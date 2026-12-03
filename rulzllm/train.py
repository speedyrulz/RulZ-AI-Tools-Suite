"""Train a LoRA on one card (M1 contract 4.4): the loop, held-out loss, checkpoints, exact resume, STOP, export.

    python -m rulzllm.train config.yaml [--job-dir DIR] [--check] [--resume] [--device cuda:0]
    python -m rulzllm.train config.yaml --fit-check [--out fit.json] [--job-dir DIR] [--device cuda:0]

The job dir (default `output_dir`) gets `config.yaml` (a copy of the run's config), `status.json`, `train.log`,
`data_cache/` (the built dataset, rulzllm.data.cache), `checkpoints/step-N/` and `export/`. A `STOP` file there ends
the run after the step under way: checkpoint, export, state `stopped`; Ctrl+C does the same. Before the first step
(preparing, loading, calibrating, the step-0 held-out loss) a STOP or a Ctrl+C ends the run once that phase is done,
state `stopped`, nothing saved; during the final export a Ctrl+C lets the export finish, then the state is `stopped`.
A second Ctrl+C aborts at once. `--check` validates the config, builds the data with the tokenizer alone (no weights)
and prints one JSON line with the data summary and the planned steps.

`--fit-check` (fit_check) runs a training run's path up to step 1 (data, load, LoRA, memory settings, vram_limit_gb,
keep_blocks auto's calibration), then ONE forward + backward of the longest training sample with AdamW's state held
as it is from step 2 on, and writes one JSON object (`--out`, and stdout): fits, the card, its free memory, the
capacity, the kept layers, the peaks, the time, the sample, and the training run's advice when it does not fit. No
optimizer step, no checkpoint, no status.json, train.log or data cache in the job dir; the random generators are put
back. Exit 0 when the check ran (fits true or false), 1 for an error (printed).

A run, in order:

1. preparing: the data (rulzllm.data.build_dataset) with the model's tokenizer (the run's commit), through the job's
   data cache: a resume or a repeated run with the same sources, tokenizer, template and data settings loads the
   samples instead of building them (status.json `data.cache`: hit | miss | off). No training samples is refused, no
   held-out samples means no held-out loss (status says so).
2. loading: `memory.vram_limit_gb` first (CUDA: torch.cuda.set_per_process_memory_fraction(limit / card), so the
   process cannot use more, as on a smaller card), then the base (rulzllm.model.load), LoRA (inject_lora, its init
   drawn after seeding train.seed), the memory settings (apply_memory), AdamW on the fp32 factors (betas 0.9 / 0.999,
   eps 1e-8) and the schedule.
3. calibrating (keep_blocks auto, CUDA only): `calibrate` at data.max_tokens, then choose_kept_blocks against the
   capacity (free plus what this process holds, at most the card and at most vram_limit_gb) less 1.25 GiB (room for
   AdamW's state, allocated in step 1); a count above the three measured ones is run for real (two synthetic steps)
   and stepped down until it fits. The predicted peak is recorded next to the measured ones. The CPU keeps 0. Out
   of memory while measuring keeps 0; any other error fails the run. A resume keeps the count the checkpoint
   recorded (its memory use stays the run's), unless the new config gives keep_blocks as a number (that is used),
   or the recorded count is not one auto measured for these settings (block_swap / vram_limit_gb /
   activation_offload / tile_mlp changed, keep_blocks was a number, or the run stopped out of memory): calibrated
   again.
4. training: per optimizer step, the step plan's samples (rulzllm.data.step_plan; one plan per epoch, shuffled by
   (seed, epoch)). N = the sum of their n_trained, counted before any forward; each sample (batch 1) backpropagates
   loss_sum / N (never a mean: M0 two-copies contract); then clip (max_grad_norm), AdamW, the schedule, zero grads.
   The logged loss is sum(loss_sum) / N. Out of GPU memory in a step: the gradients go, the kept layers halve
   (shrink_kept_blocks), the random generators go back to where the step began, and the SAME step runs again from
   its start (nothing was applied); with none left to give up, the last completed step is saved (with the generators
   as it left them) and the run fails with advice.
5. evaluating: held-out loss = sum of loss_sum over the held-out samples / their trained tokens (no grad), at step 0
   (a fresh run), every eval_every steps and at the end; one that runs out of memory is skipped and recorded
   (`held_out_errors`).
6. checkpoints every save_every steps, at STOP and at the end (rulzllm.checkpoint; newest keep_checkpoints kept).
7. exporting: rulzllm.export.export_job on the last checkpoint: the PEFT folder always (a failure fails the run), the
   GGUF adapter and the logits check when export.gguf / export.logits_check say so (a failure or a failed check is
   logged and recorded in status.json; the training run stays done: the PEFT folder is valid).

Steps: one epoch is len(step_plan) steps; the run is `epochs` epochs (a fractional last epoch stops at
ceil(fraction x its steps)), capped by max_steps (epochs 0 with max_steps: max_steps steps). Learning rate per
optimizer step s (0-based): train.lr x (s + 1) / (warmup + 1) during the warmup, then cosine (0.5 (1 + cos(pi p))),
linear (1 - p) or constant, p = (s - warmup) / (total - warmup).

The model: a Hugging Face repo id is resolved ONCE per run, resume or fit check (resolve_model): model.revision (a
branch, tag or commit; none = the main branch) becomes the commit it points at then, and the tokenizer, the prepared
base, the weights (fetched by that commit), the recorded base identity and the export all use that one commit, even
if the branch moves while the run goes on.

Resume (`--resume`): the newest complete checkpoint. Refused before anything in the job dir changes when the training
settings differ (training_hash; the changed keys are named), the base model's weights do (base_identity: config.json,
the shards' sha256 or the hub commit; the changed files are named), the device kind (cuda / cpu) or load dtype does,
or the data does (fingerprint). A hub repo resumes on exactly the commit the checkpoint recorded, wherever its branch
points now (check_resume_base; refused for another repo, a model.revision naming another commit, or that commit not on
disk and not fetchable). `model.revision` is outside training_hash. The memory placement settings (memory.block_swap,
keep_blocks, activation_offload, tile_mlp, vram_limit_gb) are outside training_hash, so a resume may change them
(after an out-of-memory stop, for one); memory.loss and ce_chunk are not. It restores the LoRA, AdamW, the schedule,
every random generator and the kept-layer count (see 3.), and continues at the next step of the same epoch's plan: on
the CPU in fp32 a resumed run is bit-identical to an uninterrupted one. A fresh run in a job dir that already has
checkpoints is refused (the two runs' checkpoints would mix).
"""
from __future__ import annotations

import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # before torch initialises CUDA: the same card numbers as nvidia-smi

import argparse
import dataclasses
import gc
import importlib.metadata
import json
import logging
import math
import random
import re
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import yaml

from . import __version__
from . import checkpoint as ckptio
from . import config as rcfg
from . import prepare
from .status import FINAL_STATES, STOP_NAME, StatusWriter, rel_path, stop_requested

log = logging.getLogger("rulzllm")

GiB = 1024 ** 3
# left free below the capacity when choosing the kept layers: AdamW's state is allocated in step 1, after the
# measurement (about 0.35 GiB for an 8B at rank 16)
CALIBRATION_RESERVE = int(1.25 * GiB)
LOG_FILE = "train.log"
CONFIG_COPY = "config.yaml"
DATA_CACHE = "data_cache"  # <job>/data_cache: rulzllm.data.cache
ADVICE = ("To fit, resume with more memory.block_swap (that many layers keep their weights in RAM), "
          "or start a new run with a lower data.max_tokens or model.base_format 4bit.")
# memory keys whose change makes a resumed keep_blocks auto measure again
RECALIBRATE_ON = ("block_swap", "vram_limit_gb", "activation_offload", "tile_mlp")


class TrainError(RuntimeError):
    """A run the trainer refuses, or ends as failed; the message says why."""


class ResumeRefused(TrainError):
    """--resume cannot continue this job: no checkpoint, or the data or the training settings changed."""


class OutOfMemoryStop(TrainError):
    """A step ran out of GPU memory with every layer already checkpointed."""


# ------------------------------------------------------------------------------------------------ small helpers
def lr_factor(step: int, *, total: int, warmup: int, schedule: str) -> float:
    """The multiplier of train.lr for optimizer step `step` (0-based): (step + 1) / (warmup + 1) during the warmup
    (no step at lr 0), then cosine / linear decay over the remaining steps (progress 0 at the first one after the
    warmup), or constant."""
    if warmup > 0 and step < warmup:
        return (step + 1) / (warmup + 1)
    if schedule == "constant":
        return 1.0
    progress = min(max((step - warmup) / max(1, total - warmup), 0.0), 1.0)
    if schedule == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    if schedule == "linear":
        return 1.0 - progress
    raise ValueError(f"unknown schedule {schedule!r}")


def total_steps(plan_len: Callable[[int], int], *, epochs: float, max_steps: int | None) -> int:
    """Optimizer steps of the run: whole epochs (plan_len(e) steps each), a fractional last epoch stopping at
    ceil(fraction x its steps), capped by max_steps. epochs <= 0 with max_steps: max_steps."""
    epochs = float(epochs or 0)
    if epochs <= 0:
        if not max_steps:
            raise ValueError("train.epochs or train.max_steps must be set")
        return int(max_steps)
    full = int(math.floor(epochs + 1e-9))
    frac = epochs - full
    total = sum(plan_len(e) for e in range(full))
    if frac > 1e-9:
        total += int(math.ceil(frac * plan_len(full) - 1e-9))
    if max_steps:
        total = min(total, int(max_steps))
    return total


def seed_all(seed: int) -> None:
    """python, numpy and torch (CPU and every CUDA device) from one seed. Called right before inject_lora: the LoRA
    init draws from torch's CPU generator."""
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np

        np.random.seed(int(seed) % (2 ** 32))
    except ImportError:
        pass


def versions() -> dict:
    out = {"rulzllm": __version__, "python": sys.version.split()[0], "torch": torch.__version__}
    for pkg in ("transformers", "peft", "liger-kernel", "safetensors"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def resolve_device(name: str | None = None) -> torch.device:
    """`--device`: cuda:0 when CUDA is available, else the CPU (tests only)."""
    if not name:
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    dev = torch.device(name)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise TrainError(f"--device {name}: CUDA is not available in this process")
        if dev.index is None:
            dev = torch.device("cuda", 0)
        if dev.index >= torch.cuda.device_count():
            raise TrainError(f"--device {name}: this process sees {torch.cuda.device_count()} CUDA devices")
        torch.cuda.set_device(dev)
    return dev


def _flatten(d, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _training_key(key: str) -> bool:
    """A dotted config key that training_hash covers (rulzllm.config's list of keys that do not change a step)."""
    parts = tuple(key.split("."))
    for x in getattr(rcfg, "_NOT_TRAINING", ()):
        if (isinstance(x, str) and parts[0] == x) or (isinstance(x, tuple) and parts[:len(x)] == x):
            return False
    return True


def config_changes(saved: dict, cfg) -> list[str]:
    """'key: old -> new' for every training-relevant key of `cfg` that differs from `saved` (a checkpoint's config)."""
    now = _flatten(json.loads(json.dumps(rcfg.to_dict(cfg), default=str)))
    then = _flatten(saved or {})
    missing = object()

    def show(v) -> str:
        return "(none)" if v is missing else json.dumps(v)

    out = []
    for k in sorted(set(now) | set(then)):
        a, b = then.get(k, missing), now.get(k, missing)
        if a != b and _training_key(k):
            out.append(f"{k}: {show(a)} -> {show(b)}")
    return out


COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")  # a (short) commit hash in model.revision, not a branch or tag name


def resolve_model(cfg_model, revision: str | None = None):
    """model.path resolved ONCE for a run, a resume or a fit check: (the model config to use from here on, its
    Source). A Hugging Face repo's `revision` (default model.revision: a branch, tag or commit; None its main branch)
    becomes the commit it points at now, and the returned config pins that commit, so the tokenizer, the prepared base,
    the weights and the recorded base identity are all of one commit even if the branch moves during the run. A local
    folder is returned as it is."""
    from rulzllm.model.load import resolve_source

    asked = revision if revision is not None else getattr(cfg_model, "revision", None)
    src = resolve_source(cfg_model.path, weights=False, revision=asked)
    if not src.is_hub:
        return cfg_model, src
    if src.revision != asked:
        log.info("%s: %s is commit %s; this run uses that commit throughout", src.repo_id, asked or "the main branch",
                 src.revision)
    return dataclasses.replace(cfg_model, revision=src.revision), src


def load_tokenizer(cfg_model, src=None):
    """The tokenizer of model.path at model.revision (a hub repo: only its small metadata files, at the pinned
    snapshot; never the weights), or of an already resolved Source (resolve_model)."""
    from transformers import AutoTokenizer

    from rulzllm.model.load import resolve_source

    if src is None:
        src = resolve_source(cfg_model.path, weights=False, revision=getattr(cfg_model, "revision", None))
    return AutoTokenizer.from_pretrained(src.path)


def build_data(cfg, job: Path | None, *, write: bool = True, src=None):
    """rulzllm.data.build_dataset at data.max_tokens with the model's tokenizer (of `src` when the run resolved the
    model already, resolve_model), through the data cache in `<job>/data_cache` (`write` False only reads it; no job:
    no cache). The report says `cache`: hit | miss | off."""
    from rulzllm.data import build_dataset

    return build_dataset(cfg.data, load_tokenizer(cfg.model, src), max_tokens=int(cfg.data.max_tokens),
                         cache_dir=(Path(job) / DATA_CACHE) if job is not None else None, cache_write=write)


def store_data_cache(build, job: Path) -> None:
    """Write a build that missed a read-only cache lookup (a resume builds before its checks, which must leave the job
    dir as it was) into `<job>/data_cache`, once the run has started."""
    if build is None or build.report.get("cache") != "miss" or not build.report.get("cache_key"):
        return
    from rulzllm.data import cache as data_cache

    data_cache.save(Path(job) / DATA_CACHE, build.report["cache_key"], build)


def write_config_copy(cfg, job: Path) -> Path:
    """<job>/config.yaml: the run's config as the trainer read it, output_dir set to the job dir (the export and a
    resume read it)."""
    from rulzllm.common.atomic import writing

    d = rcfg.to_dict(cfg)
    d["output_dir"] = str(job)
    path = job / CONFIG_COPY
    with writing(path) as tmp:
        Path(tmp).write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _prepared_shard_hashes(cfg_model, src) -> dict:
    """The source shards' entries ({name: {size, mtime_ns, sha256}}) a prepared base's manifest recorded when it was
    made (rulzllm.model.prepared hashes every source shard once then); {} for bf16 or without a local manifest."""
    from rulzllm.model import prepared

    if cfg_model.base_format == "bf16":
        return {}
    folder = (Path(cfg_model.prepared_dir) if cfg_model.prepared_dir
              else prepared.default_dir(src, cfg_model.base_format))
    source = (prepared.read_manifest(folder) or {}).get("source") or {}
    return dict(source.get("shards") or {}) if source.get("kind") == "local" else {}


_UNSET = object()


def base_identity(cfg_model, src=None, *, pinned=_UNSET) -> dict:
    """What the base model is, recorded in every checkpoint (trainer_state.json "base") and compared on resume: the
    model path, base_format, config.json's sha256 and the weights: a Hugging Face repo's commit (the snapshot the run
    resolved, `src`; the model.revision the user asked for is recorded as `pinned` and not compared), or a local
    folder's safetensors shards by name, size and sha256. A shard's sha256 is taken from the prepared base's manifest
    when its size and modification time still match the ones hashed there (the prepared base's own rule), else
    computed now (once per run: an 8B's bf16 shards take a minute or so). Without `src` model.path is resolved
    here."""
    from rulzllm.model import prepared
    from rulzllm.model.load import resolve_source

    if pinned is _UNSET:
        pinned = getattr(cfg_model, "revision", None)
    if src is None:
        src = resolve_source(cfg_model.path, weights=False, revision=getattr(cfg_model, "revision", None))
    ident = prepared.source_identity(src, with_sha256=False)
    out = {"path": str(cfg_model.path), "base_format": cfg_model.base_format, "kind": ident["kind"],
           "config_sha256": ident.get("config_sha256")}
    if ident["kind"] == "hub":
        out.update(repo=ident.get("repo"), revision=ident.get("revision"), pinned=pinned)
        return out
    known = _prepared_shard_hashes(cfg_model, src)
    shards = {}
    for name, e in ident.get("shards", {}).items():
        k = known.get(name) or {}
        same_file = (k.get("size"), k.get("mtime_ns")) == (e["size"], e["mtime_ns"]) and k.get("sha256")
        sha = k["sha256"] if same_file else prepared.sha256_file(src.path / name)
        shards[name] = {"size": e["size"], "sha256": sha}
    out["shards"] = shards
    return out


def base_changes(saved: dict, now: dict) -> list[str]:
    """How the base model of `now` differs from the one a checkpoint recorded (`saved`); [] when it is the same."""
    def short(v):
        return str(v)[:12] if v else str(v)

    out = []
    for key in ("base_format", "kind", "repo", "revision", "config_sha256"):
        if saved.get(key) != now.get(key):
            label = "config.json sha256" if key == "config_sha256" else key
            out.append(f"{label} {short(saved.get(key))} -> {short(now.get(key))}")
    if saved.get("kind") == now.get("kind") == "local":
        a, b = saved.get("shards") or {}, now.get("shards") or {}
        for name in sorted(set(a) | set(b)):
            if name not in b:
                out.append(f"{name} is gone")
            elif name not in a:
                out.append(f"{name} is new")
            elif (a[name].get("size"), a[name].get("sha256")) != (b[name].get("size"), b[name].get("sha256")):
                out.append(f"{name} (sha256 {short(a[name].get('sha256'))} -> {short(b[name].get('sha256'))}, size "
                           f"{a[name].get('size')} -> {b[name].get('size')})")
    return out


def capacity_bytes(free: int, reserved: int, total: int, limit_gb: float | None = None) -> int:
    """What this process may hold on the card: what is free plus its own allocator cache (the model already loaded
    is part of the peaks measured), at most the card's total and at most memory.vram_limit_gb."""
    cap = min(int(free) + int(reserved), int(total))
    if limit_gb is not None:
        cap = min(cap, int(float(limit_gb) * GiB))
    return cap


def apply_vram_limit(device: torch.device, limit_gb: float | None) -> dict | None:
    """memory.vram_limit_gb: on a CUDA device the caching allocator may then hold at most that much
    (torch.cuda.set_per_process_memory_fraction(limit / card)); going past it is an out-of-memory error, as on a card
    of that size. Call before anything is loaded. None without a limit; on the CPU nothing is set. Returns the figures
    status.json records."""
    if limit_gb is None:
        return None
    limit_gb = float(limit_gb)
    if torch.device(device).type != "cuda":
        log.info("memory.vram_limit_gb %.2f has no effect on the CPU", limit_gb)
        return {"limit_gb": limit_gb, "applied": False}
    total = int(torch.cuda.get_device_properties(device).total_memory)
    fraction = min(1.0, limit_gb * GiB / total)
    if fraction >= 1.0:
        log.warning("memory.vram_limit_gb %.2f is not below the card's %.2f GiB: no cap", limit_gb, total / GiB)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    log.info("memory.vram_limit_gb: this process may use %.2f of the card's %.2f GiB (fraction %.4f)",
             min(limit_gb, total / GiB), total / GiB, fraction)
    return {"limit_gb": limit_gb, "card_gb": round(total / GiB, 2), "fraction": round(fraction, 4), "applied": True}


def predicted_peak(cal: dict, kept: int) -> float | None:
    """The reserved peak a step with `kept` kept layers should reach, from the calibration (bytes): peak_one +
    (kept - 1) x per_block (choose_kept_blocks' model; with 0 or 1 kept, the measured one-kept peak, an upper
    bound for 0)."""
    peak_one, per_block = cal.get("peak_one"), cal.get("per_block")
    if peak_one is None:
        return None
    return float(peak_one) + max(0, int(kept) - 1) * float(per_block or 0.0)


def is_oom(e: BaseException) -> bool:
    """An out-of-memory error: torch.OutOfMemoryError, or the plain RuntimeError form some CUDA paths raise ("CUDA
    error: out of memory", cuBLAS / cuDNN allocation failures). The trainer's own errors never count."""
    if isinstance(e, torch.OutOfMemoryError):
        return True
    if isinstance(e, TrainError) or not isinstance(e, RuntimeError):
        return False
    text = str(e).lower()
    return "out of memory" in text or "cublas_status_alloc_failed" in text or "cudnn_status_alloc_failed" in text


def _first_line(e: BaseException, limit: int = 300) -> str:
    return (str(e).strip().splitlines() or [type(e).__name__])[0][:limit]


def guarded_calibration(measure: Callable[[], tuple[int, dict]], cleanup: Callable[[], None]) -> tuple[int, dict]:
    """Run the kept-layer measurement; running out of memory while measuring means no layer keeps its activations
    (kept 0, with a warning). Any other error is raised: a calibration bug must fail the run, not hide behind 0.
    `cleanup` (gradients and the allocator cache) runs in every case."""
    try:
        return measure()
    except Exception as e:  # noqa: BLE001  (sorted right below)
        if not is_oom(e):
            raise
        what = _first_line(e)
        log.warning("Out of GPU memory while measuring the kept layers (%s); every layer is checkpointed", what)
        return 0, {"kept": 0, "reason": f"out of memory while measuring: {what}"}
    finally:
        cleanup()


def verify_fits(oom: bool, retries: int, peak_reserved: float, capacity: float, *,
                reserve: int = CALIBRATION_RESERVE) -> bool:
    """One verify round of a kept count passes (rulzllm.common.checkpointing.verify_passes) against the capacity less
    the reserve the prediction kept free (AdamW's state arrives in step 1, after the synthetic passes): a count that
    leaves less than the reserve fails, as the prediction would have refused it."""
    from rulzllm.common import checkpointing as ck

    return ck.verify_passes(oom, retries, peak_reserved, capacity - reserve)


def plan_kept_blocks(cal: dict | None, capacity: int, *, reserve: int = CALIBRATION_RESERVE,
                     verify: Callable[[int], bool | None] | None = None) -> tuple[int, dict]:
    """How many layers keep their activations, from `calibrate`'s figures (bytes) and the capacity (capacity_bytes).
    Budget = capacity - reserve; choose_kept_blocks predicts the count; a prediction above the measured three is
    verified with `verify(k)` (True / False / None = undetermined; rulzllm.common.checkpointing.verify_kept_counts
    steps it down). Returns (count, figures for status.json: the measured peaks with 1 and 3 kept and the predicted
    peak of the chosen count, in GiB)."""
    from rulzllm.common import checkpointing as ck

    if not cal:
        return 0, {"kept": 0, "reason": "not measured"}
    n = int(cal.get("n_candidates") or 0)
    budget = int(capacity) - int(reserve)
    figures = {"sample_len": cal.get("sample_len"), "candidates": n, "budget_gb": round(budget / GiB, 2),
               "capacity_gb": round(capacity / GiB, 2), "reserve_gb": round(reserve / GiB, 2),
               "oom_at": cal.get("oom_at"),
               "measured_peak_gb": {str(k): round(v / GiB, 2) for k, v in (cal.get("peak_reserved") or {}).items()}}
    peak_one, per_block = cal.get("peak_one"), cal.get("per_block")
    if n <= 0 or peak_one is None:
        return 0, {**figures, "kept": 0, "reason": "no layer can keep its activations (one kept ran out of memory)"
                   if n > 0 else "no candidate layer"}
    figures["peak_one_gb"] = round(peak_one / GiB, 2)
    if per_block is None:  # 1 kept fit, 3 ran out
        kept = 1 if peak_one <= budget else 0
        return kept, {**figures, "kept": kept, "predicted_peak_gb": round(predicted_peak(cal, kept) / GiB, 2),
                      "reason": "three kept ran out of memory while measuring"}
    figures["per_block_gb"] = round(per_block / GiB, 3)
    predicted = ck.choose_kept_blocks(n, peak_one, per_block, budget)
    kept = predicted
    if predicted > ck.MEASURED_KEPT and verify is not None:
        kept = ck.verify_kept_counts({"gpu": predicted}, {"gpu": min(ck.MEASURED_KEPT, n)},
                                     lambda counts, searching: {"gpu": verify(counts["gpu"])})["gpu"]
    return kept, {**figures, "predicted": predicted, "kept": kept,
                  "predicted_peak_gb": round(predicted_peak(cal, kept) / GiB, 2)}


def accumulate(model, info, samples, device) -> tuple[torch.Tensor, int]:
    """Forward and backward of one optimizer step's samples, gradients accumulating on the LoRA factors.

    N = sum of the samples' n_trained, counted BEFORE any forward; each sample (batch 1) backpropagates its summed
    loss / N, so the step's gradient is that of the mean over all of the step's trained tokens, however they are spread
    over the samples. Returns (sum of the samples' summed losses, fp32, detached; N)."""
    from rulzllm.model import hidden_states, loss_sum

    n_step = sum(int(s.n_trained) for s in samples)
    div = max(n_step, 1)
    total = torch.zeros((), dtype=torch.float32, device=device)
    for s in samples:
        ids = torch.tensor([s.input_ids], dtype=torch.long, device=device)
        labels = torch.tensor([s.labels], dtype=torch.long, device=device)
        hidden = hidden_states(model, ids, None)
        part, n = loss_sum(model, info, hidden, labels)
        if n != int(s.n_trained):
            raise TrainError(f"sample {s.sample_id}: the loss counted {n} trained tokens, the data layer "
                             f"{s.n_trained} (labels and n_trained disagree)")
        (part / div).backward()
        total = total + part.detach().float()
        del hidden, part
    return total, n_step


@dataclass
class StepResult:
    loss: float
    n_trained: int
    tokens: int
    seconds: float
    lr: float
    grad_norm: float | None
    peak_allocated: int | None = None
    peak_reserved: int | None = None


class _CtrlC:
    """For the whole run: the first Ctrl+C asks for a clean stop, which the run carries out at its next safe point
    (`what()` says which, in the log): after the step under way while training (as a STOP file does), at the end of
    the phase under way before training (nothing is saved then), after the export while exporting. A second Ctrl+C
    raises KeyboardInterrupt at once. Only in the main thread (signal handlers cannot be set elsewhere)."""

    def __init__(self, what: Callable[[], str] | None = None):
        self.requested = False
        self._old = None
        self._what = what

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            self._old = signal.signal(signal.SIGINT, self._handler)
        return self

    def _handler(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        what = self._what() if self._what is not None else "stopping at the next safe point"
        log.warning("Ctrl+C: %s; press Ctrl+C again to abort at once", what)

    def __exit__(self, *exc):
        if self._old is not None:
            signal.signal(signal.SIGINT, self._old)
            self._old = None
        return False


# ------------------------------------------------------------------------------------------------ the trainer
class Trainer:
    """One training run in one job dir (see the module docstring). `run()` drives it; the pieces are methods so the
    tests can reach them (train_step, evaluate, save)."""

    def __init__(self, cfg, job: Path, *, status: StatusWriter, device: torch.device, dtype: torch.dtype,
                 min_dim: int | None = None, on_step: Callable | None = None, base: dict | None = None,
                 model_cfg=None, source=None):
        self.cfg, self.job, self.status = cfg, Path(job), status
        # model.path resolved once for the whole run (resolve_model): the config pinned to the commit, and its Source;
        # None until resolve() (a resume and the fit check pass them in)
        self.model_cfg, self.source = (model_cfg or cfg.model), source
        self.device, self.dtype, self.min_dim = device, dtype, min_dim
        self.on_step = on_step
        self.build = None
        self.model = self.info = self.lora = self.mem = self.optimizer = self.scheduler = None
        self._plans: dict[int, list[list[int]]] = {}
        self.total = 0
        self.step = 0  # optimizer steps done
        self.pos = (0, 0)  # (epoch, index) of the next step in its epoch's plan
        self.last_pos: tuple[int, int] | None = None  # (epoch, index) of the last step done
        self.losses: list[list] = []  # [step, loss] per step, the restored ones included
        self.held_out: list[list] = []  # [step, held-out loss]
        self.calibration: dict | None = None
        self.saved_step: int | None = None
        self.resumed_from: int | None = None
        self.tokens_seen = 0
        self.trained_tokens = 0
        self.peak_allocated = 0
        self.peak_reserved = 0
        self.ctrl_c: _CtrlC | None = None
        self.applying = False  # inside optimizer.step() / scheduler.step() of train_step
        self.vram_limit: dict | None = None  # apply_vram_limit's figures
        self.recalibrate: list[str] = []  # a resume with keep_blocks auto measures again: the memory keys that changed
        self.kept_source = "config"  # where the kept-layer count came from: config | calibrated | recorded
        self._verified: list[dict] = []  # the verify rounds of the last calibration
        self.phase = "starting"  # what the run is doing (what a first Ctrl+C does depends on it)
        self.stop_reason: str | None = None  # "STOP file" | "Ctrl+C" once the loop stopped
        self.base: dict | None = base  # base_identity of the model this run trains on (trainer_state.json "base")
        self._rng_snapshot: dict | None = None  # every generator's state at the start of the step under way
        self.held_out_errors: list[list] = []  # [step, "out of memory"] per held-out measurement that ran out
        self.oom_stop = False  # the run stopped out of GPU memory (recorded in the checkpoint it saved)

    # ---- plans
    def plan(self, epoch: int) -> list[list[int]]:
        if epoch not in self._plans:
            from rulzllm.data import step_plan

            self._plans[epoch] = step_plan(self.build.train, tokens_per_step=int(self.cfg.train.tokens_per_step),
                                           seed=int(self.cfg.train.seed), epoch=int(epoch))
        return self._plans[epoch]

    def _advance(self, epoch: int, index: int) -> tuple[int, int]:
        index += 1
        if index >= len(self.plan(epoch)):
            return epoch + 1, 0
        return epoch, index

    def epoch_progress(self) -> float:
        if self.last_pos is None:
            return 0.0
        e, i = self.last_pos
        return round(e + (i + 1) / len(self.plan(e)), 4)

    # ---- setup
    def resolve(self) -> None:
        """model.path to one commit (resolve_model), once: the tokenizer, the weights and the base identity of this
        run all come from that snapshot."""
        if self.source is None:
            self.model_cfg, self.source = resolve_model(self.cfg.model)

    def prepare_data(self, build=None) -> None:
        st = self.status
        st.set_state("preparing")
        if build is None:
            self.resolve()
            log.info("Preparing the data (%d source%s, max %d tokens)", len(self.cfg.data.sources),
                     "" if len(self.cfg.data.sources) == 1 else "s", self.cfg.data.max_tokens)
            build = build_data(self.cfg, self.job, src=self.source)
        self.build = build
        summ = prepare.summary(build)
        if build.report.get("cache"):  # hit | miss | off (rulzllm.data.cache); absent for a build passed in
            summ["cache"] = build.report["cache"]
        st.update(force=True, data=summ, train_samples=len(build.train), held_out_samples=len(build.held_out),
                  held_out=[])
        tot = summ["totals"]
        log.info("Data: %s rows read, %s kept, %s refused, %s cut, %s dropped; %d train / %d held out samples, %s "
                 "trained tokens (fingerprint %s, cache %s)", tot.get("read"), tot.get("kept"),
                 sum(summ["refused"].values()), tot.get("cut"), tot.get("dropped"), len(build.train),
                 len(build.held_out), summ["tokens"].get("train_trained"), build.fingerprint[:12],
                 summ.get("cache", "not used"))
        for reason, n in sorted(summ["refused"].items()):
            log.info("  refused %d: %s", n, reason)
        if not build.train:
            raise TrainError("no training samples: every sample was refused or held out (data.held_out.ids), nothing "
                             "to train")
        if not build.held_out:
            note = "no held-out samples (data.held_out.every 0 and no ids): no held-out loss is measured"
            log.info(note)
            st.update(held_out_note=note)
        self.total = total_steps(lambda e: len(self.plan(e)), epochs=float(self.cfg.train.epochs or 0),
                                 max_steps=self.cfg.train.max_steps)
        st.update(force=True, steps=self.total, steps_per_epoch=len(self.plan(0)), epochs=self.cfg.train.epochs)
        log.info("Plan: %d steps (%d per epoch, epochs %s, max_steps %s), up to %d tokens per step", self.total,
                 len(self.plan(0)), self.cfg.train.epochs, self.cfg.train.max_steps, self.cfg.train.tokens_per_step)

    def load_model(self) -> None:
        from rulzllm.model import apply_memory, inject_lora, load

        cfg, st = self.cfg, self.status
        st.set_state("loading")
        self.vram_limit = apply_vram_limit(self.device, cfg.memory.vram_limit_gb)  # before anything is on the card
        st.update(force=True, vram_limit=self.vram_limit)
        kw = {"min_dim": int(self.min_dim)} if self.min_dim else {}
        self.resolve()
        loaded = load(self.model_cfg, cfg.memory, self.device, log=log, dtype=self.dtype, source=self.source, **kw)
        self.model, self.info = loaded.model, loaded.info
        if self.base is None:  # (a resume brings the one it checked against the checkpoint)
            log.info("Recording the base model's identity (sha256 of its weight files, once per run)")
            self.base = base_identity(self.model_cfg, self.source, pinned=cfg.model.revision)
        st.update(force=True, base={k: v for k, v in self.base.items() if k != "shards"},
                  base_shards=len(self.base.get("shards") or {}))
        seed_all(int(cfg.train.seed))
        self.lora = inject_lora(self.model, cfg.lora, self.info)
        self.mem = apply_memory(self.model, cfg.memory, self.info)
        params = self.lora.parameters()
        self.optimizer = torch.optim.AdamW(params, lr=float(cfg.train.lr), betas=(0.9, 0.999), eps=1e-8,
                                           weight_decay=float(cfg.train.weight_decay))
        total, warmup, schedule = self.total, int(cfg.train.warmup_steps), cfg.train.schedule
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda s: lr_factor(s, total=total, warmup=warmup, schedule=schedule))
        n_params = sum(p.numel() for p in params)
        log.info("LoRA: %d modules, rank %d, alpha %s%s, %.1fM trainable parameters (fp32); %s on %s", len(
            self.lora.layers), self.lora.rank, self.lora.alpha, " (rsLoRA)" if self.lora.rslora else "", n_params / 1e6,
            str(self.dtype).replace("torch.", ""), self.device)
        st.update(force=True, device=str(self.device), lora_modules=len(self.lora.layers), lora_params=n_params,
                  base_format=self.info.base_format, model_family=self.info.family, kept_blocks=self.mem.kept,
                  keep_blocks=cfg.memory.keep_blocks)

    def resume_kept(self, state: dict) -> tuple[int, str]:
        """The kept-layer count of a resumed run: keep_blocks given as a number in the new config is used (apply_memory
        set it); "auto" keeps the count the checkpoint recorded, unless that count is not one auto measured for these
        settings: a memory key of RECALIBRATE_ON changed, keep_blocks was a number in the stopped run, or the run
        stopped out of GPU memory (the checkpoint's `oom_stop`). Then `self.recalibrate` says why and run() measures
        again. Returns (count now, how)."""
        from rulzllm.model import set_kept_blocks

        mem = self.cfg.memory
        if mem.keep_blocks != "auto":
            self.kept_source = "config"
            return self.mem.kept, f"keep_blocks {mem.keep_blocks} from the config"
        saved = ((state.get("config") or {}).get("memory") or {})
        why = [f"memory.{k} {saved.get(k)} -> {getattr(mem, k)}" for k in RECALIBRATE_ON
               if saved.get(k) != getattr(mem, k)]
        if saved.get("keep_blocks", "auto") != "auto":
            why.append(f"memory.keep_blocks {saved.get('keep_blocks')} -> auto")
        if state.get("oom_stop"):
            why.append("the run stopped out of GPU memory")
        self.recalibrate = why
        if why:
            self.kept_source = "calibrated"
            return self.mem.kept, f"to be calibrated again ({', '.join(why)})"
        self.kept_source = "recorded"
        return set_kept_blocks(self.mem, int(state.get("kept_blocks") or 0)), "as recorded"

    def restore(self, ckpt: Path) -> None:
        """Continue from a checkpoint (after load_model): LoRA, AdamW, schedule, kept layers (resume_kept), position,
        history; the random generators last."""
        state = ckptio.restore(ckpt, lora_set=self.lora, optimizer=self.optimizer, scheduler=self.scheduler)
        self.step = int(state["step"])
        self.resumed_from = self.step
        self.last_pos = (int(state["epoch"]), int(state["index"]))
        self.pos = self._advance(*self.last_pos)
        self.losses = [list(x) for x in state.get("losses") or []]
        self.held_out = [list(x) for x in state.get("held_out") or []]
        self.held_out_errors = [list(x) for x in state.get("held_out_errors") or []]
        self.calibration = state.get("calibration")
        self.tokens_seen = int(state.get("tokens_seen") or 0)
        self.trained_tokens = int(state.get("trained_tokens") or 0)
        kept, how = self.resume_kept(state)
        self.saved_step = self.step
        ckptio.restore_rng(ckpt)
        st = self.status
        if self.losses:  # the status file's loss history continues where the stopped run's ended
            last_lr = state.get("lr") or self.optimizer.param_groups[0]["lr"]
            for s, loss in self.losses:
                st.step(int(s), float(loss), float(last_lr))
            if hasattr(st, "_dts"):  # replayed steps took no time: they must not count into the ETA
                st._dts.clear()
                st._last_step_time = None
        st.update(force=True, resumed_from=self.step, held_out=list(self.held_out),
                  held_out_errors=list(self.held_out_errors), kept_blocks=kept, kept_source=self.kept_source,
                  calibration=self.calibration, epoch=self.epoch_progress(), checkpoints=self._checkpoint_list())
        log.info("Resumed from %s: step %d of %d, epoch %d step %d of %d, %d layers keep their activations (%s)",
                 ckpt.name, self.step, self.total, self.pos[0], self.pos[1] + 1, len(self.plan(self.pos[0])), kept,
                 how)

    # ---- calibration (CUDA only)
    def capacity(self) -> int:
        """capacity_bytes on the run's card now: free + this process's cache, at most the card and vram_limit_gb."""
        free, total = torch.cuda.mem_get_info(self.device)
        return capacity_bytes(free, torch.cuda.memory_reserved(self.device), total, self.cfg.memory.vram_limit_gb)

    def calibrate_kept(self) -> None:
        """keep_blocks auto: measure and choose the kept-layer count (module docstring, 3.); 0 on the CPU."""
        from rulzllm.model import calibrate, set_kept_blocks

        cfg, st = self.cfg, self.status
        if cfg.memory.keep_blocks != "auto":
            return
        self.kept_source = "calibrated"
        if self.device.type != "cuda":
            self.calibration = {"kept": 0, "reason": "no calibration on the CPU"}
            set_kept_blocks(self.mem, 0)
            st.update(force=True, kept_blocks=0, kept_source=self.kept_source, calibration=self.calibration)
            return
        st.set_state("calibrating")
        dev = self.device
        self._verified = []

        def measure() -> tuple[int, dict]:
            cal = calibrate(self.model, int(cfg.data.max_tokens), state=self.mem)
            free_cuda()
            return plan_kept_blocks(cal, self.capacity(), verify=self._verify_kept)

        def cleanup() -> None:
            self._clear_grads()
            free_cuda()

        kept, figures = guarded_calibration(measure, cleanup)
        kept = set_kept_blocks(self.mem, kept)
        figures["kept"] = kept
        if self._verified:
            figures["verified"] = list(self._verified)
        if cfg.memory.vram_limit_gb is not None:
            figures["vram_limit_gb"] = float(cfg.memory.vram_limit_gb)
        torch.cuda.reset_peak_memory_stats(dev)  # a calibration's peak is not a training step's
        self.calibration = figures
        st.update(force=True, kept_blocks=kept, kept_source=self.kept_source, calibration=figures,
                  vram_predicted_peak_gb=figures.get("predicted_peak_gb"))
        log.info("keep_blocks auto: %d of %d layers keep their activations at %d tokens (%s)", kept,
                 figures.get("candidates", 0), cfg.data.max_tokens,
                 ", ".join(f"{k} {v}" for k, v in figures.items() if k not in ("kept", "candidates", "verified")))

    def _verify_kept(self, k: int) -> bool | None:
        """Two synthetic max_tokens steps back to back with `k` kept layers: passes with no out-of-memory error, no
        allocator retries and a reserved peak that leaves the calibration reserve plus checkpointing.verify_margin
        free (verify_fits)."""
        from rulzllm.model import set_kept_blocks
        from rulzllm.model.memory import synthetic_step

        dev, n = self.device, int(self.cfg.data.max_tokens)
        set_kept_blocks(self.mem, k)
        torch.cuda.synchronize(dev)
        free_cuda()
        capacity = self.capacity()  # (vram_limit_gb included)
        torch.cuda.reset_peak_memory_stats(dev)
        before = torch.cuda.memory_stats(dev)
        oom = False
        try:
            synthetic_step(self.model, self.mem, n, seed=0)
            synthetic_step(self.model, self.mem, n, seed=1)
        except Exception as e:  # noqa: BLE001  (only out of memory is an answer here)
            if not is_oom(e):
                raise
            oom = True
        # (out of the except block: its traceback no longer holds the failed pass's tensors)
        torch.cuda.synchronize(dev)
        if oom and self.mem.block_swap is not None:
            self.mem.block_swap.reset()  # prefetched copies of the aborted pass are stale
        after = torch.cuda.memory_stats(dev)
        retries = after.get("num_alloc_retries", 0) - before.get("num_alloc_retries", 0)
        peak = torch.cuda.max_memory_reserved(dev)
        self._clear_grads()
        free_cuda()
        ok = verify_fits(oom, retries, peak, capacity)
        self._verified.append({"kept": int(k), "fits": bool(ok), "peak_reserved_gb": round(peak / GiB, 2),
                               "capacity_gb": round(capacity / GiB, 2),
                               "budget_gb": round((capacity - CALIBRATION_RESERVE) / GiB, 2), "oom": oom,
                               "alloc_retries": int(retries)})
        log.info("keep_blocks auto: verifying %d kept: %s (peak reserved %.2f GiB, budget %.2f = capacity %.2f less "
                 "the %.2f reserve%s)", k, "fits" if ok else "does not fit", peak / GiB,
                 (capacity - CALIBRATION_RESERVE) / GiB, capacity / GiB, CALIBRATION_RESERVE / GiB,
                 ", out of memory" if oom else "")
        return ok

    # ---- one step
    def _clear_grads(self) -> None:
        if self.lora is not None:
            for p in self.lora.parameters():
                p.grad = None

    def train_step(self, samples) -> StepResult:
        """One optimizer step on `samples` (see accumulate): forward/backward, clip, AdamW, schedule, zero grads."""
        cfg, dev = self.cfg, self.device
        cuda = dev.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        total, n = accumulate(self.model, self.info, samples, dev)
        params = self.lora.parameters()
        max_norm = float(cfg.train.max_grad_norm or 0)
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm if max_norm > 0 else float("inf"))
        grad_norm = float(norm)
        loss = float(total) / max(n, 1)
        if not (math.isfinite(grad_norm) and math.isfinite(loss)):
            self._clear_grads()
            raise TrainError(f"step {self.step + 1}: loss {loss} / gradient norm {grad_norm} is not finite; nothing "
                             f"was applied (the last checkpoint stands)")
        lr = float(self.optimizer.param_groups[0]["lr"])
        self.applying = True  # from here an out-of-memory error leaves the factors partly updated: no redo
        self.optimizer.step()
        self.scheduler.step()
        self.applying = False
        self.optimizer.zero_grad(set_to_none=True)
        res = StepResult(loss=loss, n_trained=n, tokens=sum(len(s.input_ids) for s in samples),
                         seconds=time.perf_counter() - t0, lr=lr, grad_norm=grad_norm)
        if cuda:
            res.peak_allocated = int(torch.cuda.max_memory_allocated(dev))
            res.peak_reserved = int(torch.cuda.max_memory_reserved(dev))
        return res

    def _free_after_oom(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)  # activation offload's side-stream copies of the aborted step end
        self._clear_grads()
        if self.mem is not None:
            if self.mem.block_swap is not None:
                self.mem.block_swap.reset()
            if self.mem.offload is not None:
                self.mem.offload.take_bytes()
        free_cuda()

    def step_with_retry(self, samples) -> StepResult:
        """train_step; out of GPU memory: free, shrink the kept layers and run the same step again from its start
        (nothing was applied: the optimizer runs only after every backward). With nothing left to shrink: save the
        last completed step and raise OutOfMemoryStop with advice. Out of memory inside the optimizer's update itself
        (AdamW allocates its state in the first step) is not redone and not saved: the factors may be partly
        updated, so the last checkpoint stands.

        Every random generator's state is taken before the first attempt and put back before a retry, so the retry
        draws what the first attempt drew (dropout masks: the step is the same step); the checkpoint saved when
        nothing is left to shrink records that state, the one the last completed step left."""
        from rulzllm.model import shrink_kept_blocks

        snap = self._rng_snapshot = ckptio.rng_state()
        while True:
            what = None
            self.applying = False
            try:
                return self.train_step(samples)
            except Exception as e:  # noqa: BLE001  (out of memory, in either form, is handled; the rest raised)
                if not is_oom(e):
                    raise
                what = _first_line(e)
                if self.applying:
                    raise OutOfMemoryStop(f"Out of GPU memory in step {self.step + 1} while AdamW applied the update "
                                          f"({what}): the LoRA in memory is partly updated, so nothing was saved; the "
                                          f"last checkpoint stands. {ADVICE}") from None
            # out of the except block: the traceback no longer pins the failed step's tensors
            self._free_after_oom()
            ckptio.set_rng_state(snap)  # as before the failed attempt
            if shrink_kept_blocks(self.mem):
                log.warning("Out of GPU memory in step %d (%s): running it again with %d layers keeping their "
                            "activations", self.step + 1, what, self.mem.kept)
                self.status.update(force=True, kept_blocks=self.mem.kept)
                continue
            # the checkpoint of the last completed step says the run stopped out of memory: a resume with keep_blocks
            # auto measures again instead of reusing a kept count that no longer fits (resume_kept)
            self.oom_stop = True
            saved = self.save(rng=snap) if self.step > 0 else None
            where = f" Saved the last completed step as {saved.name}." if saved is not None else ""
            raise OutOfMemoryStop(f"Out of GPU memory in step {self.step + 1} with every layer already checkpointed "
                                  f"({what}).{where} {ADVICE}")

    def fit_step(self, sample) -> dict:
        """The fit check's step (fit_check): forward + backward of `sample` alone, with AdamW's state held as it is
        from step 2 on (stand-ins: two fp32 zero tensors per LoRA factor, the size of exp_avg / exp_avg_sq), no
        optimizer step, the gradients and stand-ins dropped afterwards. Out of GPU memory: the kept layers shrink and
        the pass runs again, as a training step's retry does; with nothing left to shrink OutOfMemoryStop is raised.
        Returns {seconds, tokens, n_trained, loss, shrinks, optimizer_state_bytes, peak_allocated, peak_reserved,
        capacity} (the last three CUDA only, else None)."""
        from rulzllm.model import shrink_kept_blocks

        dev = self.device
        cuda = dev.type == "cuda"
        params = self.lora.parameters()
        state_bytes = 2 * sum(p.numel() * 4 for p in params)
        shrinks = 0
        while True:
            what = None
            standin = None
            try:
                standin = [torch.zeros(p.shape, dtype=torch.float32, device=p.device) for p in params for _ in "mv"]
                capacity = None
                if cuda:
                    torch.cuda.synchronize(dev)
                    capacity = self.capacity()
                    torch.cuda.reset_peak_memory_stats(dev)
                t0 = time.perf_counter()
                total, n = accumulate(self.model, self.info, [sample], dev)
                if cuda:
                    torch.cuda.synchronize(dev)
                seconds = time.perf_counter() - t0
                out = {"seconds": seconds, "tokens": len(sample.input_ids), "n_trained": n,
                       "loss": float(total) / max(n, 1), "shrinks": shrinks, "optimizer_state_bytes": state_bytes,
                       "peak_allocated": None, "peak_reserved": None, "capacity": capacity}
                if cuda:
                    out.update(peak_allocated=int(torch.cuda.max_memory_allocated(dev)),
                               peak_reserved=int(torch.cuda.max_memory_reserved(dev)))
                return out
            except Exception as e:  # noqa: BLE001  (out of memory, in either form, is handled; the rest raised)
                if not is_oom(e):
                    raise
                what = _first_line(e)
            finally:
                standin = None
                self._clear_grads()
            # out of the except block: the traceback no longer pins the failed pass's tensors
            self._free_after_oom()
            if shrink_kept_blocks(self.mem):
                shrinks += 1
                log.warning("Fit check: out of GPU memory (%s): running the pass again with %d layers keeping their "
                            "activations", what, self.mem.kept)
                continue
            raise OutOfMemoryStop(f"Out of GPU memory in the forward and backward of the longest sample with every "
                                  f"layer already checkpointed ({what}). {ADVICE}")

    # ---- held-out loss
    @torch.no_grad()
    def evaluate(self) -> float | None:
        """Held-out loss: the sum of loss_sum over every held-out sample / their trained tokens; None without any.
        Out of GPU memory (either form) skips this measurement: recorded in status.json `held_out_errors` ([step,
        "out of memory"]) and the run's result, the memory freed as after a failed step; training goes on."""
        from rulzllm.model import hidden_states, loss_sum

        held = self.build.held_out
        if not held:
            return None
        st = self.status
        st.set_state("evaluating")
        self.model.eval()
        total, n, t0 = 0.0, 0, time.perf_counter()
        failed = None
        try:
            for s in held:
                ids = torch.tensor([s.input_ids], dtype=torch.long, device=self.device)
                labels = torch.tensor([s.labels], dtype=torch.long, device=self.device)
                part, k = loss_sum(self.model, self.info, hidden_states(self.model, ids, None), labels)
                total += float(part)
                n += k
        except Exception as e:  # noqa: BLE001  (out of memory is recorded and skipped; the rest raised)
            if not is_oom(e):
                raise
            failed = _first_line(e, 200)
        finally:
            self.model.train()
        if failed is not None:  # (out of the except block: the traceback no longer pins the pass's tensors)
            self._free_after_oom()
            self.held_out_errors.append([self.step, "out of memory"])
            log.warning("Held-out loss at step %d skipped: out of GPU memory (%s)", self.step, failed)
            st.set_state("training", held_out_errors=list(self.held_out_errors))
            return None
        loss = total / max(n, 1)
        self.held_out.append([self.step, loss])
        log.info("Held-out loss at step %d: %.4f (%d samples, %d tokens, %.1f s)", self.step, loss, len(held), n,
                 time.perf_counter() - t0)
        st.set_state("training", held_out=list(self.held_out))
        return loss

    # ---- checkpoints
    def _checkpoint_list(self) -> list[str]:
        return [rel_path(self.job, ckptio.step_dir(self.job, s)) for s in ckptio.list_steps(self.job)]

    def trainer_state(self) -> dict:
        e, i = self.last_pos if self.last_pos is not None else (0, -1)
        return {
            "epoch": e, "index": i, "steps_in_epoch": len(self.plan(e)), "epoch_progress": self.epoch_progress(),
            "total_steps": self.total, "kept_blocks": int(self.mem.kept) if self.mem is not None else 0,
            "keep_blocks": self.cfg.memory.keep_blocks, "kept_source": self.kept_source,
            "calibration": self.calibration, "vram_limit": self.vram_limit,
            "data_fingerprint": self.build.fingerprint, "training_hash": rcfg.training_hash(self.cfg),
            "base": self.base,
            "config": rcfg.to_dict(self.cfg), "train_samples": len(self.build.train),
            "held_out_samples": len(self.build.held_out), "losses": self.losses, "held_out": self.held_out,
            "held_out_errors": self.held_out_errors, "oom_stop": self.oom_stop,
            "lr": float(self.optimizer.param_groups[0]["lr"]) if self.optimizer is not None else None,
            "tokens_seen": self.tokens_seen, "trained_tokens": self.trained_tokens, "versions": versions(),
            "device": str(self.device), "dtype": str(self.dtype).replace("torch.", ""),
            "loss_head": getattr(self.mem, "loss_head", None),
        }

    def save(self, rng: dict | None = None) -> Path:
        """Checkpoint the last completed step (once per step), prune to keep_checkpoints. `rng`: the generators'
        state to record instead of the current one (step_with_retry passes the state the last completed step left).
        When the step is already saved and the run has since stopped out of memory, that checkpoint's
        trainer_state.json gets `oom_stop: true` (its kept count is the one the step ran with, and stays)."""
        if self.saved_step == self.step:
            path = ckptio.step_dir(self.job, self.step)
            if self.oom_stop and ckptio.is_complete(path):
                ckptio.update_state(path, oom_stop=True)
                log.info("Checkpoint %s marked: the run stopped out of GPU memory after it", rel_path(self.job, path))
            return path
        path = ckptio.save(self.job, self.step, lora_set=self.lora, info=self.info, optimizer=self.optimizer,
                           scheduler=self.scheduler, state=self.trainer_state(),
                           keep=int(self.cfg.train.keep_checkpoints), rng=rng)
        self.saved_step = self.step
        self.status.add_checkpoint(path)
        self.status.update(force=True, checkpoints=self._checkpoint_list())
        log.info("Checkpoint %s", rel_path(self.job, path))
        return path

    # ---- the loop
    def stop_wanted(self) -> str | None:
        if stop_requested(self.job):
            return "STOP file"
        if self.ctrl_c is not None and self.ctrl_c.requested:
            return "Ctrl+C"
        return None

    def train(self) -> str:
        """Steps until the plan's end ("done") or a STOP / Ctrl+C ("stopped")."""
        cfg, st = self.cfg, self.status
        eval_every, save_every = int(cfg.train.eval_every or 0), int(cfg.train.save_every or 0)
        cuda = self.device.type == "cuda"
        st.set_state("training", kept_blocks=self.mem.kept, kept_source=self.kept_source)
        while self.step < self.total:
            epoch, index = self.pos
            idx = self.plan(epoch)[index]
            samples = [self.build.train[i] for i in idx]
            res = self.step_with_retry(samples)
            self.step += 1
            self.last_pos, self.pos = (epoch, index), self._advance(epoch, index)
            self.losses.append([self.step, res.loss])
            self.tokens_seen += res.tokens
            self.trained_tokens += res.n_trained
            tps = res.tokens / res.seconds if res.seconds > 0 else None
            fields = {"epoch": self.epoch_progress(), "tokens_per_s": round(tps, 1) if tps else None,
                      "step_seconds": round(res.seconds, 3), "grad_norm": res.grad_norm, "n_trained": res.n_trained,
                      "step_tokens": res.tokens, "loss_head": self.mem.loss_head, "kept_blocks": self.mem.kept,
                      "tokens_seen": self.tokens_seen, "trained_tokens": self.trained_tokens}
            if cuda:
                self.peak_allocated = max(self.peak_allocated, res.peak_allocated or 0)
                self.peak_reserved = max(self.peak_reserved, res.peak_reserved or 0)
                fields.update(vram_step_gb=round((res.peak_allocated or 0) / GiB, 2),
                              vram_step_reserved_gb=round((res.peak_reserved or 0) / GiB, 2),
                              vram_peak_gb=round(self.peak_allocated / GiB, 2),
                              vram_peak_reserved_gb=round(self.peak_reserved / GiB, 2))
            st.data.update(fields)
            st.step(self.step, res.loss, res.lr)
            log.info("step %d/%d  epoch %.2f  loss %.4f  lr %.3e  grad %.3f  %d tok (%d trained)  %.1f tok/s%s",
                     self.step, self.total, fields["epoch"], res.loss, res.lr, res.grad_norm or 0.0, res.tokens,
                     res.n_trained, tps or 0.0,
                     f"  peak {fields['vram_step_gb']:.2f} GiB (reserved {fields['vram_step_reserved_gb']:.2f})"
                     if cuda else "")
            if self.on_step is not None:
                self.on_step(self, self.step)
            final = self.step >= self.total
            if final or (eval_every and self.step % eval_every == 0):
                self.evaluate()
            if final or (save_every and self.step % save_every == 0):
                self.save()
            if not final:
                why = self.stop_wanted()
                if why:
                    log.info("%s: stopping after step %d", why, self.step)
                    self.stop_reason = why
                    self.save()
                    return "stopped"
        return "done"

    # ---- export
    def release_model(self) -> None:
        """Drop the model, LoRA and optimizer (the export reads the checkpoint; the logits check needs the RAM)."""
        self.model = self.lora = self.mem = self.optimizer = self.scheduler = None
        free_cuda()

    def export_base_path(self) -> Path | None:
        """The base folder the export reads: for a Hugging Face repo, the local snapshot of the commit this run
        trained on (base_identity's revision; the export's own lookup would take the main branch's snapshot, another
        commit once the repo moved on). None for a local folder, or when that snapshot is not on disk: the export then
        finds the base itself."""
        b = self.base or {}
        if b.get("kind") != "hub" or not b.get("repo") or not b.get("revision"):
            return None
        try:
            from huggingface_hub import snapshot_download

            return Path(snapshot_download(str(b["repo"]), revision=str(b["revision"]), local_files_only=True))
        except Exception as e:  # noqa: BLE001  (not on disk: the export's own lookup, as before)
            log.warning("The snapshot of %s at %s is not on disk (%s); the export looks the base up itself", b["repo"],
                        b["revision"], e)
            return None

    def export(self) -> dict:
        """export_job on the last checkpoint: PEFT always (a failure raises), then GGUF / logits check per config (a
        failure or a failed check is recorded, the run's state does not change)."""
        from rulzllm.export.__main__ import export_job

        cfg, st, step = self.cfg, self.status, self.step
        st.set_state("exporting")
        self.release_model()
        base_path = self.export_base_path()

        def say(msg):
            log.info("%s", msg)

        res = export_job(self.job, step, do_gguf=False, do_check=False, base_path=base_path, log=say)
        exports = {"peft": rel_path(self.job, res["peft_dir"])}
        st.update(force=True, exports=dict(exports))
        if cfg.export.gguf or cfg.export.logits_check:
            try:
                res2 = export_job(self.job, step, peft_dir=res["peft_dir"], do_gguf=True,
                                  do_check=bool(cfg.export.logits_check), base_path=base_path, log=say)
                if res2.get("gguf"):
                    exports["gguf"] = rel_path(self.job, res2["gguf"])
                check = res2.get("logits_check")
                if check is not None:
                    exports["logits_check"] = rel_path(self.job, Path(res2["out_dir"]) / "logits_check.json")
                    st.update(logits_check={k: check.get(k) for k in ("passed", "gap", "G", "effect", "gap_limit",
                                                                      "effect_min")})
                    if not check.get("passed"):
                        log.warning("Logits check FAILED (gap %.2e, G %.2e, effect %.2e): the GGUF adapter does not "
                                    "match; the PEFT folder is still valid", check.get("gap", float("nan")),
                                    check.get("G", float("nan")), check.get("effect", float("nan")))
            except Exception as e:  # noqa: BLE001  (llama.cpp missing, a converter error, too little RAM ...)
                log.error("GGUF export / logits check failed: %s: %s (the PEFT folder %s is valid; run python -m "
                          "rulzllm.export %s --step %d to try again)", type(e).__name__, e, exports["peft"],
                          self.job, step)
                st.update(export_error=f"{type(e).__name__}: {e}")
        st.update(force=True, exports=exports)
        return exports

    # ---- everything
    def _ctrl_c_says(self) -> str:
        """What a first Ctrl+C does now (the handler logs it)."""
        if self.phase == "training":
            return "stopping after this step (checkpoint, then export)"
        if self.phase == "exporting":
            return "the export finishes first, then the run stops"
        return f"stopping once {self.phase} is done, before training: nothing will be saved"

    def _stopped_before_training(self) -> dict | None:
        """At a safe point before the first step: a Ctrl+C or a STOP file since the run began ends it here, state
        stopped, nothing saved (a resumed run's checkpoint stands). None to go on."""
        why = self.stop_wanted()
        if not why:
            return None
        kept = f" (the checkpoint step-{self.step} stands)" if self.resumed_from is not None else ""
        note = f"{why} while {self.phase}: stopped before training, nothing was saved{kept}"
        log.info("%s", note)
        self.status.update(stop_reason=note)
        self.status.finish("stopped")
        return {"state": "stopped", "step": self.step, "total_steps": self.total, "losses": list(self.losses),
                "held_out": list(self.held_out),
                "checkpoint": str(ckptio.step_dir(self.job, self.step)) if self.resumed_from is not None else None,
                "exports": {}, "kept_blocks": getattr(self.mem, "kept", None), "loss_head": None,
                "resumed_from": self.resumed_from, "job_dir": str(self.job), "stop_reason": note}

    def run(self, *, build=None, resume_ckpt: Path | None = None) -> dict:
        """The whole run (module docstring). A first Ctrl+C anywhere is a clean stop at the next safe point (_CtrlC)."""
        with _CtrlC(self._ctrl_c_says) as self.ctrl_c:
            self.phase = "preparing the data"
            self.prepare_data(build)
            if (early := self._stopped_before_training()) is not None:
                return early
            self.phase = "loading the model"
            self.load_model()
            if resume_ckpt is not None:
                self.restore(resume_ckpt)
            if (early := self._stopped_before_training()) is not None:
                return early
            if resume_ckpt is not None:
                if self.recalibrate:  # keep_blocks auto after a memory placement change (resume_kept)
                    self.phase = "calibrating"
                    self.calibrate_kept()
            else:
                self.phase = "calibrating"
                self.calibrate_kept()
                if (early := self._stopped_before_training()) is not None:
                    return early
                if int(self.cfg.train.eval_every or 0) > 0:
                    self.phase = "measuring the step-0 held-out loss"
                    self.evaluate()  # step 0: the base's held-out loss, the line the training must come down from
            if (early := self._stopped_before_training()) is not None:
                return early
            if self.step >= self.total:
                log.info("Nothing left to train (step %d of %d)", self.step, self.total)
                state = "done"
            else:
                self.phase = "training"
                state = self.train()
                if state == "stopped":
                    self.status.update(stop_reason=f"{self.stop_reason} after step {self.step}")
            loss_head, kept = getattr(self.mem, "loss_head", None), self.mem.kept
            self.phase = "exporting"
            asked_before = self.ctrl_c.requested  # (during the last step: the run had nothing left but the export)
            exports = self.export()
            if state == "done" and self.ctrl_c.requested and not asked_before:  # the export finished, then the stop
                state = "stopped"
                self.status.update(stop_reason="Ctrl+C during the export (finished first)")
        self.ctrl_c = None
        self.status.update(loss_head=loss_head)
        self.status.finish(state)
        log.info("Run %s at step %d of %d", state, self.step, self.total)
        return {"state": state, "step": self.step, "total_steps": self.total, "losses": list(self.losses),
                "held_out": list(self.held_out), "held_out_errors": list(self.held_out_errors),
                "checkpoint": str(ckptio.step_dir(self.job, self.step)),
                "exports": exports, "kept_blocks": kept, "loss_head": loss_head, "resumed_from": self.resumed_from,
                "job_dir": str(self.job)}


# ------------------------------------------------------------------------------------------------ entry points
def _attach_log(job: Path) -> logging.Handler:
    handler = logging.FileHandler(job / LOG_FILE, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    if log.level == logging.NOTSET or log.level > logging.INFO:
        log.setLevel(logging.INFO)
    return handler


def _detach_log(handler: logging.Handler) -> None:
    log.removeHandler(handler)
    handler.close()


def _known_errors() -> tuple[type[BaseException], ...]:
    """Errors whose message is the whole story (a refusal, bad data, a model that cannot load): logged without a
    traceback, by run() and main()."""
    from rulzllm.data import DataError
    from rulzllm.model import LoadError, PreparedBaseError

    return (TrainError, rcfg.ConfigError, DataError, LoadError, PreparedBaseError, ckptio.CheckpointError)


def _resume_point(job: Path, cfg) -> tuple[Path, dict]:
    """The newest complete checkpoint and its state, refusing (ResumeRefused) when there is none or the training
    settings changed. The data is checked after it is built (check_resume_data)."""
    ckpt = ckptio.latest(job)
    if ckpt is None:
        raise ResumeRefused(f"--resume: no complete checkpoint in {ckptio.checkpoints_dir(job)}")
    try:
        state = ckptio.read_state(ckpt)
    except ckptio.CheckpointError as e:
        raise ResumeRefused(f"--resume: {e}") from e
    if state.get("training_hash") != rcfg.training_hash(cfg):
        changes = config_changes(state.get("config") or {}, cfg)
        what = "; ".join(changes) if changes else "training_hash differs"
        raise ResumeRefused(f"cannot resume from {ckpt.name}: the training settings changed ({what}). Put them "
                            f"back, or start a new run in another job dir.")
    return ckpt, state


def check_resume_runtime(ckpt: Path, state: dict, device: torch.device, dtype: torch.dtype) -> None:
    """Refuse (ResumeRefused) a resume on another kind of device (cuda vs cpu) or in another load dtype than the
    checkpoint's steps ran with: the base's numerics would change under the LoRA. Another card of the same kind
    (cuda:1 instead of cuda:0) is fine."""
    saved_dev, saved_dtype = state.get("device"), state.get("dtype")
    now_type, now_dtype = torch.device(device).type, str(dtype).replace("torch.", "")
    saved_type = torch.device(saved_dev).type if saved_dev else None
    diffs = []
    if saved_type is not None and saved_type != now_type:
        diffs.append(f"device {saved_type} ({saved_dev}) -> {now_type} ({device})")
    if saved_dtype is not None and saved_dtype != now_dtype:
        diffs.append(f"dtype {saved_dtype} -> {now_dtype}")
    if diffs:
        raise ResumeRefused(f"cannot resume from {ckpt.name}: it was trained on {saved_type} in {saved_dtype}, this "
                            f"run is {now_type} in {now_dtype} ({'; '.join(diffs)}). Resume on the same kind of "
                            f"device, or start a new run in another job dir.")


def check_resume_base(ckpt: Path, state: dict, cfg):
    """The base a resume trains on, resolved once: (the model config pinned to it, its Source, its base_identity).
    Refused (ResumeRefused) when it differs from the one the checkpoint recorded: the LoRA was trained against those
    weights.

    A Hugging Face repo resumes on exactly the commit the checkpoint recorded, wherever its branch points now (an
    unpinned run, or model.revision naming a branch or tag that moved, continues on the commit it trained on; the
    log says so). Refused: another repo, a model.revision that names another commit (a hash), or that commit not on
    disk and not fetchable. A local folder is compared file by file. A checkpoint without a record (none is written
    without one since the base identity was added) is let through with a warning, resolved as configured."""
    from rulzllm.model.load import resolve_source

    saved = state.get("base") or {}
    path, pin = str(cfg.model.path), getattr(cfg.model, "revision", None)
    if saved.get("kind") == "hub" and saved.get("revision") and not Path(path).is_dir():
        commit = str(saved["revision"])
        if saved.get("repo") != path:
            raise ResumeRefused(f"cannot resume from {ckpt.name}: it trained on {saved.get('repo')}, model.path is "
                                f"now {path}. Put it back, or start a new run in another job dir.")
        if pin and COMMIT_RE.fullmatch(pin) and not commit.startswith(pin):
            raise ResumeRefused(f"cannot resume from {ckpt.name}: model.revision {pin} is another commit than the "
                                f"{commit[:12]} this run trained on. Set model.revision to {commit} (or remove it), "
                                f"or start a new run in another job dir.")
        try:
            src = resolve_source(path, weights=False, revision=commit)
        except Exception as e:  # noqa: BLE001  (offline without the snapshot, the commit gone from the repo ...)
            raise ResumeRefused(f"cannot resume from {ckpt.name}: commit {commit} of {path}, the one this run trained "
                                f"on, is not on disk and cannot be fetched ({type(e).__name__}: {e}). Connect to the "
                                f"internet or copy that snapshot into the Hugging Face cache, or start a new run in "
                                f"another job dir.") from None
        if src.revision != commit:
            raise ResumeRefused(f"cannot resume from {ckpt.name}: asking {path} for commit {commit} gave "
                                f"{src.revision}. Start a new run in another job dir.")
    else:
        src = resolve_source(path, weights=False, revision=pin)
    model_cfg = dataclasses.replace(cfg.model, revision=src.revision) if src.is_hub else cfg.model
    now = base_identity(model_cfg, src, pinned=pin)
    if not saved:
        log.warning("%s records no base model identity: the model's weights cannot be checked", ckpt.name)
        return model_cfg, src, now
    changes = base_changes(saved, now)
    if changes:
        raise ResumeRefused(f"cannot resume from {ckpt.name}: the model weights changed: {'; '.join(changes)} "
                            f"({cfg.model.path}). Put the original files back, or start a new run in another job "
                            f"dir.")
    return model_cfg, src, now


def check_resume_data(ckpt: Path, state: dict, build) -> None:
    if state.get("data_fingerprint") != build.fingerprint:
        counts = ""
        if (state.get("train_samples"), state.get("held_out_samples")) != (len(build.train), len(build.held_out)):
            counts = (f"; samples train/held out {state.get('train_samples')}/{state.get('held_out_samples')} -> "
                      f"{len(build.train)}/{len(build.held_out)}")
        raise ResumeRefused(f"cannot resume from {ckpt.name}: the data changed (fingerprint "
                            f"{str(state.get('data_fingerprint'))[:12]} -> {build.fingerprint[:12]}{counts}): a source "
                            f"file, the data settings, the chat template or the tokenizer differ from the run's. Put "
                            f"them back, or start a new run in another job dir.")


def run(cfg, job_dir=None, *, resume: bool = False, device: str | torch.device | None = None,
        dtype: torch.dtype | None = None, min_dim: int | None = None, on_step: Callable | None = None) -> dict:
    """Train `cfg` (a RunConfig) in `job_dir` (default cfg.output_dir). Returns the run's result (state done or
    stopped, steps, losses, held-out losses, exports); raises TrainError (state failed in status.json) otherwise.

    `dtype` defaults to bf16 on CUDA and fp32 on the CPU (CPU runs are tests: fp32 makes a resume bit-identical);
    `min_dim` (the smallest Linear side that is quantized) and `on_step(trainer, step)` (called after every optimizer
    step) are for tests."""
    job = Path(job_dir or cfg.output_dir)
    dev = device if isinstance(device, torch.device) else resolve_device(device)
    dtype = dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)
    # refusals first: a refused run leaves the job dir as it was
    ckpt, state, build, base, model_cfg, src = None, None, None, None, None, None
    if resume:
        ckpt, state = _resume_point(job, cfg)
        check_resume_runtime(ckpt, state, dev, dtype)
        log.info("Checking the base model and the data against %s", ckpt)
        model_cfg, src, base = check_resume_base(ckpt, state, cfg)  # the recorded commit, resolved once
        build = build_data(cfg, job, write=False, src=src)  # the cache is only read until the checks passed
        check_resume_data(ckpt, state, build)
    else:
        old = ckptio.list_steps(job, complete_only=False)
        if old:
            raise TrainError(f"{job} already has checkpoints (step-{old[-1]}{' and more' if len(old) > 1 else ''}): "
                             f"pass --resume to continue that run, or use another job dir")
    job.mkdir(parents=True, exist_ok=True)
    handler = _attach_log(job)
    try:
        if (job / STOP_NAME).exists():
            (job / STOP_NAME).unlink()
            log.info("Removed a STOP file left by an earlier stop")
        write_config_copy(cfg, job)
        store_data_cache(build, job)  # a resume's build that missed the cache (the checks have passed)
        status = StatusWriter(job, cfg.name, 0)
        log.info("RulZ LLM Trainer %s: %s run %s in %s on %s", __version__, "resuming" if resume else "starting",
                 cfg.name, job, dev)
        pin = getattr(cfg.model, "revision", None)
        if resume and src is not None and src.is_hub and pin != src.revision:
            log.info("Resuming on commit %s of %s, the one this run trained on (%s is not looked up again)",
                     src.revision, src.repo_id, f"model.revision {pin}" if pin else "the main branch")
        trainer = Trainer(cfg, job, status=status, device=dev, dtype=dtype, min_dim=min_dim, on_step=on_step,
                          base=base, model_cfg=model_cfg, source=src)  # (a fresh run resolves in prepare_data)
        try:
            return trainer.run(build=build, resume_ckpt=ckpt)
        except _known_errors() as e:  # the message says it all: no traceback
            log.error("%s", e)
            if status.data["state"] not in FINAL_STATES:
                status.finish("failed", str(e))
            raise
        except KeyboardInterrupt:
            if status.data["state"] not in FINAL_STATES:
                status.finish("stopped", "interrupted (Ctrl+C outside a step, or twice): what was under way was not "
                                         "saved; the last checkpoint stands")
            raise
        except BaseException as e:
            log.error("%s: %s", type(e).__name__, e, exc_info=True)
            if status.data["state"] not in FINAL_STATES:
                status.finish("failed", f"{type(e).__name__}: {e}")
            raise
    finally:
        _detach_log(handler)


def check(config_path, job_dir=None) -> dict:
    """What `--check` prints: {"ok": True, name, model, job_dir, steps, steps_per_epoch, epochs, max_steps,
    tokens_per_step, training_hash, data (the summary)} or {"ok": False, "error"}. Reads the tokenizer only: no
    weights, no status file; the job dir's data cache is read when valid, nothing is written."""
    from rulzllm.data import DataError, step_plan
    from rulzllm.model.load import LoadError

    try:
        cfg = rcfg.load(config_path)
        build = build_data(cfg, Path(job_dir or cfg.output_dir), write=False)
        summ = prepare.summary(build)
        if build.report.get("cache"):
            summ["cache"] = build.report["cache"]
        out = {"ok": True, "name": cfg.name, "model": cfg.model.path, "base_format": cfg.model.base_format,
               "job_dir": str(job_dir or cfg.output_dir), "epochs": cfg.train.epochs, "max_steps": cfg.train.max_steps,
               "tokens_per_step": cfg.train.tokens_per_step, "training_hash": rcfg.training_hash(cfg)}
        if not build.train:
            return {**out, "ok": False, "error": "no training samples: every sample was refused or held out",
                    "steps": 0, "data": summ}
        plans: dict[int, int] = {}

        def plan_len(e: int) -> int:
            if e not in plans:
                plans[e] = len(step_plan(build.train, tokens_per_step=int(cfg.train.tokens_per_step),
                                         seed=int(cfg.train.seed), epoch=e))
            return plans[e]

        steps = total_steps(plan_len, epochs=float(cfg.train.epochs or 0), max_steps=cfg.train.max_steps)
        return {**out, "steps": steps, "steps_per_epoch": plan_len(0), "data": summ}
    except (rcfg.ConfigError, DataError, LoadError, OSError, ValueError, yaml.YAMLError) as e:
        return {"ok": False, "error": str(e) or type(e).__name__}
    except Exception as e:  # noqa: BLE001  (--check always answers with one JSON line)
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


# ------------------------------------------------------------------------------------------------ fit check
FIT_NOTE = ("measured: the longest training sample's forward and backward with the run's memory settings and AdamW's "
            "state held; the update itself adds a few hundred MB at most")


class _QuietStatus:
    """StatusWriter's interface for the fit check, kept in memory: no status.json is written anywhere."""

    def __init__(self):
        self.data: dict = {"state": "starting"}

    def set_state(self, state: str, **fields) -> None:
        self.data["state"] = state
        self.data.update(fields)

    def update(self, force: bool = False, **fields) -> None:
        self.data.update(fields)

    def step(self, step: int, loss: float, lr: float) -> None:
        self.data.update(step=step, loss=loss, lr=lr)

    def add_checkpoint(self, path) -> None:
        pass

    def finish(self, state: str, error: str | None = None) -> None:
        self.data.update(state=state, error=error)

    def write(self, force: bool = False) -> bool:
        return False


def _gb(n) -> float | None:
    return None if n is None else round(float(n) / GiB, 3)


def fit_check(cfg, job_dir=None, *, device: str | torch.device | None = None, dtype: torch.dtype | None = None,
              min_dim: int | None = None) -> dict:
    """`--fit-check` (module docstring): the run's path up to step 1, then one forward + backward of the longest
    training sample (Trainer.fit_step). Returns {fits, card, device, free_gb, vram_limit_gb, capacity_gb, kept_blocks,
    peak_gb, peak_reserved_gb, seconds_per_step, tokens, sample_id, base_format, max_tokens, advice} plus: ok,
    oom ({phase, error} or None), kept_source, calibration, oom_retries, optimizer_state_gb, headroom_gb,
    tokens_per_s, n_trained, loss_head, card_gb, data_cache, train_samples, model, revision, commit (a hub repo's
    commit the check resolved once and used for the tokenizer and the weights), seconds, note.

    fits: the pass ran without running out of GPU memory (the kept layers may have shrunk on the way, as a training
    step would). Out of memory anywhere (placing the model, the calibration, the pass) with nothing left to shrink:
    fits false and `advice`, the training run's. GiB figures; the GPU ones are None on the CPU. peak_gb /
    peak_reserved_gb are torch's peaks of the pass (AdamW's state included); free_gb is the card's free memory before
    the model loaded; capacity_gb what this process may hold for the pass (free + its own cache, at most the card and
    vram_limit_gb). Nothing is written into the job dir (the data cache is only read) and every random generator is
    put back as it was. Errors other than out of memory are raised."""
    job = Path(job_dir or cfg.output_dir)
    dev = device if isinstance(device, torch.device) else resolve_device(device)
    cuda = dev.type == "cuda"
    dtype = dtype or (torch.bfloat16 if cuda else torch.float32)
    out = {"ok": True, "fits": None, "card": None, "device": str(dev), "free_gb": None,
           "vram_limit_gb": cfg.memory.vram_limit_gb, "capacity_gb": None, "kept_blocks": None, "peak_gb": None,
           "peak_reserved_gb": None, "seconds_per_step": None, "tokens": None, "sample_id": None,
           "base_format": cfg.model.base_format, "max_tokens": int(cfg.data.max_tokens), "advice": None,
           "oom": None, "kept_source": None, "calibration": None, "oom_retries": 0, "optimizer_state_gb": None,
           "headroom_gb": None, "tokens_per_s": None, "n_trained": None, "loss_head": None, "card_gb": None,
           "data_cache": None, "train_samples": None, "model": cfg.model.path,
           "revision": getattr(cfg.model, "revision", None), "commit": None, "seconds": None, "note": FIT_NOTE}
    if cuda:
        free, total = torch.cuda.mem_get_info(dev)
        out.update(card=torch.cuda.get_device_name(dev), free_gb=_gb(free), card_gb=_gb(total))
    rng = ckptio.rng_state()  # (load_model seeds every generator; they are put back at the end)
    t_start = time.perf_counter()
    trainer = None
    phase = "preparing the data"
    try:
        model_cfg, src = resolve_model(cfg.model)  # once: the tokenizer and the weights are of one commit
        if src.is_hub:
            out["commit"] = src.revision
        build = build_data(cfg, job, write=False, src=src)
        out["data_cache"] = build.report.get("cache")
        trainer = Trainer(cfg, job, status=_QuietStatus(), device=dev, dtype=dtype, min_dim=min_dim,
                          base={"skipped": "fit check"},  # (no sha256 of the weights: nothing is saved)
                          model_cfg=model_cfg, source=src)
        trainer.prepare_data(build)
        out["train_samples"] = len(build.train)
        longest = max(build.train, key=lambda s: len(s.input_ids))
        out.update(tokens=len(longest.input_ids), sample_id=longest.sample_id)
        phase = "loading the model"
        trainer.load_model()
        phase = "calibrating"
        trainer.calibrate_kept()
        out.update(kept_source=trainer.kept_source, calibration=trainer.calibration)
        phase = "the forward and backward"
        res = trainer.fit_step(longest)
        out.update(fits=True, kept_blocks=trainer.mem.kept, oom_retries=res["shrinks"],
                   seconds_per_step=round(res["seconds"], 3), n_trained=res["n_trained"],
                   tokens_per_s=round(res["tokens"] / res["seconds"], 1) if res["seconds"] > 0 else None,
                   optimizer_state_gb=_gb(res["optimizer_state_bytes"]), loss_head=trainer.mem.loss_head,
                   peak_gb=_gb(res["peak_allocated"]), peak_reserved_gb=_gb(res["peak_reserved"]),
                   capacity_gb=_gb(res["capacity"]))
        if res["capacity"] is not None and res["peak_reserved"] is not None:
            out["headroom_gb"] = _gb(res["capacity"] - res["peak_reserved"])
    except OutOfMemoryStop as e:
        out.update(fits=False, advice=ADVICE, oom={"phase": phase, "error": _first_line(e)})
    except Exception as e:  # noqa: BLE001  (out of memory anywhere is an answer; the rest is raised)
        if not is_oom(e):
            raise
        out.update(fits=False, advice=ADVICE, oom={"phase": phase, "error": _first_line(e)})
    finally:
        if trainer is not None:
            if trainer.mem is not None and out["kept_blocks"] is None:
                out["kept_blocks"] = trainer.mem.kept
            if out["kept_source"] is None and trainer.mem is not None:
                out["kept_source"] = trainer.kept_source
            if out["optimizer_state_gb"] is None and trainer.lora is not None:
                out["optimizer_state_gb"] = _gb(2 * sum(p.numel() * 4 for p in trainer.lora.parameters()))
            trainer.release_model()
            trainer.build = None
        free_cuda()
        ckptio.set_rng_state(rng)
        out["seconds"] = round(time.perf_counter() - t_start, 1)
    if cuda and out["capacity_gb"] is None and trainer is not None:
        try:  # out of memory before the pass: what the process could have held
            free, total = torch.cuda.mem_get_info(dev)
            out["capacity_gb"] = _gb(capacity_bytes(free, torch.cuda.memory_reserved(dev), total,
                                                    cfg.memory.vram_limit_gb))
        except Exception:  # noqa: BLE001
            pass
    log.info("Fit check: %s (%s)", "fits" if out["fits"] else "does NOT fit",
             ", ".join(f"{k} {out[k]}" for k in ("kept_blocks", "peak_gb", "peak_reserved_gb", "capacity_gb",
                                                  "seconds_per_step", "tokens") if out[k] is not None))
    return out


def _write_json(path: Path | None, data: dict) -> None:
    if path is None:
        return
    from rulzllm.common.atomic import writing

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with writing(path) as tmp:
        Path(tmp).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def fit_check_main(config_path: Path, *, job_dir=None, out_path: Path | None = None, device=None) -> int:
    """`--fit-check`: the JSON goes to `out_path` (written whole) and stdout. Exit 0 when the check ran (fits true or
    false), 1 for an error: printed, and {"ok": false, "fits": null, "error"} written."""
    try:
        cfg = rcfg.load(config_path)
        answer = fit_check(cfg, job_dir, device=device)
    except KeyboardInterrupt:
        print("fit check: interrupted", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001  (a real error: the message, and the traceback for the unexpected ones)
        known = isinstance(e, _known_errors() + (OSError, ValueError, yaml.YAMLError))
        if not known:
            log.error("%s: %s", type(e).__name__, e, exc_info=True)
        msg = str(e) if known and str(e) else f"{type(e).__name__}: {e}"
        print(f"fit check failed: {msg}", file=sys.stderr)
        try:
            _write_json(out_path, {"ok": False, "fits": None, "error": msg})
        except OSError:
            pass
        return 1
    _write_json(out_path, answer)
    print(json.dumps(answer))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rulzllm.train", description=(__doc__ or "").splitlines()[0])
    ap.add_argument("config", type=Path, help="run config (YAML)")
    ap.add_argument("--job-dir", type=Path, default=None, help="job dir (default: the config's output_dir)")
    ap.add_argument("--check", action="store_true", help="validate the config and the data (tokenizer only), print "
                                                         "one JSON line, start nothing")
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in the job dir")
    ap.add_argument("--fit-check", action="store_true", help="load the model and run one forward + backward of the "
                                                             "longest sample, write the fit JSON, train nothing")
    ap.add_argument("--out", type=Path, default=None, help="--fit-check: write the JSON to this file too")
    ap.add_argument("--device", default=None, help="cuda:N (default cuda:0 when available, else cpu)")
    a = ap.parse_args(argv)
    if a.check:
        answer = check(a.config, a.job_dir)
        print(json.dumps(answer))
        return 0 if answer["ok"] else 1
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if a.fit_check:
        if a.resume:
            ap.error("--fit-check and --resume do not go together")
        if log.level == logging.NOTSET or log.level > logging.INFO:
            log.setLevel(logging.INFO)
        return fit_check_main(a.config, job_dir=a.job_dir, out_path=a.out, device=a.device)
    try:
        cfg = rcfg.load(a.config)
        result = run(cfg, a.job_dir, resume=a.resume, device=a.device)
    except KeyboardInterrupt:
        log.error("interrupted")
        return 130
    except _known_errors() as e:
        log.error("%s", e)
        return 1
    except Exception as e:  # noqa: BLE001  (logged with its traceback in run)
        log.error("%s: %s", type(e).__name__, e)
        return 1
    log.info("%s", json.dumps({k: result[k] for k in ("state", "step", "total_steps", "exports", "job_dir")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
