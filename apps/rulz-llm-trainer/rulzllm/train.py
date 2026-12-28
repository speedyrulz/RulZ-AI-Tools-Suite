"""Train a LoRA on one card or two (M1 contract 4.4, M3 contract): the loop, held-out loss, checkpoints, exact resume,
STOP, export.

    python -m rulzllm.train config.yaml [--job-dir DIR] [--check] [--resume] [--device cuda:0]
    python -m rulzllm.train config.yaml --fit-check [--out fit.json] [--job-dir DIR] [--device cuda:0]

Cards (`gpus`, M3): `gpus.mode one` trains on the card gpus.devices[0] (`--device cuda:N` replaces it; refused with two
cards). `two_copies` puts a whole model copy on each of gpus.devices[0] (the primary) and gpus.devices[1] (the
replica), each training its share of every step (rulzllm.multi.twocopies): the base is loaded once and copied card to
card (rulzllm.model.load.replicate); each copy gets its own LoRA (the replica's factors copied from the primary's), its
own memory settings and memory.vram_limit_gb on its card. Per step: N counted over every sample of the step, the
samples shared by assign_by_tokens on the balancer's speeds (balance auto: tokens/s measured per card; even: equal),
each card backpropagates its samples' summed loss / N in its own thread, the replica's gradients are ADDED onto the
primary's, clip / AdamW / schedule run on the primary, and its factors are copied to the replica. The logged loss is
the sum of both cards' summed losses / N. A card's first pass of a kind (grad / no grad) and a pass with a token-count
shape class that card has not run yet run alone (Triton compiles per class: 1, divisible by 16 or neither; with
kernels that autotune by length, linear attention or an int8 backward: every new exact length), the rest run
together. `split` (rulzllm.multi.split)
trains ONE model whose decoder layers are divided over the two cards: the first range on gpus.devices[0] (the primary,
which also holds the embedding, the final norm, lm_head and the loss; a tied head stays with its embedding there), the
rest on gpus.devices[1]; the ranges come from gpus.split_plan or from each card's free memory at start (the Fit
planner's rulzllm.fitplan.split_for: the same function and part estimates), the model is loaded on the CPU and placed
one range at a time, a DeviceMover's hooks move every tensor a layer receives to its card, and the cards take turns
(no overlap: about one card's speed). Refused: block swap, KV-shared layers (Gemma E2B/E4B). Per card (a position in
gpus.devices, never a torch.device: tests run two cards that are both the CPU): the kept layers (split: the last n of
each card's range, in the one MemoryState), the out-of-memory shrinking, the peaks and a status row (status.json
`cards`; split: role "split" and the card's `layers`); per copy: the model, the LoRA and the MemoryState. gpus.devices
are nvidia-smi numbers: torch's CUDA number is the same, or the card's place in CUDA_VISIBLE_DEVICES when that lists
cards (cuda_ordinal); status, checkpoints and fit.json record the nvidia-smi number. Without CUDA every card is the CPU
(tests only, as for one card).

Evaluation (M4, the `eval` section, rulzllm.evals): besides the held-out loss a run can answer fixed prompts (probes:
greedy decoding through the quantized model with the KV cache, the base model once before step 1 with the LoRA switched
off, then the checkpoint's LoRA at every eval.probe_every-th checkpoint: `probes/step-N.jsonl`, step 0 = the base, with
start.run the adapter the run started from) and
score held-out preference pairs (accuracy of chosen over rejected by log-probability with the training loss head: base
once, then every eval.pairs_every steps, 0 = with the held-out loss: `preference/step-N.json`). status.json carries
`probes` {done_steps, last_step, count, seconds, refused}, `preference` [[step, accuracy, margin, n]],
`preference_per_token`, `preference_info`, `eval_seconds` and `eval_errors`, all derived from those files (so a resume
continues the charts). In one-card, Two copies and Split runs the evaluation runs on the training card BETWEEN steps
(the primary copy; a split model through its DeviceMover; the run pauses, state `evaluating`, and logs how long): it
never changes training (the model's mode, the LoRA's scale and every random generator are put back, a test proves the
losses, LoRA, optimizer state and generators bit-identical with and without it), and a failure of it is recorded in
`eval_errors`, never raised. A STOP does not wait for probes. The `eval` section is outside training_hash.

Train + helper (`gpus.mode train_helper`, two cards in gpus.devices): devices[0] trains as ONE card (the Trainer sees one
card; checkpoints and resume treat the run as one-card, so a one-card run resumes under it and back without measuring the
kept layers again) and devices[1] runs `python -m rulzllm.helper` (rulzllm.helper), a separate process the trainer starts
right after its own model is loaded (so the two never quantize the base at once; a hub repo's pinned commit, the load
dtype and min_dim are passed on) and stops at the end. The helper loads the same prepared base on its card, answers the
probes and scores the pairs for the base, then for each checkpoint it finds complete (reading its LoRA whole into memory
first, so the trainer's pruning can delete the folder; skipping to the newest when it falls behind) and writes the same
files; the trainer never waits for it during training, mirrors its files and `helper.json` into status.json (`helper`:
the helper's own account plus {process: {pid, running, exit_code}, result}) after every step, and pairs are scored at
checkpoints only (eval.pairs_every is ignored). When training ends the helper is asked to drain (finish the checkpoint
under way and the newest one, then exit) while the export runs; the trainer then waits HELPER_FINISH_SECONDS at most for
it and terminates it after that (`helper.result`: finished | timeout | crashed). A helper that crashes, or cannot be
started, is logged and recorded in `eval_errors` and never fails the run. It exits by itself when the trainer's process is
gone. With neither eval.probes nor eval.pairs no helper is started (a warning says the second card idles). Fit check and
the Fit planner treat the training card as one card (the planner adds the helper card's inference estimate).

The job dir (default `output_dir`) gets `config.yaml` (a copy of the run's config), `status.json`, `train.log`,
`data_cache/` (the built dataset, rulzllm.data.cache), `data_rows.json` (which rows are trained and which held out, by
hashes and ids: rulzllm.data.rows), `checkpoints/step-N/`, `export/`, with export.best `exports/`, with start.run
`start/`, and with eval: `probes/`, `preference/` and, with a helper, `helper.json` and `helper.log`. `pins.json` there
is the WebUI's (rulzllm.keep): the trainer reads it before it deletes a checkpoint; a fresh run removes an old one.
`.run.lock` there is locked while a run or a resume is under way (rulzllm.runlock): a second trainer in the same folder
is refused. `--check` and `--fit-check` do not take it. A `STOP` file there ends the run after the step under way:
checkpoint, export, state `stopped`; Ctrl+C does the same. Before the first step
(preparing, loading, calibrating, the step-0 held-out loss) a STOP or a Ctrl+C ends the run once that phase is done,
state `stopped`, nothing saved; during the final export a Ctrl+C lets the export finish, then the state is `stopped`.
A second Ctrl+C aborts at once. `--check` validates the config, builds the data with the tokenizer alone (no weights)
and prints one JSON line with the data summary and the planned steps.

`--fit-check` (fit_check) runs a training run's path up to step 1 (data, load, LoRA, memory settings, vram_limit_gb,
keep_blocks auto's calibration), then ONE forward + backward of the longest training sample with AdamW's state held
as it is from step 2 on, and writes one JSON object (`--out`, and stdout): fits, the card, its free memory, the
capacity, the kept layers, the peaks, the time, the sample, and the training run's advice when it does not fit. No
optimizer step, no checkpoint, no status.json, train.log or data cache in the job dir; the random generators are put
back. Exit 0 when the check ran (fits true or false), 1 for an error (printed). With two copies both copies are loaded
and calibrated (one card after the other), then the longest sample runs on both cards at once, as training runs them
(pinned RAM and PCIe shared; when a card's kernels had to compile, after one pass alone per card); `cards` gives each
card's figures, the top level is the worst card's and `fits` is true when every card fits. A split model runs the pass
through both cards (`cards` with each card's peaks and layers, `assignment`).

A run, in order:

1. preparing: the data (rulzllm.data.build_dataset) with the model's tokenizer (the run's commit), through the job's
   data cache and the one all runs share: a resume, a repeated run or a run after a check with the same sources,
   tokenizer, template and data settings loads the samples instead of building them (status.json `data.cache`: hit |
   shared | miss | off). No training samples is refused, no held-out samples means no held-out loss (status says so).
2. loading: `memory.vram_limit_gb` first, on each card (CUDA: torch.cuda.set_per_process_memory_fraction(limit /
   card), so the process cannot use more, as on a smaller card), then the base (rulzllm.model.load; two copies: then
   replicate), LoRA (inject_lora, its init drawn after seeding train.seed), the memory settings (apply_memory), AdamW
   on the (primary's) fp32 factors (betas 0.9 / 0.999, eps 1e-8) and the schedule.
3. calibrating (keep_blocks auto, CUDA only; each card on its own, one after the other: the cards differ in free
   memory; a split model measures both cards at once, each its own peak, and verifies them together):
   `calibrate` at the longest training sample's length (calibration_lengths), then choose_kept_blocks against the
   capacity (free plus what this process holds, at most the card and at most vram_limit_gb) less 1.25 GiB or more (calibration_reserve: room for
   AdamW's state, allocated in step 1); a count above the three measured ones is run for real (two synthetic steps)
   and stepped down until it fits. The predicted peak is recorded next to the measured ones. The CPU keeps 0. Out
   of memory while measuring keeps 0; any other error fails the run. A resume keeps the counts the checkpoint
   recorded (its memory use stays the run's), unless the new config gives keep_blocks as a number (that is used),
   or the recorded counts are not ones auto measured for these settings (block_swap / vram_limit_gb /
   activation_offload / tile_mlp changed, the cards changed (gpus mode, devices or split plan, a card's name or
   memory, a split's layer ranges; a 0.1.0 checkpoint reads as one card on its recorded device), keep_blocks was a
   number, or the run stopped out of memory): calibrated again (and the balancer starts from equal speeds).
4. training: per optimizer step, the step plan's samples (rulzllm.data.step_plan; one plan per epoch, shuffled by
   (seed, epoch)). N = the sum of their n_trained, counted before any forward; each sample (batch 1) backpropagates
   loss_sum / N (never a mean: M0 two-copies contract); then clip (max_grad_norm), AdamW, the schedule, zero grads.
   The logged loss is sum(loss_sum) / N. Out of GPU memory in a step (two copies: both cards' threads finish first,
   both copies' gradients go; the main thread's work before AdamW is the primary's; split: the card whose allocator
   ran out, else every card that keeps layers): the gradients go, the kept layers halve (shrink_kept_blocks) on the
   card(s) that ran out, the random generators go back to where the step began, and the SAME step runs again from its
   start (nothing was applied); with none left to give up on a card that ran out, the last completed step is saved
   (with the generators as it left them) and the run fails with advice.
5. evaluating: held-out loss = sum of loss_sum over the held-out samples / their trained tokens (no grad; two copies:
   the samples shared over both cards by the balancer's speeds), at step 0 (a fresh run), every eval_every steps and
   at the end; one that runs out of memory is skipped and recorded (`held_out_errors`).
6. checkpoints every save_every steps, at STOP and at the end (rulzllm.checkpoint; newest keep_checkpoints kept, and
   every one pinned in `pins.json`, rulzllm.keep): the primary's LoRA, AdamW and schedule (the format of 0.1.0);
   trainer_state.json adds `gpus` (mode, cards with name and total memory, balance and the speeds in use, kept layers
   per card). train.keep_best (or export.best): the checkpoint with the lowest held-out loss of those on disk stays
   too. When a held-out loss beats that one and no checkpoint is due at its step, one is saved for it, marked
   `extra`: it takes no keep_checkpoints place, goes when a better one is in place, and gets no probes or pairs of its
   own (one card and Train + helper alike).
7. exporting: rulzllm.export.export_job on the last checkpoint: the PEFT folder always (a failure fails the run), the
   GGUF adapter and the logits check when export.gguf / export.logits_check say so (a failure or a failed check is
   logged and recorded in status.json; the training run stays done: the PEFT folder is valid). With export.best a run
   that ends as done then exports its best checkpoint on disk the same way into a new `exports/step-N-<time>/`
   (nothing when that is the last step); status.json `best_export` says how it went ({step, peft, gguf, logits_check:
   the check's figures, error}; a failure changes nothing else).

Early stop (train.early_stop, 0 = off): after a held-out loss, when that many measurements in a row brought no new best
(rulzllm.keep.early_stop_due), the step just done becomes the run's last: the final checkpoint, probes, pairs and
export are made there and the state is `done`. Nothing about a step changes: the learning rate follows the planned
steps to the end. status.json keeps the planned number in `steps` and says `early_stopped` {step, best_step, patience,
planned_steps}; trainer_state.json has the real end in `total_steps` (Train + helper reads it there), the plan in
`planned_steps`, and `early_stopped` as well. A resume counts the steps from the config again: while the rule still
holds for the recorded history there is nothing left to train and only what is missing is made; with early_stop
raised or off, training goes on as if it had never stopped.

Steps: one epoch is len(step_plan) steps; the run is `epochs` epochs (a fractional last epoch stops at
ceil(fraction x its steps)), capped by max_steps (epochs 0 with max_steps: max_steps steps). Learning rate per
optimizer step s (0-based): train.lr x (s + 1) / (warmup + 1) during the warmup, then cosine (0.5 (1 + cos(pi p))),
linear (1 - p) or constant, p = (s - warmup) / (total - warmup).

The model: a Hugging Face repo id is resolved ONCE per run, resume or fit check (resolve_model): model.revision (a
branch, tag or commit; none = the main branch) becomes the commit it points at then, and the tokenizer, the prepared
base, the weights (fetched by that commit), the recorded base identity and the export all use that one commit, even
if the branch moves while the run goes on.

Resume (`--resume`): the newest complete checkpoint that can be read (a damaged newer one, after a power loss for
example, is moved aside as `damaged-step-N`; one whose rename into place failed at the save is moved there now). Probes
and pairs that checkpoint was due and does not have yet are made first. Refused before anything in the job dir changes
when the training settings differ (training_hash; the changed keys are named), the base model's weights do
(base_identity: config.json, the shards' sha256 or the hub commit; the changed files are named), the device kind (cuda
/ cpu) or load dtype does, or the data does (fingerprint). A hub repo resumes on exactly the commit the checkpoint
recorded, wherever its branch points now (check_resume_base; refused for another repo, a model.revision naming another
commit, or that commit not on disk and not fetchable). `model.revision` is outside training_hash. The memory placement
settings (memory.block_swap, keep_blocks, activation_offload, tile_mlp, vram_limit_gb) are outside training_hash, so a
resume may change them (after an out-of-memory stop, for one); memory.loss and ce_chunk are not. The whole `gpus`
section is outside training_hash too: a resume may change the mode or the cards (two copies resumed on one card, or the
other way round). It restores the LoRA (two copies: into the primary, then copied to the replica), AdamW, the schedule,
every random generator, the kept-layer counts (see 3.) and, on the same cards, the balancer's speeds, and continues at
the next step of the same epoch's plan: on the CPU in fp32 a resumed one-card run is bit-identical to an uninterrupted
one. A fresh run in a job dir that already has checkpoints is refused (the two runs' checkpoints would mix).

Starting from an earlier run (`start.run`, rulzllm.starting): a fresh run whose LoRA begins as that of a checkpoint of
another run, bit for bit; the optimizer, the schedule, the steps and the random generators start anew. The base model
has to be the one the earlier run trained on (for a hub repo its commit is used) and the LoRA settings the same, and the
split of the data follows what all earlier runs trained and held out (rulzllm.data.history). All this is checked
before anything in the job dir changes; then `start/` gets a copy of what the run needs, and a resume reads that and
never the earlier run's folder. The fit check splits the data in the same way and trains no LoRA of the earlier run.
Step 0 (held-out loss, probes, pairs) is the earlier run's adapter then, not the base model. status.json `start` says
where the run began (rulzllm.starting.status); the held-out loss it had there is compared with step 0's when both were
measured on the same texts, and more than START_LOSS_TOLERANCE apart is a warning.
"""
from __future__ import annotations

import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # before torch initialises CUDA: the same card numbers as nvidia-smi

import argparse
import contextlib
import dataclasses
import functools
import gc
import importlib.metadata
import json
import logging
import math
import random
import re
import shutil
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

_IMPORTED_AT = time.time()  # before the heavy imports: the fallback for process_start_time()

import torch
import yaml

from . import __version__
from . import checkpoint as ckptio
from . import config as rcfg
from . import evals, keepawake, prepare, starting
from . import keep as keepio
from .multi import twocopies as tcopies
from .runlock import RunLock
from .status import FINAL_STATES, STATUS_NAME, STOP_NAME, StatusWriter, rel_path, stop_requested

log = logging.getLogger("rulzllm")

GiB = 1024 ** 3
# left free below the capacity when choosing the kept layers: AdamW's state is allocated in step 1, after the
# measurement (about 0.35 GiB for an 8B at rank 16)
CALIBRATION_RESERVE = int(1.25 * GiB)
CALIBRATION_SLACK = int(0.75 * GiB)  # of the reserve, what is not the LoRA's own (Trainer.calibration_reserve)
START_LOSS_TOLERANCE = 0.02  # step 0 against the loss the earlier run measured there (another card or kernel is less)
LOG_FILE = "train.log"
CONFIG_COPY = "config.yaml"
DATA_CACHE = "data_cache"  # <job>/data_cache: rulzllm.data.cache
ADVICE = ("To fit, resume with more memory.block_swap (that many layers keep their weights in RAM), "
          "or start a new run with a lower data.max_tokens or model.base_format 4bit.")
# a split model refuses block swap (M5): its own advice
SPLIT_ADVICE = ("To fit, resume with a gpus.split_plan that moves layers off the card that ran out, or start a new run "
                "with a lower data.max_tokens or model.base_format 4bit.")
# memory keys whose change makes a resumed keep_blocks auto measure again (the cards: Trainer.layout_changes)
RECALIBRATE_ON = ("block_swap", "vram_limit_gb", "activation_offload", "tile_mlp")


class TrainError(RuntimeError):
    """A run the trainer refuses, or ends as failed; the message says why."""


class ResumeRefused(TrainError):
    """--resume cannot continue this job: no checkpoint, or the data or the training settings changed."""


class OutOfMemoryStop(TrainError):
    """A step ran out of GPU memory with every layer already checkpointed (`cards`: the positions of the card(s) that
    ran out with nothing left to give up, when known)."""

    cards: list[int] | None = None


def advice(mode: str) -> str:
    """What to change when a run of gpus.mode `mode` does not fit."""
    return SPLIT_ADVICE if mode == "split" else ADVICE


class CardsOutOfMemory(RuntimeError):
    """Out of GPU memory on one or more cards of a two-card pass; `cards` are their positions. is_oom() counts it
    (the text says "out of memory"); it holds only the first line of each card's error, never the error itself, so
    nothing pins the failed pass's tensors."""

    def __init__(self, cards: list[int], what: str):
        super().__init__(f"out of memory: {what}")
        self.cards = list(cards)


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


def cards_wanted(mode: str) -> int:
    """Cards a gpus.mode needs: one for `one`, two for `two_copies`, `split` (M3) and `train_helper` (M4: the second
    card is the evaluation helper's; the Trainer itself trains on the first only)."""
    return 1 if mode == "one" else 2


BUILT_MODES = ("one", "two_copies", "split", "train_helper")  # gpus.mode values this trainer runs


def check_gpus_mode(cfg) -> None:
    """Refuse (TrainError) a gpus.mode this build does not train yet, before anything in the job dir changes."""
    if cfg.gpus.mode not in BUILT_MODES:
        raise TrainError(f"gpus.mode {cfg.gpus.mode} is not available in this build yet; use "
                         f"{' or '.join(BUILT_MODES)}")


VISIBLE_ENV = "CUDA_VISIBLE_DEVICES"


@functools.lru_cache(maxsize=1)
def _smi_uuids() -> dict[int, str] | str:
    """{nvidia-smi index: GPU UUID} of every card (`nvidia-smi --query-gpu=index,uuid`, read only; nvidia-smi lists
    every card whatever CUDA_VISIBLE_DEVICES says), or the reason it could not be read. Asked once per process."""
    import subprocess

    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        return f"nvidia-smi could not be run ({type(e).__name__}: {e})"
    if p.returncode != 0:
        return f"nvidia-smi failed ({(p.stderr or p.stdout).strip()[:200]})"
    return parse_smi_uuids(p.stdout)


def parse_smi_uuids(text: str) -> dict[int, str]:
    """`nvidia-smi --query-gpu=index,uuid --format=csv,noheader` output as {index: uuid}; lines that do not parse are
    skipped."""
    out: dict[int, str] = {}
    for line in str(text).splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1]:
            out[int(parts[0])] = parts[1]
    return out


def visible_cards(env: str | None = None, uuids: dict[int, str] | str | None = None
                  ) -> tuple[str, list[int] | str | None]:
    """How CUDA_VISIBLE_DEVICES (`env`: its value; None reads the environment) renumbers the cards: ("all", None)
    when it is unset or empty (an empty value hides nothing on Windows), ("list", [nvidia-smi index of CUDA ordinal
    0, 1, ...]) when every entry maps to a card: a plain number, or a GPU UUID as nvidia-smi shows it or a unique
    prefix of one ("GPU-8a1b", matched against `uuids`: {index: uuid}, default nvidia-smi's, _smi_uuids); CUDA stops
    at the first negative number, so "-1" hides every card. ("opaque", why) when an entry cannot be mapped (a MIG
    instance, a UUID no card or several cards have, nvidia-smi not readable). The numbers are nvidia-smi's because
    the trainer sets CUDA_DEVICE_ORDER=PCI_BUS_ID."""
    raw = os.environ.get(VISIBLE_ENV) if env is None else env
    raw = (raw or "").strip()
    if not raw:
        return "all", None
    out: list[int] = []
    for tok in (t.strip() for t in raw.split(",")):
        if re.fullmatch(r"-?\d+", tok):
            if int(tok) < 0:
                break
            out.append(int(tok))
            continue
        if not tok.upper().startswith("GPU-"):
            return "opaque", f"{tok!r} is not a card number or a GPU UUID (a MIG instance cannot be matched to a card)"
        table = _smi_uuids() if uuids is None else uuids
        if isinstance(table, str):
            return "opaque", f"{tok!r} is a GPU UUID and {table}"
        hits = [i for i, u in sorted(table.items()) if u.lower().startswith(tok.lower())]
        if len(hits) != 1:
            return "opaque", (f"{tok!r} matches {'no card' if not hits else 'several cards'} in nvidia-smi's list "
                              f"({', '.join(f'{i}: {u}' for i, u in sorted(table.items())) or 'none'})")
        out.append(hits[0])
    return "list", out


def cuda_ordinal(index: int, env: str | None = None, uuids: dict[int, str] | str | None = None) -> int:
    """torch's CUDA number of the card nvidia-smi numbers `index` (gpus.devices), through CUDA_VISIBLE_DEVICES
    (visible_cards). Refused (TrainError): a card that variable hides, or a variable whose entries cannot be matched
    to nvidia-smi's cards (a MIG instance, an unknown or ambiguous UUID): then torch's card 0 might be any card."""
    raw = os.environ.get(VISIBLE_ENV, "") if env is None else env
    kind, visible = visible_cards(raw, uuids)
    if kind == "all":
        return int(index)
    if kind == "list":
        if int(index) not in visible:
            raise TrainError(f"gpus.devices: card {index} is hidden from this process by {VISIBLE_ENV}={raw} (it "
                             f"shows nvidia-smi card(s) {', '.join(map(str, visible)) or 'none'}); unset "
                             f"{VISIBLE_ENV} or add card {index} to it")
        return visible.index(int(index))
    raise TrainError(f"gpus.devices: {VISIBLE_ENV}={raw} cannot be matched to nvidia-smi's card numbers ({visible}), "
                     f"so nvidia-smi card {index} might not be the card this process would use; unset "
                     f"{VISIBLE_ENV}, or set it to plain numbers (e.g. 0,1)")


def nvidia_index(ordinal: int | None, env: str | None = None, uuids: dict[int, str] | str | None = None
                 ) -> int | None:
    """The nvidia-smi number of torch's CUDA card `ordinal` (the inverse of cuda_ordinal); None when it cannot be
    known (CUDA_VISIBLE_DEVICES entries that cannot be matched to cards)."""
    if ordinal is None:
        return None
    kind, visible = visible_cards(env, uuids)
    if kind == "all":
        return int(ordinal)
    if kind == "list":
        return visible[int(ordinal)] if 0 <= int(ordinal) < len(visible) else None
    return None


def resolve_devices(cfg, device: str | torch.device | None = None, devices=None) -> list[torch.device]:
    """The run's cards in gpus.devices order (position 0 = the primary): for each nvidia-smi index N of gpus.devices
    torch's CUDA card of that number (cuda_ordinal: N itself, or its place in CUDA_VISIBLE_DEVICES when that lists
    cards; CUDA_DEVICE_ORDER=PCI_BUS_ID makes torch count as nvidia-smi does); without CUDA every card is the CPU
    (tests only, as for one card). `device` (--device cuda:N, torch's numbering) replaces the card of gpus.mode one;
    with two cards it is refused. `devices` (tests) replaces gpus.devices as a whole, e.g. ["cpu", "cpu"]. Refused
    (TrainError): another number of cards than the mode runs on, a card this process does not see, cards of different
    kinds, one card twice. Status, checkpoints and fit.json record the nvidia-smi number (nvidia_index)."""
    mode = cfg.gpus.mode
    want = cards_wanted(mode)
    if devices is not None:
        if device is not None:
            raise TrainError("give a device or a list of devices, not both")
        devs = [torch.device(d) for d in devices]
    elif device is not None:
        if want != 1:
            raise TrainError(f"--device {device}: gpus.mode {mode} trains on two cards (gpus.devices "
                             f"{list(cfg.gpus.devices)}); --device only picks the card of gpus.mode one. Set "
                             f"gpus.devices instead.")
        return [resolve_device(device)]
    elif torch.cuda.is_available():
        devs = [torch.device("cuda", cuda_ordinal(int(i))) for i in cfg.gpus.devices]
    else:
        devs = [torch.device("cpu")] * want
    if len(devs) != want:
        raise TrainError(f"gpus.mode {mode} trains on {want} card{'' if want == 1 else 's'}, {len(devs)} given")
    if len({d.type for d in devs}) != 1:
        raise TrainError(f"the cards must be of one kind, got {', '.join(str(d) for d in devs)}")
    out = []
    for d in devs:
        if d.type == "cuda":
            if not torch.cuda.is_available():
                raise TrainError(f"{d}: CUDA is not available in this process")
            if d.index is None:
                d = torch.device("cuda", 0)
            if d.index >= torch.cuda.device_count():
                raise TrainError(f"gpus.devices: card {d.index} is not there; this process sees "
                                 f"{torch.cuda.device_count()} CUDA device(s) (numbered as nvidia-smi does)")
        out.append(d)
    if out[0].type == "cuda":
        if len({d.index for d in out}) != len(out):
            raise TrainError(f"gpus.devices lists a card twice ({', '.join(str(d) for d in out)})")
        torch.cuda.set_device(out[0])
    return out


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
    def flat(d: dict) -> dict:
        out = _flatten(d)
        if isinstance(out.get("data.sources"), list):  # only the kinds count, as in training_hash: a file may move
            out["data.sources"] = [{"kind": s.get("kind") if isinstance(s, dict) else None}
                                   for s in out["data.sources"]]
        for key, value in (("data.detect", rcfg.DataConfig.detect), ("data.duplicates", rcfg.DataConfig.duplicates),
                           ("data.held_out.stable", rcfg.HeldOutConfig.stable)):
            out.setdefault(key, value)  # (left out of a config at its default)
        return out

    now = flat(json.loads(json.dumps(rcfg.to_dict(cfg), default=str)))
    then = flat(rcfg.normalised(saved) or saved or {})  # (read as `cfg` was: "1e-4" is 0.0001)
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
    from rulzllm.source import resolve_source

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
    from rulzllm.source import resolve_source, tokenizer_of

    if src is None:
        src = resolve_source(cfg_model.path, weights=False, revision=getattr(cfg_model, "revision", None))
    return tokenizer_of(src.path)


def build_data(cfg, job: Path | None, *, write: bool = True, src=None, start=None):
    """rulzllm.data.build_dataset at data.max_tokens with the model's tokenizer (of `src` when the run resolved the
    model already, resolve_model), through the data cache in `<job>/data_cache` (`write` False only reads it; no job:
    none) and the one all runs share, where every build goes. The report says `cache`: hit | shared | miss | off. With
    start.run the split follows the earlier runs (`start`: rulzllm.starting.of, read here when it is not given)."""
    from rulzllm.data import build_dataset
    from rulzllm.data.cache import shared_folder

    start = start or starting.of(cfg, job)
    return build_dataset(cfg.data, load_tokenizer(starting.model_of(cfg.model, start), src),
                         max_tokens=int(cfg.data.max_tokens), cache_write=write,
                         cache_dir=(Path(job) / DATA_CACHE) if job is not None else None, shared_dir=shared_folder(),
                         **starting.data_args(cfg, start))


def nothing_to_train(build, start=None) -> str:
    """Why a build has no training samples."""
    if start is None:
        return "no training samples: every sample was refused or held out"
    n, run = build.report["held_out"]["start"], start.info["run"]
    if n["data"] == "new":
        return (f"There is nothing new to train: of {build.report['total']['read']} rows, {n['trained_before']} were "
                f"trained by {run} or a run before it, and the others are held out or refused.")
    return (f"There is nothing to train: every row is held out, refused, or left out because {run} or a run before it "
            f"had its group both in training and held out.")


def store_data_cache(build, job: Path) -> None:
    """Write a build that a read-only lookup did not find in `<job>/data_cache` into it, once the run has started (a
    resume builds before its checks, which must leave the job dir as it was)."""
    if build is None or build.report.get("cache") not in ("miss", "shared") or not build.report.get("cache_key"):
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
    computed now (once per run: several shards at a time). Without `src` model.path is resolved
    here."""
    from rulzllm.model import prepared
    from rulzllm.source import resolve_source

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
    shards, unknown = {}, []
    for name, e in ident.get("shards", {}).items():
        k = known.get(name) or {}
        same_file = (k.get("size"), k.get("mtime_ns")) == (e["size"], e["mtime_ns"]) and k.get("sha256")
        shards[name] = {"size": e["size"], "sha256": k["sha256"] if same_file else None}
        if not same_file:
            unknown.append(name)
    for name, sha in zip(unknown, prepared.sha256_files(src.path / name for name in unknown)):
        shards[name]["sha256"] = sha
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
                     verify: Callable[[int], bool | None] | None = None,
                     most: int | None = None) -> tuple[int, dict]:
    """How many layers keep their activations, from `calibrate`'s figures (bytes) and the capacity (capacity_bytes).
    Budget = capacity - reserve; choose_kept_blocks predicts the count; a prediction above the measured three is
    verified with `verify(k)` (True / False / None = undetermined; rulzllm.common.checkpointing.verify_kept_counts
    steps it down). `most`: a count not to go above (another sample length settled on it). Returns (count, figures for status.json: the measured peaks with 1 and 3 kept and the predicted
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
    if most is not None:
        predicted = min(predicted, most)
    kept = predicted
    if predicted > ck.MEASURED_KEPT and verify is not None:
        kept = ck.verify_kept_counts({"gpu": predicted}, {"gpu": min(ck.MEASURED_KEPT, n)},
                                     lambda counts, searching: {"gpu": verify(counts["gpu"])})["gpu"]
    return kept, {**figures, "predicted": predicted, "kept": kept,
                  "predicted_peak_gb": round(predicted_peak(cal, kept) / GiB, 2)}


def split_cut_notes(cals: list[dict | None], labels: list[str]) -> list[str | None]:
    """A split calibration's reason text per card for a card whose measurement was cut short because ANOTHER card
    ran out in that pass (memory.calibrate_cards' `cut_at`), else None: plan_kept_blocks alone would say this card's
    own kept layers ran out."""
    out: list[str | None] = []
    for p, cal in enumerate(cals):
        k = (cal or {}).get("cut_at")
        if k is None:
            out.append(None)
            continue
        who = [f"{labels[q]} ran out of memory with {c['oom_at']} kept" for q, c in enumerate(cals)
               if q != p and (c or {}).get("oom_at") is not None]  # (each card's own count: candidates cap them)
        out.append(f"{' and '.join(who) or 'the other card ran out of memory'}; this card's {k}-kept figure was not "
                   f"measured")
    return out


def accumulate(model, info, samples, device, *, n_step: int | None = None) -> tuple[torch.Tensor, int]:
    """Forward and backward of one optimizer step's samples, gradients accumulating on the LoRA factors.

    N = sum of the samples' n_trained, counted BEFORE any forward; each sample (batch 1) backpropagates its summed
    loss / N, so the step's gradient is that of the mean over all of the step's trained tokens, however they are spread
    over the samples. Two copies pass `n_step`, the N of the WHOLE step (every card's samples): a card runs its share
    only, divided by the step-wide N, never by its own. Returns (sum of the samples' summed losses, fp32, detached;
    N)."""
    from rulzllm.model import hidden_states, loss_sum

    if n_step is None:
        n_step = sum(int(s.n_trained) for s in samples)
    div = max(n_step, 1)
    total = torch.zeros((), dtype=torch.float32, device=device)
    for s in samples:
        ids = torch.tensor([s.input_ids], dtype=torch.long, device=device)
        labels = torch.tensor([s.labels], dtype=torch.long, device=device)
        hidden = hidden_states(model, ids, None)
        part, n = loss_sum(model, info, hidden, labels)
        del hidden  # [1, tokens, hidden]: the graph does not need it, and the backward is where the step's peak is
        if n != int(s.n_trained):
            raise TrainError(f"sample {s.sample_id}: the loss counted {n} trained tokens, the data layer "
                             f"{s.n_trained} (labels and n_trained disagree)")
        (part / div).backward()
        total = total + part.detach().float()
        del part
    return total, n_step


@dataclass
class StepResult:
    loss: float
    n_trained: int
    tokens: int
    seconds: float
    lr: float
    grad_norm: float | None
    peak_allocated: int | None = None  # the fullest card's peaks of the step
    peak_reserved: int | None = None
    cards: list[dict] | None = None  # two copies: per card {samples, tokens, seconds, predicted, waited, alone, peaks}
    retried: bool = False  # the step ran again after running out of memory (its times are not speeds)


@dataclass
class Card:
    """One card of the run: a position in gpus.devices (0 = the primary). Per-card state is kept by this position,
    never by the torch.device (tests run two cards that are both the CPU). The kept-layer count is not kept here: it
    is read from the copy's MemoryState (Trainer.card_kept)."""
    pos: int
    device: torch.device
    index: int | None = None  # its nvidia-smi number (None on the CPU)
    role: str = "primary"  # primary | replica | split
    name: str | None = None
    total: int | None = None  # bytes (CUDA)
    free_at_start: int | None = None  # bytes free before this run loaded anything (CUDA)
    vram_limit: dict | None = None  # apply_vram_limit's figures
    calibration: dict | None = None  # its keep_blocks auto figures
    verified: list = field(default_factory=list)  # the verify rounds of its last calibration
    layers: str | None = None  # split: its decoder layers ("0-21")
    peak_allocated: int = 0  # the run's peaks on this card (bytes)
    peak_reserved: int = 0
    last: dict = field(default_factory=dict)  # its share of the last step (the status row's step_* figures)

    def label(self) -> str:
        return f"GPU {self.index}" if self.index is not None else f"card {self.pos} ({self.device})"


@dataclass
class ModelCopy:
    """One model copy: its model, LoRA set and MemoryState (with its ActivationOffload), and the card positions it runs
    on (one per copy for one card and Two copies; Split spreads one copy over two cards)."""
    model: object
    lora: object
    mem: object
    cards: list[int]


def _gb2(n) -> float | None:
    return None if n is None else round(float(n) / GiB, 2)


def _round(v, nd: int = 3):
    return None if v is None else round(float(v), nd)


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
    tests can reach them (train_step, evaluate, save).

    Cards and copies (M3 contract section 0): `self.cards` (Card, by position in gpus.devices) and `self.copies`
    (ModelCopy: model, LoRA, MemoryState, the cards it runs on). `self.model`, `self.lora` and `self.mem` are the
    primary copy's (the one AdamW trains and the checkpoint saves); `self.device` is the primary card's."""

    def __init__(self, cfg, job: Path, *, status: StatusWriter, device: torch.device | None = None,
                 dtype: torch.dtype, min_dim: int | None = None, on_step: Callable | None = None,
                 base: dict | None = None, model_cfg=None, source=None, devices: list | None = None, start=None):
        self.cfg, self.job, self.status = cfg, Path(job), status
        # model.path resolved once for the whole run (resolve_model): the config pinned to the commit, and its Source;
        # None until resolve() (a resume and the fit check pass them in)
        self.model_cfg, self.source = (model_cfg or cfg.model), source
        self.start = start  # starting.Start of a run that continues from an earlier one (start.run)
        if devices is None:
            if device is None:
                raise TrainError("Trainer needs its device (or devices)")
            devices = [device]
        self.devices = [torch.device(d) for d in devices]
        self.mode = cfg.gpus.mode
        if len(self.devices) != cards_wanted(self.mode):
            raise TrainError(f"gpus.mode {self.mode} trains on {cards_wanted(self.mode)} card(s), "
                             f"{len(self.devices)} given")
        check_gpus_mode(cfg)
        # Train + helper: devices[0] trains as one card, devices[1] is the evaluation helper's (a separate process,
        # rulzllm.helper): the Trainer's own cards, copies and passes are those of one card
        self.helper_device = self.devices[1] if self.mode == "train_helper" else None
        if self.mode == "train_helper":
            self.devices = self.devices[:1]
        self.device, self.dtype, self.min_dim = self.devices[0], dtype, min_dim
        roles = {"one": ["primary"], "two_copies": ["primary", "replica"], "split": ["split", "split"],
                 "train_helper": ["primary"]}[self.mode]
        self.cards = [Card(pos=k, device=d, index=nvidia_index(d.index) if d.type == "cuda" else None, role=roles[k])
                      for k, d in enumerate(self.devices)]
        self.copies: list[ModelCopy] = []
        self.pool: tcopies.CardPool | None = None  # two copies: the cards' worker threads
        self.mover = None  # split: the DeviceMover (rulzllm.multi.split) moving tensors between the cards
        self.assignment: list[int] | None = None  # split: the card position of every decoder layer
        self.split_plan: dict | None = None  # split: fitplan.split_for's figures for the assignment in use
        self.mover_transform: Callable | None = None  # split, tests: DeviceMover's transform (a cloning one)
        self.fine_shapes: str | None = None  # two copies: why the serial-pass rule keys shapes finely (None: coarse)
        self.balancer = tcopies.Balancer(len(self.cards), cfg.gpus.balance) if self.mode == "two_copies" else None
        self.steps_run = 0  # steps this process ran (its first one is not timed for the balancer)
        self.on_step = on_step
        self.build = None
        self.model = self.info = self.lora = self.mem = self.optimizer = self.scheduler = None
        self._plans: dict[int, list[list[int]]] = {}
        self.total = 0  # the run's last step: the planned one, or the step early stop ended it at
        self.planned = 0  # the steps the config asks for: the learning rate always follows these
        self.early_stopped: dict | None = None  # {step, best_step, patience, planned_steps} once early stop ended it
        self.step = 0  # optimizer steps done
        self.pos = (0, 0)  # (epoch, index) of the next step in its epoch's plan
        self.last_pos: tuple[int, int] | None = None  # (epoch, index) of the last step done
        self.losses: list[list] = []  # [step, loss] per step, the restored ones included
        self.held_out: list[list] = []  # [step, held-out loss]
        self.calibration: dict | None = None
        self.saved_step: int | None = None
        self.resumed_from: int | None = None
        self.resume_state: dict | None = None  # the checkpoint's trainer_state.json, until restore() has loaded it
        self.tokens_seen = 0
        self.trained_tokens = 0
        self.peak_allocated = 0
        self.peak_reserved = 0
        self.ctrl_c: _CtrlC | None = None
        self.applying = False  # inside optimizer.step() / scheduler.step() of train_step
        self.vram_limit: dict | None = None  # apply_vram_limit's figures
        self.recalibrate: list[str] = []  # a resume with keep_blocks auto measures again: the memory keys that changed
        self.stale_speeds = False  # a resume on other cards or memory settings: the recorded balancer speeds go
        self.kept_source = "config"  # where the kept-layer count came from: config | calibrated | recorded
        self.phase = "starting"  # what the run is doing (what a first Ctrl+C does depends on it)
        self.stop_reason: str | None = None  # "STOP file" | "Ctrl+C" once the loop stopped
        self.base: dict | None = base  # base_identity of the model this run trains on (trainer_state.json "base")
        self.held_out_errors: list[list] = []  # [step, "out of memory"] per held-out measurement that ran out
        self.oom_stop = False  # the run stopped out of GPU memory (recorded in the checkpoint it saved)
        self.tokenizer = None  # the base model's tokenizer (load_model)
        self.evaluator: evals.Evaluator | None = None  # M4: the probes and pairs answered between steps
        self.helper = None  # M4: Train + helper: rulzllm.helper.HelperProcess
        self.eval_seconds = 0.0  # time the run paused for probes and pairs
        self.eval_errors: list[str] = []  # an evaluation that failed (the run went on)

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
            build = build_data(self.cfg, self.job, src=self.source, start=self.start)
        self.build = build
        summ = prepare.summary(build)
        if build.report.get("cache"):  # hit | shared | miss | off (rulzllm.data.cache); absent for a build passed in
            summ["cache"] = build.report["cache"]
        st.update(force=True, data=summ, train_samples=len(build.train), held_out_samples=len(build.held_out),
                  held_out=[list(x) for x in (self.resume_state or {}).get("held_out") or []])
        tot = summ["totals"]
        log.info("Data: %s rows read, %s kept, %s refused, %s cut, %s dropped; %d train / %d held out samples, %s "
                 "trained tokens (fingerprint %s, cache %s)", tot.get("read"), tot.get("kept"),
                 sum(summ["refused"].values()), tot.get("cut"), tot.get("dropped"), len(build.train),
                 len(build.held_out), summ["tokens"].get("train_trained"), build.fingerprint[:12],
                 summ.get("cache", "not used"))
        for reason, n in sorted(summ["refused"].items()):
            log.info("  refused %d: %s", n, reason)
        parts = tot.get("parts") or {}
        if parts.get("samples"):
            log.info("  %d of the train samples are later parts of %d long sessions", parts["samples"],
                     parts["sessions"])
        twice = build.report.get("duplicates") or {}
        if twice.get("samples"):
            log.info("  %d of the samples repeat an earlier one word for word (%d rows are exact copies of another "
                     "row): %s", twice["samples"], twice["copies"], "left out" if twice["rule"] == "drop" else
                     "they are used as well (data.duplicates: drop leaves them out)")
        if self.start is not None:
            came = starting.status(self.start, self.cfg, build)
            st.update(force=True, start=came)
            for line in starting.lines(came, summ["held_out_split"]):
                log.info("%s", line)
            if came["unknown"]:
                log.warning("What the earlier runs trained is not fully known. %s", starting.UNKNOWN)
        if not build.train:
            raise TrainError("no training samples: every sample was refused or held out (data.held_out.ids), nothing "
                             "to train")
        unmatched = prepare.unmatched_ids(build.report)
        if unmatched:
            log.warning(unmatched)
        if not build.held_out:
            held = self.cfg.data.held_out
            why = "no ids" if not held.ids else "no ids that match a sample"
            why = f"data.held_out.every {held.every} and {why}"
            if held.stable and int(held.every) and not held.ids:
                why = "data.held_out.stable: all rows belong to one chat or share text, so none can be kept apart"
            note = f"no held-out samples ({why}): no held-out loss is measured"
            if self.start is not None:
                note = starting.nothing_held_out(summ["held_out_split"]) or note
            log.info(note)
            st.update(held_out_note=note)
        for warning in (rcfg.held_out_warning(self.cfg, len(build.held_out)),
                        rcfg.task_ids_warning(self.cfg, build.report.get("sources") or [])):
            if warning:
                log.warning("%s", warning)
        self.total = self.planned = total_steps(lambda e: len(self.plan(e)), epochs=float(self.cfg.train.epochs or 0),
                                 max_steps=self.cfg.train.max_steps)
        st.update(force=True, steps=self.total, steps_per_epoch=len(self.plan(0)), epochs=self.cfg.train.epochs)
        log.info("Plan: %d steps (%d per epoch, epochs %s, max_steps %s), up to %d tokens per step", self.total,
                 len(self.plan(0)), self.cfg.train.epochs, self.cfg.train.max_steps, self.cfg.train.tokens_per_step)

    def _card_facts(self, card: Card) -> None:
        """A CUDA card's name, total memory and free memory now (before this run loads anything onto it)."""
        if card.device.type != "cuda":
            return
        card.name = torch.cuda.get_device_name(card.device)
        free, total = torch.cuda.mem_get_info(card.device)
        card.total, card.free_at_start = int(total), int(free)

    def load_model(self) -> None:
        """The cards' facts and vram_limit_gb, then the model(s), LoRA and memory settings by gpus.mode (one card and
        two copies: _load_copies; split: _load_split), the LoRA a continued run starts from (a resume loads its own
        checkpoint's), AdamW on the primary's factors and the schedule."""
        cfg, st = self.cfg, self.status
        st.set_state("loading")
        for card in self.cards:
            self._card_facts(card)
            card.vram_limit = apply_vram_limit(card.device, cfg.memory.vram_limit_gb)  # before anything is on it
        self.vram_limit = self.cards[0].vram_limit
        st.update(force=True, vram_limit=self.vram_limit, gpus=self.gpus_status(), cards=self.card_rows())
        self.resolve()
        if self.mode == "split":
            self._load_split()
        else:
            self._load_copies()
        if self.start is not None and self.resume_state is None and self.start.info.get("lora_sha256"):
            starting.apply(self.start, self.lora)
            self._sync_replicas()
            log.info("The LoRA starts from %s", self.start.label())
        params = self.lora.parameters()
        self.optimizer = torch.optim.AdamW(params, lr=float(cfg.train.lr), betas=(0.9, 0.999), eps=1e-8,
                                           weight_decay=float(cfg.train.weight_decay))
        total, warmup, schedule = self.planned, int(cfg.train.warmup_steps), cfg.train.schedule
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda s: lr_factor(s, total=total, warmup=warmup, schedule=schedule))
        n_params = sum(p.numel() for p in params)
        log.info("LoRA: %d modules, rank %d, alpha %s%s, %.1fM trainable parameters (fp32); %s on %s", len(
            self.lora.layers), self.lora.rank, self.lora.alpha, " (rsLoRA)" if self.lora.rslora else "", n_params / 1e6,
            str(self.dtype).replace("torch.", ""), self.where())
        st.update(force=True, device=str(self.device), lora_modules=len(self.lora.layers), lora_params=n_params,
                  base_format=self.info.base_format, model_family=self.info.family, kept_blocks=self.card_kept(0),
                  keep_blocks=cfg.memory.keep_blocks, cards=self.card_rows(), **self.balance_status())

    def _load_kw(self) -> dict:
        return {"min_dim": int(self.min_dim)} if self.min_dim else {}

    def _record_base(self) -> None:
        if self.base is None:  # (a resume brings the one it checked against the checkpoint)
            log.info("Recording the base model's identity (sha256 of its weight files, once per run)")
            self.base = base_identity(self.model_cfg, self.source, pinned=self.cfg.model.revision)
        self.status.update(force=True, base={k: v for k, v in self.base.items() if k != "shards"},
                           base_shards=len(self.base.get("shards") or {}))

    def _on_card(self, pos: int):
        """Card `pos` as the current CUDA device (a no-op context on the CPU)."""
        dev = self.cards[pos].device
        return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()

    def _guard_oom(self, cards: list[int] | None, fn: Callable):
        """fn(); with two cards an out-of-memory error in it becomes CardsOutOfMemory naming the card(s) it is
        charged to: `cards`, or (None, a split model) the cards whose allocator ran out (rulzllm.multi.split
        .out_of_memory_cards; [] when that is not known). Raised outside the except block (its traceback would pin
        the failed tensors). One card: the error as it is."""
        if len(self.cards) == 1:
            return fn()
        before = self._oom_counts()
        what = None
        try:
            return fn()
        except Exception as e:  # noqa: BLE001  (out of memory is named; the rest raised)
            if not is_oom(e):
                raise
            what = _first_line(e)
            got = list(cards) if cards is not None else self._ran_out(e, before)
        raise CardsOutOfMemory(got, "; ".join(f"{self.cards[p].label()}: {what}" for p in got) if got else what)

    def _load_copies(self) -> None:
        """One card, or two copies (contract section 2.1): the base loaded once onto the primary, the replica copied
        card to card (replicate) before any LoRA or memory setting; each copy its own LoRA (the replica's factors
        copied from the primary's) and MemoryState. With two cards an out-of-memory error names the card it hit."""
        from rulzllm.model import apply_memory, inject_lora, load
        from rulzllm.model.load import replicate

        cfg = self.cfg
        loaded = self._guard_oom([0], lambda: load(self.model_cfg, cfg.memory, self.device, log=log, dtype=self.dtype,
                                                   source=self.source, **self._load_kw()))
        self.model, self.info, self.tokenizer = loaded.model, loaded.info, loaded.tokenizer
        others = []
        for card in self.cards[1:]:  # two copies: the replica, copied card to card before any LoRA or memory setting
            log.info("Copying the base model to %s for the second copy", card.device)
            others.append(self._guard_oom([card.pos], functools.partial(
                replicate, self.model, card.device, block_swap=int(cfg.memory.block_swap or 0))))
        self._record_base()
        seed_all(int(cfg.train.seed))
        self.lora = self._guard_oom([0], lambda: inject_lora(self.model, cfg.lora, self.info))
        self.mem = self._guard_oom([0], lambda: apply_memory(self.model, cfg.memory, self.info))
        self.copies = [ModelCopy(self.model, self.lora, self.mem, [0])]
        for k, model in enumerate(others, start=1):
            self.copies.append(self._guard_oom([k], functools.partial(self._make_replica, k, model)))
        if len(self.copies) > 1:
            self.pool = tcopies.CardPool(self.devices, is_oom=is_oom)
            self.fine_shapes = tcopies.autotunes_by_length(self.model)
            if self.fine_shapes:
                log.info("Serial passes: %s: a card runs alone for its first pass of a kind and on every new sample "
                         "length (autotuned kernels)", self.fine_shapes)
            else:
                log.info("Serial passes: a card runs alone for its first pass of a kind and for each new token-count "
                         "class (1, divisible by 16 or neither: Triton compiles per class; no kernel here autotunes "
                         "by length)")

    def _make_replica(self, k: int, model) -> ModelCopy:
        """The replica on card `k`: its LoRA (drawn from the CPU generator alone, under fork_rng, so every generator
        stays where a one-card run leaves it: CUDA's are neither reseeded nor touched) and memory settings, made with
        card k as the current CUDA device; then the primary's factors copied in."""
        from rulzllm.model import apply_memory, inject_lora
        from rulzllm.model.seam import share_swapped

        cfg = self.cfg
        with self._on_card(k):
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(int(cfg.train.seed))  # (the primary's init; its factors follow)
                lora = inject_lora(model, cfg.lora, self.info)
            if self.mem.block_swap is not None:  # one page-locked copy of the swapped weights serves both cards
                share_swapped(self.mem.block_swap, self.model, model)
            mem = apply_memory(model, cfg.memory, self.info)
        tcopies.copy_lora(self.lora, lora)
        return ModelCopy(model, lora, mem, [k])

    def _model_config(self) -> dict:
        """The model's config.json (of the commit this run resolved): what the Fit planner reads too."""
        path = Path(self.source.path) / "config.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise TrainError(f"cannot read {path}: {e}") from None

    def _load_split(self) -> None:
        """Split (contract section 3): the card of every decoder layer (rulzllm.multi.split.assignment_for: the
        Fit planner's split_for, gpus.split_plan or the even cut by each card's free memory at start, capped by
        vram_limit_gb), the model loaded on the CPU and placed one layer range at a time (load's layer_devices: never
        whole on one card), LoRA (each factor on its layer's card), one MemoryState counting kept layers per card,
        and the DeviceMover. Refused (TrainError): KV-shared layers, a malformed plan, a tied head off the
        primary."""
        from rulzllm.model import inject_lora, load
        from rulzllm.model.memory import apply_memory
        from rulzllm.multi import assign
        from rulzllm.multi import split as msplit

        cfg = self.cfg
        free = [None if c.free_at_start is None else c.free_at_start / GiB for c in self.cards]
        try:
            res = msplit.assignment_for(cfg, self._model_config(), free, context_gb=0.0)  # (free measured in-context)
        except msplit.SplitRefused as e:
            raise TrainError(str(e)) from None
        self.assignment, self.split_plan = list(res["assignment"]), res
        for c, r in zip(self.cards, assign.format_ranges(self.assignment, len(self.cards))):
            c.layers = r
        per = res.get("per_card") or []
        log.info("Split: %s%s", "; ".join(
            f"{c.label()} layers {c.layers}" + (f" (estimate {per[c.pos]['estimate_gb']} of {per[c.pos]['budget_gb']} "
                                                f"GiB)" if c.pos < len(per) else "") for c in self.cards),
            f" from gpus.split_plan {cfg.gpus.split_plan}" if str(cfg.gpus.split_plan or "").strip() else "")
        if not res.get("fits"):
            log.warning("Split: the estimate says the layers do not fit (%s); going on with this cut (the estimate is "
                        "not a measurement: --fit-check measures it)", res.get("reason") or "per card")
        layer_devices = [self.devices[p] for p in self.assignment]
        loaded = self._guard_oom(None, lambda: load(self.model_cfg, cfg.memory, self.device, log=log, dtype=self.dtype,
                                                    source=self.source, layer_devices=layer_devices,
                                                    **self._load_kw()))
        self.model, self.info, self.tokenizer = loaded.model, loaded.info, loaded.tokenizer
        if msplit.kv_shared_layers(self.model.config) > 0:  # (the config's defaults included)
            raise TrainError(f"gpus.mode split: this model has KV-shared layers (num_kv_shared_layers "
                             f"{msplit.kv_shared_layers(self.model.config)}): not supported in a split model. Use "
                             f"gpus.mode two_copies or one card.")
        self._record_base()
        seed_all(int(cfg.train.seed))
        self.lora = self._guard_oom(None, lambda: inject_lora(self.model, cfg.lora, self.info))
        self.mem = apply_memory(self.model, cfg.memory, self.info, layer_cards=self.assignment)
        self.copies = [ModelCopy(self.model, self.lora, self.mem, [c.pos for c in self.cards])]
        try:
            self.mover = msplit.DeviceMover(self.model, self.devices, self.assignment,
                                            transform=self.mover_transform).install()
        except msplit.SplitRefused as e:
            raise TrainError(str(e)) from None

    def where(self) -> str:
        """The cards for the log: "cuda:0", or "cuda:0 + cuda:1 (two copies)"."""
        if len(self.cards) == 1:
            return str(self.device)
        return f"{' + '.join(str(c.device) for c in self.cards)} ({self.mode.replace('_', ' ')})"

    # ---- per card
    def copy_on(self, pos: int) -> ModelCopy:
        """The model copy that runs on card `pos`."""
        for c in self.copies:
            if pos in c.cards:
                return c
        raise KeyError(f"no model copy on card {pos}")

    def card_kept(self, pos: int) -> int:
        """Layers keeping their activations on card `pos` (from its copy's MemoryState: a split model counts them
        per card, the last n of each card's range)."""
        from rulzllm.model.memory import card_kept_blocks

        return card_kept_blocks(self.copy_on(pos).mem, pos)

    def card_kept_or_none(self, pos: int) -> int | None:
        """card_kept, or None for a card without a model copy (yet: a replica whose setup failed)."""
        try:
            return self.card_kept(pos) if self.copies else None
        except (KeyError, IndexError):
            return None

    def set_card_kept(self, pos: int, n: int) -> int:
        from rulzllm.model.memory import set_card_kept_blocks

        return set_card_kept_blocks(self.copy_on(pos).mem, pos, int(n))

    def shrink_card(self, pos: int) -> bool:
        """Halve card `pos`'s kept layers after it ran out of memory (shrink_kept_blocks); False with none kept."""
        from rulzllm.model import shrink_kept_blocks

        copy = self.copy_on(pos)
        if len(copy.cards) > 1:  # split: that card's count in the one MemoryState
            return shrink_kept_blocks(copy.mem, pos)
        return shrink_kept_blocks(copy.mem)

    def gpus_status(self) -> dict:
        """status.json `gpus`: the mode, the balance and the cards."""
        out = {"mode": self.mode, "balance": self.cfg.gpus.balance if self.mode == "two_copies" else None,
               "devices": [{"index": c.index, "device": str(c.device), "name": c.name, "total_gb": _gb2(c.total)}
                           for c in self.cards]}
        if self.helper_device is not None:  # Train + helper: the second card runs the evaluation helper
            out["helper_device"] = str(self.helper_device)
        return out

    def balance_status(self) -> dict:
        """{"balance": ...} for status.json with two copies, else {}."""
        return {"balance": self.balancer.status()} if self.balancer is not None else {}

    def card_rows(self) -> list[dict]:
        """status.json `cards`: one row per card (M3 contract section 5), the last step's figures in it."""
        rows = []
        for c in self.cards:
            last = c.last
            secs, tokens = last.get("seconds"), last.get("tokens")
            cuda = c.device.type == "cuda"
            rows.append({
                "device": str(c.device), "index": c.index, "name": c.name, "role": c.role, "layers": c.layers,
                "kept_blocks": self.card_kept_or_none(c.pos), "step_tokens": tokens,
                "step_samples": last.get("samples"),
                "step_seconds": _round(secs), "predicted_seconds": _round(last.get("predicted")),
                "waited_seconds": _round(last.get("waited")),
                "tokens_per_s": round(tokens / secs, 1) if tokens and secs else None,
                "vram_step_gb": _gb2(last.get("peak_allocated")) if cuda else None,
                "vram_step_reserved_gb": _gb2(last.get("peak_reserved")) if cuda else None,
                "vram_peak_gb": _gb2(c.peak_allocated) if cuda and last else None,
                "vram_peak_reserved_gb": _gb2(c.peak_reserved) if cuda and last else None,
                "vram_limit_gb": self.cfg.memory.vram_limit_gb, "free_gb_at_start": _gb2(c.free_at_start)})
        return rows

    def gpus_layout(self) -> dict:
        """The cards as resume compares them (layout_changes): mode, the devices really used, the split plan, each
        card's name and total memory (a swapped card behind the same number is another card) and, split, each card's
        layer range."""
        return {"mode": "one" if self.mode == "train_helper" else self.mode,  # (the training is one card's)
                "devices": [str(c.device) for c in self.cards],
                "split_plan": self.cfg.gpus.split_plan if self.mode == "split" else "",
                "cards": [[c.name, _gb2(c.total)] for c in self.cards],
                "layers": [c.layers for c in self.cards] if self.mode == "split" else None}

    @staticmethod
    def saved_layout(state: dict) -> dict:
        """The cards a checkpoint's steps ran on; a checkpoint without `gpus` (0.1.0) ran one card on its device (its
        card's name and memory unknown: not compared)."""
        g = state.get("gpus") or None
        if not g:
            return {"mode": "one", "devices": [str(state.get("device"))], "split_plan": "", "cards": None,
                    "layers": None}
        devs = g.get("devices") or []
        mode = "one" if g.get("mode") == "train_helper" else g.get("mode")  # (a helper does not change the training)
        return {"mode": mode, "devices": [str(d.get("device")) for d in devs],
                "split_plan": g.get("split_plan") or "",
                "cards": [[d.get("name"), d.get("total_gb")] for d in devs] if all("name" in d for d in devs) else None,
                "layers": list(g.get("layers") or []) if mode == "split" else None}

    @staticmethod
    def layout_changes(was: dict, now: dict) -> list[str]:
        """How the cards of `now` differ from the checkpoint's (`was`); [] when they are the same. Card names and
        memory, and a split's layer ranges, are compared where both sides recorded them."""
        out = []

        def show(x):
            plan = f" plan {x['split_plan']}" if x.get("split_plan") else ""
            return f"{x['mode']} on {' + '.join(x['devices'])}{plan}"

        if (was["mode"], was["devices"], was["split_plan"] or "") != (now["mode"], now["devices"],
                                                                     now["split_plan"] or ""):
            out.append(f"gpus {show(was)} -> {show(now)}")
            return out
        if was.get("cards") is not None and now.get("cards") is not None and was["cards"] != now["cards"]:
            def cards(x):
                return " + ".join(f"{n or '?'} {t if t is not None else '?'} GiB" for n, t in x["cards"])
            out.append(f"gpus cards {cards(was)} -> {cards(now)}")
        if was.get("layers") and now.get("layers") and list(was["layers"]) != list(now["layers"]):
            out.append(f"gpus split layers {' / '.join(map(str, was['layers']))} -> "
                       f"{' / '.join(map(str, now['layers']))}")
        return out

    def gpus_record(self) -> dict:
        """trainer_state.json `gpus`: mode, cards (device, nvidia-smi number, name, total memory), balance and the
        speeds in use, kept layers and calibration per card, roles, layer ranges (split)."""
        bal = self.balancer.state() if self.balancer is not None else {}
        return {"mode": self.mode, "balance": self.cfg.gpus.balance, "split_plan": self.cfg.gpus.split_plan,
                "devices": [{"device": str(c.device), "index": c.index, "name": c.name, "total_gb": _gb2(c.total)}
                            for c in self.cards],
                "speeds": bal.get("speeds"), "decided_at": bal.get("decided_at"), "checked_at": bal.get("checked_at"),
                "kept_blocks": [self.card_kept_or_none(c.pos) for c in self.cards],
                "calibration": [c.calibration for c in self.cards],
                "roles": [c.role for c in self.cards], "layers": [c.layers for c in self.cards]}

    def resume_kept(self, state: dict) -> tuple[int, str]:
        """The kept-layer counts of a resumed run: keep_blocks given as a number in the new config is used on every
        card (apply_memory set it); "auto" keeps the counts the checkpoint recorded per card, unless they are not ones
        auto measured for these settings: a memory key of RECALIBRATE_ON changed, the cards changed
        (layout_changes: mode, the devices, the split plan; a card's name or memory: another card behind the same
        number; a split's layer ranges; a checkpoint without `gpus` ran one card on its recorded device),
        keep_blocks was a number in the stopped run, or the run stopped out of GPU memory (the checkpoint's
        `oom_stop`). Then `self.recalibrate` says why and run() measures again. Returns (the primary's count now,
        how)."""
        mem = self.cfg.memory
        saved = ((state.get("config") or {}).get("memory") or {})
        why = [f"memory.{k} {saved.get(k)} -> {getattr(mem, k)}" for k in RECALIBRATE_ON
               if saved.get(k) != getattr(mem, k)]
        why += self.layout_changes(self.saved_layout(state), self.gpus_layout())
        if mem.keep_blocks != "auto":
            self.kept_source = "config"
            self.recalibrate = []
            self.stale_speeds = bool(why)
            return self.card_kept(0), f"keep_blocks {mem.keep_blocks} from the config"
        if saved.get("keep_blocks", "auto") != "auto":
            why.append(f"memory.keep_blocks {saved.get('keep_blocks')} -> auto")
        if state.get("oom_stop"):
            why.append("the run stopped out of GPU memory")
        self.recalibrate = why
        self.stale_speeds = bool(why)
        if why:
            self.kept_source = "calibrated"
            return self.card_kept(0), f"to be calibrated again ({', '.join(why)})"
        self.kept_source = "recorded"
        counts = (state.get("gpus") or {}).get("kept_blocks") or [state.get("kept_blocks")]
        for c in self.cards:
            self.set_card_kept(c.pos, int(counts[c.pos] or 0) if c.pos < len(counts) else 0)
        return self.card_kept(0), "as recorded"

    def _sync_replicas(self) -> None:
        """The primary's LoRA factors into every other copy (after AdamW, and after a resume restored them)."""
        for c in self.copies[1:]:
            tcopies.copy_lora(self.lora, c.lora)

    def restore(self, ckpt: Path) -> None:
        """Continue from a checkpoint (after load_model): LoRA (into the primary, then the replica), AdamW, schedule,
        kept layers (resume_kept), the balancer's speeds (only when the cards and the memory settings are the same:
        resume_kept found nothing to measure again), position, history; the random generators last."""
        state = ckptio.restore(ckpt, lora_set=self.lora, optimizer=self.optimizer, scheduler=self.scheduler)
        self._sync_replicas()
        self.step = int(state["step"])
        self.resumed_from = self.step
        self.last_pos = (int(state["epoch"]), int(state["index"]))
        self.pos = self._advance(*self.last_pos)
        self.losses = [list(x) for x in state.get("losses") or []]
        self.held_out = [list(x) for x in state.get("held_out") or []]
        self.held_out_errors = [list(x) for x in state.get("held_out_errors") or []]
        self.calibration = state.get("calibration")
        same_cards = not self.layout_changes(self.saved_layout(state), self.gpus_layout())
        cals = (state.get("gpus") or {}).get("calibration") or [self.calibration]
        if same_cards:
            for c in self.cards:
                c.calibration = cals[c.pos] if c.pos < len(cals) else None
        self.tokens_seen = int(state.get("tokens_seen") or 0)
        self.trained_tokens = int(state.get("trained_tokens") or 0)
        kept, how = self.resume_kept(state)
        if self.balancer is not None:
            g = state.get("gpus") or {}
            if self.stale_speeds:
                log.info("Balance: equal speeds to start with (the speeds the checkpoint recorded were measured on "
                         "other cards or memory settings)")
            elif g.get("balance") == self.cfg.gpus.balance and self.balancer.restore(
                    {"mode": g.get("balance"), "speeds": g.get("speeds"), "decided_at": g.get("decided_at"),
                     "checked_at": g.get("checked_at")}):
                log.info("Balance: the speeds in use at step %s are kept (%s)", g.get("decided_at"),
                         "equal" if g.get("speeds") is None else ", ".join(f"{s:.0f}" for s in g["speeds"]) + " tok/s")
        self.saved_step = self.step
        self.resume_state = None
        ckptio.restore_rng(ckpt)
        st = self.status
        if self.losses:  # the status file's loss history continues where the stopped run's ended
            last_lr = state.get("lr") or self.optimizer.param_groups[0]["lr"]
            st.set_history(self.losses, float(last_lr))
        st.update(force=True, resumed_from=self.step, held_out=list(self.held_out),
                  held_out_errors=list(self.held_out_errors), kept_blocks=kept, kept_source=self.kept_source,
                  calibration=self.calibration, epoch=self.epoch_progress(), checkpoints=self._checkpoint_list(),
                  cards=self.card_rows(), **self.balance_status())
        log.info("Resumed from %s: step %d of %d, epoch %d step %d of %d, %d layers keep their activations (%s)",
                 ckpt.name, self.step, self.total, self.pos[0], self.pos[1] + 1, len(self.plan(self.pos[0])), kept,
                 how)

    # ---- calibration (CUDA only)
    def capacity(self, pos: int = 0) -> int:
        """capacity_bytes on card `pos` now: free + this process's cache, at most the card and vram_limit_gb."""
        dev = self.cards[pos].device
        free, total = torch.cuda.mem_get_info(dev)
        return capacity_bytes(free, torch.cuda.memory_reserved(dev), total, self.cfg.memory.vram_limit_gb)

    def calibration_lengths(self) -> list[int]:
        """The sample lengths keep_blocks auto measures at, longest first; the smallest count over them is used.
        First the longest training sample (at most data.max_tokens): samples run one at a time, so measuring at
        max_tokens when every sample is shorter would keep fewer layers than fit (held-out passes have no backward and
        keep nothing). Then, when that one runs a tiled MLP, the longest sample of at most memory.tile_mlp tokens: it
        runs the MLP in one piece, and a kept layer then holds the MLP's own activations, which can be more than a
        somewhat longer, tiled sample holds. Without data (bench_lengths): data.max_tokens."""
        limit, tile = int(self.cfg.data.max_tokens), int(self.cfg.memory.tile_mlp or 0)
        lengths = [min(limit, len(s.input_ids)) for s in self.build.train] if self.build else []
        longest = max(lengths, default=limit)
        whole = max((n for n in lengths if n <= tile), default=0) if longest > tile else 0
        return [longest, whole] if whole else [longest]

    def calibration_reserve(self, pos: int) -> int:
        """Bytes left free on card `pos` when choosing its kept layers: CALIBRATION_RESERVE, more for a big LoRA. The
        synthetic passes run without what a real step holds besides, per fp32 LoRA parameter on the card: the
        gradients of the step's earlier samples, and AdamW's two states (not on a replica, which has no optimizer; not
        those a resume has restored already, which the measured peaks include)."""
        lora, dev = self.copy_on(pos).lora, self.cards[pos].device
        need = 0
        for p in lora.parameters() if lora is not None else ():
            if p.device == dev:
                trained = self.optimizer is not None and lora is self.lora
                states = 2 if trained and not self.optimizer.state.get(p) else 0
                need += 4 * p.numel() * (1 + states)
        return max(CALIBRATION_RESERVE, need + CALIBRATION_SLACK)

    def calibrate_kept(self) -> None:
        """keep_blocks auto: measure and choose the kept-layer count (module docstring, 3.) of every card, one card
        after the other (each against its own capacity; a split model: every card at once, _calibrate_split); 0 on
        the CPU."""
        cfg, st = self.cfg, self.status
        if cfg.memory.keep_blocks != "auto":
            return
        self.kept_source = "calibrated"
        if self.device.type != "cuda":
            self.calibration = {"kept": 0, "reason": "no calibration on the CPU"}
            for c in self.cards:
                self.set_card_kept(c.pos, 0)
                c.calibration = dict(self.calibration)
            st.update(force=True, kept_blocks=0, kept_source=self.kept_source, calibration=self.calibration,
                      cards=self.card_rows())
            return
        st.set_state("calibrating")
        if self.mode == "split":
            with torch.cuda.device(self.device):
                self._calibrate_split()
        else:
            for c in self.cards:
                with torch.cuda.device(c.device):
                    self._calibrate_card(c.pos)
        self.calibration = self.cards[0].calibration
        predicted = [c.calibration.get("predicted_peak_gb") for c in self.cards if c.calibration]
        predicted = [p for p in predicted if p is not None]
        st.update(force=True, kept_blocks=self.card_kept(0), kept_source=self.kept_source, calibration=self.calibration,
                  vram_predicted_peak_gb=max(predicted) if predicted else None, cards=self.card_rows())

    def _calibrate_card(self, pos: int) -> None:
        """calibrate_kept for card `pos` (CUDA): its copy measured at calibration_lengths, the count chosen against this
        card's capacity and verified on it."""
        from rulzllm.model import calibrate

        card = self.cards[pos]
        copy = self.copy_on(pos)
        card.verified = []

        def measure() -> tuple[int, dict]:
            plans = []
            for n in self.calibration_lengths():
                cal = calibrate(copy.model, n, state=copy.mem)
                free_cuda()
                plans.append(plan_kept_blocks(cal, self.capacity(pos), reserve=self.calibration_reserve(pos),
                                              verify=lambda k, n=n: self._verify_kept(k, pos, n),
                                              most=min((k for k, _ in plans), default=None)))
            return min(plans, key=lambda p: p[0])  # (a tie: the longest sample's figures)

        def cleanup() -> None:
            self._clear_grads()
            free_cuda()

        kept, figures = guarded_calibration(measure, cleanup)
        self._settle_card_calibration(pos, kept, figures)

    def _settle_card_calibration(self, pos: int, kept: int, figures: dict) -> None:
        cfg, card = self.cfg, self.cards[pos]
        kept = self.set_card_kept(pos, kept)
        figures["kept"] = kept
        if card.verified:
            figures["verified"] = list(card.verified)
        if cfg.memory.vram_limit_gb is not None:
            figures["vram_limit_gb"] = float(cfg.memory.vram_limit_gb)
        torch.cuda.reset_peak_memory_stats(card.device)  # a calibration's peak is not a training step's
        card.calibration = figures
        log.info("keep_blocks auto: %d of %d layers keep their activations at %d tokens%s (%s)", kept,
                 figures.get("candidates", 0),
                 figures.get("sample_len") or self.calibration_lengths()[0],
                 f" on {card.label()}" if len(self.cards) > 1 else "",
                 ", ".join(f"{k} {v}" for k, v in figures.items() if k not in ("kept", "candidates", "verified")))

    def _calibrate_split(self) -> None:
        """calibrate_kept for a split model (CUDA): every card measured at once (memory.calibrate_cards: 1 and 3 kept
        layers of each card's range, each card's own peak), each card's count chosen against its own capacity
        (plan_kept_blocks), the predictions above the measured three verified together (checkpointing
        .verify_kept_counts per card: a card that ran out steps down, the others keep their count). Out of memory
        while measuring keeps 0 on every card."""
        from rulzllm.common import checkpointing as ck
        from rulzllm.model.memory import calibrate_cards

        for c in self.cards:
            c.verified = []
        plans: dict[int, tuple[int, dict]] = {}

        def measure() -> tuple[int, dict]:
            for n in self.calibration_lengths():
                found: dict[int, tuple[int, dict]] = {}
                cals = calibrate_cards(self.model, n, self.devices, state=self.mem)
                free_cuda()
                notes = split_cut_notes(cals, [c.label() for c in self.cards])
                for c in self.cards:
                    found[c.pos] = plan_kept_blocks(cals[c.pos], self.capacity(c.pos),
                                                    reserve=self.calibration_reserve(c.pos),
                                                    most=plans[c.pos][0] if c.pos in plans else None)
                    if notes[c.pos]:  # cut short by the other card: say so (plan_kept_blocks would blame this card)
                        found[c.pos][1].update(reason=notes[c.pos], cut_at=cals[c.pos]["cut_at"])
                predicted = {p: k for p, (k, _) in found.items()}
                measured = {p: min(ck.MEASURED_KEPT, int(f.get("candidates") or 0)) for p, (_, f) in found.items()}
                if any(predicted[p] > measured[p] for p in predicted):
                    final = ck.verify_kept_counts(
                        predicted, measured,
                        lambda counts, searching, n=n: self._verify_split_round(counts, searching, n))
                    for p, k in final.items():
                        kept, figures = found[p]
                        if k != kept:
                            figures.update(kept=k, predicted_peak_gb=round(predicted_peak(cals[p], k) / GiB, 2))
                        found[p] = (k, figures)
                for p, plan in found.items():  # the smallest count over the lengths (a tie: the longest sample's)
                    if p not in plans or plan[0] < plans[p][0]:
                        plans[p] = plan
            return plans[0][0], plans[0][1]

        def cleanup() -> None:
            self._clear_grads()
            free_cuda()

        kept0, figures0 = guarded_calibration(measure, cleanup)
        if not plans or figures0.get("reason", "").startswith("out of memory while measuring"):
            plans = {c.pos: (0, dict(figures0)) for c in self.cards}  # (out of memory while measuring: 0 everywhere)
        for c in self.cards:
            kept, figures = plans[c.pos]
            figures["layers"] = c.layers
            self._settle_card_calibration(c.pos, kept, figures)

    def _verify_split_round(self, counts: dict[int, int], searching: list[int], n: int) -> dict[int, bool | None]:
        """One verify round of a split model: every card at its count (`counts`), two synthetic `n`-token steps back
        to back, each searching card judged by its own reserved peak, allocator retries and out-of-memory count
        against its capacity less the calibration reserve (as verify_fits does for one card). An out-of-memory error
        fails only a searching card that ran out (its allocator's count, else the card the message names); one on a
        card already settled, or on no known card, leaves the searching cards undetermined
        (rulzllm.multi.split.verify_round_outcomes)."""
        from rulzllm.model.memory import oom_count, synthetic_step
        from rulzllm.multi import split as msplit

        reserve = {c.pos: self.calibration_reserve(c.pos) for c in self.cards}
        for p, k in counts.items():
            self.set_card_kept(p, k)
        caps, before = {}, {}
        for c in self.cards:
            torch.cuda.synchronize(c.device)
        free_cuda()
        for c in self.cards:
            caps[c.pos] = self.capacity(c.pos)
            torch.cuda.reset_peak_memory_stats(c.device)
            before[c.pos] = (torch.cuda.memory_stats(c.device).get("num_alloc_retries", 0), oom_count(c.device))
        oom, text = False, ""
        try:
            synthetic_step(self.model, self.mem, n, seed=0)
            synthetic_step(self.model, self.mem, n, seed=1)
        except Exception as e:  # noqa: BLE001  (only out of memory is an answer here)
            if not is_oom(e):
                raise
            oom, text = True, _first_line(e)
        if self.mover is not None:
            self.mover.clear()
        stats = {}
        for c in self.cards:
            torch.cuda.synchronize(c.device)
            retries = torch.cuda.memory_stats(c.device).get("num_alloc_retries", 0) - before[c.pos][0]
            stats[c.pos] = (torch.cuda.max_memory_reserved(c.device), retries, caps[c.pos] - reserve[c.pos],
                            oom_count(c.device) - before[c.pos][1])
        self._clear_grads()
        free_cuda()
        ran_out = None
        if oom:
            ran_out = [p for p in stats if stats[p][3] > 0] or msplit.cards_named(
                text, [c.device.index for c in self.cards])
            if not any(p in ran_out for p in searching):
                log.info("keep_blocks auto: the verify round ran out of memory on %s, not on a card whose count is "
                         "being searched: their counts are tried again (%s)", ", ".join(
                             self.cards[p].label() for p in ran_out) or "a card not known", text)
        out = msplit.verify_round_outcomes(searching, stats, ran_out)
        for p in searching:
            peak, retries, budget, ooms = stats[p]
            self.cards[p].verified.append({"kept": int(counts[p]), "sample_len": int(n), "fits": out.get(p), "peak_reserved_gb":
                                           round(peak / GiB, 2), "capacity_gb": round(caps[p] / GiB, 2),
                                           "budget_gb": round(budget / GiB, 2), "oom": bool(ooms > 0),
                                           "alloc_retries": int(retries)})
            log.info("keep_blocks auto: verifying %d kept at %d tokens on %s: %s (peak reserved %.2f GiB, budget %.2f = capacity "
                     "%.2f less the %.2f reserve%s)", counts[p], n, self.cards[p].label(),
                     {True: "fits", False: "does not fit"}.get(out.get(p), "not known (the other card ran out)"),
                     peak / GiB, budget / GiB, caps[p] / GiB, reserve[p] / GiB,
                     ", out of memory" if ooms > 0 else "")
        return out

    def _verify_kept(self, k: int, pos: int, n: int) -> bool | None:
        """Two synthetic `n`-token steps back to back with `k` kept layers on card `pos`: passes with no
        out-of-memory error, no allocator retries and a reserved peak that leaves the calibration reserve plus
        checkpointing.verify_margin free (verify_fits)."""
        from rulzllm.model.memory import synthetic_step

        card = self.cards[pos]
        copy = self.copy_on(pos)
        dev, reserve = card.device, self.calibration_reserve(pos)
        self.set_card_kept(pos, k)
        torch.cuda.synchronize(dev)
        free_cuda()
        capacity = self.capacity(pos)  # (vram_limit_gb included)
        torch.cuda.reset_peak_memory_stats(dev)
        before = torch.cuda.memory_stats(dev)
        oom = False
        try:
            synthetic_step(copy.model, copy.mem, n, seed=0)
            synthetic_step(copy.model, copy.mem, n, seed=1)
        except Exception as e:  # noqa: BLE001  (only out of memory is an answer here)
            if not is_oom(e):
                raise
            oom = True
        # (out of the except block: its traceback no longer holds the failed pass's tensors)
        torch.cuda.synchronize(dev)
        if oom and copy.mem.block_swap is not None:
            copy.mem.block_swap.reset()  # prefetched copies of the aborted pass are stale
        after = torch.cuda.memory_stats(dev)
        retries = after.get("num_alloc_retries", 0) - before.get("num_alloc_retries", 0)
        peak = torch.cuda.max_memory_reserved(dev)
        self._clear_grads()
        free_cuda()
        ok = verify_fits(oom, retries, peak, capacity, reserve=reserve)
        card.verified.append({"kept": int(k), "sample_len": int(n), "fits": bool(ok), "peak_reserved_gb": round(peak / GiB, 2),
                              "capacity_gb": round(capacity / GiB, 2),
                              "budget_gb": round((capacity - reserve) / GiB, 2), "oom": oom,
                              "alloc_retries": int(retries)})
        log.info("keep_blocks auto: verifying %d kept at %d tokens%s: %s (peak reserved %.2f GiB, budget %.2f = capacity %.2f "
                 "less the %.2f reserve%s)", k, n, f" on {card.label()}" if len(self.cards) > 1 else "",
                 "fits" if ok else "does not fit", peak / GiB, (capacity - reserve) / GiB,
                 capacity / GiB, reserve / GiB, ", out of memory" if oom else "")
        return ok

    # ---- one step
    def _clear_grads(self) -> None:
        loras = [c.lora for c in self.copies] if self.copies else [self.lora]
        for lora in loras:
            if lora is not None:
                for p in lora.parameters():
                    p.grad = None

    def _reset_peaks(self) -> None:
        for c in self.cards:
            if c.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(c.device)

    def _card_peaks(self, pos: int) -> dict:
        dev = self.cards[pos].device
        if dev.type != "cuda":
            return {}
        return {"peak_allocated": int(torch.cuda.max_memory_allocated(dev)),
                "peak_reserved": int(torch.cuda.max_memory_reserved(dev))}

    def _oom_counts(self) -> list[int]:
        """Each card's allocator out-of-memory count (rulzllm.model.memory.oom_count; 0 off CUDA)."""
        from rulzllm.model.memory import oom_count

        return [oom_count(c.device) for c in self.cards]

    def _ran_out(self, e: BaseException, before: list[int]) -> list[int]:
        """The card position(s) an out-of-memory error `e` is charged to: one card: [0]; the error's own `cards`
        (CardsOutOfMemory); a split model: the cards whose allocator ran out since `before`, else the cards its text
        names (rulzllm.multi.split.out_of_memory_cards); [] when that cannot be told."""
        if len(self.cards) == 1:
            return [0]
        cards = getattr(e, "cards", None)
        if cards:
            return sorted(set(int(c) for c in cards))
        if self.mode != "split":
            return []
        from rulzllm.multi import split as msplit

        ordinals = [c.device.index if c.device.type == "cuda" else None for c in self.cards]
        return msplit.out_of_memory_cards(e, before, self._oom_counts(), ordinals)

    def _primary_oom(self, fn: Callable):
        """fn() on the main thread, where the primary's gradients and optimizer live (two copies: adding the replica's
        gradients, the clip): out of memory there is the primary's, CardsOutOfMemory([0]) (raised outside the except
        block, the gradients cleared)."""
        what = None
        try:
            return fn()
        except Exception as e:  # noqa: BLE001  (out of memory is the primary's; the rest raised)
            if not is_oom(e):
                raise
            what = _first_line(e)
        self._clear_grads()
        raise CardsOutOfMemory([0], f"{self.cards[0].label()}: {what}")

    def train_step(self, samples) -> StepResult:
        """One optimizer step on `samples` (see accumulate): forward/backward, clip, AdamW, schedule, zero grads. Two
        copies: _train_step_copies. A split model runs here too (one copy over two cards: the DeviceMover moves the
        tensors); each card's peaks go into StepResult.cards, the fullest card's into the top-level peaks."""
        if len(self.copies) > 1:
            return self._train_step_copies(samples)
        cfg, dev = self.cfg, self.device
        cuda = dev.type == "cuda"
        if cuda:
            self._reset_peaks()
        t0 = time.perf_counter()
        total, n = accumulate(self.model, self.info, samples, dev)
        params = self.lora.parameters()
        max_norm = float(cfg.train.max_grad_norm or 0)
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm if max_norm > 0 else float("inf"))  # (any cards)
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
        if len(self.cards) > 1:  # split: every card ran every sample (its layers of it), one after the other
            res.cards = [{"samples": len(samples), "tokens": res.tokens, "seconds": res.seconds, "predicted": None,
                          "waited": None, "alone": False, **self._card_peaks(c.pos)} for c in self.cards]
        if cuda:
            peaks = [self._card_peaks(c.pos) for c in self.cards]
            res.peak_allocated = max(p["peak_allocated"] for p in peaks)
            res.peak_reserved = max(p["peak_reserved"] for p in peaks)
        return res

    # ---- one step on two copies
    def _card_pass(self, pos: int, samples, n_step: int) -> dict:
        """Card `pos`'s share of a step, in its worker thread: accumulate on its copy with the step-wide N. Its seconds
        run from its first sample's start to its last sample's end (CUDA: synchronized on its card)."""
        dev = self.cards[pos].device
        cuda = dev.type == "cuda"
        if cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        total, _ = accumulate(self.copy_on(pos).model, self.info, samples, dev, n_step=n_step)
        total = float(total)
        if cuda:
            torch.cuda.synchronize(dev)
        return {"total": total, "seconds": time.perf_counter() - t0}

    def _raise_failed(self, outcomes: list) -> None:
        """After every card's job of a pass is done: nothing failed, or every copy's gradients go and the error
        surfaces: another error as it is, out of memory as CardsOutOfMemory (the cards that ran out)."""
        oom = [o for o in outcomes if o.oom is not None]
        errors = [o.error for o in outcomes if o.error is not None]
        if not oom and not errors:
            return
        self._clear_grads()
        if errors:
            raise errors[0]
        raise CardsOutOfMemory([o.card for o in oom], "; ".join(f"{self.cards[o.card].label()}: {o.oom}"
                                                                for o in oom))

    def backward_copies(self, samples) -> tuple[float, int, list[dict]]:
        """Forward and backward of one step's samples on the copies (M0 contract section 3): N over every sample,
        counted before any forward; the samples shared by the balancer (Balancer.assign, on its speeds; a card may
        get none); each card runs its share with the step-wide N in its worker thread (CardPool, the serial-pass rule);
        once both are done the replica's gradients are ADDED onto the primary's (out of memory there: the
        primary's). Returns (sum of every card's summed losses, N, a row per card: samples, tokens, seconds,
        predicted, waited, alone). A card's wait is the pass's wall time less its own seconds: with a pass run alone
        by the serial-pass rule, the whole of the other card's pass."""
        n_step = sum(int(s.n_trained) for s in samples)
        lengths = [len(s.input_ids) for s in samples]
        shares, probed = self.balancer.assign(lengths)
        snap = ckptio.rng_state() if probed else None
        tile = int(self.cfg.memory.tile_mlp or 0)
        jobs = []
        for pos, idx in enumerate(shares):
            mine = [samples[i] for i in idx]
            if mine:
                jobs.append(tcopies.CardJob(pos, functools.partial(self._card_pass, pos, mine, n_step),
                                            tcopies.samples_keys(mine, tile, fine=bool(self.fine_shapes))))
        outcomes = self.pool.run("grad", jobs)
        wall = self.pool.last_wall
        oom = [o.card for o in outcomes if o.oom is not None]
        if oom and set(oom) <= set(probed) and all(o.error is None for o in outcomes):
            # only a card that the balancer was timing again (no sample was due to it) ran out: that must cost the run
            # neither its kept layers nor its life, so the pass runs again without it
            log.warning("Out of GPU memory on %s while its speed was measured again: the step goes on without it",
                        ", ".join(self.cards[p].label() for p in oom))
            for p in oom:
                self.balancer.give_up(p, wait=tcopies.PROBE_WAIT_MAX)
            self._free_after_oom()
            ckptio.set_rng_state(snap)
            return self.backward_copies(samples)
        self._raise_failed(outcomes)
        self._primary_oom(lambda: tcopies.reduce_grads_sum(self.lora, [c.lora for c in self.copies[1:]]))
        got = {o.card: o for o in outcomes}
        tokens = [sum(lengths[i] for i in idx) for idx in shares]
        predicted = self.balancer.predict(tokens)
        rows = []
        for pos, idx in enumerate(shares):
            o = got.get(pos)
            rows.append({"samples": len(idx), "tokens": tokens[pos], "seconds": o.result["seconds"] if o else 0.0,
                         "predicted": predicted[pos] if idx else None, "alone": bool(o is not None and o.alone)})
        wall = max(wall, max(r["seconds"] for r in rows))
        for r in rows:
            r["waited"] = max(0.0, wall - r["seconds"])
        return sum(o.result["total"] for o in outcomes), n_step, rows

    def _train_step_copies(self, samples) -> StepResult:
        """train_step on two copies: backward_copies (the gradient of the whole step on the primary), then clip,
        AdamW and the schedule on the primary, and its new factors copied to the replica. Out of memory on the main
        thread before AdamW (adding the gradients, the clip) is the primary's."""
        cfg = self.cfg
        cuda = self.device.type == "cuda"
        if cuda:
            self._reset_peaks()
        t0 = time.perf_counter()
        total, n, rows = self.backward_copies(samples)
        params = self.lora.parameters()
        max_norm = float(cfg.train.max_grad_norm or 0)
        norm = self._primary_oom(lambda: torch.nn.utils.clip_grad_norm_(params, max_norm if max_norm > 0
                                                                        else float("inf")))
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
        self._sync_replicas()
        self.applying = False
        self.optimizer.zero_grad(set_to_none=True)
        res = StepResult(loss=loss, n_trained=n, tokens=sum(len(s.input_ids) for s in samples),
                         seconds=time.perf_counter() - t0, lr=lr, grad_norm=grad_norm, cards=rows)
        if cuda:
            for c, row in zip(self.cards, rows):
                row["peak_allocated"] = int(torch.cuda.max_memory_allocated(c.device))
                row["peak_reserved"] = int(torch.cuda.max_memory_reserved(c.device))
            res.peak_allocated = max(r["peak_allocated"] for r in rows)
            res.peak_reserved = max(r["peak_reserved"] for r in rows)
        return res

    def _free_after_oom(self) -> None:
        for c in self.cards:
            if c.device.type == "cuda":
                torch.cuda.synchronize(c.device)  # activation offload's side-stream copies of the aborted step end
        if self.mover is not None:
            self.mover.clear()  # the aborted forward's moved tensors go, the primary is the current device again
        self._clear_grads()
        mems = [c.mem for c in self.copies] if self.copies else [self.mem]
        for mem in mems:
            if mem is not None:
                if mem.block_swap is not None:
                    mem.block_swap.reset()
                if mem.offload is not None:
                    mem.offload.take_bytes()
        free_cuda()

    def _shrink_after_oom(self, known: list[int]) -> tuple[list[int], list[int]]:
        """After an out-of-memory error charged to the cards `known`: (the cards whose kept layers were halved, the
        cards stuck with none to give up). Known cards: each halves; one of them with none kept is stuck (the run
        stops even when another card still keeps some: that would not help it). Not known ([], a split model whose
        allocator did not say): every card that still keeps some halves; stuck only when none does."""
        if known:
            stuck = [p for p in known if self.card_kept(p) <= 0]
            if stuck:
                return [], stuck
            for p in known:
                self.shrink_card(p)
            return list(known), []
        have = [c.pos for c in self.cards if self.card_kept(c.pos) > 0]
        if not have:
            return [], [c.pos for c in self.cards]
        for p in have:
            self.shrink_card(p)
        return have, []

    def _kept_text(self, cards: list[int]) -> str:
        if len(self.cards) == 1:
            return f"{self.card_kept(0)} layers keeping their activations"
        return ", ".join(f"{self.card_kept(p)} layers keeping their activations on {self.cards[p].label()}"
                         for p in cards)

    def step_with_retry(self, samples) -> StepResult:
        """train_step; out of GPU memory: free, shrink the kept layers and run the same step again from its start
        (nothing was applied: the optimizer runs only after every backward). With nothing left to shrink: save the
        last completed step and raise OutOfMemoryStop with advice. Out of memory inside the optimizer's update itself
        (AdamW allocates its state in the first step) is not redone and not saved: the factors may be partly
        updated, so the last checkpoint stands.

        Every random generator's state is taken before the first attempt and put back before a retry, so the retry
        draws what the first attempt drew (dropout masks: the step is the same step); the checkpoint saved when
        nothing is left to shrink records that state, the one the last completed step left.

        Two cards: the error is charged to the card(s) that ran out (_ran_out: two copies' threads name them, the main
        thread's work before AdamW is the primary's; a split model asks each card's allocator) and those halve their
        kept layers (_shrink_after_oom). Two copies: both cards' threads are done before the error surfaces and both
        copies' gradients go. A card that ran out with none kept stops the run, even when the other card still keeps
        some; when the card is not known every card that keeps some gives up half."""
        snap = ckptio.rng_state()
        retried = False
        while True:
            what = None
            known: list[int] = []
            self.applying = False
            before = self._oom_counts()
            try:
                res = self.train_step(samples)
                res.retried = retried
                return res
            except Exception as e:  # noqa: BLE001  (out of memory, in either form, is handled; the rest raised)
                if not is_oom(e):
                    raise
                what = _first_line(e)
                known = self._ran_out(e, before)
                if self.applying:
                    raise OutOfMemoryStop(f"Out of GPU memory in step {self.step + 1} while AdamW applied the update "
                                          f"({what}): the LoRA in memory is partly updated, so nothing was saved; the "
                                          f"last checkpoint stands. {advice(self.mode)}") from None
            # out of the except block: the traceback no longer pins the failed step's tensors
            self._free_after_oom()
            ckptio.set_rng_state(snap)  # as before the failed attempt
            shrunk, stuck = self._shrink_after_oom(known)
            if shrunk:
                log.warning("Out of GPU memory in step %d (%s): running it again with %s", self.step + 1, what,
                            self._kept_text(shrunk))
                self.status.update(force=True, kept_blocks=self.card_kept(0), cards=self.card_rows())
                retried = True
                continue
            if len(self.cards) > 1:
                what = f"{what}; {', '.join(self.cards[p].label() for p in stuck)} has no kept layer left to give up"
            # the checkpoint of the last completed step says the run stopped out of memory: a resume with keep_blocks
            # auto measures again instead of reusing a kept count that no longer fits (resume_kept)
            self.oom_stop = True
            saved = self.save(rng=snap) if self.step > 0 else None
            where = f" Saved the last completed step as {saved.name}." if saved is not None else ""
            err = OutOfMemoryStop(f"Out of GPU memory in step {self.step + 1} with every layer already checkpointed "
                                  f"({what}).{where} {advice(self.mode)}")
            err.cards = stuck
            raise err

    def _free_after_eval_oom(self) -> None:
        """What an evaluation pass that ran out of memory leaves to clean up: its own tensors and the allocator's cache
        (and a split model's moved tensors, the DeviceMover's per-forward cache). Never the training's state: the LoRA's
        gradients, the optimizer, block swap and activation offload are not touched (the model's mode and the LoRA's
        scale are put back by the evaluation's own context managers)."""
        if self.mover is not None:
            self.mover.clear()
        free_cuda()

    def _optimizer_standins(self, params) -> list[torch.Tensor]:
        """AdamW's state as it is from step 2 on, for the fit check: two fp32 zero tensors per LoRA factor (the size
        of exp_avg / exp_avg_sq), each on its factor's card."""
        return [torch.zeros(p.shape, dtype=torch.float32, device=p.device) for p in params for _ in "mv"]

    def fit_step(self, sample) -> dict:
        """The fit check's step (fit_check): forward + backward of `sample` alone, with AdamW's state held as it is
        from step 2 on (_optimizer_standins), no optimizer step, the gradients and stand-ins dropped afterwards. Out
        of GPU memory: the kept layers shrink (_shrink_after_oom: a split model's card that ran out, or every card
        that keeps some when that is not known) and the pass runs again, as a training step's retry does; with
        nothing left to shrink OutOfMemoryStop is raised (`cards`). Returns {seconds, tokens, n_trained, loss,
        shrinks, optimizer_state_bytes, peak_allocated, peak_reserved, capacity} (the last three CUDA only, else None:
        the fullest card's peaks and the smallest capacity), plus a split model's `cards`: per card {seconds,
        peak_allocated, peak_reserved, capacity}. Two copies: _fit_step_copies."""
        if len(self.copies) > 1:
            return self._fit_step_copies(sample)
        dev = self.device
        cuda = dev.type == "cuda"
        params = self.lora.parameters()
        state_bytes = 2 * sum(p.numel() * 4 for p in params)
        shrinks = 0
        while True:
            what = None
            known: list[int] = []
            standin = None
            before = self._oom_counts()
            try:
                standin = self._optimizer_standins(params)
                capacity: list[int | None] = [None] * len(self.cards)
                if cuda:
                    for c in self.cards:
                        torch.cuda.synchronize(c.device)
                        capacity[c.pos] = self.capacity(c.pos)
                    self._reset_peaks()
                t0 = time.perf_counter()
                total, n = accumulate(self.model, self.info, [sample], dev)
                if cuda:
                    for c in self.cards:
                        torch.cuda.synchronize(c.device)
                seconds = time.perf_counter() - t0
                rows = [{"seconds": seconds, "peak_allocated": None, "peak_reserved": None, "capacity": capacity[c.pos],
                         **self._card_peaks(c.pos)} for c in self.cards]
                out = {"seconds": seconds, "tokens": len(sample.input_ids), "n_trained": n,
                       "loss": float(total) / max(n, 1), "shrinks": shrinks, "optimizer_state_bytes": state_bytes,
                       "peak_allocated": None, "peak_reserved": None, "capacity": None}
                if cuda:
                    out.update(peak_allocated=max(r["peak_allocated"] for r in rows),
                               peak_reserved=max(r["peak_reserved"] for r in rows),
                               capacity=min(r["capacity"] for r in rows))
                if len(self.cards) > 1:
                    out["cards"] = rows
                return out
            except Exception as e:  # noqa: BLE001  (out of memory, in either form, is handled; the rest raised)
                if not is_oom(e):
                    raise
                what = _first_line(e)
                known = self._ran_out(e, before)
            finally:
                standin = None  # noqa: F841
                self._clear_grads()
            # out of the except block: the traceback no longer pins the failed pass's tensors
            self._free_after_oom()
            shrunk, stuck = self._shrink_after_oom(known)
            if shrunk:
                shrinks += 1
                log.warning("Fit check: out of GPU memory (%s): running the pass again with %s", what,
                            self._kept_text(shrunk))
                continue
            which = f" on {', '.join(self.cards[p].label() for p in stuck)}" if len(self.cards) > 1 else ""
            err = OutOfMemoryStop(f"Out of GPU memory in the forward and backward of the longest sample with every "
                                  f"layer already checkpointed{which} ({what}). {advice(self.mode)}")
            err.cards = stuck
            raise err

    def _fit_pass(self, pos: int, sample) -> dict:
        """Card `pos`'s fit-check pass, in its worker thread: forward + backward of `sample` on its copy, timed and
        with its card's peaks (CUDA)."""
        dev = self.cards[pos].device
        cuda = dev.type == "cuda"
        if cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        total, n = accumulate(self.copy_on(pos).model, self.info, [sample], dev)
        total = float(total)
        if cuda:
            torch.cuda.synchronize(dev)
        out = {"seconds": time.perf_counter() - t0, "total": total, "n": n, "peak_allocated": None,
               "peak_reserved": None}
        if cuda:
            out.update(peak_allocated=int(torch.cuda.max_memory_allocated(dev)),
                       peak_reserved=int(torch.cuda.max_memory_reserved(dev)))
        return out

    def _fit_step_copies(self, sample) -> dict:
        """fit_step with two copies: the longest sample's forward + backward on every card at once, as training runs
        them (pinned RAM and PCIe shared), with AdamW's stand-ins on the primary (the replica holds no optimizer
        state). When a card's pass had to run alone (its kernels compiled: the serial-pass rule), the pass runs once
        more with the cards together and that one is measured. Out of memory on a card: its kept layers shrink and the
        pass runs again; a card that ran out with none kept raises OutOfMemoryStop (`cards`). Out of memory while
        allocating AdamW's stand-ins is the primary's (they live there). Returns fit_step's fields (the fullest card's
        peaks, the slowest card's seconds, the smallest capacity) plus `cards`: per card {seconds, peak_allocated,
        peak_reserved, capacity}."""
        cuda = self.device.type == "cuda"
        params = self.lora.parameters()
        state_bytes = 2 * sum(p.numel() * 4 for p in params)
        keys = tcopies.samples_keys([sample], int(self.cfg.memory.tile_mlp or 0), fine=bool(self.fine_shapes))
        shrinks, warmed = 0, False
        while True:
            ran_out: list[int] = []
            what = ""
            standin = None
            if warmed:
                free_cuda()  # the measured pass starts from an emptied cache, as the one-card check's does
            try:
                try:
                    standin = self._optimizer_standins(params)
                except Exception as e:  # noqa: BLE001  (out of memory here is the primary's; the rest raised)
                    if not is_oom(e):
                        raise
                    ran_out, what = [0], f"{self.cards[0].label()}: {_first_line(e)}"
                if not ran_out:
                    got = self._fit_copies_pass(sample, keys, shrinks, state_bytes, warmed, cuda)
                    if got == "warmed":
                        warmed = True
                        continue
                    if isinstance(got, dict):
                        return got
                    ran_out, what = got
            finally:
                standin = None  # noqa: F841
                self._clear_grads()
            self._free_after_oom()
            shrunk, stuck = self._shrink_after_oom(ran_out)
            if stuck:
                which = ", ".join(self.cards[p].label() for p in stuck)
                err = OutOfMemoryStop(f"Out of GPU memory in the forward and backward of the longest sample with "
                                      f"every layer already checkpointed on {which} ({what}). {advice(self.mode)}")
                err.cards = stuck
                raise err
            shrinks += 1
            log.warning("Fit check: out of GPU memory (%s): running the pass again with %s", what,
                        self._kept_text(shrunk))

    def _fit_copies_pass(self, sample, keys, shrinks: int, state_bytes: int, warmed: bool, cuda: bool):
        """One try of _fit_step_copies: its result (a dict), "warmed" (a card's pass ran alone, compiling: measure
        again together), or (the cards that ran out, the text)."""
        capacity: list[int | None] = [None] * len(self.cards)
        if cuda:
            for c in self.cards:
                torch.cuda.synchronize(c.device)
                capacity[c.pos] = self.capacity(c.pos)
                torch.cuda.reset_peak_memory_stats(c.device)
        jobs = [tcopies.CardJob(c.pos, functools.partial(self._fit_pass, c.pos, sample), keys) for c in self.cards]
        outcomes = self.pool.run("grad", jobs)
        errors = [o.error for o in outcomes if o.error is not None]
        if errors:
            raise errors[0]
        ran_out = [o.card for o in outcomes if o.oom is not None]
        what = "; ".join(f"{self.cards[o.card].label()}: {o.oom}" for o in outcomes if o.oom is not None)
        if ran_out:
            return ran_out, what
        if any(o.alone for o in outcomes) and not warmed:
            log.info("Fit check: the kernels compiled on the way; measuring a second pass with the cards together")
            return "warmed"
        rows = [{"seconds": o.result["seconds"], "peak_allocated": o.result["peak_allocated"],
                 "peak_reserved": o.result["peak_reserved"], "capacity": capacity[o.card]}
                for o in sorted(outcomes, key=lambda o: o.card)]
        first = outcomes[0].result
        peaks = [r["peak_allocated"] for r in rows if r["peak_allocated"] is not None]
        rpeaks = [r["peak_reserved"] for r in rows if r["peak_reserved"] is not None]
        caps = [r["capacity"] for r in rows if r["capacity"] is not None]
        return {"seconds": max(r["seconds"] for r in rows), "tokens": len(sample.input_ids),
                "n_trained": first["n"], "loss": first["total"] / max(first["n"], 1), "shrinks": shrinks,
                "optimizer_state_bytes": state_bytes, "peak_allocated": max(peaks) if peaks else None,
                "peak_reserved": max(rpeaks) if rpeaks else None, "capacity": min(caps) if caps else None,
                "cards": rows}

    # ---- held-out loss
    @torch.no_grad()
    def evaluate(self) -> float | None:
        """Held-out loss: the sum of loss_sum over every held-out sample / their trained tokens; None without any.
        Two copies: the samples shared over the cards by assign_by_tokens with the balancer's speeds, each card's
        sums in its worker thread (no grad), added. Out of GPU memory (either form, on any card) skips this
        measurement: recorded in status.json `held_out_errors` ([step, "out of memory"]) and the run's result, the
        memory freed as after a failed step; training goes on."""
        from rulzllm.model import hidden_states, loss_sum

        held = self.build.held_out
        if not held:
            return None
        st = self.status
        st.set_state("evaluating")
        total, n, t0 = 0.0, 0, time.perf_counter()
        failed = None
        if len(self.copies) > 1:
            total, n, failed = self._held_out_copies(held)
        else:
            self.model.eval()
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

    def check_start_loss(self) -> None:
        """A continued run, after the held-out loss at step 0: a warning when it is not the one the earlier run measured
        at that checkpoint, on the same texts. Then the adapter was not loaded as it was, or the model runs in another
        way. It never stops the run."""
        came = self.status.data.get("start") or {}
        then, now = came.get("held_out"), dict(self.held_out).get(0)
        if not came.get("same_held_out") or then is None or now is None:
            return
        if abs(now - then) <= START_LOSS_TOLERANCE * abs(then):
            log.info("The held-out loss at step 0 (%.4f) is the one %s had (%.4f)", now, self.start.label(), then)
        else:
            log.warning("The held-out loss at step 0 is %.4f, but %s had %.4f on the same data. The adapter may not "
                        "have been loaded as it was: compare the settings of the two runs", now, self.start.label(),
                        then)

    def _held_out_pass(self, pos: int, samples) -> tuple[float, int]:
        """Card `pos`'s held-out sums (in its worker thread, no grad): (sum of loss_sum, trained tokens)."""
        from rulzllm.model import hidden_states, loss_sum

        model, dev = self.copy_on(pos).model, self.cards[pos].device
        total, n = 0.0, 0
        for s in samples:
            ids = torch.tensor([s.input_ids], dtype=torch.long, device=dev)
            labels = torch.tensor([s.labels], dtype=torch.long, device=dev)
            part, k = loss_sum(model, self.info, hidden_states(model, ids, None), labels)
            total += float(part)
            n += k
        return total, n

    def _held_out_copies(self, held) -> tuple[float, int, str | None]:
        """evaluate()'s sums over the copies: (total, trained tokens, the out-of-memory text or None). Another error
        is raised once every card is done."""
        lengths = [len(s.input_ids) for s in held]
        shares = tcopies.assign_by_tokens(lengths, self.balancer.speeds())
        tile = int(self.cfg.memory.tile_mlp or 0)
        jobs = []
        for pos, idx in enumerate(shares):
            mine = [held[i] for i in idx]
            if mine:
                jobs.append(tcopies.CardJob(pos, functools.partial(self._held_out_pass, pos, mine),
                                            tcopies.samples_keys(mine, tile, fine=bool(self.fine_shapes))))
        for c in self.copies:
            c.model.eval()
        try:
            outcomes = self.pool.run("nograd", jobs)
        finally:
            for c in self.copies:
                c.model.train()
        errors = [o.error for o in outcomes if o.error is not None]
        if errors:
            raise errors[0]
        oom = [f"{self.cards[o.card].label()}: {o.oom}" for o in outcomes if o.oom is not None]
        if oom:
            return 0.0, 0, "; ".join(oom)[:200]
        return sum(o.result[0] for o in outcomes), sum(o.result[1] for o in outcomes), None

    # ---- evaluation beyond the held-out loss (M4: probes, preference accuracy, the helper)
    def setup_eval(self) -> None:
        """After the model is loaded (and a resume's checkpoint restored): in one-card, Two copies and Split runs an
        Evaluator over the primary model (the replica idles meanwhile; a split model answers through its DeviceMover);
        in Train + helper the helper process on the second card. Nothing is done when eval.probes and eval.pairs are
        empty (Train + helper then says the second card idles). The status fields are rebuilt from the files on disk
        (a resume continues the charts)."""
        cfg = self.cfg
        if not (cfg.eval.probes or cfg.eval.pairs):
            if self.mode == "train_helper":
                log.warning("gpus.mode train_helper with eval.probes and eval.pairs empty: there is nothing for the "
                            "helper to do, so none is started and the second card idles")
            return
        # Everything from here on is isolated: the files were checked before the job dir was touched; whatever else is
        # wrong with the evaluation (a probes file without a usable probe, a folder that cannot be made, a helper that
        # cannot be started) is logged, recorded in eval_errors, and the run trains on
        try:
            if self.mode == "train_helper":
                self.start_helper()
            else:
                ev = evals.Evaluator(
                    cfg, self.job, model=self.model, info=self.info, lora=self.lora, tokenizer=self.tokenizer,
                    device=self.device, max_tokens=int(cfg.data.max_tokens), on_oom=self._free_after_eval_oom,
                    build=self.build)
                for note in ev.prepare():
                    log.info("Evaluation: %s", note)
                self.eval_errors.extend(ev.errors)
                self.evaluator = ev
            self.sync_eval_status(force=True)
        except Exception as e:  # noqa: BLE001  (evaluation must never end a run)
            log.error("Evaluation setup failed: %s: %s; the run goes on without it", type(e).__name__, e,
                      exc_info=True)
            self.eval_errors.append(f"evaluation setup: {type(e).__name__}: {e}"[:300])
            self.evaluator = None
            if self.helper is not None:
                self.helper.stop_now()
                self.helper = None
            self.sync_eval_status(force=True)

    def start_helper(self) -> None:
        """Train + helper: start `python -m rulzllm.helper` on the second card (it loads the same prepared base the
        training card just loaded, so the two never quantize at once). A helper that cannot be started is logged and
        recorded; the run goes on without it."""
        from . import helper as helper_mod

        cfg = self.cfg
        hub = self.source is not None and getattr(self.source, "is_hub", False)
        try:
            write_config_copy(cfg, self.job)  # the helper reads the run's own copy
            self.helper = helper_mod.HelperProcess(
                self.job, str(self.helper_device), dtype=str(self.dtype).replace("torch.", ""), min_dim=self.min_dim,
                revision=getattr(self.model_cfg, "revision", None) if hub else None)
            self.helper.start()
        except Exception as e:  # noqa: BLE001  (a config copy that cannot be written, a process that cannot start)
            log.error("The evaluation helper could not be started (%s: %s); the run goes on without it",
                      type(e).__name__, e)
            self.eval_errors.append(f"the helper could not be started: {type(e).__name__}: {e}"[:300])
            self.helper = None
            return
        if int(cfg.eval.pairs_every or 0) > 0:
            log.info("Train + helper: eval.pairs_every is ignored, the helper scores the pairs at every checkpoint")

    def sync_eval_status(self, *, force: bool = False) -> None:
        """status.json's evaluation fields from the files on disk (rulzllm.evals.scan: `probes`, `preference`,
        `preference_per_token`), `preference_info` / `probe_info` (what the pairs and probes were), `helper` (Train +
        helper: helper.json and the process), `eval_seconds` (the time the run paused for evaluation) and
        `eval_errors`. Nothing is added to a run that evaluates nothing (and has no evaluation error to show)."""
        if self.evaluator is None and self.helper is None:
            if self.eval_errors:  # an evaluation that could not be set up: the reason still reaches the status
                self.status.update(force=force, eval_seconds=0.0, eval_errors=list(self.eval_errors[-20:]))
            return
        fields = evals.scan(self.job)
        if self.evaluator is not None:
            fields.update({k: v for k, v in self.evaluator.status_fields().items() if k in ("preference_info",
                                                                                            "probe_info")})
        if self.helper is not None:
            info = self.helper.info()
            fields["helper"] = info
            if info.get("preference_info"):
                fields["preference_info"] = info["preference_info"]
            if info.get("probe_info"):
                fields["probe_info"] = info["probe_info"]
        fields.update(eval_seconds=round(self.eval_seconds, 1), eval_errors=list(self.eval_errors[-20:]))
        self.status.update(force=force, **fields)

    def run_eval(self, what: str, fn: Callable) -> None:
        """fn() (probes and / or pairs on the model in memory) with the run paused: state `evaluating`, the time logged
        and counted (`eval_seconds`), the allocator's cache given back afterwards. Evaluation never changes training
        (the model's mode, the LoRA's scale and every random generator are put back by what fn runs), and a failure of
        it is logged and recorded, never raised: the run goes on."""
        st = self.status
        prior = st.data.get("state") or "training"
        st.set_state("evaluating")
        t0 = time.perf_counter()
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (an evaluation bug must not end a long run; the traceback is in the log)
            log.error("Evaluation (%s) failed: %s: %s", what, type(e).__name__, e, exc_info=True)
            self.eval_errors.append(f"{what}: {type(e).__name__}: {e}"[:300])
        finally:
            dt = time.perf_counter() - t0
            self.eval_seconds += dt
            free_cuda()
        log.info("Evaluation (%s): the run paused %.1f s", what, dt)
        st.set_state(prior if prior in ("training", "calibrating", "loading", "preparing") else "training")
        self.sync_eval_status(force=True)

    def eval_base(self) -> None:
        """Before step 1: the answers and pair scores of what the run starts from (the base model, the LoRA switched
        off, or an earlier run's adapter), unless the files are there already (a resume). Not in Train + helper: the
        helper does it on its own card."""
        ev = self.evaluator
        if ev is None:
            return
        if (ev.has_probes and not ev.probes_done(0)) or (ev.has_pairs and not ev.preference_done(0)):
            what = keepio.zero_name(self.status.data)
            self.phase = f"evaluating {what}"
            with self._start_lora() as there:
                if there:
                    self.run_eval(what.removeprefix("the "), lambda: (ev.run_probes(0), ev.run_preference(0)))

    @contextlib.contextmanager
    def _start_lora(self):
        """The primary's LoRA as it is before step 1 while the block runs. That is how it stands, except on a resume of
        a run that continues from an earlier one: then the adapter in `start/` takes its place, and the trained factors
        come back after, bit for bit. False when that adapter cannot be read any more: step 0 is then left out."""
        if self.start is None or self.resumed_from is None:
            yield True
            return
        trained, there = self.lora.raw_state(), True
        try:
            try:
                starting.apply(self.start, self.lora)
            except starting.StartRefused as e:
                there = False
                self.eval_errors.append(f"step 0 is not evaluated: {e}"[:300])
                log.warning("%s", self.eval_errors[-1])
                self.sync_eval_status(force=True)
            yield there
        finally:
            self.lora.load_raw(trained)

    def step_events(self) -> tuple[bool, bool, bool]:
        """What the step just done is due: (it is the last one, a held-out loss, a checkpoint)."""
        eval_every, save_every = int(self.cfg.train.eval_every or 0), int(self.cfg.train.save_every or 0)
        final = self.step >= self.total
        return (final, bool(final or (eval_every and self.step % eval_every == 0)),
                bool(final or (save_every and self.step % save_every == 0)))

    def eval_resumed(self) -> None:
        """On a resume: the probes and pairs the checkpoint's step was due and does not have, because the run was
        ended (killed, aborted) during them. Not those of a checkpoint a STOP saved off the grid: a STOP does not wait
        for probes."""
        final, held_event, saved = self.step_events()
        if self.evaluator is not None:  # (Train + helper: the helper catches up by itself)
            self.phase = f"evaluating step {self.step}"
            self.eval_after_step(final=final, held_event=held_event, saved=saved)

    def eval_after_step(self, *, final: bool, held_event: bool, saved: bool) -> None:
        """After a step (and its held-out loss and checkpoint). Train + helper: look at the helper (a crash is logged
        and recorded; the run goes on) and mirror its files into status.json. Otherwise, on the card between steps:
        the probes when a checkpoint was saved and eval.probe_every says so (probes_due), the preference pairs every
        eval.pairs_every steps, or with the held-out loss when that is 0, and at the end."""
        if self.helper is not None:
            note = self.helper.crashed()
            if note:
                log.warning("%s", note)
                self.eval_errors.append(note[:300])
            self.sync_eval_status()
            return
        ev = self.evaluator
        if ev is None:
            return
        every = int(self.cfg.eval.pairs_every or 0)
        pairs_now = ev.has_pairs and (final or (held_event if every == 0 else self.step % every == 0))
        probes_now = ev.has_probes and saved and evals.probes.probes_due(
            self.step, save_every=int(self.cfg.train.save_every or 0), probe_every=int(self.cfg.eval.probe_every),
            total=self.total)
        # a step evaluated before (a resume) is not done again
        pairs_now = pairs_now and not ev.preference_done(self.step)
        probes_now = probes_now and not ev.probes_done(self.step)
        if not (pairs_now or probes_now):
            return
        step = self.step

        def work():
            if probes_now:
                ev.run_probes(step)
            if pairs_now:
                ev.run_preference(step)

        self.run_eval(f"step {step}", work)

    def drain_helper(self) -> None:
        """The training ended: ask the helper to finish the checkpoint under way and the newest one, then exit."""
        if self.helper is not None:
            self.helper.request_stop("drain")

    def finish_helper(self) -> None:
        """After the export: wait (HELPER_FINISH_SECONDS at most, mirroring its progress into status.json) for the
        helper to finish; one that is still working then is terminated. Records how it ended (`helper.result`)."""
        h = self.helper
        if h is None:
            return
        deadline = time.monotonic() + h.finish_seconds
        if h.running():
            log.info("Waiting for the evaluation helper to finish the last checkpoint (at most %.0f s)",
                     h.finish_seconds)
        while h.running() and time.monotonic() < deadline:
            time.sleep(1.0)
            self.sync_eval_status()
        result = h.finish(seconds=max(0.0, deadline - time.monotonic()))
        log.info("The evaluation helper ended: %s", result)
        if result == "timeout":
            self.eval_errors.append("the helper was still working when the wait ended and was terminated")
        elif result == "crashed":
            self.eval_errors.append("the helper ended with an error (see helper.log)")
        self.sync_eval_status(force=True)

    # ---- the best step and early stop
    def new_best(self) -> bool:
        """Whether the held-out loss just measured beats every measured checkpoint on disk (or there is none), so this
        step is worth a checkpoint."""
        now = keepio.best_of(self.held_out, [self.step])
        if now is None:  # not a number
            return False
        best = keepio.best_of(self.held_out, [s for s in ckptio.list_steps(self.job) if s != self.step])
        return best is None or now[1] < best[1]

    def check_early_stop(self) -> bool:
        """End the run at the step just done when early stop's rule says so: from here on it is the last one for
        everything (step_events, the checkpoint's total_steps, probes_due, the loop)."""
        patience = int(self.cfg.train.early_stop or 0)
        if self.step >= self.total or not keepio.early_stop_due(self.held_out, patience):
            return False
        best = keepio.best_of(self.held_out)
        self.total = self.step
        self.early_stopped = {"step": self.step, "best_step": best[0] if best else None, "patience": patience,
                              "planned_steps": self.planned}
        log.info("Early stop: %d held-out measurements in a row without a new best (%s). The run ends at step %d of %d "
                 "planned", keepio.since_best(self.held_out),
                 f"best: {best[1]:.4f} at step {best[0]}" if best else "none was a number", self.step, self.planned)
        self.status.update(force=True, early_stopped=dict(self.early_stopped), eta_seconds=0)
        return True

    def resume_early_stop(self) -> None:
        """After restore(): a run early stop ended stays ended while its rule still holds under the config as it is now;
        otherwise it goes on to the planned steps."""
        if self.check_early_stop():
            self.save()  # (already there: marked as the last one, which the helper looks for)
        elif self.status.data.pop("early_stopped", None) is not None:
            self.status.write(force=True)
            if self.step < self.total:
                log.info("Early stop ended this run at step %d; train.early_stop is %s now, so it goes on to step %d",
                         self.step, self.cfg.train.early_stop or "off", self.total)

    # ---- checkpoints
    def _checkpoint_list(self) -> list[str]:
        return [rel_path(self.job, ckptio.step_dir(self.job, s)) for s in ckptio.list_steps(self.job)]

    def trainer_state(self) -> dict:
        e, i = self.last_pos if self.last_pos is not None else (0, -1)
        return {
            "epoch": e, "index": i, "steps_in_epoch": len(self.plan(e)), "epoch_progress": self.epoch_progress(),
            "total_steps": self.total, "planned_steps": self.planned, "early_stopped": self.early_stopped,
            "kept_blocks": self.card_kept(0) if self.mem is not None else 0,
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
            "loss_head": getattr(self.mem, "loss_head", None), "gpus": self.gpus_record(),
        }

    def save(self, rng: dict | None = None, *, extra: bool = False) -> Path:
        """Checkpoint the last completed step (once per step), prune to keep_checkpoints. `rng`: the generators'
        state to record instead of the current one (step_with_retry passes the state the last completed step left).
        `extra`: saved only because its held-out loss is a new best. When the step is already saved, only its
        trainer_state.json is brought up to date (_update_saved)."""
        if self.saved_step == self.step:
            path = ckptio.step_dir(self.job, self.step)
            if ckptio.is_complete(path):
                self._update_saved(path, extra)
            return path
        state = self.trainer_state()
        if extra:
            state["extra"] = True
        path = ckptio.save(self.job, self.step, lora_set=self.lora, info=self.info, optimizer=self.optimizer,
                           scheduler=self.scheduler, state=state, keep=int(self.cfg.train.keep_checkpoints), rng=rng,
                           held_out=self._best_among())
        self.saved_step = self.step
        self.status.add_checkpoint(path)
        self.status.update(force=True, checkpoints=self._checkpoint_list())
        log.info("Checkpoint %s%s", rel_path(self.job, path), " (the best held-out loss so far)" if extra else "")
        return path

    def _update_saved(self, path: Path, extra: bool) -> None:
        """What changed about a checkpoint since it was saved, written into its trainer_state.json. The run stopped out
        of GPU memory after it: `oom_stop: true` (its kept count is the one the step ran with, and stays). It was an
        extra one and is an ordinary one now (a STOP, the end). It turned out to be the run's last: `total_steps`."""
        fields = {}
        try:
            state = ckptio.read_state(path)
            if self.oom_stop:
                fields["oom_stop"] = True
            if state.get("extra") is True and not extra:
                fields["extra"] = False
            if self.early_stopped is not None and state.get("early_stopped") != self.early_stopped:
                fields.update(total_steps=self.total, planned_steps=self.planned, early_stopped=self.early_stopped)
            if fields:
                ckptio.update_state(path, **fields)
        except (OSError, ckptio.CheckpointError) as e:
            if self.oom_stop:  # (a resume would keep a memory setting that does not fit)
                raise
            log.warning("Checkpoint %s is whole, but its %s could not be brought up to date (%s)",
                        rel_path(self.job, path), ckptio.STATE_FILE, e)
            return
        if self.oom_stop:
            log.info("Checkpoint %s marked: the run stopped out of GPU memory after it", rel_path(self.job, path))
        if "extra" in fields:  # it counts for keep_checkpoints from now on
            ckptio.prune(self.job, int(self.cfg.train.keep_checkpoints), held_out=self._best_among())
            self.status.update(force=True, checkpoints=self._checkpoint_list())

    def _best_among(self) -> list[list] | None:
        """The held-out history when the best measured checkpoint is to stay (config.keeps_best), for the pruning."""
        return self.held_out if rcfg.keeps_best(self.cfg) else None

    # ---- the loop
    def stop_wanted(self) -> str | None:
        if stop_requested(self.job):
            return "STOP file"
        if self.ctrl_c is not None and self.ctrl_c.requested:
            return "Ctrl+C"
        return None

    def train(self) -> str:
        """Steps until the plan's end ("done") or a STOP / Ctrl+C ("stopped")."""
        st = self.status
        cuda = self.device.type == "cuda"
        st.set_state("training", kept_blocks=self.card_kept(0), kept_source=self.kept_source)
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
                      "step_tokens": res.tokens, "loss_head": self.mem.loss_head, "kept_blocks": self.card_kept(0),
                      "tokens_seen": self.tokens_seen, "trained_tokens": self.trained_tokens}
            if cuda:
                self.peak_allocated = max(self.peak_allocated, res.peak_allocated or 0)
                self.peak_reserved = max(self.peak_reserved, res.peak_reserved or 0)
                fields.update(vram_step_gb=round((res.peak_allocated or 0) / GiB, 2),
                              vram_step_reserved_gb=round((res.peak_reserved or 0) / GiB, 2),
                              vram_peak_gb=round(self.peak_allocated / GiB, 2),
                              vram_peak_reserved_gb=round(self.peak_reserved / GiB, 2))
            rows = self._record_cards(res, samples, cuda)
            fields.update(cards=self.card_rows(), **self.balance_status())
            st.data.update(fields)
            st.step(self.step, res.loss, res.lr, seconds=res.seconds)
            log.info("step %d/%d  epoch %.2f  loss %.4f  lr %.3e  grad %.3f  %d tok (%d trained)  %.1f tok/s%s%s",
                     self.step, self.total, fields["epoch"], res.loss, res.lr, res.grad_norm or 0.0, res.tokens,
                     res.n_trained, tps or 0.0,
                     f"  peak {fields['vram_step_gb']:.2f} GiB (reserved {fields['vram_step_reserved_gb']:.2f})"
                     if cuda else "", self._cards_log(rows))
            if self.on_step is not None:
                self.on_step(self, self.step)
            final, held_event, saved = self.step_events()
            measured = held_event and self.evaluate() is not None
            if measured and self.check_early_stop():
                final, held_event, saved = self.step_events()  # this step is the last one now
            if saved:
                self.save()
            elif measured and rcfg.keeps_best(self.cfg) and self.new_best():
                self.save(extra=True)  # (`saved` stays False: no probes or pairs that would not have run without it)
            self.eval_after_step(final=final, held_event=held_event, saved=saved)
            if not final:
                why = self.stop_wanted()
                if why:
                    log.info("%s: stopping after step %d", why, self.step)
                    self.stop_reason = why
                    self.save()
                    return "stopped"
        return "done"

    def _record_cards(self, res: StepResult, samples, cuda: bool) -> list[dict]:
        """After a step: each card's share of it (Card.last, the status rows), its run peaks, and the balancer's
        timings (two copies). Not timed: the first step this process runs, a step that ran again after running out
        of memory, a card with nothing to do, and every card of a step in which any card's pass ran alone by the
        serial-pass rule (the alone pass's time includes compiling, and the other card's pass then ran without the
        contention for PCIe and pinned RAM a shared pass has). The balancer then recomputes when due."""
        rows = res.cards or [{"samples": len(samples), "tokens": res.tokens, "seconds": res.seconds,
                              "predicted": None, "waited": None, "alone": False,
                              "peak_allocated": res.peak_allocated, "peak_reserved": res.peak_reserved}]
        for c, row in zip(self.cards, rows):
            c.last = dict(row)
            if cuda:
                c.peak_allocated = max(c.peak_allocated, row.get("peak_allocated") or 0)
                c.peak_reserved = max(c.peak_reserved, row.get("peak_reserved") or 0)
        if self.balancer is not None:
            self.balancer.took([r["samples"] for r in rows])
            if self.steps_run > 0 and not res.retried and not any(r["alone"] for r in rows):
                for c, row in zip(self.cards, rows):
                    if row["samples"]:
                        self.balancer.observe(c.pos, row["tokens"], row["seconds"])
            if self.balancer.update(self.step):
                sp, shares = self.balancer.speeds(), self.balancer.shares()
                log.info("Balance at step %d: %s", self.step, ", ".join(
                    f"{c.label()} {sp[c.pos]:.0f} tok/s ({shares[c.pos]:.0%} of the tokens)" for c in self.cards))
        self.steps_run += 1
        return rows

    def _cards_log(self, rows: list[dict]) -> str:
        """The step log line's per-card part (two cards): samples, tokens, seconds, predicted seconds, wait; a split
        model: each card's layers and peak."""
        if len(self.cards) < 2:
            return ""
        parts = []
        if self.mode == "split":
            for c, r in zip(self.cards, rows):
                peak = f" peak {r['peak_reserved'] / GiB:.2f} GiB reserved" if r.get("peak_reserved") else ""
                parts.append(f"{c.label()} layers {c.layers}{peak}")
            return "  | " + "; ".join(parts)
        for c, r in zip(self.cards, rows):
            pred = f" (predicted {r['predicted']:.1f})" if r.get("predicted") is not None else ""
            alone = ", alone" if r.get("alone") else ""
            parts.append(f"{c.label()} {r['samples']} samples {r['tokens']} tok {r['seconds']:.2f} s{pred}, waited "
                         f"{r['waited']:.2f} s{alone}")
        return "  | " + "; ".join(parts)

    # ---- export
    def release_model(self) -> None:
        """Drop the model, LoRA and optimizer (the export reads the checkpoint; the logits check needs the RAM), and
        the cards' worker threads (a split model: the DeviceMover's hooks)."""
        if self.mover is not None:
            self.mover.remove()
            self.mover = None
        self.model = self.lora = self.mem = self.optimizer = self.scheduler = None
        self.copies = []
        if self.evaluator is not None:  # (it stays for its status fields; its last evaluation is done)
            self.evaluator.release()
        if self.pool is not None:
            self.pool.close()
            self.pool = None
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
        for key in ("logits_check", "best_export"):  # a resume shows the last export's until here
            st.data.pop(key, None)
        st.set_state("exporting", exports={})
        self.release_model()
        self.build = None  # the export reads the checkpoint: the tokenized dataset is not kept in RAM beside it
        self._plans.clear()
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
                    st.update(logits_check=self._check_figures(check))
            except Exception as e:  # noqa: BLE001  (llama.cpp missing, a converter error, too little RAM ...)
                log.error("GGUF export / logits check failed: %s: %s (the PEFT folder %s is valid; run python -m "
                          "rulzllm.export %s --step %d to try again)", type(e).__name__, e, exports["peft"],
                          self.job, step)
                st.update(export_error=f"{type(e).__name__}: {e}")
        st.update(force=True, exports=exports)
        return exports

    @staticmethod
    def _check_figures(check: dict) -> dict:
        """What the status file says about a logits check; one that did not pass is logged."""
        gap, limit = check.get("gap"), check.get("gap_limit")
        if not check.get("passed") and gap is not None and limit is not None and gap <= limit:
            # the GGUF does what the adapter does, but the adapter does next to nothing
            log.warning("Logits check not passed (gap %.2e, at most %.2e; effect %.2e, at least %.2e): the adapter "
                        "changes the model too little to prove the conversion; the PEFT folder is still valid", gap,
                        limit, check.get("effect") or 0.0, check.get("effect_min") or 0.0)
        elif not check.get("passed"):
            log.warning("Logits check FAILED (gap %.2e, G %.2e, effect %.2e): the GGUF adapter does not match; the "
                        "PEFT folder is still valid", check.get("gap", float("nan")), check.get("G", float("nan")),
                        check.get("effect", float("nan")))
        return {k: check.get(k) for k in ("passed", "gap", "G", "effect", "gap_limit", "effect_min")}

    def export_best(self) -> dict | None:
        """export.best, after export(): the best measured checkpoint on disk, exported with the same settings into a new
        `exports/step-N-<time>/`. Returns (and records) status.json `best_export`; None when there is nothing to do. A
        failure is logged and recorded there: the run is done and its own export stands."""
        from rulzllm.export.__main__ import _fresh_export_dir, export_job

        cfg, st = self.cfg, self.status
        best = keepio.best_of(self.held_out, ckptio.list_steps(self.job))
        if best is None:
            log.info("Best checkpoint: no checkpoint on disk has a held-out loss, nothing more to export")
            return None
        step = best[0]
        if step == self.step:
            log.info("Best checkpoint: it is the last one (step %d), which is exported already", step)
            return None
        log.info("Exporting the best checkpoint too: step %d, held-out loss %.4f", step, best[1])
        out = {"step": step, "peft": None, "gguf": None, "logits_check": None, "error": None}
        folder = None

        def say(msg):
            log.info("%s", msg)

        try:
            base_path = self.export_base_path()
            folder, _ = _fresh_export_dir(self.job, step, None)
            res = export_job(self.job, step, do_gguf=False, do_check=False, out_dir=folder, base_path=base_path,
                             log=say)
            out["peft"] = rel_path(self.job, res["peft_dir"])
            st.update(force=True, best_export=dict(out))
            if cfg.export.gguf or cfg.export.logits_check:
                res = export_job(self.job, step, peft_dir=res["peft_dir"], do_gguf=True,
                                 do_check=bool(cfg.export.logits_check), out_dir=folder, base_path=base_path, log=say)
                if res.get("gguf"):
                    out["gguf"] = rel_path(self.job, res["gguf"])
                if res.get("logits_check") is not None:
                    out["logits_check"] = self._check_figures(res["logits_check"])
        except Exception as e:  # noqa: BLE001  (a full disk, llama.cpp missing, too little RAM ...)
            out["error"] = f"{type(e).__name__}: {e}"
            log.error("The export of the best checkpoint (step %d) failed: %s (the run and its own export are not "
                      "affected; run python -m rulzllm.export %s --step %d to try again)", step, out["error"], self.job,
                      step)
            if folder is not None and out["peft"] is None:  # nothing usable in it, and it is this export's own
                shutil.rmtree(folder, ignore_errors=True)
        st.update(force=True, best_export=dict(out))
        return out

    # ---- everything
    def _ctrl_c_says(self) -> str:
        """What a first Ctrl+C does now (the handler logs it)."""
        if self.phase == "training":
            return "stopping after this step (checkpoint, then export)"
        if self.phase == "exporting":
            return "the export finishes first, then the run stops"
        return f"stopping once {self.phase} is done, before training: nothing will be saved"

    def write_rows(self) -> None:
        """<job>/data_rows.json: every row of the data and its side (rulzllm.data.rows). A record only: a run goes on
        without it."""
        from rulzllm.data import rows

        if getattr(self.build, "rows", None) is None:  # (a build passed in)
            return
        try:
            rows.write(self.job, self.build)
        except Exception as e:  # noqa: BLE001  (a full disk, a locked file)
            log.warning("Could not write %s (%s: %s): the run goes on", rows.FILE, type(e).__name__, e)

    def _stopped_before_training(self) -> dict | None:
        """At a safe point before the first step: a Ctrl+C or a STOP file since the run began ends it here, state
        stopped, nothing saved (a resumed run's checkpoint stands). None to go on."""
        why = self.stop_wanted()
        if not why:
            return None
        step, losses, held_out, resumed = self.step, self.losses, self.held_out, self.resumed_from
        if self.resume_state is not None:  # a resume that ends before restore(): the run stands where it was
            old = self.resume_state
            step = resumed = int(old["step"])
            losses, held_out = old.get("losses") or [], old.get("held_out") or []
        kept = f" (the checkpoint step-{step} stands)" if resumed is not None else ""
        note = f"{why} while {self.phase}: stopped before training, nothing was saved{kept}"
        log.info("%s", note)
        self.status.update(stop_reason=note)
        self.status.finish("stopped")
        return {"state": "stopped", "step": step, "total_steps": self.total, "losses": list(losses),
                "held_out": list(held_out),
                "checkpoint": str(ckptio.step_dir(self.job, step)) if resumed is not None else None,
                "exports": {}, "kept_blocks": self.card_kept_or_none(0), "loss_head": None,
                "resumed_from": resumed, "job_dir": str(self.job), "stop_reason": note}

    def run(self, *, build=None, resume_ckpt: Path | None = None) -> dict:
        """The whole run (module docstring). A first Ctrl+C anywhere is a clean stop at the next safe point (_CtrlC)."""
        with _CtrlC(self._ctrl_c_says) as self.ctrl_c:
            self.phase = "preparing the data"
            self.prepare_data(build)
            self.write_rows()
            del build  # (self.build alone holds it: the export lets it go)
            if (early := self._stopped_before_training()) is not None:
                return early
            self.phase = "loading the model"
            self.load_model()
            if resume_ckpt is not None:
                self.restore(resume_ckpt)
            if (early := self._stopped_before_training()) is not None:
                return early
            if resume_ckpt is not None:
                self.resume_early_stop()  # (before the helper starts: it reads the last step from the checkpoint)
            self.setup_eval()  # (Train + helper: the helper starts now and loads while this card calibrates)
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
                    self.evaluate()  # step 0 (keep.zero_name), the line the training must come down from
                    self.check_start_loss()
            self.eval_base()  # step 0's probe answers and pair scores (not in Train + helper)
            if resume_ckpt is not None:
                self.eval_resumed()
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
            loss_head, kept = getattr(self.mem, "loss_head", None), self.card_kept(0)
            best = keepio.best_of(self.held_out)
            if best is not None and keepio.beats_base(self.held_out, best[0]) is False:
                log.info("No checkpoint beat the starting point: the held-out loss of %s, %.4f, is still the lowest "
                         "(the best after it is %.4f at step %d)", keepio.zero_name(self.status.data),
                         keepio.base_loss(self.held_out), best[1], best[0])
            self.phase = "exporting"
            asked_before = self.ctrl_c.requested  # (during the last step: the run had nothing left but the export)
            self.drain_helper()  # (the helper works on the last checkpoint while the export runs)
            exports = self.export()
            if self.cfg.export.best and state == "done":
                if self.stop_wanted():
                    log.info("Best checkpoint: not exported, the run was asked to stop")
                else:
                    self.export_best()
            self.finish_helper()
            if state == "done" and self.ctrl_c.requested and not asked_before:  # the export finished, then the stop
                state = "stopped"
                self.status.update(stop_reason="Ctrl+C during the export (finished first)")
        self.ctrl_c = None
        self.status.update(loss_head=loss_head)
        self.status.finish(state)
        log.info("Run %s at step %d of %d%s", state, self.step, self.planned,
                 " (early stop)" if self.early_stopped else "")
        return {"state": state, "step": self.step, "total_steps": self.total, "planned_steps": self.planned,
                "early_stopped": self.early_stopped, "losses": list(self.losses),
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

    return (TrainError, rcfg.ConfigError, DataError, LoadError, PreparedBaseError, ckptio.CheckpointError,
            tcopies.CardStartError, evals.ProbeFileError, evals.PairsError, starting.StartRefused)


def _resume_point(job: Path, cfg) -> tuple[Path, dict, list[Path]]:
    """The newest complete checkpoint that can be read, its state, and the damaged newer ones that were passed over
    (run() moves them aside once the other checks passed: a refused resume leaves the job dir as it was). Refused
    (ResumeRefused) when there is none or the training settings changed. The data is checked after it is built
    (check_resume_data)."""
    damaged: list[Path] = []
    why: list[str] = []
    for _, ckpt in ckptio.candidates(job):
        try:
            state = ckptio.verify(ckpt)
            break
        except ckptio.DamagedCheckpoint as e:
            damaged.append(ckpt)
            why.append(str(e))
        except ckptio.CheckpointError as e:
            raise ResumeRefused(f"--resume: {e}") from e
    else:
        if damaged:
            raise ResumeRefused(f"--resume: no checkpoint in {ckptio.checkpoints_dir(job)} can be read: "
                                f"{'; '.join(why)}. Start a new run in another job dir.")
        raise ResumeRefused(f"--resume: no complete checkpoint in {ckptio.checkpoints_dir(job)}")
    for text in why:
        log.warning("%s: it is damaged, resuming from %s instead", text, ckpt.name)
    if not rcfg.same_training(state.get("training_hash"), state.get("config"), cfg):
        changes = config_changes(state.get("config") or {}, cfg)
        what = "; ".join(changes) if changes else "training_hash differs"
        raise ResumeRefused(f"cannot resume from {ckpt.name}: the training settings changed ({what}). Put them "
                            f"back, or start a new run in another job dir.")
    return ckpt, state, damaged


def _last_exports(job: Path) -> dict:
    """What the status file says about the exports on disk (a checkpoint does not record them)."""
    try:
        old = json.loads((job / STATUS_NAME).read_text(encoding="utf-8"))
        return {k: old[k] for k in ("exports", "logits_check", "best_export") if isinstance(old.get(k), dict)}
    except (OSError, ValueError, AttributeError):
        return {}


def _continue_status(status: StatusWriter, state: dict, exports: dict) -> None:
    """A resume's status starts where the run stands (the checkpoint's `state`), not empty: it may end before the
    checkpoint is loaded (a STOP, a model that cannot load), and the run is still there then."""
    status.set_history(state.get("losses") or [], float(state.get("lr") or 0.0))
    if isinstance(state.get("early_stopped"), dict):  # (until the run knows whether it goes on: resume_early_stop)
        status.update(early_stopped=dict(state["early_stopped"]))
    status.update(force=True, step=int(state["step"]),
                  steps=int(state.get("planned_steps") or state.get("total_steps") or 0),
                  epoch=state.get("epoch_progress"), held_out=[list(x) for x in state.get("held_out") or []],
                  held_out_errors=[list(x) for x in state.get("held_out_errors") or []],
                  checkpoints=[rel_path(status.job_dir, ckptio.step_dir(status.job_dir, s))
                               for s in ckptio.list_steps(status.job_dir)], **exports)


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


def check_resume_base(ckpt: Path, state: dict, cfg, *, start=None):
    """The base a resume trains on, resolved once: (the model config pinned to it, its Source, its base_identity).
    Refused (ResumeRefused) when it differs from the one the checkpoint recorded: the LoRA was trained against those
    weights.

    A Hugging Face repo resumes on exactly the commit the checkpoint recorded, wherever its branch points now (an
    unpinned run, or model.revision naming a branch or tag that moved, continues on the commit it trained on; the
    log says so). Refused: another repo, a model.revision that names another commit (a hash), or that commit not on
    disk and not fetchable. A local folder is compared file by file. A checkpoint without a record (none is written
    without one since the base identity was added) is let through with a warning, resolved as configured; so are the
    weights of a folder that has no safetensors, when the checkpoint lists none (.bin files were not listed once).

    `start` (starting.Start): the same check for a new run that starts from that checkpoint of an earlier run
    (StartRefused, in words that fit it)."""
    from rulzllm.source import resolve_source

    no, other, error = f"cannot resume from {ckpt.name}", "start a new run in another job dir", ResumeRefused
    this, name = "this run", ckpt.name
    if start is not None:
        no, other = f"cannot continue from {start.label()}", "choose another run or start from the base model"
        this, name, error = start.info["run"], start.label(), starting.StartRefused
    saved = state.get("base") or {}
    path, pin = str(cfg.model.path), getattr(cfg.model, "revision", None)
    if saved.get("kind") == "hub" and saved.get("revision") and not Path(path).is_dir():
        commit = str(saved["revision"])
        if saved.get("repo") != path:
            raise error(f"{no}: it trained on {saved.get('repo')}, model.path is now {path}. Put it back, or {other}.")
        if pin and COMMIT_RE.fullmatch(pin) and not commit.startswith(pin):
            raise error(f"{no}: model.revision {pin} is another commit than the {commit[:12]} {this} trained on. Set "
                        f"model.revision to {commit} (or remove it), or {other}.")
        try:
            src = resolve_source(path, weights=False, revision=commit)
        except Exception as e:  # noqa: BLE001  (offline without the snapshot, the commit gone from the repo ...)
            raise error(f"{no}: commit {commit} of {path}, the one {this} trained on, is not on disk and cannot be "
                        f"fetched ({type(e).__name__}: {e}). Connect to the internet or copy that snapshot into the "
                        f"Hugging Face cache, or {other}.") from None
        if src.revision != commit:
            raise error(f"{no}: asking {path} for commit {commit} gave {src.revision}. {other.capitalize()}.")
    else:
        src = resolve_source(path, weights=False, revision=pin)
    model_cfg = dataclasses.replace(cfg.model, revision=src.revision) if src.is_hub else cfg.model
    now = base_identity(model_cfg, src, pinned=pin)
    if not saved:
        log.warning("%s records no base model identity: the model's weights cannot be checked", name)
        return model_cfg, src, now
    shards = now.get("shards") or {}
    if (saved.get("kind") == now["kind"] == "local" and shards and not saved.get("shards")
            and not any(name.endswith(".safetensors") for name in shards)):
        log.warning("%s records no weight files of %s: whether %s changed since cannot be checked", name,
                    cfg.model.path, ", ".join(sorted(shards)))
        saved = {**saved, "shards": shards}
    changes = base_changes(saved, now)
    if changes:
        what = "the model weights changed" if start is None else f"{this} was trained on other model weights"
        raise error(f"{no}: {what}: {'; '.join(changes)} ({cfg.model.path}). Put the original files back, or {other}.")
    return model_cfg, src, now


def check_start_modules(cfg, src, start) -> None:
    """Refuse (StartRefused) lora.targets / lora.exclude that pick other modules than the earlier run's LoRA has. The
    model is built without weights for it (the meta device: no memory). When that is not possible, starting.apply
    compares them once the model is loaded."""
    if starting.same_targets(cfg, start):
        return
    from transformers import AutoConfig

    from rulzllm.model.load import text_model_class
    from rulzllm.model.lora import select_targets

    try:
        config = AutoConfig.from_pretrained(src.path)
        cls, _ = text_model_class(config)
        with torch.device("meta"):
            if hasattr(cls, "from_config"):  # an Auto class
                model = cls.from_config(config)
            else:
                model = cls._from_config(config if isinstance(config, cls.config_class) else
                                         cls.config_class.from_pretrained(src.path))
    except Exception as e:  # noqa: BLE001
        log.info("Which modules the LoRA covers is compared once the model is loaded (%s: %s)", type(e).__name__, e)
        return
    try:
        modules = select_targets(model, cfg.lora.targets, cfg.lora.exclude)
    except ValueError as e:
        raise starting.StartRefused(f"cannot continue from {start.label()}: {e}") from None
    starting.same_modules(start, {"modules": modules})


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


def process_start_time() -> float:
    """When this process started (epoch seconds): psutil's creation time, else when this module was first imported."""
    try:
        import psutil

        return float(psutil.Process().create_time())
    except Exception:  # noqa: BLE001  (psutil missing or refusing: the import time is close enough)
        return _IMPORTED_AT


def run(cfg, job_dir=None, *, resume: bool = False, device: str | torch.device | None = None,
        dtype: torch.dtype | None = None, min_dim: int | None = None, on_step: Callable | None = None,
        devices: list | None = None, started_at: float | None = None) -> dict:
    """Train `cfg` (a RunConfig) in `job_dir` (default cfg.output_dir). Returns the run's result (state done or
    stopped, steps, losses, held-out losses, exports); raises TrainError (state failed in status.json) otherwise.

    The cards: resolve_devices (gpus.devices; `device` = --device, one card only). `dtype` defaults to bf16 on CUDA
    and fp32 on the CPU (CPU runs are tests: fp32 makes a resume bit-identical); `devices` (a device list replacing
    gpus.devices, e.g. ["cpu", "cpu"]), `min_dim` (the smallest Linear side that is quantized) and
    `on_step(trainer, step)` (called after every optimizer step) are for tests.

    `started_at` is when the run began (epoch seconds; the CLI passes the process's start, a call from Python the moment
    it is made): a STOP file older than that is left by an earlier stop and removed, a newer one is the user's, pressed
    during the resume's base-model and data checks, and is kept so the run stops.

    The run folder is locked (rulzllm.runlock) from before its first change until this returns or raises; TrainError
    when another trainer holds it."""
    started = time.time() if started_at is None else float(started_at)
    job = Path(job_dir or cfg.output_dir)
    # refusals first: a refused run leaves the job dir as it was
    check_gpus_mode(cfg)
    evals.check_files(cfg)  # the probes file and the pairs files are there
    devs = resolve_devices(cfg, device, devices)
    dev = devs[0]
    dtype = dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)
    old = [] if resume else ckptio.list_steps(job, complete_only=False) + [s for s, _ in ckptio.kept_tmp(job)]
    if old:
        raise TrainError(f"{job} already has checkpoints (step-{max(old)}{' and more' if len(old) > 1 else ''}): "
                         f"pass --resume to continue that run, or use another job dir")
    if resume and not ckptio.candidates(job):
        raise ResumeRefused(f"--resume: no complete checkpoint in {ckptio.checkpoints_dir(job)}")
    if not resume and (why := starting.problem(cfg, job)):
        raise starting.StartRefused(why)
    job.mkdir(parents=True, exist_ok=True)
    lock = RunLock(job)
    if not lock.acquire():
        raise TrainError(f"another trainer is running in {job} right now: wait for it to end or stop it first (a file "
                         f"named STOP in that folder ends it after its step)")
    try:
        return _run_locked(cfg, job, resume=resume, devs=devs, dtype=dtype, min_dim=min_dim, on_step=on_step,
                           started=started)
    finally:
        lock.release()


def _run_locked(cfg, job: Path, *, resume: bool, devs: list, dtype: torch.dtype, min_dim: int | None,
                on_step: Callable | None, started: float) -> dict:
    """run() once the job dir is this process's: the checks of a resume or of a start from an earlier run, then the
    run."""
    dev, start = devs[0], None
    ckpt, state, build, base, model_cfg, src, damaged = None, None, None, None, None, None, []
    if resume:
        ckpt, state, damaged = _resume_point(job, cfg)
        check_resume_runtime(ckpt, state, dev, dtype)
        log.info("Checking the base model and the data against %s", ckpt)
        model_cfg, src, base = check_resume_base(ckpt, state, cfg)  # the recorded commit, resolved once
        start = starting.read(job) if cfg.start.run else None  # (its own copy: the earlier run may be gone)
        build = build_data(cfg, job, write=False, src=src, start=start)  # only reads the cache until the checks passed
        check_resume_data(ckpt, state, build)
    elif cfg.start.run:
        start = starting.of(cfg, job, with_lora=True)  # in memory from here on: the earlier run may be pruned
        cfg = dataclasses.replace(cfg, start=dataclasses.replace(cfg.start, step=start.info["step"]))
        log.info("Checking the base model against %s", start.label())
        model_cfg, src, base = check_resume_base(Path(start.label()), {"base": start.info["base"]}, cfg, start=start)
        check_start_modules(cfg, src, start)
        build = build_data(cfg, job, write=False, src=src, start=start)
        if not build.train:
            raise starting.StartRefused(nothing_to_train(build, start))
        starting.store(job, start)  # all this run and its resumes need of the earlier run
    else:
        try:
            starting.clear(job)
        except starting.StartRefused as e:  # (only in the way of a run that has its own)
            log.warning("%s", e)
    handler = _attach_log(job)
    try:
        for bad in damaged:
            to = ckptio.set_aside(bad)
            log.warning("The damaged checkpoint %s was %s", bad.name, f"moved to {to.name}: it can be deleted" if to
                        else "deleted")
        if resume:
            ckpt = ckptio.adopt(job, int(state["step"]), ckpt)
        try:
            stop_mtime = (job / STOP_NAME).stat().st_mtime
        except OSError:
            stop_mtime = None
        if stop_mtime is not None:
            if stop_mtime < started:
                with contextlib.suppress(OSError):
                    (job / STOP_NAME).unlink()
                log.info("Removed a STOP file left by an earlier stop")
            else:
                log.info("A STOP file was put here after this run started: kept, the run will stop")
        if not resume:
            evals.clear_outputs(job)  # the answers of an earlier run in this folder are not this run's
            keepio.clear_pins(job)  # (nor are its pins: a fresh run needs a folder without checkpoints)
        write_config_copy(cfg if start is None or not resume else dataclasses.replace(cfg, start=dataclasses.replace(
            cfg.start, run=start.info["path"], step=start.info["step"])), job)  # (where it did start)
        store_data_cache(build, job)  # a resume's build that was not in the job's cache (the checks have passed)
        exports = _last_exports(job) if resume else {}
        status = StatusWriter(job, cfg.name, 0)
        if resume:
            _continue_status(status, state, exports)
        log.info("RulZ LLM Trainer %s: %s run %s in %s on %s", __version__, "resuming" if resume else "starting",
                 cfg.name, job, dev if len(devs) == 1 else
                 f"{' + '.join(str(d) for d in devs)} ({cfg.gpus.mode.replace('_', ' ')})")
        warning = rcfg.two_copies_warning(cfg)
        if warning:
            log.warning("%s", warning)
        if start is not None:
            log.info("This run continues from %s (%s)", start.label(), start.info["path"])
            if resume and (cfg.start.step not in (None, start.info["step"])
                           or Path(cfg.start.run).name != start.info["run"]):
                log.warning("start.run and start.step now name another checkpoint: a resume does not change where a "
                            "run started")
        pin = getattr(cfg.model, "revision", None)
        if resume and src is not None and src.is_hub and pin != src.revision:
            log.info("Resuming on commit %s of %s, the one this run trained on (%s is not looked up again)",
                     src.revision, src.repo_id, f"model.revision {pin}" if pin else "the main branch")
        trainer = Trainer(cfg, job, status=status, devices=devs, dtype=dtype, min_dim=min_dim, on_step=on_step,
                          base=base, model_cfg=model_cfg, source=src, start=start)
        # (a fresh run without start.run resolves its model in prepare_data)
        trainer.resume_state = state
        given, build = [build], None  # (handed over: not kept here through the export)
        try:
            return trainer.run(build=given.pop(), resume_ckpt=ckpt)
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
            if trainer.helper is not None:  # (a failed or stopped run: the helper never keeps the second card)
                trainer.helper.stop_now()
            if trainer.pool is not None:  # (a failed run: the export did not release the cards' threads)
                trainer.pool.close()
                trainer.pool = None
    finally:
        _detach_log(handler)


def check(config_path, job_dir=None) -> dict:
    """What `--check` prints: {"ok": True, name, model, job_dir, steps, steps_per_epoch, epochs, max_steps,
    tokens_per_step, training_hash, warnings, data (the summary)} or {"ok": False, "error"}. `warnings`: what the
    config allows but should not be left as it is (config.two_copies_warning: Two copies with steps of one sample;
    prepare.unmatched_ids: held-out ids that match nothing; config.held_out_warning: early stop or the best checkpoint
    without held-out samples; config.task_ids_warning: task ids that data.detect "head" missed). With data.long_sessions
    "parts" the summary's totals.parts counts the later parts (rulzllm.data.report); `steps` always takes in every
    sample.
    With start.run: `start`, as in status.json (starting.status; starting.lines puts it in words).
    `start_unknown`: True beside an error that start.unchecked would let pass (starting.StartUnknown).
    Reads the tokenizer only: no weights, no status file; the job dir's data cache is read when valid, nothing is
    written into the job dir (the prepared data goes into the folder all runs share: rulzllm.data.cache)."""
    from rulzllm.data import DataError, step_plan
    from rulzllm.source import LoadError

    try:
        cfg = rcfg.load(config_path)
        evals.check_files(cfg)  # as run() does first
        job = Path(job_dir or cfg.output_dir)
        start = starting.of(cfg, job)
        build = build_data(cfg, job, write=False, start=start)
        summ = prepare.summary(build)
        if build.report.get("cache"):
            summ["cache"] = build.report["cache"]
        warnings = [w for w in (rcfg.two_copies_warning(cfg), prepare.unmatched_ids(build.report),
                                rcfg.held_out_warning(cfg, len(build.held_out)),
                                rcfg.task_ids_warning(cfg, build.report.get("sources") or [])) if w]
        out = {"ok": True, "name": cfg.name, "model": cfg.model.path, "base_format": cfg.model.base_format,
               "job_dir": str(job_dir or cfg.output_dir), "epochs": cfg.train.epochs, "max_steps": cfg.train.max_steps,
               "tokens_per_step": cfg.train.tokens_per_step, "training_hash": rcfg.training_hash(cfg),
               "warnings": warnings}
        if start is not None:
            out["start"] = starting.status(start, cfg, build)
        if not build.train:
            return {**out, "ok": False, "error": nothing_to_train(build, start), "steps": 0, "data": summ}
        plans: dict[int, int] = {}

        def plan_len(e: int) -> int:
            if e not in plans:
                plans[e] = len(step_plan(build.train, tokens_per_step=int(cfg.train.tokens_per_step),
                                         seed=int(cfg.train.seed), epoch=e))
            return plans[e]

        steps = total_steps(plan_len, epochs=float(cfg.train.epochs or 0), max_steps=cfg.train.max_steps)
        return {**out, "steps": steps, "steps_per_epoch": plan_len(0), "data": summ}
    except (rcfg.ConfigError, DataError, LoadError, evals.ProbeFileError, evals.PairsError, OSError, ValueError,
            yaml.YAMLError) as e:
        unchecked = {"start_unknown": True} if isinstance(e, starting.StartUnknown) else {}
        return {"ok": False, "error": str(e) or type(e).__name__, **unchecked}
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


FIT_CARD_KEYS = ("device", "index", "name", "fits", "free_gb", "card_gb", "capacity_gb", "kept_blocks", "peak_gb",
                 "peak_reserved_gb", "headroom_gb", "seconds_per_step", "tokens_per_s", "layers")
# fit.json's top-level card figures, taken from the worst card's row (row key -> top-level key)
FIT_TOP_FROM_CARD = {"device": "device", "index": "index", "name": "card", "free_gb": "free_gb", "card_gb": "card_gb",
                     "capacity_gb": "capacity_gb", "kept_blocks": "kept_blocks", "peak_gb": "peak_gb",
                     "peak_reserved_gb": "peak_reserved_gb", "headroom_gb": "headroom_gb",
                     "seconds_per_step": "seconds_per_step", "tokens_per_s": "tokens_per_s"}


def worst_card(rows: list[dict]) -> dict:
    """The card fit.json's top level shows: one that does not fit, else the one with the least headroom, else (no GPU
    figures) the slowest."""
    def key(r):
        head = r.get("headroom_gb")
        return (r.get("fits") is not False, head if head is not None else float("inf"),
                -(r.get("seconds_per_step") or 0.0))
    return min(rows, key=key)


def fit_check(cfg, job_dir=None, *, device: str | torch.device | None = None, dtype: torch.dtype | None = None,
              min_dim: int | None = None, devices: list | None = None) -> dict:
    """`--fit-check` (module docstring): the run's path up to step 1, then one forward + backward of the longest
    training sample (Trainer.fit_step). Returns {fits, card, device, free_gb, vram_limit_gb, capacity_gb, kept_blocks,
    peak_gb, peak_reserved_gb, seconds_per_step, tokens, sample_id, base_format, max_tokens, advice} plus: ok,
    oom ({phase, error} or None), kept_source, calibration, oom_retries, optimizer_state_gb, headroom_gb,
    tokens_per_s, n_trained, loss_head, card_gb, data_cache, train_samples, model, revision, commit (a hub repo's
    commit the check resolved once and used for the tokenizer and the weights), seconds, note, mode (gpus.mode),
    index (the card's nvidia-smi number), assignment (split: the card position of every layer) and cards: one row per
    card {device, index, name, fits, free_gb, card_gb, capacity_gb, kept_blocks, peak_gb, peak_reserved_gb,
    headroom_gb, seconds_per_step, tokens_per_s, layers (split: "0-21")}.

    fits: the pass ran without running out of GPU memory (the kept layers may have shrunk on the way, as a training
    step would); with two cards, on every card. Out of memory anywhere (placing the model, the calibration, the pass)
    with nothing left to shrink: fits false and `advice`, the training run's (a card's row: false when it ran out,
    null when that is not known; out of memory while a card's model copy was set up is that card's). GiB figures;
    the GPU ones are None on the CPU. peak_gb / peak_reserved_gb are torch's peaks of the pass (AdamW's state
    included); free_gb is the card's free memory before the model loaded; capacity_gb what this process may hold for
    the pass (free + its own cache, at most the card and vram_limit_gb).
    With two cards the top-level card figures are the worst card's (worst_card), so 0.1.0 readers keep working.
    Nothing is written into the job dir (its data cache is only read) and every random generator is put back as it
    was. Errors other than out of memory are raised. The cards: resolve_devices (`devices` for tests)."""
    job = Path(job_dir or cfg.output_dir)
    check_gpus_mode(cfg)
    devs = resolve_devices(cfg, device, devices)
    dev = devs[0]
    fdevs = devs[:1] if cfg.gpus.mode == "train_helper" else devs  # (the helper's card trains nothing: not measured)
    cuda = dev.type == "cuda"
    dtype = dtype or (torch.bfloat16 if cuda else torch.float32)
    out = {"ok": True, "fits": None, "card": None, "device": str(dev), "free_gb": None,
           "vram_limit_gb": cfg.memory.vram_limit_gb, "capacity_gb": None, "kept_blocks": None, "peak_gb": None,
           "peak_reserved_gb": None, "seconds_per_step": None, "tokens": None, "sample_id": None,
           "base_format": cfg.model.base_format, "max_tokens": int(cfg.data.max_tokens), "advice": None,
           "oom": None, "kept_source": None, "calibration": None, "oom_retries": 0, "optimizer_state_gb": None,
           "headroom_gb": None, "tokens_per_s": None, "n_trained": None, "loss_head": None, "card_gb": None,
           "data_cache": None, "train_samples": None, "model": cfg.model.path,
           "revision": getattr(cfg.model, "revision", None), "commit": None, "seconds": None, "note": FIT_NOTE,
           "mode": cfg.gpus.mode, "index": None, "cards": []}
    if cfg.gpus.mode == "split":
        out["assignment"] = None
    facts = [{"device": str(d), "index": nvidia_index(d.index) if d.type == "cuda" else None, "name": None,
              "free": None, "total": None} for d in fdevs]
    out["index"] = facts[0]["index"]
    if cuda:
        for f, d in zip(facts, fdevs):
            free, total = torch.cuda.mem_get_info(d)
            f.update(name=torch.cuda.get_device_name(d), free=int(free), total=int(total))
        out.update(card=facts[0]["name"], free_gb=_gb(facts[0]["free"]), card_gb=_gb(facts[0]["total"]))
    rng = ckptio.rng_state()  # (load_model seeds every generator; they are put back at the end)
    t_start = time.perf_counter()
    trainer = None
    res, stuck, kept_cards, layers = None, None, [None] * len(devs), [None] * len(devs)
    phase = "preparing the data"
    try:
        start = starting.of(cfg, job)  # (for the data: another LoRA of the same shape needs the same memory)
        # once: the tokenizer and the weights are of one commit
        model_cfg, src = resolve_model(starting.model_of(cfg.model, start))
        if src.is_hub:
            out["commit"] = src.revision
        build = build_data(cfg, job, write=False, src=src, start=start)
        if start is not None and not build.train:
            raise starting.StartRefused(nothing_to_train(build, start))
        out["data_cache"] = build.report.get("cache")
        trainer = Trainer(cfg, job, status=_QuietStatus(), devices=devs, dtype=dtype, min_dim=min_dim,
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
        out.update(fits=True, kept_blocks=trainer.card_kept(0), oom_retries=res["shrinks"],
                   seconds_per_step=round(res["seconds"], 3), n_trained=res["n_trained"],
                   tokens_per_s=round(res["tokens"] / res["seconds"], 1) if res["seconds"] > 0 else None,
                   optimizer_state_gb=_gb(res["optimizer_state_bytes"]), loss_head=trainer.mem.loss_head,
                   peak_gb=_gb(res["peak_allocated"]), peak_reserved_gb=_gb(res["peak_reserved"]),
                   capacity_gb=_gb(res["capacity"]))
        if res["capacity"] is not None and res["peak_reserved"] is not None:
            out["headroom_gb"] = _gb(res["capacity"] - res["peak_reserved"])
    except OutOfMemoryStop as e:
        stuck = e.cards
        out.update(fits=False, advice=advice(cfg.gpus.mode), oom={"phase": phase, "error": _first_line(e)})
    except Exception as e:  # noqa: BLE001  (out of memory anywhere is an answer; the rest is raised)
        if not is_oom(e):
            raise
        stuck = list(getattr(e, "cards", None) or []) or None  # (CardsOutOfMemory: the card a model copy ran out on)
        out.update(fits=False, advice=advice(cfg.gpus.mode), oom={"phase": phase, "error": _first_line(e)})
    finally:
        if trainer is not None:  # (safe whatever failed: a card may have no model copy yet)
            if trainer.mem is not None and out["kept_blocks"] is None:
                out["kept_blocks"] = trainer.card_kept_or_none(0)
            if out["kept_source"] is None and trainer.mem is not None:
                out["kept_source"] = trainer.kept_source
            if out["optimizer_state_gb"] is None and trainer.lora is not None:
                out["optimizer_state_gb"] = _gb(2 * sum(p.numel() * 4 for p in trainer.lora.parameters()))
            kept_cards = [trainer.card_kept_or_none(c.pos) for c in trainer.cards]
            layers = [c.layers for c in trainer.cards]
            if "assignment" in out:
                out["assignment"] = trainer.assignment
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
    out["cards"] = _fit_rows(out, facts, res, kept_cards, stuck, cfg, fdevs if trainer is not None else None,
                             layers)
    if len(out["cards"]) > 1:
        worst = worst_card(out["cards"])
        out.update({top: worst[k] for k, top in FIT_TOP_FROM_CARD.items()})
    log.info("Fit check: %s (%s)", "fits" if out["fits"] else "does NOT fit",
             ", ".join(f"{k} {out[k]}" for k in ("kept_blocks", "peak_gb", "peak_reserved_gb", "capacity_gb",
                                                  "seconds_per_step", "tokens") if out[k] is not None))
    for row in out["cards"] if len(out["cards"]) > 1 else []:
        log.info("Fit check on %s: %s (%s)", row["device"], {True: "fits", False: "does NOT fit"}.get(
            row["fits"], "not known"), ", ".join(f"{k} {row[k]}" for k in ("kept_blocks", "peak_gb", "headroom_gb",
                                                                          "seconds_per_step") if row[k] is not None))
    return out


def _fit_rows(out: dict, facts: list[dict], res: dict | None, kept: list, stuck: list | None, cfg,
              devs: list | None, layers: list | None = None) -> list[dict]:
    """fit.json `cards`: one row per card (FIT_CARD_KEYS). One card: the top-level figures. Two cards: each card's
    pass (fit_step's `cards`), fits per card (all true when the check fit; false for a card that ran out with nothing
    left to give up; null when not known); on CUDA a card without a pass gets the capacity it could have held; a
    split model's layer range per card."""
    layers = layers or [None] * len(facts)
    if len(facts) == 1:
        return [{"device": out["device"], "index": facts[0]["index"], "name": out["card"], "fits": out["fits"],
                 "free_gb": out["free_gb"],
                 "card_gb": out["card_gb"], "capacity_gb": out["capacity_gb"], "kept_blocks": out["kept_blocks"],
                 "peak_gb": out["peak_gb"], "peak_reserved_gb": out["peak_reserved_gb"],
                 "headroom_gb": out["headroom_gb"], "seconds_per_step": out["seconds_per_step"],
                 "tokens_per_s": out["tokens_per_s"], "layers": None}]
    per = (res or {}).get("cards") or [{} for _ in facts]
    rows = []
    for k, f in enumerate(facts):
        r = per[k] if k < len(per) else {}
        cap, peak_r, secs = r.get("capacity"), r.get("peak_reserved"), r.get("seconds")
        if cap is None and devs is not None and devs[k].type == "cuda":
            try:  # no pass on this card: what it could have held
                free, total = torch.cuda.mem_get_info(devs[k])
                cap = capacity_bytes(free, torch.cuda.memory_reserved(devs[k]), total, cfg.memory.vram_limit_gb)
            except Exception:  # noqa: BLE001
                cap = None
        if out["fits"] is True:
            fits = True
        else:
            fits = False if stuck and k in stuck else None
        rows.append({"device": f["device"], "index": f["index"], "name": f["name"], "fits": fits,
                     "free_gb": _gb(f["free"]),
                     "card_gb": _gb(f["total"]), "capacity_gb": _gb(cap), "kept_blocks": kept[k],
                     "peak_gb": _gb(r.get("peak_allocated")), "peak_reserved_gb": _gb(peak_r),
                     "headroom_gb": _gb(cap - peak_r) if cap is not None and peak_r is not None else None,
                     "seconds_per_step": round(secs, 3) if secs else None,
                     "tokens_per_s": round(out["tokens"] / secs, 1) if secs and out["tokens"] else None,
                     "layers": layers[k] if k < len(layers) else None})
    return rows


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
    print(json.dumps(answer), flush=True)
    try:  # after the print: a path that cannot be written must not cost the measurement
        _write_json(out_path, answer)
    except OSError as e:
        print(f"fit check: could not write {out_path}: {e}", file=sys.stderr)
        return 1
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
    ap.add_argument("--device", default=None, help="gpus.mode one: the card, cuda:N (default gpus.devices[0]; the CPU "
                                                    "without CUDA); refused with two cards (set gpus.devices)")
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
        with keepawake.hold():
            return fit_check_main(a.config, job_dir=a.job_dir, out_path=a.out, device=a.device)
    try:
        cfg = rcfg.load(a.config)
        with keepawake.hold():  # main(), so the main thread: the request lives as long as the thread that made it
            result = run(cfg, a.job_dir, resume=a.resume, device=a.device, started_at=process_start_time())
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
