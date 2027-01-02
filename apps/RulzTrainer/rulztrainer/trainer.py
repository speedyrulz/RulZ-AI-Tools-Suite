"""LoRA training loop (flow matching) for the architectures in rulztrainer.archs: MOSS-Image and FIBO 2.0."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import gc
import json
import logging
import math
import os
import pickle
import random
import re
import shutil
import sys
import threading
import time
import weakref
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from . import atomic
from . import attention
from . import capabilities
from . import cep
from . import checkpointing as ckpt
from . import clarity as clarity_mod
from .combined import has_part
from . import compiling
from . import delora as delora_mod
from . import eva
from . import hra as hra_mod
from . import history
from . import int8_attention
from . import livereq
from . import lora as lora_mod
from . import lora_merge
from . import lrtaper
from . import nora as nora_mod
from .lrtaper import automagic_floor
from .isolation import saved_subjects
from . import profiling
from . import psoft as psoft_mod
from . import race as race_mod
from . import sampleprompts as SP
from . import thinning
from .savemeta import base_model_name, kohya_training_keys, public_config, public_overrides
from . import weightnoise
from .trainclock import Clock
from .ema import LoraEMA, ema_placement
from . import quant as Q
from .config import AUTOMAGIC, KEEL, KEEL_FB, ON_A5, REMOVED_OPTIMIZERS, MUON_EDGE_TARGETS, SCHEDULE_FREE, TrainConfig, alpha_lr_note, effective_optimizer, trained_optimizer, \
    alpha_lr_factor, SELF_SETTING_RATE, _saved_alpha_cfg, parse_prodigyplus_args, PRODIGYPLUS_DEFAULT_ARGS, \
    keel_band_weights, keel_consensus_mode, weight_noise_reason, module_dropout_reason
from . import schedulefree
from .config import ARCH_GUIDANCE_LORA, EVERY_KEYS, PREVIEW_SAMPLER_FAMILIES, preview_recipe_for, side_to_mp, training_adapter_in_finetune
from . import high_noise
from .dataset import (BucketBatcher, augment_items, cache_latents, cache_text, describe_sides, drop_other_latents,
                      drop_unreadable, dropout_text_path, dropout_texts, ideogram4_caption_warning, items_for_side,
                      load_batch, batch_loss_mask, ignore_cells, train_batch, trained_parts,
                      readable_refs, scan_dataset, scan_reg, text_cache_path, TEXT_BATCH)
from .archs import contains_word, detect_arch, get_arch, refuse_without_velocity
from .h3.model import placeholder_seed, same_placeholder_noise
from .idloss import effective_weight as idloss_weight
from .readings import reader_of
from .losses import apply_loss_mask, elementwise_loss, signal_correction
from . import blockaudit, elementboost, regionsweep, regionwatch
from .race_parallel import RaceParallelMixin
from .steptry import StepTry
from .slowwatch import SlowWatch, counts_step, message as slow_message
from .triggers import dataset_triggers, run_trigger
from .multigpu import (Balancer, choose_counts, clone_to, compile_count, job_order, no_recompile_stance, norm_device,
                       run_queue, stance_available, step_seconds)
log = logging.getLogger("rulztrainer")
_MD_LOCK = threading.Lock()  # (data-parallel threads reach module_dropout's first log line together)
DP_COMPILE_QUIET_STEPS = 3  # data parallel + compile: serial steps without a new graph before going parallel
BOARD_STEP_SECONDS = 0.3  # a render's step counter is written to status.json at most this often (_Board.step)
STATUS_STEP_SECONDS = 0.5  # and the training steps' figures at most this often (Status.update)
RENDER_PNG_LEVEL = 1  # rendered pictures: the GPU waits while one is packed, and PNG keeps every pixel at any level
START_CONDITIONS = 8  # encoded I2V start pictures kept in RAM (Trainer._start_condition)
START_SETTLED_NS = 2_000_000_000  # one is kept only when its file is at least this old
_START_LOCK = threading.Lock()  # (the GPUs of a round share them)
TEXT_TIMING_PROMPTS = 3 * TEXT_BATCH  # prompts (three batches) timed on the first copy before deciding on a second
NEAR_DUPLICATES_SHOWN = 20  # pairs of near-identical training photos named in the log and on the Monitor
BAD_STEP_LIMIT = 25  # non-finite gradient steps in a row that end a run (a race's bad configuration just scores low)
STATE_MOVE_TRIES = 8  # rounds of atomic._replace (0.75 s each) for a state folder: a scanner reads its new files that long
SAVE_FAIL_LIMIT = 3  # step checkpoints in a row that could not be written before a run ends


@dataclass
class SampleSlot:
    """One GPU's share of a sampling round: the model copy, the VAE and the device they live on."""
    model: object
    device: str
    vae: object
    compiled: bool = False  # the model's blocks are torch.compiled (graph tracing must not overlap)


def render_frames(trainer, what: str = "still") -> int:
    """Frames of a sample ("sample") or probe ("probe") render: above 1 on a video model with sample_frames /
    probe_frames set, as many as its VAE gives back (4k + 1); 1 for everything else."""
    cfg = getattr(trainer, "cfg", None)
    asked = {"sample": getattr(cfg, "sample_frames", 1), "probe": getattr(cfg, "probe_frames", 1)}.get(what, 1)
    arch = getattr(trainer, "arch", None)
    return arch.snap_frames(asked) if asked > 1 and getattr(arch, "supports_video", False) else 1


def render_prompt(trainer, prompt: str, what: str = "still") -> str:
    """The prompt as a sample / probe render reads it and the text cache holds it (a clip's carries its length)."""
    frames = render_frames(trainer, what)
    prompt = trainer.arch.render_prompt(prompt, frames) if frames > 1 and prompt else prompt
    if not getattr(getattr(trainer, "cfg", None), "preview_recipe", ""):
        return prompt
    return trainer.arch.preview_prompt(trainer.cfg, prompt)


def render_negative(trainer, what: str = "still") -> str:
    """trainer.negative_prompt for a render of that kind (a stand-in without the argument gives its one negative)."""
    return trainer.negative_prompt(what) if render_frames(trainer, what) > 1 else trainer.negative_prompt()


@dataclass
class RenderJob:
    prompt: str
    width: int
    height: int
    steps: int
    cfg_scale: float
    seed: int
    out_path: Path
    label: str  # e.g. "sample 2/4" or "probe face seed 1/2"
    kind: str = "sample"  # sample | face | body
    frames: int = 1  # above 1: a clip (a video model), saved beside out_path, which is its middle frame
    shown: str = ""  # the prompt as the user wrote it, for the log (a clip's prompt is wrapped with its length)
    # an edit sample (a dataset with control_dir): its cached text features (the edit caption read with the control
    # picture) and the control picture's cached latent, passed to the model as context_latents
    text_path: Path | None = None
    context_path: Path | None = None
    # a clip rendered with its sound (a family that makes sound: LTX-2.3), saved as an MP4 beside the animated WebP
    audio: bool = False
    person: str = ""  # per-person likeness: the person a probe render is of (its key)
    # an image-to-video family (Wan 2.2 I2V-A14B): the start picture (a picture or a video's first frame) it renders from
    start_image: str = ""
    # a MiniMax H3 sample clip on its first / last frame (sample_start_images / sample_end_images; start_image holds
    # the first): the picture it ends on, "" for none
    end_image: str = ""
    # a MiniMax H3 Ref2VA sample clip (sample_reference_images): its reference pictures; text_path then holds the
    # prompt's features read with them (h3/reference.py) and their row tags
    ref_images: tuple = ()
    ref_sizes: tuple = ()  # (w, h) of each reference picture as the model sees it
    # MiniMax-H3-Image training samples only (sample_speed_boost): the first steps render at half size (h3/speed_boost.py).
    # Probes, self-training pictures and LoRA tests never set it
    boost: bool = False
    # a training sample's own noise levels, the final 0 included (sample_sigmas): the sampler steps through these instead
    # of the family's schedule, and `steps` is their count. Only training samples set it, as `boost`
    sigmas: tuple = ()

    @property
    def shape_key(self):
        key = (self.width, self.height, self.cfg_scale != 1.0, self.frames, self.context_path is not None)
        if self.ref_images:  # (its own sequence length: each picture's grid)
            key = key + (tuple(self.ref_sizes) or (len(self.ref_images),),)
        if self.boost:  # (sample_speed_boost: its first steps trace a half-size grid as well, so its own graphs)
            key = key + ("boost",)
        return key + (True,) if self.audio else key


def distilled_steps_message(what: str, steps: int, grid: int, label: str) -> str:
    """The warning for samples or probes that render another number of steps than the fixed grid a model is distilled
    for (Arch.distilled_sample_steps): its schedule is read at in-between points, and Euler overcooks it."""
    return (f"{what} render {steps} steps, but {label} is distilled for {grid}: other counts interpolate its schedule "
            f"and Euler overcooks; set {grid}")


def reduce_render(img: Image.Image, factor: int) -> Image.Image:
    """sample_downscale: the rendered picture at 1/factor of its width and height, each new pixel the plain average of
    its factor x factor block (PIL's reduce, an area / box filter). A side that factor does not divide rounds up and
    its last block averages the pixels that are there. factor 1 (or less) returns the picture itself."""
    factor = int(factor)
    return img if factor <= 1 else img.reduce(factor)


EDIT_SAMPLES = 3  # edit runs: the first N pairs rendered at each sample point


def edit_sample_pairs(items, n: int = EDIT_SAMPLES) -> list:
    """The edit pairs an edit run samples: one item per training picture (its largest training size), plain pictures
    only (no crops, LoRA Isolation pairs or regularisation pictures), sorted by picture path, the first n."""
    best: dict[str, object] = {}
    for it in items:
        if it.ref is None or it.ref_latent_path is None or getattr(it, "reg", False) or it.category != "image" \
                or it.pair_side or it.frames > 1:
            continue
        key = str(it.image)
        have = best.get(key)
        if have is None or (it.width * it.height, it.width) > (have.width * have.height, have.width):
            best[key] = it
    return [best[k] for k in sorted(best)][:max(0, int(n))]


def edit_sample_name(prefix: str, step: int, index: int, image) -> str:
    """An edit sample's file name: edit_<stem> before the step, so the Monitor's step<NNNNNN>_<i>.png pattern still
    reads its step and number."""
    stem = re.sub(r"[^A-Za-z0-9-]+", "-", Path(str(image)).stem).strip("-")[:40] or "picture"
    return f"{prefix}edit_{stem}_step{step:06d}_{index}.png"


class _Board:
    """Combines per-GPU progress into the single status 'stage' line the WebUI shows."""

    def __init__(self, status, title: str):
        import threading

        self.status, self.title, self.parts, self.lock = status, title, {}, threading.Lock()
        self.written = 0.0  # when the line was last written (time.monotonic)

    def _line(self, device: str, text: str) -> str:
        self.parts[device] = text
        if len(self.parts) == 1 and not self.title:
            return text
        return " | ".join(([self.title] if self.title else []) +
                          [f"{d}: {t}" for d, t in sorted(self.parts.items())])

    def set(self, device: str, text: str) -> None:
        with self.lock:
            self.status.update(stage=self._line(device, text))
            self.written = time.monotonic()

    def step(self, device: str, text: str, k: int, total: int) -> None:
        """Denoising step k of `total`: written for a picture's first and last step and otherwise at most every
        BOARD_STEP_SECONDS (each write is the whole status.json); between those the line is only noted, for the next
        write of the status from anywhere."""
        note = getattr(self.status, "note", None)  # (a stand-in status may only have update)
        with self.lock:
            if note is not None and 1 < k < total and time.monotonic() - self.written < BOARD_STEP_SECONDS:
                note(stage=self._line(device, text))
                return
            self.status.update(stage=self._line(device, text))
            self.written = time.monotonic()


def setup_logging(job_dir: Path) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(job_dir / "train.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)


def cap_cpu_threads(quota=None, env=None) -> int | None:
    """PyTorch's CPU threads down to the container's CPU quota (machine.cpu_quota) when it starts more than that, so
    the work it does on the CPU (the gold face scorer with face_provider cpu, body and face models on the CPU) is not
    throttled to a crawl: on a vast.ai instance showing 24 CPUs with a quota of 11.5, embedding 111 reference faces
    with AdaFace took 19 min 38 s against 53 s on one with 96 CPUs and a quota of 23, with the container throttled in
    74% of its periods. Left alone when the user set OMP_NUM_THREADS / MKL_NUM_THREADS. Returns the new count, or
    None when nothing changed."""
    from . import machine

    try:
        quota = machine.cpu_quota() if quota is None else quota
        before = torch.get_num_threads()
        cap = machine.cpu_thread_cap(before, quota, env)
        if cap is None:
            return None
        torch.set_num_threads(cap)
    except Exception as e:  # noqa: BLE001  (never a reason for a run not to start)
        log.debug("CPU thread cap skipped: %s", e)
        return None
    log.info("CPU quota %.1f CPUs: PyTorch CPU threads %d -> %d", quota, before, cap)
    return cap


def prune_checkpoints(job_dir: Path, stem: str, keep: int, up_to: int | None = None, own=None,
                      lineage: int = 0) -> list[Path]:
    """Keep the newest `keep` step checkpoints of `stem` (<stem>_<step>.safetensors and its extra ranks
    <stem>_<step>_r<rank>.safetensors) in a job folder and delete the older ones. The final file, <stem>_best and
    the dropped / winner files are never numbered, so they are never touched. keep <= 0 keeps everything. Returns the
    files deleted.

    up_to: the run's current step: checkpoints numbered above it are left alone. own (the paths this run saved) and
    lineage (the step it resumed from, 0 for a fresh run): only those files, and the ones numbered up to lineage (the
    run it carries on), take part. An earlier run in the same job folder (a job name used again) keeps its files:
    counted in, they made the new run delete each checkpoint it had just saved, or one between them.

    An expert pair's files (<stem>_<step>_high_noise / _low_noise, ckptnames) are one checkpoint: kept or deleted
    together."""
    if keep <= 0:
        return []
    from . import ckptnames

    by_step: dict[int, list[Path]] = {}
    for p in Path(job_dir).iterdir():
        found = ckptnames.step_of(p.name, stem)
        if found is None or (up_to is not None and found > up_to):
            continue
        if own is not None and str(p) not in own and found > lineage:
            continue
        by_step.setdefault(found, []).append(p)
    gone = []
    for step in sorted(by_step)[: max(0, len(by_step) - keep)]:
        for p in by_step[step]:
            try:
                p.unlink()
                gone.append(p)
            except OSError as e:
                log.warning("Could not delete the old checkpoint %s: %s", p, e)
    return gone


def readable_loss(value: float, series: list) -> float:
    """A step's value for a chart with one value per step: the series' last one again when it is not finite (the step
    itself is left out), 0 before there is any."""
    return value if math.isfinite(value) else (series[-1] if series else 0.0)


def free_cuda():
    """Collect garbage and give every GPU's cached blocks back. One empty_cache covers every GPU the allocator has
    used; switching to each device first (as this did) made a CUDA context, about 0.3-0.5 GB, on cards the run never
    used (a probe GPU, a card ComfyUI is on)."""
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def without_frames(exc: BaseException) -> BaseException:
    """An error that is kept past its except block, without the frames that raised it (its causes' too): their local
    variables are the failed render's tensors. Log its traceback first."""
    e, seen = exc, set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        e.__traceback__ = None
        e = e.__cause__ or e.__context__
    return exc


def optimizer_carry(opt):
    """What a fine-tune's next window takes over from the last window's optimizer (Automagic's adapted lr), without
    the optimizer itself: holding that would keep the old window's weights, gradients and state on the GPU. None for
    no optimizer."""
    if opt is None:
        return None
    carry = SimpleNamespace()
    if hasattr(opt, "get_avg_learning_rate"):
        lr = float(opt.get_avg_learning_rate())
        carry.get_avg_learning_rate = lambda: lr
    return carry


def release_optimizer(opt) -> None:
    """Let an optimizer's parameters, gradients and state go now. A gradient hook (Keel, Automagic 3) makes a cycle,
    parameter -> hook -> optimizer -> parameter, that reference counting never frees: without this the old window
    of a fine-tune stayed on the GPU until Python's next full garbage collection, and the windows piled up."""
    if opt is None:
        return
    for h in getattr(opt, "_hook_handles", None) or []:
        h.remove()
    if hasattr(opt, "_hook_handles"):
        opt._hook_handles = []
    for g in opt.param_groups:
        for p in g["params"]:
            p.grad = None
        g["params"] = []  # whoever still names the old optimizer (the loop's LearningRateReader does, until its next
    opt.state.clear()     # read) must not hold the old window's fp32 weights through the next window's first step
    if hasattr(opt, "_param_group_index"):  # torch's own parameter -> group map (the Optimizers built on its base)
        opt._param_group_index = {}
    if hasattr(opt, "_param_pool_index"):  # Automagic 5's parameter -> vote pool map and its pools
        opt._param_pool_index = {}
        opt._pools = []


def pinned_rows(*modules) -> list[tuple]:
    """[(module, name, is_buffer, CPU copy)] of every tensor of these frozen modules, pinned where possible: what
    blockswap._set points them at while they wait in RAM (they never change, so nothing is copied back)."""
    rows = []
    for root in modules:
        for mod in root.modules():
            tensors = [(n, False, p) for n, p in mod.named_parameters(recurse=False) if p is not None]
            tensors += [(n, True, b) for n, b in mod.named_buffers(recurse=False) if b is not None]
            for name, is_buf, t in tensors:
                cpu = t.detach().to("cpu", copy=True)
                try:
                    cpu = cpu.pin_memory()
                except RuntimeError:  # no pinned memory left: pageable works, just slower to copy
                    pass
                rows.append((mod, name, is_buf, cpu))
    return rows


class ParkedModels:
    """The body scorer's frozen models, waiting in RAM while the run trains. park() is called before a training step;
    the next picture scored brings them back by itself (a forward pre-hook), once per scoring round. The modules stay
    the same objects, so a person's scorer (a shallow copy) shares them. Scoring and training both run in the trainer
    thread, one after the other, so no forward can be running when they are parked."""

    def __init__(self, models, device):
        self.models, self.device, self.rows, self.parked = list(models), torch.device(device), None, False
        for m in self.models:
            m.register_forward_pre_hook(lambda *_: self.restore())

    def park(self) -> None:
        if self.parked:
            return
        if self.rows is None:
            self.rows = pinned_rows(*self.models)
        self._point_at_ram()
        self.parked = True

    def _point_at_ram(self) -> None:
        from .blockswap import _set

        for mod, name, is_buf, cpu in self.rows:
            _set(mod, name, is_buf, cpu)  # the GPU copies are freed (the allocator reuses them for training)

    def restore(self) -> None:
        from .blockswap import _set

        if not self.parked:
            return
        try:
            for mod, name, is_buf, cpu in self.rows:
                _set(mod, name, is_buf, cpu.to(self.device, non_blocking=cpu.is_pinned()))
        except BaseException:  # out of memory half way: all of them wait in RAM again, for the next picture
            self._point_at_ram()
            raise
        self.parked = False


def unload_model(model) -> None:
    """Release a model fully, including accelerate dispatch hooks, so its VRAM is returned. Its tensors go to the
    meta device (dropped, not copied to RAM first: a 19 GB text encoder would otherwise pass through system memory);
    a model that cannot move there is moved to the CPU as before."""
    try:
        from accelerate.hooks import remove_hook_from_submodules

        remove_hook_from_submodules(model)
    except Exception:  # noqa: BLE001
        pass
    try:
        model.to("meta")
    except Exception:  # noqa: BLE001
        try:
            model.to("cpu")
        except Exception:  # noqa: BLE001
            pass
    del model
    free_cuda()


def _longest_text_path(items, pad_embeds) -> Path:
    """The cached caption with the most tokens, read from the file headers only (the family's pad_embeds, run on a
    meta tensor of that shape, says which dim is the sequence)."""
    from safetensors import safe_open

    def length(path) -> int:
        with safe_open(str(path), "pt") as f:
            shape = f.get_slice("embeds").get_shape()
        return pad_embeds([torch.empty(shape, device="meta")])[1].shape[1]

    return max({it.text_path for it in items} | {p for it in items for p in getattr(it, "alt_text_paths", [])}, key=length)


def load_text_embeds(cfg: TrainConfig, prompt: str) -> torch.Tensor:
    """The cached text features of a prompt a sample, probe or self-training render reads (never a training caption:
    those are read through the items' own paths): from the cache of the model that renders it (Arch.sampling_text_cfg:
    Anima Turbo's adapter is not Base's)."""
    from safetensors.torch import load_file

    return load_file(str(text_cache_path(get_arch(cfg).sampling_text_cfg(cfg), prompt)))["embeds"]


def policy_text_cfg(cfg: TrainConfig) -> TrainConfig:
    """cfg for a render that runs on the model that trains (the reward stage's policy), not on the sampling model: with no
    sampling model, load_text_embeds then reads the training model's text cache."""
    if not cfg.sample_model_path:
        return cfg
    import copy

    out = copy.copy(cfg)
    out.sample_model_path = ""
    return out


def stage_key(stage) -> str:
    """A stage line with its numbers taken out: "reward fine-tuning 3/100" and "4/100" are one stage."""
    import re

    return re.sub(r"\d+(?:[.,]\d+)*", "#", str(stage or ""))


class Status:
    """Writes a small JSON file the WebUI polls."""

    def __init__(self, path: Path):
        import threading

        self.path = path
        self.lock = threading.RLock()  # GPU worker threads report progress concurrently
        self.written = -math.inf  # when the file was last written (time.monotonic)
        self.data = {"stage": "starting", "step": 0, "total": 0, "loss": None, "avg_loss": None,
                     "elapsed": 0.0, "eta": None, "samples": [], "saved": [], "error": None, "done": False,
                     "losses": [], "states": [], "stage_since": time.time(), "stage_frac": None}
        self.write()

    def note(self, **kw):
        """update() without the write: the next write, whoever makes it, carries it. stage_since is when the stage began
        (the WebUI shows how long it has run) and stage_frac how far it is (0-1, None when unknown); both start over when
        the stage changes, counts in it aside ("3 of 9", "4/100")."""
        with self.lock:
            if "stage" in kw and stage_key(kw["stage"]) != stage_key(self.data.get("stage")):
                kw.setdefault("stage_since", time.time())
                kw.setdefault("stage_frac", None)
            self.data.update(kw)

    def update(self, every: float = 0.0, **kw):
        """note() and the write. every: write only when the last write is that many seconds ago (the figures of each
        optimizer step: a write is the whole file, which grows with the run's probes and samples)."""
        with self.lock:
            self.note(**kw)
            if every <= 0 or time.monotonic() - self.written >= every:
                self.write()

    def write(self):
        """Atomic replace with retries: on Windows a reader (the WebUI poll) can briefly lock the target."""
        with self.lock:
            self._write()

    def _write(self):
        payload = json.dumps(self.data)
        tmp = self.path.with_suffix(".tmp")
        for attempt in range(6):
            try:
                tmp.write_text(payload, encoding="utf-8")
                tmp.replace(self.path)
                self.written = time.monotonic()
                return
            except OSError:
                time.sleep(0.02 * (attempt + 1))
        try:  # last resort: non-atomic write; a torn read is handled by the UI's JSON error check
            self.path.write_text(payload, encoding="utf-8")
            self.written = time.monotonic()
        except OSError as e:
            log.debug("status write skipped: %s", e)


def side_job_kind(what: str) -> str:
    """The job a side job's name ("Saving at step 500") stands for, whatever its step: what its error is kept and taken
    away under. Every way to save, and to render samples or a probe, is one job each."""
    for word, kind in (("state", "state"), ("sav", "save"), ("sampl", "samples"), ("probe", "probe")):
        if word in what.lower():
            return kind
    return re.sub(r" (?:at|of) step \d+", "", what)


# These can be out on another GPU or PC: their side job also succeeds when it only starts one or finds none in yet, so
# what takes the result in clears the error (_side_job_worked), not the side job
SIDE_JOBS_ELSEWHERE = ("samples", "probe", "The sweep and maps results")


def dropout_unused(cfg) -> bool:
    """lora_dropout is set but the adapter has no part that it acts on: only a LoRA pair (alone or in a combined kind),
    DeLoRA and PSOFT drop their input (lora.LoRALinear._added)."""
    return (cfg.lora_dropout > 0 and not cfg.finetune and cfg.network_type not in ("lora", "delora", "psoft")
            and not has_part(cfg.network_type, "lora"))


def network_metadata(kind: str, rank: int, alpha: float, factor: int, block: int, constraint: float) -> dict:
    """ss_network_dim / ss_network_alpha of a saved adapter: a LoKr's factor, an OFT's or BOFT's block size and
    constraint, else the rank and alpha. A DeLoRA, PSOFT or HRA file is a plain LoRA at scale 1: alpha = rank."""
    kind = lora_mod.meta_kind(kind)
    return {"ss_network_dim": str({"lokr": factor, "oft": block, "boft": block}.get(kind, rank)),
            "ss_network_alpha": str({"lokr": 1.0, "oft": constraint, "boft": constraint, "delora": float(rank),
                                     "psoft": float(rank), "hra": float(rank)}.get(kind, alpha))}


def arch_metadata(arch) -> dict:
    """The architecture entries of a saved LoRA's metadata (Arch.lora_metadata; an arch-like stub: modelspec only),
    with ss_base_model_version (the key the A1111 / kohya tools read): the family's own, else its modelspec name."""
    own = getattr(arch, "lora_metadata", None)
    meta = dict(own()) if own is not None else {"modelspec.architecture": arch.modelspec}
    if version := getattr(arch, "modelspec", ""):
        meta.setdefault("ss_base_model_version", version)
    return meta


def prediction_metadata(arch, cfg) -> dict:
    """What the file of a run also says about its model's prediction type (SDXL v-prediction; else nothing)."""
    own = getattr(arch, "prediction_metadata", None)
    return own(cfg) if own is not None else {}


def _shift_logit(s: torch.Tensor, logit_shift: float) -> torch.Tensor:
    """Apply the curriculum shift in logit space to an arbitrary sigma sample (keeps it in (0, 1))."""
    if logit_shift == 0.0:
        return s
    s = s.clamp(1e-4, 1 - 1e-4)
    return torch.sigmoid(torch.log(s / (1 - s)) + logit_shift)


class TimestepStrata:
    """timestep_buckets (musubi-tuner's num_timestep_buckets): stratified sigma draws. The unit interval is cut into N
    equal buckets and every N draws in a row take one value from each, in a shuffled order (a fresh deck of the N
    buckets each time one runs out), so a short run or a small dataset covers the sampling curve evenly instead of by
    luck. The values then go through the timestep mode's own curve (its inverse CDF: a normal draw is ndtri(u)), so
    the curve's shape is unchanged; only where on it the steps land is evened out. musubi-tuner deals the buckets per
    epoch; here the deck runs over the whole run, so every N draws are even whatever the epoch length."""

    def __init__(self, n: int):
        self.n = int(n)
        self.deck: list[int] = []

    def uniform(self, k: int, gen: torch.Generator) -> torch.Tensor:
        idx = []
        for _ in range(k):
            if not self.deck:
                self.deck = torch.randperm(self.n, generator=gen).tolist()
            idx.append(self.deck.pop())
        u = (torch.tensor(idx, dtype=torch.float64) + torch.rand(k, generator=gen, dtype=torch.float64)) / self.n
        return u.clamp(1e-6, 1 - 1e-6).float()

    def state_dict(self) -> dict:
        return {"n": self.n, "deck": list(self.deck)}

    def load_state_dict(self, state: dict | None) -> None:
        if state and int(state.get("n", 0)) == self.n:  # (another bucket count starts a fresh deck)
            self.deck = [int(i) for i in state["deck"]]


def make_strata(cfg: TrainConfig) -> TimestepStrata | None:
    """The run's (or a race configuration's) bucket deck, or None when timestep_buckets is off."""
    if cfg.timestep_buckets < 2:
        return None
    if cfg.timestep_sampling == "reference":
        try:
            curriculum = get_arch(cfg).reference_exact_curriculum  # SDXL: its uniform timestep draw is bucketed
        except Exception:  # noqa: BLE001  (a config the family cannot be guessed for: the plain rule)
            curriculum = False
        if not curriculum:
            log.warning("timestep_buckets: the reference sampler draws the model family's own way; its draws are not "
                        "bucketed")
            return None
    log.info("Timestep buckets: %d (every %d draws cover the sampling curve evenly)", cfg.timestep_buckets,
             cfg.timestep_buckets)
    return TimestepStrata(cfg.timestep_buckets)


_RESOLUTION_SHIFT_WARNED = False


def resolution_shift(cfg: TrainConfig, tokens: int, arch=None) -> float:
    """resolution_shift's factor exp(mu) for an image of `tokens` latent cells (Arch.resolution_mu), 1.0 when the image
    size is unknown (tokens < 1: a warning, once)."""
    global _RESOLUTION_SHIFT_WARNED
    if tokens < 1:
        if not _RESOLUTION_SHIFT_WARNED:
            _RESOLUTION_SHIFT_WARNED = True
            log.warning("resolution_shift: the image size is not known here (0 tokens); no resolution shift applied")
        return 1.0
    return math.exp((arch or get_arch(cfg)).resolution_mu(tokens))


def resolution_shift_note(cfg: TrainConfig, arch) -> list[tuple[str, str]]:
    """What the trainer says once at the start of a run with resolution_shift on, as (level, text) lines."""
    if not cfg.resolution_shift:
        return []
    if arch.reference_sigmas_exact:  # (sample_sigmas skips the shift for these: SDXL, Ostris MGIT, MiniMax-H3-Image)
        return [("warning", f"resolution_shift has no effect on {arch.label}: it trains on its own sampling noise levels "
                            "as drawn")]
    if cfg.timestep_sampling == "reference":
        return [("warning", "resolution_shift has no effect with timestep_sampling: reference: the reference curve "
                            "already carries the model family's own shift")]
    sizes = sorted({max(0.01, float(mp)) for mp in cfg.resolutions}) or [1.0]
    lo, hi = sizes[0], sizes[-1]

    def at(mp: float) -> str:
        side = math.sqrt(mp) * 1024  # pixels a side; one token is a 16 px cell
        return f"x{math.exp(arch.resolution_mu(max(1, round(mp * 1024 * 1024 / 256)))):.2f} at {side:.0f} px"

    text = at(lo) if lo == hi else f"{at(lo)} .. {at(hi)}"
    return [("info", f"Resolution shift: {text} (on top of timestep_shift {cfg.timestep_shift:g})")]


def sample_sigmas(cfg: TrainConfig, n: int, gen: torch.Generator, logit_shift: float = 0.0, tokens: int = 0,
                  arch=None, strata: TimestepStrata | None = None) -> torch.Tensor:
    """tokens: the batch's image token count (H/16 x W/16), which the architectures' own recipes depend on. strata:
    timestep_buckets' deck (make_strata); None draws freely, as every run without it always has."""
    mode = cfg.timestep_sampling
    if mode == "reference":
        arch = arch or get_arch(cfg)
        if arch.reference_sigmas_exact:
            if arch.reference_exact_curriculum:  # SDXL: the model's own timesteps, s(t) exactly, through the run's
                # curriculum (logit shift, timestep_shift) and the strata's draw
                u = strata.uniform(n, gen) if strata is not None else None
                return arch.reference_sigmas(n, gen, tokens, logit_shift, u=u, timestep_shift=cfg.timestep_shift,
                                             cfg=cfg)
            # a step-distilled model's own sampling sigmas, used as drawn; clean_share
            # alone moves steps between them (MiniMaxH3ImageArch.reference_sigmas), not the curriculum's shift
            return arch.reference_sigmas(n, gen, tokens, logit_shift if cfg.clean_share else 0.0)
    if strata is not None and mode != "reference":
        u = strata.uniform(n, gen)
        rand, randn = (lambda: u), (lambda: torch.special.ndtri(u))
    else:
        rand, randn = (lambda: torch.rand(n, generator=gen)), (lambda: torch.randn(n, generator=gen))
    if mode == "uniform":
        s = _shift_logit(rand(), logit_shift)
    elif mode == "reference":  # the model family's own training recipe (Bria's trainer / the MOSS-Image report)
        s = _shift_logit((arch or get_arch(cfg)).reference_sigmas(n, gen, tokens), logit_shift)
    elif mode == "logit_normal":
        s = torch.sigmoid(randn() * cfg.logit_std + cfg.logit_mean + logit_shift)
    elif mode == "sigmoid":
        s = torch.sigmoid(randn() * cfg.sigmoid_scale + logit_shift)
    elif mode == "logsnr":  # style-friendly (arXiv 2411.14793): log-SNR ~ N(mean, std); SNR = ((1 - s) / s)^2
        logsnr = randn() * cfg.logsnr_std + cfg.logsnr_mean
        s = torch.sigmoid(-logsnr / 2 + logit_shift)
    elif mode == "identity":  # detail-heavy: logit-normal with mean -0.5 (median sigma ~0.38)
        s = torch.sigmoid(randn() * 1.0 - 0.5 + logit_shift)
    elif mode == "content":  # ai-toolkit style cubic sampling toward low noise (structure/identity)
        s = _shift_logit(rand() ** cfg.content_power, logit_shift)
    elif mode == "style":  # mirror: toward high noise
        s = _shift_logit(1 - rand() ** cfg.content_power, logit_shift)
    elif mode == "shift":  # legacy alias: uniform + timestep_shift
        s = _shift_logit(rand(), logit_shift)
    else:
        raise ValueError(f"Unknown timestep_sampling {mode}")
    if cfg.timestep_shift != 1.0:
        s = cfg.timestep_shift * s / (1 + (cfg.timestep_shift - 1) * s)
    # the family's own image-size shift, on top of timestep_shift (shifts multiply); not for families trained on their
    # own exact noise levels (SDXL, MiniMax-H3-Image), where capabilities.py greys it out as having no effect
    if cfg.resolution_shift and mode != "reference" and not (arch := arch or get_arch(cfg)).reference_sigmas_exact:
        rs = resolution_shift(cfg, tokens, arch)
        if rs != 1.0:
            s = rs * s / (1 + (rs - 1) * s)
    if cfg.sigma_min > 0.0 or cfg.sigma_max < 1.0:
        s = cfg.sigma_min + (cfg.sigma_max - cfg.sigma_min) * s
    # a family whose schedule does not cover (0, 1) (SDXL's epsilon models: about 0.03 to 0.94) has its levels moved
    # into what it covers, not cut off at the ends
    lo, hi = (arch or get_arch(cfg)).sigma_bounds(cfg)
    bounded = (lo, hi) != (0.0, 1.0)
    if bounded:
        s = lo + (hi - lo) * s
    # snap to the 1000-step training grid (sigma = k/1000, k in [1,1000])
    s = (s * 1000).round().clamp(1, 1000) / 1000
    return s.clamp(lo, hi) if bounded else s  # (the snap can step just outside the bounds)


def pairs_sigma(cfg: TrainConfig) -> bool:
    """Whether a step's micro-batches share one sigma (Keel's keel_pair_sigma)."""
    return effective_optimizer(cfg)[0] in KEEL and bool(cfg.keel_pair_sigma)


def audio_trains(cfg: TrainConfig) -> bool:
    """A batch with sound runs its audio stream and trains the audio LoRA layers (audio_loss_weight above 0). At 0 it
    trains as a silent batch: no audio stream, the audio layers masked (Trainer._still_mask), no weight noise on
    them."""
    return float(getattr(cfg, "audio_loss_weight", 1.0)) > 0.0


def audio_only_batch(batch) -> bool:
    """A batch of sound recordings (Item.audio_only: MiniMax H3): its video side is zeros and only the sound's loss
    trains. The bucket key keeps them apart from every other item, so a batch is all recordings or none."""
    return bool(batch) and all(getattr(it, "audio_only", False) for it in batch)


# MiniMax H3's audio preservation pass (audio_preservation_weight): its clip is 56 frames (17n + 5, n = 3: 2.3 s, 17
# latent frames, 93 audio latent frames per channel; musubi-tuner's default) on a zeros video side of 128 px, the size a
# sound recording's has (h3/audio.py RECORDING_SIDE)
AUDIO_KEEP_FRAMES = 56
AUDIO_KEEP_SIDE = 128


def audio_keep_due(cfg: TrainConfig, arch, batch, sound, step: int) -> bool:
    """Does MiniMax H3's audio preservation pass follow this batch: audio_preservation_weight above 0, a batch without
    sound (stills or silent clips, and a clip's sound left out at audio_loss_weight 0; never sound recordings) and a
    step that audio_preservation_every picks?"""
    if float(getattr(cfg, "audio_preservation_weight", 0.0) or 0.0) <= 0.0:
        return False
    if getattr(arch, "name", None) != "minimax_h3" or sound is not None or audio_only_batch(batch):
        return False
    return int(step) % max(1, int(getattr(cfg, "audio_preservation_every", 1) or 1)) == 0


def audio_keep_inputs(seed: int, step: int, keys, latent_frames: int, rows: int, channels: int, side: int,
                      arch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The audio preservation pass's inputs for a batch of len(keys) items: (its video side [n, 24, T, s, s], a zeros
    clip noised to sigma, bf16; made-up sound [n, rows, channels] noised to the audio's level at sigma, bf16; the video
    sigmas [n]). The sound's clean rows and both noises are Gaussian and each item's level is a uniform base time on
    the two schedulers' shifts (12 for the video, 3 for the audio), as musubi-tuner's pass draws them. They come from a
    generator of their own, seeded by the run's seed, the step and the batch's items, so the run's random streams are
    untouched and a resume or an out-of-memory retry draws the same."""
    from .h3.model import SHIFT_VIDEO, shift_sigma

    n = len(keys)
    tag = f"{int(seed)}:{int(step)}:" + "|".join(str(k) for k in keys)
    gen = torch.Generator().manual_seed(zlib.crc32(tag.encode("utf-8")) ^ 0x4A75D10)
    clean = torch.randn(n, rows, channels, generator=gen)
    a_noise = torch.randn(n, rows, channels, generator=gen)
    cells = side // 16
    v_noise = torch.randn(n, 24, int(latent_frames), cells, cells, generator=gen)
    base = torch.rand(n, generator=gen).clamp(1e-4, 1.0 - 1e-4)
    sigma = shift_sigma(base, SHIFT_VIDEO)
    audio, _ = noise_audio(arch, sigma, clean, a_noise)
    video = (sigma.view(-1, 1, 1, 1, 1) * v_noise).to(torch.bfloat16)  # (1 - s) * 0 + s * noise
    return video, audio, sigma


def noise_audio(arch, sigma: torch.Tensor, a_lat: torch.Tensor, a_noise: torch.Tensor):
    """(a batch's audio latents noised to its level, the audio's target) at the batch's video sigmas [B]: the audio runs
    at arch.audio_sigma(sigma) (MiniMax H3: shift 3 beside the video's 12, the level the model's own audio time
    embedding reads; LTX: the same sigma). The target is the noise-ward velocity, as for the video."""
    sa = arch.audio_sigma(sigma.to(torch.float32)).view(-1, 1, 1).to(a_lat.dtype)
    return ((1 - sa) * a_lat + sa * a_noise).to(torch.bfloat16), a_noise - a_lat


def jobs_with_sound(per_rep, at: int = 12) -> bool:
    """Does one of a step's jobs (per model copy, its batches) carry sound (the job's entry `at`: 12 in the trainer's
    jobs, 11 in race_parallel's; left out when audio_trains is false)?"""
    return any(len(job) > at for jobs in per_rep for job in jobs)


def sigma_tokens(arch, latents: torch.Tensor) -> int:
    """The token count a batch's sigma draw reads: one frame's latent cells (the shifts are per picture), or every
    latent frame's for a family whose recipe shifts by the clip's whole video (Arch.sigma_tokens_all_frames:
    LTX-2.3)."""
    if getattr(arch, "sigma_tokens_all_frames", False):
        return int(latents[0, 0].numel())
    return latents.shape[-2] * latents.shape[-1]


def draw_sigmas(cfg: TrainConfig, n: int, gen: torch.Generator, shift: float, tokens: int, arch,
                step_sigma: torch.Tensor | None, strata: TimestepStrata | None = None, expert: tuple | None = None):
    """A micro-batch's sigmas: sample_sigmas, or the step's one sigma repeated when pairs_sigma(cfg) (drawn with the
    step's first micro-batch). Returns (sigma [n], the step's sigma to carry to the next micro-batch, or None).
    expert: (name, boundary) of the expert that trains this step (Wan 2.2 A14B): drawn inside its range instead
    (wan22.pair.expert_sigmas), the curriculum shift and the timestep settings left out."""
    if step_sigma is not None:
        return step_sigma.expand(n).clone(), step_sigma
    if expert is not None:
        from .wan22.pair import expert_sigmas

        def draw(k):
            return expert_sigmas(k, gen, expert[0], expert[1], strata)
    else:
        def draw(k):
            return sample_sigmas(cfg, k, gen, shift, tokens=tokens, arch=arch, strata=strata)
    if pairs_sigma(cfg):  # (a bucketed run draws the one sigma alone: the others would leave the deck unused)
        sigma = draw(1 if strata is not None else n)
        step_sigma = sigma[:1].clone()
        return step_sigma.expand(n).clone(), step_sigma
    return draw(n), None


def step_grad_norm(params, max_norm: float) -> float | None:
    """The step's gradient norm before clipping (the gradients clipped to max_norm when it is above 0), for the log and
    the Monitor; None when it is not finite (the step's update is then garbage, and JSON has no NaN)."""
    if max_norm > 0:
        total = torch.nn.utils.clip_grad_norm_(params, max_norm)
    else:
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return None
        total = torch.nn.utils.get_total_norm(grads)
    value = float(total)
    return value if math.isfinite(value) else None


def bad_gradients(params, norm: float | None) -> bool:
    """True when the step's gradients hold a NaN or an infinity (step_grad_norm's None, which also means no gradients
    at all). A clip spreads one such value to every parameter, and the optimizer's moments keep it for good, so the
    trainer leaves that step out."""
    return norm is None and any(p.grad is not None for p in params)


BAD_STEP_NAMED = 4  # pictures the line about a step left out names before "and N more"


def bad_step_pictures(per_copy: list, lists: list) -> str:
    """The pictures to name in the line about a step left out: those of the batches whose own loss was not finite, or,
    when every loss was (the backward pass broke), all of the step's. per_copy: each model copy's jobs (job[1] is the
    batch); lists: their work_list results."""
    pairs = [(job[1], res[0]) for jobs, done in zip(per_copy, lists) for job, (res, _, _) in zip(jobs, done)]
    broken = [batch for batch, loss in pairs if not math.isfinite(loss)] or [batch for batch, _ in pairs]
    names = list(dict.fromkeys(Path(str(it.key)).name for batch in broken for it in batch))
    more = len(names) - BAD_STEP_NAMED
    return ", ".join(names[:BAD_STEP_NAMED]) + (f" and {more} more" if more > 0 else "")


def format_grad_norm(norm: float | None, max_norm: float) -> str:
    """The log line's gradient norm: "0.412", "3.20 (clipped)" above max_grad_norm, "nan" when not finite."""
    if norm is None:
        return "nan"
    return f"{norm:.3g} (clipped)" if 0 < max_norm < norm else f"{norm:.3g}"


def round_norms(norms: list) -> list:
    """Gradient norms for the status file: 4 significant digits (they span decades), None kept."""
    return [None if v is None else float(f"{v:.4g}") for v in norms]


def loss_weight(cfg: TrainConfig, sigma: torch.Tensor) -> torch.Tensor:
    if cfg.loss_weighting == "none":
        return torch.ones_like(sigma)
    if cfg.loss_weighting == "sigma_sqrt":
        return (sigma ** -0.5).clamp(max=10.0) * 0.5
    if cfg.loss_weighting == "min_snr":
        snr = ((1 - sigma) / sigma) ** 2
        return (snr.clamp(max=5.0) / (snr + 1)).clamp(min=1e-3)
    raise ValueError(f"Unknown loss_weighting {cfg.loss_weighting}")


def _adam_betas(cfg: TrainConfig) -> tuple[float, float]:
    """adamw / adamw8bit's betas: adam_beta1 and adam_beta2 (0.9 and 0.99 unless set)."""
    return (float(cfg.adam_beta1), float(cfg.adam_beta2))


def build_optimizer(cfg: TrainConfig, params, pairs=None, ref_norms=None, scales=None, start_lr: float | None = None):
    """`params` may be a list of tensors or a list of param-group dicts (LoRA+). `pairs`: the (lora_down, lora_up)
    pairs among them (lora.lora_pairs), which Keel preconditions; the other optimizers ignore them. `ref_norms` and
    `scales`: each pair's frozen-weight norm and alpha / rank, for Hull. `start_lr`: the rate Automagic and Keel start
    at when it is not the run's learning_rate (a fine-tune's next window); their floor stays the run's."""
    name, lr, wd = trained_optimizer(cfg)  # (the optimizer effective_optimizer picks, with lr_alpha_scale applied)
    if name not in ("adamw", "adamw8bit") and (cfg.adam_beta1, cfg.adam_beta2, cfg.adam_eps) != (0.9, 0.99, 1e-8):
        log.info("adam_beta1 / adam_beta2 / adam_eps are ignored with %s (they set adamw and adamw8bit only)", name)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=_adam_betas(cfg),
                                 eps=float(cfg.adam_eps))
    if name == "adamw8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=wd,
                                   betas=_adam_betas(cfg), eps=float(cfg.adam_eps))
    if name in ("muon", "normuon"):  # LoRA+ groups keep their own lr: lora_up's step is ratio x lora_down's
        from .optimizers.muon import Muon

        edge = sorted(set(cfg.resolved_lora_targets()) & set(MUON_EDGE_TARGETS))
        if edge:
            log.warning("%s orthogonalizes the %s layers like the blocks' (untested): Muon's authors, Moonshot and "
                        "OneTrainer keep embedders, the timestep modulation, the text projection and the final layer "
                        "on AdamW. Race it against %s without them if they matter.", name, ", ".join(edge), name)
        if name == "normuon":
            log.info("normuon is experimental and untested in RulZ AI Trainer")
        return Muon(params, lr=lr, weight_decay=wd, normuon=name == "normuon")
    if name == "adafactor" and cfg.steps_in_backward():  # the same maths, each layer stepped in the backward pass
        from .optimizers.adafactor_backward import BackwardAdafactor

        return BackwardAdafactor(params, lr=lr, weight_decay=wd)
    if name == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(params, lr=lr, scale_parameter=False, relative_step=False,
                         warmup_init=False, weight_decay=wd)
    if name == "came":  # LoRA+ groups (dicts with their own lr) pass through and keep their rates
        from .optimizers.came import CAME

        top = max([lr] + [float(g.get("lr", lr)) for g in params if isinstance(g, dict)])  # LoRA+ groups too
        if top > 1e-4:
            log.warning("came at learning rate %g: its steps run larger than AdamW's at the same rate (4 to 30 times on Fizgig's LoRA-shaped test), so an AdamW-sized rate can overtrain; Fizgig uses 5e-5", top)
        log.info("came is untested on a real model in RulZ AI Trainer")
        return CAME(params, lr=lr, weight_decay=wd)
    if name == "prodigyplus":  # Prodigy + Schedule-Free: lr 1.0 is a multiplier on the rate it finds
        from .optimizers.prodigy_plus import ProdigyPlusScheduleFree

        if lr != 1.0:  # (validate refuses it; a race row or a direct caller is told once)
            log.warning("prodigyplus finds its own learning rate: learning_rate %g is a multiplier on it (1.0 is the "
                        "setting)", lr)
        # the recipe's options, then any the args name (weight decay: the Weight decay field)
        kw = {**parse_prodigyplus_args(PRODIGYPLUS_DEFAULT_ARGS), **parse_prodigyplus_args(cfg.prodigyplus_args)}
        log.info("prodigyplus (Prodigy + Schedule-Free): learning rate %g x the rate it finds, weight decay %g, %s; "
                 "saves, samples and probes use its averaged weights", lr, wd, " ".join(f"{k}={v}" for k, v in kw.items()))
        return ProdigyPlusScheduleFree(params, lr=lr, weight_decay=wd, **kw)
    if name == "hull":
        from .optimizers.hull import Hull

        if params and isinstance(params[0], dict):
            if len(params) > 1:
                log.warning("lora_plus_ratio is ignored with hull (its balanced frame sets both factors' steps)")
            params = [p for g in params for p in g["params"]]
        if cfg.weight_decay:
            log.info("weight_decay is ignored with hull (it pulls the LoRA back toward the base model)")
        if cfg.loss_weighting == "min_snr":
            log.warning("loss_weighting min_snr weights sigma 0.9 at about 1/64 of sigma 0.3: hull's noise levels are "
                        "meant to keep their natural shares")
        if cfg.hull_state_dtype != "fp32":  # saved configs hold bf16: a rebalance multiplied its rounding into the step
            log.warning("hull_state_dtype %s is ignored: hull's momentum is fp32", cfg.hull_state_dtype)
        return Hull(params, pairs=pairs, ref_norms=ref_norms, scales=scales, lr=cfg.hull_rho,
                    betas=tuple(cfg.hull_betas), state_dtype="fp32", clip=cfg.hull_clip,
                    factor_cap=cfg.hull_factor_cap, safety_cap=cfg.hull_safety_cap, gain_max=cfg.hull_gain_max,
                    ns_iters=cfg.hull_ns_iters, damping=cfg.hull_damping, seed=cfg.seed,
                    face_safe=cfg.hull_face_safe, retreat=cfg.hull_retreat)
    if name in AUTOMAGIC:
        group_names, depth_ordered = None, True  # what pool_rates calls each param group
        if params and isinstance(params[0], dict):
            if {g.get("name") for g in params} <= {"lora", "lora_down", "lora_up"}:  # Automagic owns its lr: collapse
                if len(params) > 1:  # the LoRA+ groups
                    log.warning("lora_plus_ratio is ignored with %s (it adapts each group's lr itself)", name)
                    depth_ordered = False  # (every lora_down, then every lora_up)
                params = [p for g in params for p in g["params"]]
            else:  # automagic_groups: by_type, each layer type adapts its own lr from the shared start (Wan
                # 2.2 A14B: each expert's groups of its own, pair_param_groups)
                group_names = [rate_group_name(g.get("name")) for g in params]
                params = [{"params": g["params"]} for g in params]
        floor = automagic_floor(cfg)
        if cfg.automagic_lr_reset:
            reset_target = float(cfg.automagic_lr_reset_to) if cfg.automagic_lr_reset_to > 0 else float(cfg.learning_rate)
            if reset_target < floor:
                log.warning("automagic_lr_reset: reset value %g is below the floor (Min lr %g); the reset will land "
                            "on %g (lower automagic_min_lr to allow a lower reset)", reset_target, floor, floor)
        on_a5 = name in ON_A5
        kw = dict(lr=cfg.learning_rate if start_lr is None else start_lr, min_lr=floor, max_lr=cfg.automagic_max_lr,
                  weight_decay=cfg.weight_decay, fused=False)
        if not on_a5:  # Automagic 3's sign history and trust region (Automagic 5 has neither)
            kw.update(polarity_history=cfg.automagic_polarity_history, clip_threshold=cfg.automagic_clip_threshold)
        else:  # Automagic 5's stochastic rounding: its own stream from the run's seed, not the global one
            kw.update(seed=int(cfg.seed), auto_pools=bool(cfg.automagic_depth_rates))
        if cfg.automagic_momentum > 0:
            if name == "automagic5":  # upstream's step since e933faf: its beta2 goes with its momentum
                kw.update(beta1=float(cfg.automagic_momentum), beta2=0.99)
                log.info("automagic5: momentum %g (the step follows about the last %d updates; experimental)",
                         cfg.automagic_momentum, round(1 / (1 - cfg.automagic_momentum)))
            else:
                log.warning("automagic_momentum is ignored with %s (automagic5 only)", name)
        if name in KEEL:
            from .optimizers.keel import Keel3, Keel5

            fb = name in KEEL_FB  # the face-and-body version: the body share and the magnitude vote
            if cfg.keel_lookahead and cfg.keel_lookahead_lr_to > 0 and cfg.keel_lookahead_lr_to < floor:
                log.warning("keel_lookahead_lr_to: pull value %g is below the floor (Min lr %g); pulls will land "
                            "on %g (lower automagic_min_lr to allow a lower value)",
                            cfg.keel_lookahead_lr_to, floor, floor)
            for n_sw, (_, sw_lr) in enumerate(cfg.lookahead_switches(), 1):
                if 0 < sw_lr < floor:
                    log.warning("keel_lookahead_switch%d_lr: pull value %g is below the floor (Min lr %g); that pull "
                                "will land on %g (lower automagic_min_lr to allow a lower value)", n_sw, sw_lr, floor,
                                floor)
            if on_a5:
                log.info("%s is Keel on Automagic 5, which ostris marks experimental (expect changes upstream)", name)
                kw.update(history=cfg.keel_history)
            elif cfg.keel_history > 0:
                log.warning("keel_history is ignored with %s (the history gate reads Automagic 5's recent moves: use "
                            "%s)", name, "keel5_fb" if fb else "keel5")
            opt = (Keel5 if on_a5 else Keel3)(params, pairs=pairs, gauge=cfg.keel_gauge, gauge_eps=cfg.keel_gauge_eps,
                       cautious=cfg.keel_cautious, bands=cfg.keel_bands,
                       band_weights=keel_band_weights(cfg.keel_band_weights, cfg.keel_bands),
                       consensus=cfg.keel_consensus, consensus_power=cfg.keel_consensus_power,
                       consensus_mode=keel_consensus_mode(cfg.keel_consensus_mode, name),
                       lookahead=cfg.keel_lookahead, lookahead_pullback=cfg.keel_lookahead_pullback,
                       lookahead_lr=cfg.keel_lookahead_lr, lookahead_lr_to=cfg.keel_lookahead_lr_to,
                       lookahead_lock=cfg.keel_lookahead_lock, lookahead_grace=cfg.keel_lookahead_grace,
                       face_gain=cfg.keel_face_gain, face_gain_max=cfg.keel_face_gain_max,
                       face_gain_beta=cfg.keel_face_gain_beta, body_weight=cfg.keel_body_weight if fb else 0.0, **kw)
            if fb and cfg.keel_lookahead and cfg.face_weight != cfg.body_weight:
                log.info("%s: the lookahead follows the probes' combined score, weighted face %g / body %g "
                         "(face_weight, body_weight); set them equal for an equal focus", name, cfg.face_weight,
                         cfg.body_weight)
        elif name == "automagic5":
            from .optimizers.automagic5 import Automagic5

            log.info("automagic5 is experimental upstream (ostris: \"expect breaking changes and bugs\")")
            opt = Automagic5(params, **kw)
        else:
            from .optimizers.automagic3 import Automagic3

            opt = Automagic3(params, **kw)
        opt.group_names, opt.depth_ordered = group_names, depth_ordered
        return opt
    raise ValueError(f"Unknown optimizer {cfg.optimizer}")


def rate_group_name(name) -> str:
    """A param group's name as the Monitor shows it: "attn", "high attn" (Wan 2.2 A14B's high.attn), "high" (its
    high.lora: one group for the whole expert)."""
    return " ".join(x for x in str(name or "").split(".") if x and x != "lora")


def pair_param_groups(injected: dict, cfg: TrainConfig, name: str, lr: float, group_of=None,
                      oft_ratio: float | None = None, lokr_ratio: float | None = None) -> list[dict]:
    """Wan 2.2 A14B's param groups: each expert's adapter (names high.* / low.*) in groups of its own, named
    "<expert>.<group>", so nothing an optimizer keeps per group (Automagic's and Keel's adapted lr, which
    reset_lr_at_ceiling writes into every parameter of a group) is shared by the expert that trains and the idle one.
    The groups within an expert are the ones a single model gets: one group with Automagic / Keel (by_type: one per
    layer type), LoRA+'s down / up pair, scaled OFT's block sizes otherwise. `name`: the optimizer (trained_optimizer).
    Automagic 5 splits each group into vote pools of its own, so no pool spans the two experts either. `oft_ratio` /
    `lokr_ratio` (default: the config's two lr ratios; _make_optimizer passes 1 for a self-tuning optimizer)."""
    from .wan22.pair import split_adapter

    oft_ratio = cfg.oftlora_oft_lr_ratio if oft_ratio is None else oft_ratio
    lokr_ratio = cfg.combined_lokr_lr_ratio if lokr_ratio is None else lokr_ratio

    groups = []
    for expert, sub in split_adapter(injected).items():
        if name in AUTOMAGIC and cfg.automagic_groups == "by_type" and group_of is not None:
            own = lora_mod.lora_param_groups_by(sub, cfg.learning_rate, group_of)
        elif name in AUTOMAGIC:  # (one adapted lr per expert, as build_optimizer collapses a single model's groups)
            own = [{"params": list(lora_mod.lora_parameters(sub)), "lr": lr, "name": "lora"}]
        else:
            oft_scaled = bool(cfg.oft_scaled_lr) and name not in AUTOMAGIC + ("hull",)
            own = lora_mod.lora_param_groups(sub, lr, cfg.lora_plus_ratio, oft_scaled=oft_scaled,
                                             oft_ratio=oft_ratio, lokr_ratio=lokr_ratio)
        groups += [{**g, "name": f"{expert}.{g['name']}"} for g in own if g["params"]]
    return groups


def limit_step_mult(cfg: TrainConfig, mult: float) -> float:
    """A step's lr multiplier: nothing loss-driven may raise Hull's step."""
    return min(mult, 1.0) if cfg.optimizer.lower() == "hull" else mult


LR_FLOOR_WARN_STEPS = 100  # steps the adapted lr sits on its floor before the run says so


def lr_at_floor(optimizer, lr_now: float) -> bool:
    """True when a self-tuning optimizer's average adapted lr is on (within 5% of) its floor."""
    groups = getattr(optimizer, "param_groups", None) or []
    floor = groups[0].get("min_lr") if groups else None
    return floor is not None and lr_now <= float(floor) * 1.05


@torch.no_grad()
def reset_lr_at_ceiling(optimizer, reset_lr: float, counter: torch.Tensor | None = None,
                        idle: set | None = None) -> torch.Tensor | None:
    """Automagic 3/5 and Keel: when a param group's adapted lr has reached its ceiling (max_lr), write `reset_lr`
    (0 = the group's start lr; clamped to [min_lr, max_lr]) in place into every mirror tensor of that group and add
    the hit to the on-device integer `counter`. No host sync; each group resets on its own, and with Automagic 5 (one
    lr per vote pool) each pool. idle: id() of parameters that did not train this step (Wan 2.2 A14B's idle expert, in
    groups of its own): a group of them alone is left as it was. (Not read from .grad: these optimizers clear the
    gradients inside step().)"""
    for group, params in lrtaper.rate_units(optimizer):
        max_lr = group.get("max_lr")
        if max_lr is None:
            continue
        if idle and params and all(id(p) in idle for p in params):
            continue
        min_lr = float(group.get("min_lr", 0.0))
        by_dev: dict = {}
        rep = None
        locked = False
        for p in params:
            st = optimizer.state.get(p)
            if st is not None and "locked_max_lr" in st:  # Keel's Pull lowers Max lr has taken this group over
                locked = True
                break
            if st is not None and "lr" in st:
                lr_t = st["lr"]
                if rep is None:
                    rep = lr_t
                by_dev.setdefault(lr_t.device, []).append(lr_t)
        if rep is None or locked:
            continue
        raw = float(reset_lr) if reset_lr > 0 else float(group["lr"])
        target = min(max(raw, min_lr), float(max_lr))
        if target >= float(max_lr) * (1.0 - 1e-4):
            continue
        hit = rep >= float(max_lr) * (1.0 - 1e-4)
        new = torch.where(hit, rep.new_full((), target), rep)
        for dev, mirrors in by_dev.items():
            src = new if new.device == dev else new.to(dev)
            torch._foreach_copy_(mirrors, [src] * len(mirrors))
        if counter is None:
            counter = torch.zeros((), dtype=torch.int64, device=rep.device)
        counter.add_(hit.to(device=counter.device, dtype=counter.dtype))
    return counter


def current_lr(optimizer, scheduler) -> float:
    """Adapted lr for self-tuning optimizers, scheduler lr otherwise."""
    if hasattr(optimizer, "get_avg_learning_rate"):
        return float(optimizer.get_avg_learning_rate())
    if optimizer.__class__.__name__ == "ProdigyPlusScheduleFree":  # the rate it found (d) times the multiplier
        groups = optimizer.param_groups
        return sum(float(g["lr"]) * float(g.get("d", 1.0)) for g in groups) / max(1, len(groups))
    return float(scheduler.get_last_lr()[0])


LR_READ_EVERY = 20
RATE_LINES = 8  # adapted rates a status and its chart show; past them each param group's rates are averaged
RATE_POINTS = 800  # points kept per run or race configuration: past them every other one goes
RATE_LOG_EVERY = 100  # steps between the log lines that name several rates


def shown_rates(optimizer) -> list[dict]:
    """A self-tuning optimizer's rates as the Monitor shows them, {"label", "lr", "share"} each: its pool_rates (one per
    vote pool of Automagic 5, one per param group of Automagic 3), each param group's as one (by weight) when they are
    more than RATE_LINES, the largest then; [] for the other optimizers."""
    if not hasattr(optimizer, "pool_rates"):
        return []
    rates = optimizer.pool_rates()
    if len(rates) > RATE_LINES:
        by_group: dict[int, list] = {}
        for r in rates:
            by_group.setdefault(r["group"], []).append(r)
        rates = [{"label": optimizer._rate_label(gi), "share": sum(r["share"] for r in rs),
                  "lr": sum(r["lr"] * r["share"] for r in rs) / max(1e-30, sum(r["share"] for r in rs))}
                 for gi, rs in by_group.items()]
    if len(rates) > RATE_LINES:
        keep = sorted(range(len(rates)), key=lambda i: -rates[i]["share"])[:RATE_LINES]
        rates = [rates[i] for i in sorted(keep)]
    return rates


class RateHistory:
    """The adapted rates over the run for the Monitor (status key lr_pools: {"labels", "shares", "rows"}, a row being
    [step, one rate per label]), one history per race configuration."""

    def __init__(self):
        self.runs: dict = {}
        self.shown = False

    def note(self, optimizer, step: int, who: str = "") -> None:
        rates = shown_rates(optimizer)
        if not rates:
            return
        labels = [r["label"] for r in rates]
        run = self.runs.get(who)
        if run is None or run["labels"] != labels:
            run = self.runs[who] = {"labels": labels, "shares": [], "rows": [], "logged": step}
        run["shares"] = [round(r["share"], 4) for r in rates]
        rows = run["rows"]
        while rows and rows[-1][0] >= step:  # (the same step read again)
            rows.pop()
        rows.append([int(step)] + [float(f"{r['lr']:.4g}") for r in rates])
        if len(rows) > RATE_POINTS:
            del rows[1:-1:2]
        if len(rates) > 1 and step - run["logged"] >= RATE_LOG_EVERY:
            run["logged"] = step
            log.info("%slearning rates: %s", f"[{who}] " if who else "",
                     ", ".join(f"{r['label']} {r['lr']:.2e}" for r in rates))

    def status(self, who: str = "") -> dict:
        """The status keys for `who`, who trains now: none on a run whose optimizer has no adapted rates."""
        run = self.runs.get(who)
        if run is None:
            return {"lr_pools": None} if self.shown else {}
        self.shown = True
        return {"lr_pools": {k: run[k] for k in ("labels", "shares", "rows")}}


class LearningRateReader:
    """Cache expensive self-tuning optimizer reads; refresh on requested log steps."""
    def __init__(self):
        self.optimizer = None
        self.value = None
        self.last_read = None
        self.history = RateHistory()

    def read(self, optimizer, scheduler, step, force=False, at=None, who=""):
        """The current lr. `at` (the training step, where `step` counts this process's): a real read of a self-tuning
        optimizer is also kept in the history, under `who` (a race configuration)."""
        if (not hasattr(optimizer, "get_avg_learning_rate") or optimizer is not self.optimizer
                or self.last_read is None or step - self.last_read >= LR_READ_EVERY or force):
            self.value = current_lr(optimizer, scheduler)
            self.optimizer = optimizer
            self.last_read = step
            if at is not None:
                self.history.note(optimizer, at, who)
        return self.value


def warmup_length(cfg: TrainConfig) -> int:
    """Warm-up steps: round(warmup_fraction x steps) when warmup_fraction is above 0, else warmup_steps (never
    read as a share, whatever its value)."""
    if cfg.warmup_fraction > 0:
        return max(0, int(round(cfg.warmup_fraction * cfg.steps)))
    return max(0, int(cfg.warmup_steps))


def lr_factor(cfg: TrainConfig, step: int) -> float:
    """The learning rate's multiplier at a step: linear warm-up to 1, then the schedule from 1 down to lr_min_factor
    (cosine, linear, rex: REX, Chen et al. 2021, f(z) = (1 - z) / (0.5 + 0.5 (1 - z)); cosine_restarts: cosine cycles
    that each start again at 1). constant stays at 1."""
    warm = warmup_length(cfg)
    if step < warm:
        return (step + 1) / (warm + 1)
    p = min(1.0, (step - warm) / max(1, cfg.steps - warm))
    kind = cfg.lr_scheduler
    if kind == "cosine":
        f = 0.5 * (1 + math.cos(math.pi * p))
    elif kind == "linear":
        f = max(0.0, 1 - p)
    elif kind == "rex":
        f = (1 - p) / (0.5 + 0.5 * (1 - p))
    elif kind == "cosine_restarts":
        q = 0.0 if p >= 1.0 else (p * max(1, int(cfg.lr_cycles))) % 1.0
        f = 0.5 * (1 + math.cos(math.pi * q)) if p < 1.0 else 0.0
    else:
        return 1.0
    m = min(1.0, max(0.0, float(cfg.lr_min_factor)))
    return m + (1 - m) * f


def build_scheduler(cfg: TrainConfig, optimizer, offset: int = 0):
    """offset: the run's step this optimizer starts at (a fine-tune rebuilds its optimizer every window)."""
    if effective_optimizer(cfg)[0] in AUTOMAGIC + SCHEDULE_FREE:  # self-tuning lr: no warmup/decay from outside
        if cfg.lr_scheduler != "constant" or cfg.lr_min_factor or cfg.warmup_fraction:
            log.info("The learning-rate schedule is ignored with %s (it adapts its own rate%s)",
                     effective_optimizer(cfg)[0], "; automagic_taper lowers it at the end of the run"
                     if effective_optimizer(cfg)[0] in AUTOMAGIC and not cfg.automagic_taper else "")
        taper_from = lrtaper.start_step(cfg)
        if taper_from is not None and not offset:  # (a fine-tune window's rebuild says nothing again)
            floor, end = automagic_floor(cfg, say=False), lrtaper.end_rate(cfg)
            log.info("Late taper: from step %d to the last step, %d, the adapted lr falls to %.3g%s", taper_from + 1,
                     cfg.steps, end, f" (under Min lr {floor:.3g}, which comes down with it)" if end < floor else "")
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    if not offset:  # (a fine-tune window's rebuild says nothing again)
        if cfg.warmup_fraction > 0:
            log.info("Warm-up: %d steps (warmup_fraction %g of %d steps; warmup_steps %d is not used)",
                     warmup_length(cfg), cfg.warmup_fraction, cfg.steps, cfg.warmup_steps)
        else:
            log.info("Warm-up: %d steps (warmup_steps)", warmup_length(cfg))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(cfg, step + offset))


# Numpy scalars and the dtype classes a scalar unpickles as. save_state writes tensors and plain Python, which
# weights_only=True already allows. A numpy scalar stored by a library needs these exact types on torch's safe
# list. A custom class is not added: a state from another machine that needs one is refused.
_RESUME_NUMPY_DTYPES = ("Float64DType", "Float32DType", "Float16DType", "Int64DType", "Int32DType", "Int16DType",
                        "Int8DType", "UInt64DType", "UInt32DType", "UInt16DType", "UInt8DType", "BoolDType",
                        "Complex64DType", "Complex128DType")
_RESUME_GLOBALS_READY = False
RESUME_SAFE_GLOBALS: list = []  # the types actually passed to add_safe_globals (install_resume_safe_globals)


def install_resume_safe_globals() -> list:
    """Allowlist the numpy scalar types above, once. Returns the types that were added."""
    global _RESUME_GLOBALS_READY, RESUME_SAFE_GLOBALS
    if _RESUME_GLOBALS_READY:
        return list(RESUME_SAFE_GLOBALS)
    candidates = []
    try:
        import numpy
        from numpy._core.multiarray import scalar

        candidates.append(scalar)
        candidates.append(numpy.dtype)
        dtypes = getattr(numpy, "dtypes", None)
        if dtypes is not None:
            for name in _RESUME_NUMPY_DTYPES:
                cls = getattr(dtypes, name, None)
                if cls is not None:
                    candidates.append(cls)
    except Exception:  # noqa: BLE001 - no numpy, or a build without these names: the tensor state still loads
        candidates = []
    added = []
    for item in candidates:
        try:
            torch.serialization.add_safe_globals([item])
        except Exception:  # noqa: BLE001 - one type torch will not allowlist does not drop the others
            log.debug("resume safe global not added: %s", getattr(item, "__name__", item), exc_info=True)
            continue
        added.append(item)
    RESUME_SAFE_GLOBALS = added
    _RESUME_GLOBALS_READY = True
    return list(added)


def resume_safe_global_names() -> list[str]:
    """module.qualname of each type install_resume_safe_globals added."""
    names = []
    for item in install_resume_safe_globals():
        mod = getattr(item, "__module__", "") or ""
        name = getattr(item, "__qualname__", None) or getattr(item, "__name__", type(item).__name__)
        names.append(f"{mod}.{name}" if mod else str(name))
    return names


def state_folder(path) -> Path:
    """The state directory: a file inside it names its parent, as load_state does."""
    folder = Path(path)
    if folder.is_file():
        folder = folder.parent
    return folder


def state_cache_key(path) -> str:
    folder = state_folder(path)
    try:
        return str(folder.resolve())
    except OSError:
        return str(folder)


def read_pulled_marker(folder: Path) -> dict | None:
    """pulled.json when this state was downloaded from a vast.ai instance, else None. A marker that cannot be
    read still counts ({}), so a broken marker is not treated as a state written on this PC."""
    marker = folder / "pulled.json"
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _weights_only_refused(exc: BaseException) -> bool:
    """True when torch's safe loader refused the pickle, rather than the file being missing or unreadable."""
    if isinstance(exc, pickle.UnpicklingError):
        return True
    text = str(exc)
    return "Unsupported global" in text or "add_safe_globals" in text or "Weights only load failed" in text


def load_train_state(path) -> dict:
    """Read train_state.pt. weights_only=True first (numpy scalars allowlisted). A folder with pulled.json that
    still cannot be read that way is refused. Unmarked states require an explicit opt-in to unsafe pickle loading."""
    folder = state_folder(path)
    pt = folder / "train_state.pt"
    pulled = read_pulled_marker(folder)
    install_resume_safe_globals()
    try:
        return torch.load(pt, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise
    except Exception as exc:
        if pulled is not None:
            inst = pulled.get("instance")
            shown = inst if inst not in (None, "") else "unknown"
            raise ValueError(
                f"This training state came from vast.ai instance {shown} and could not be read safely; "
                "it was not loaded.") from exc
        if isinstance(exc, (PermissionError, MemoryError, torch.OutOfMemoryError)):  # (nothing is wrong with the file)
            raise
        empty = pt.stat().st_size == 0  # (PyTorch 2.16 refuses an empty file as an unsafe one)
        if empty or not _weights_only_refused(exc):
            why = "the file is empty" if empty else f"{type(exc).__name__}: {exc}"
            raise ValueError(f"{pt} could not be read: it is damaged or incomplete ({why}). "
                             "Resume from an earlier state_ folder.") from exc
        found = re.search(r"Unsupported global: GLOBAL (\S+)", str(exc))
        reason = f"it holds {found.group(1)}" if found else type(exc).__name__
        if os.environ.get("RULZ_ALLOW_UNSAFE_STATE") != "1":
            raise ValueError(
                f"This training state could not be read safely ({reason}). If you made it on this PC with an older "
                "RulZ AI Trainer and trust it, set RULZ_ALLOW_UNSAFE_STATE=1 and start again.") from exc
        log.warning("weights_only=True could not read %s (%s); loading the pickle because "
                    "RULZ_ALLOW_UNSAFE_STATE=1", pt, reason)
        return torch.load(pt, map_location="cpu", weights_only=False)


def _thin_patch(trainer) -> int:
    """background_kept: how many 16 px latent cells one image token of the run's family covers per side
    (capabilities.BACKGROUND_KEPT, keyed by the arch's name, which cfg.model_arch is set to; 1 where a token is one
    cell, and for a family that is not in the table)."""
    return int(capabilities.BACKGROUND_KEPT.get(getattr(getattr(trainer, "arch", None), "name", None), 1))


def _race_clarity(variants) -> dict | None:
    """A race table's Clarity (clarity.race_table); None when it cannot be made: it never breaks a race."""
    try:
        return clarity_mod.race_table(variants)
    except Exception as e:  # noqa: BLE001
        log.debug("Clarity: %s", e)
        return None


RETRY_FIX = "stop the run and start it again: the download is tried again at the start"  # (likeness_notice)


class Trainer(RaceParallelMixin):
    # maps_async / sweep_async: the probe process (probeworker.ProbeProcess) while it also reads this run's region sweeps and
    # training maps; the same object as probe_worker when probes use it too (class default: stand-ins built without
    # __init__ have none)
    analysis_worker = None
    sample_worker = None  # the same process when the in-loop samples render on it (sample_async)
    # remote render (remoterender.py): the renderer while a run offers its samples and probes to a helper on the user's
    # PC, the probe round and the shadow probe it has out, the sample rounds it has out, and where a probe record's
    # pictures were rendered (class defaults: stand-ins built without __init__ render on the instance)
    remote = None
    remote_probe = None
    remote_shadow = None
    remote_samples: tuple = ()
    remote_plan: tuple = ()
    probe_rendered_on = "instance"
    _resume_state_cache = None  # (folder, train_state dict without its big entries): _read_resume_state
    id_vae_own = False  # the identity loss decodes with a VAE copy of its own, not with the sampling VAE (_park_vae)
    body_parking = None  # ParkedModels: the body scorer's models, in RAM while the run trains (_make_body_scorer)
    # Wan 2.2 A14B (wan22/pair.py): the expert pair being trained, the Lightning pair attached for samples ({"high":
    # path, "low": path}) and the I2V sample start pictures; None / empty for every other family
    pair = None
    lightning: dict | None = None
    start_images: list = []
    # MiniMax H3 (FL2VA): the sample clips' first and last frame pictures (sample_start_images / sample_end_images,
    # h3/keyframes.py); empty: text-only clips as before
    keyframe_starts: list = []
    keyframe_ends: list = []
    # MiniMax H3 (Ref2VA): sample prompt index -> its reference pictures (sample_reference_images, h3/reference.py);
    # empty: text-only clips as before
    reference_jobs: dict = {}
    _reference_snapshot: dict = {}
    # Keel's lookahead on the held-out score and its timestep switches: the values of a run without them (a trainer
    # built without __init__, as the tests do, reads these)
    la_source = "probes"
    la_closed = False
    la_scored_step = None
    la_last_switch = -1
    la_now = 0
    la_pulls = 0
    ts_stage = 0
    ts_draw_cfg = None

    def __init__(self, cfg: TrainConfig):
        cfg.name_device()
        self.cfg = cfg
        self.job_dir = cfg.job_dir()
        setup_logging(self.job_dir)
        cap_cpu_threads()
        cfg.save(self.job_dir / "config.yaml")
        self.status = Status(self.job_dir / "status.json")
        self.run_id = history.new_run_id(cfg.job_name)  # this run's file in the history folder (Previous Runs tab)
        self.status.update(run_id=self.run_id)  # whose files the job folder holds (Previous Runs' downloads)
        self.run_started = time.time()
        self.stop_file = self.job_dir / "STOP"
        if self.stop_file.exists():
            self.stop_file.unlink()
        # a drop asked of an earlier run of this job name (Drop, then Kill or a crash) must not drop this run's row
        (self.job_dir / "RACE_DROP").unlink(missing_ok=True)
        (self.job_dir / "RACE_PICK").unlink(missing_ok=True)
        livereq.clear(self.job_dir)  # (Save now / Sample now likewise)
        self.device = torch.device(cfg.device)
        self.arch = get_arch(cfg)  # confirmed against the model's transformer config once the model dir is resolved
        self.vae = None
        # the sampling VAE waits in pinned RAM between rounds (_park_vae) instead of holding training memory:
        # vae_parked is its GPU while it is parked (None while it is on it), vae_park_rows its weights' pinned copies
        # [(module, name, is_buffer, CPU tensor)], made once (the VAE is frozen, nothing is copied back)
        self.vae_parked: str | None = None
        self.vae_park_rows: list | None = None
        self.kept: dict[int, list[int]] = {}  # id(model copy) -> blocks keeping their activations
        self.ema = None  # LoraEMA: the weight average saves, samples and probes use (lora_ema)
        self.sf_optimizer = None  # a Schedule-Free optimizer (prodigyplus): its average is what saves and probes use
        self._sf_applied = False  # its average is in the LoRA right now (_averaged does not nest)
        self.resumed_ema = None  # its state from a resumed training state
        self.ema_placement_why = ""  # why the average is where it is (the setup log line)
        self.resumed_alignment = None
        self.resumed_id_loss = None
        self.resumed_controller = None  # the likeness controller's, from a resumed training state
        self.save_fails = 0  # step checkpoints in a row that could not be written (_periodic_save)
        self.resumed_loss_watch = None  # the per-image loss watch's (None: a state without one, or an older one)
        self.crash_save = None  # while training: saves the LoRA as it stands (run() calls it after an error)
        self._wn_logged: set[int] = set()  # configurations weight_noise has said its piece about
        self._md_logged: set[int] = set()  # the same for module_dropout
        self.bad_steps = 0  # steps in a row left out for non-finite gradients (a parallel race: per configuration)
        self.skipped_steps = 0  # in the whole run
        self.vaes: dict[str, object] = {}  # VAE copies on the other GPUs (sampling / caching side jobs)
        self._audio_seen: list[float] = []  # the sound's part of each batch's loss this step (the step's log reads it)
        self.audio_losses: list[float] = []  # ... per step (0 where a step had no sound): the Monitor's second curve
        self.audio_losses_on = False  # a run that trains sound (clips with sound, recordings) reports it
        self.loss_tools: dict[str, object] = {}  # Arch.loss_tools per training device (Ostris MGIT's feature loss)
        self._feature_seen: list[float] = []  # that loss' part of each batch this step, apart from the step's loss
        # what this step's batches tell the loss watch and the region watch, passed on once the step's last batch is
        # through: a step that is trained again (out of memory, a cuDNN failure) then counts its pictures once
        self._watch_notes: list = []
        self.feature_losses: list[float] = []  # ... per step (0 where no picture had enough known codes)
        self._silent_rec_warned = False
        self.sample_graphs: set = set()  # (device, shape) pairs a compiled model has already traced for sampling
        self.face_scorer = None
        self.id_loss = None  # idloss.IdentityLoss when id_loss_weight > 0
        self.id_ref = None  # this step's reference embedding
        self.id_time, self.id_count = 0.0, 0  # identity-loss seconds and samples (overhead logging)
        self.body_scorer = None
        self.copy_checker = None  # copycheck.CopyChecker when copy_check is on
        self.controller = None
        # per-person likeness (personlikeness.py; LoRA Isolation with two or more people): the people with their
        # references and prompts (planned before the text cache), their controllers and the aggregate (self.controller
        # is then the aggregate), each person's (face scorer, body scorer)
        self.person_plan = None
        self.person_likeness = None
        self.person_scorers: dict = {}
        self.resumed_people = None  # the person controllers' state from a resumed training state
        self.batcher = None
        self.maps = None  # trainmaps.TrainingMaps when training_maps is on
        self.ts_logit_shift = 0.0
        self.ts_strata: TimestepStrata | None = None  # timestep_buckets' deck (a race configuration's own)
        self.item_face_frac: dict[str, float] = {}
        self.loss_watch = None
        self.region_watch = None  # regionwatch.RegionWatch when region_watch is on
        self.sweep = None  # regionsweep.RegionSweep when sweeps or held-out pictures are on (a race: the training one's)
        self.block_audit = None  # blockaudit.BlockAudit when block_audit_every is on
        self.holdout_items: list = []  # the photos kept out of training (holdout_images)
        self.holdout_stop = False  # the held-out subject score went holdout_patience sweeps without a new best
        self.su_queue: list = []  # step_up_holdout: held-out sweeps waiting for the loop, (the step read, the row)
        self.su_stop = False  # ... and the stop was the step-up's (step_up_stop_patience sweeps at the highest)
        # Keel's lookahead on the held-out score and its timestep switches (config.lookahead_*; _la_* methods)
        self.ts_stage = 0  # 0 = cfg.timestep_sampling, 1 / 2 = after the 1st / 2nd pull's switch (cfg itself never changes)
        self.ts_draw_cfg = None  # the config sigmas are drawn with: a copy at the stage's sampling (None: cfg)
        self.ts_cfgs: dict[int, TrainConfig] = {}  # those copies by stage, made once
        self.ts_starts: list[int] = [0]  # the step each stage began at
        self.ts_whys: list[str] = [""]  # why each stage began: "" (the first), "score" (it stalled) or "limit" (its steps)
        self.la_source = "probes"  # what the lookahead follows: "probes", "holdout" (the held-out sweeps) or "none"
        self.la_queue: list = []  # held-out sweeps waiting for the loop: (scored step, the sweep's row, its LoRA state)
        self.la_now = 0  # the training step the loop is at (a result scored earlier may come in later)
        self.la_last_switch = -1  # the step of the latest timestep switch: results scored before it are not used
        self.la_closed = False  # the training loop has ended
        self.la_pulls = 0  # the lookahead's pulls this run (a resume keeps them): the step-up log line numbers them
        self.resumed_la = None  # the lookahead_stage entry of a resumed training state
        self.region_watch_off = ""  # why it cannot run (no parser), when it cannot
        self.boost_per_step = 1  # batches in one optimizer step (accumulation x copies): Fizgig counts batches
        self.boost_bpe: dict = {}  # configuration -> batches in an epoch, fixed once for Element boost's schedule
        self.boost_phase: dict = {}  # configuration -> its Element boost phase last logged
        self.curriculum_w: dict[str, float] | None = None
        self.all_items: list = []
        self.edit_pairs: list = []  # an edit run: the pairs every sample round also renders (edit_sample_pairs)
        self.reg_items: list = []  # the regularisation dataset's pictures: in the caches and the image queue only
        self.sides: list[int] = []
        self.res_stage = 0
        self.batch_iter = None
        self.face_detector = None
        self.face_analysis: dict[str, dict] = {}
        # attention localization / identity alignment (alignment.py): the trigger's token positions per cached text,
        # each photo's face embedding, the alignment's projector and its optimizer, and their values since the log
        self.stage_tag = ""  # "_reward" while the reward stage saves its files
        if cfg.reward_steps > 0 and not cfg.reward_prompts:
            cfg.reward_prompts = self._default_prompts(cfg, "reward_prompts")
        try:
            racing_selftrain = cfg.race and any(c.selftrain for _, c, _ in race_mod.variant_configs(cfg))
        except ValueError:  # bad race rows: validate() says so
            racing_selftrain = False
        if (cfg.selftrain or racing_selftrain) and not cfg.selftrain_prompts:
            cfg.selftrain_prompts = self._default_prompts(cfg, "selftrain_prompts")
        self.selftrain_steps: list[int] = []  # the steps a self-training round runs at (selftrain.py)
        self.trigger_pos: dict[str, list[int]] = {}
        self.face_embs: dict[str, torch.Tensor] = {}
        self.body_embs: dict[str, torch.Tensor] = {}
        self.align_layer: int | None = None
        self.id_aligner = None
        self.id_align_opt = None
        self.align_values: dict[str, list[float]] = {"attn": [], "id": [], "body": [], "pairs": []}
        if not (0.0 <= cfg.sigma_min < cfg.sigma_max <= 1.0):
            raise ValueError("sigma_min/sigma_max must satisfy 0 <= sigma_min < sigma_max <= 1")
        self.devices: list[str] = [cfg.device]
        self.dp = None  # DataParallelLoRA when multi_gpu == data_parallel
        self.balancer = None  # multigpu.Balancer: batches per model copy per step (dp_balance)
        self.balance_hinted = False  # the dp_balance suggestion was logged
        self.resumed_dp_counts = None  # its split from a resumed training state
        self.race = None  # race.RaceRun while a configuration race runs (and after, for its report)
        self.last_probe = None  # (face, body, images, per-seed scores) of the last probe
        self.last_probe_rec = self.last_probe_step = None  # its controller record and the step it scored
        self.probe_worker = None  # probeworker.ProbeProcess: probes render on a second GPU (probe_async)
        self.analysis_worker = None  # the same process when it reads sweeps and maps (maps_async, sweep_async)
        self.sample_worker = None  # ... and when the in-loop samples render on it (sample_async)
        self.race_base = None  # the run's own config when racing (the configurations change parts of it)
        self.race_rows = None  # [(name, config, overrides)] of the race
        self._lr_floor_steps, self._lr_floor_warned = 0, False  # steps a self-tuning lr has sat on its floor
        self._lr_reset_state: dict[int, list] = {}  # id(optimizer) -> [weakref, on-device counter, last_read]
        self._lr_resets_total: int = 0  # running total of ceiling resets across the run (races / fine-tune windows)
        self.race_layouts = None  # [(blocks, LoRA module names)] per configuration
        self.race_union_names = None  # the LoRA wrappers: every configuration's modules together
        self.race_region_dirs: dict[str, Path | None] = {}  # configuration -> its own region-map folder
        self.hull_unarmed: set[int] = set()  # id() of the configurations warned that a batch came without parts
        self.race_id_loss = None  # the identity loss shared by the configurations that use it
        self.race_parallel = False  # race_parallel: one configuration per GPU at the same time (race_parallel.py)
        self.clock: Clock | None = None  # the training clock of the run (trainclock.py); None in a race
        self.race_clocks: dict[str, Clock] = {}  # a race: each configuration's clock, by name (not in v.state)
        self.resumed_clock = None  # the clock dict of a resumed training state (None: the state had none)
        self.look_outliers: set[str] = set()  # look_warmup: the look filter's outlier images (_look_outlier_images)
        self.isolation = None  # LoRA Isolation's subjects (isolation.py) when it is on
        self.dop_values: list[float] = []  # DOP losses since the last log line
        self.audio_keep_values: list[float] = []  # audio preservation losses since the last log line (MiniMax H3)
        self.ft = None  # finetune.FineTuner while a full fine-tune runs
        self.ft_layout: dict = {}  # finetune.layout_of when it continues one with layers it does not train itself
        self.block_swap = None  # blockswap.BlockSwap when block_swap is on
        self.act_offload: list = []  # actoffload.ActivationOffload per model copy when activation_offload is on
        self.act_ram = (0, 0)  # the RAM they held when it was last logged: (page-locked, ordinary) bytes
        self.ft_rotate_steps = 1
        self.ft_pending_save = False
        self.ft_window = 0
        self.ft_rotated_at = -1  # the step of the last rotation
        self.compiled = False  # torch.compile active on the DiT blocks
        self.compile_dirs: list = []  # compile_cache folders (the first is written)
        self.dp_quiet_steps = 0  # consecutive data-parallel steps without a new compile
        self.replicas: list[tuple] = []  # (model, device) for every training copy, primary first
        if cfg.multi_gpu in ("data_parallel", "model_split"):
            from .multigpu import parse_devices

            self.devices = parse_devices(cfg.devices, cfg.device)
            if len(self.devices) < 2:
                log.warning("multi_gpu=%s needs at least two devices in 'devices'; running on %s only",
                            cfg.multi_gpu, self.devices[0])
                cfg.multi_gpu = "off"
            cfg.device = self.devices[0]
            self.device = torch.device(cfg.device)
        self.model_dir: Path | None = None

    @staticmethod
    def _default_prompts(cfg, key: str) -> list[str]:
        """The reward stage's or self-training's prompts (key: their setting) when none are set: they name the run's
        trigger word, else the first dataset's."""
        from .reward import default_prompts

        words = [] if str(cfg.trigger_word or "").strip() else dataset_triggers(cfg)
        if len(words) > 1:
            log.info("%s is empty: its prompts name '%s', the first dataset's trigger word. Write your own to name %s "
                     "too", key, words[0], ", ".join(words[1:]))
        return default_prompts(run_trigger(cfg), cfg.face_weight, cfg.body_weight)

    def render_frames(self, what: str = "still") -> int:
        return render_frames(self, what)

    def render_prompt(self, prompt: str, what: str = "still") -> str:
        return render_prompt(self, prompt, what)

    def negative_prompt(self, what: str = "still") -> str:
        """The sample / probe negative prompt: the config's, else the preview recipe's, else the architecture's default
        (FIBO 2.0: the null caption; PAN 2: its structured negative for the render's length)."""
        return self.arch.preview_negative(self.cfg, render_frames(self, what))

    def side_devices(self) -> list[str]:
        """GPUs that side jobs (samples, probes, caching, SAM 3 masks) are split across."""
        cfg = self.cfg
        if cfg.parallel_jobs and cfg.multi_gpu != "off" and len(self.devices) > 1:
            return [norm_device(d) for d in self.devices]
        return [norm_device(self.device)]

    def _vae_on(self, device: str):
        """The VAE on `device` (the primary one, or a cached copy made on first use)."""
        device = norm_device(device)
        if self.vae is None:
            return None
        if getattr(self, "vae_parked", None) == device:
            self._unpark_vae()
        if norm_device(self.vae.device) == device:
            return self.vae
        if device not in self.vaes:
            self.vaes[device] = clone_to(self.vae, device).eval().requires_grad_(False)
        return self.vaes[device]

    @torch.no_grad()
    def _park_vae(self) -> None:
        """The sampling VAE to pinned RAM until the next render needs it (_vae_on brings it back): it is used only
        for samples, probes and other decodes, and on the GPU it would cost the training steps that memory. Not with
        an identity loss that decodes with this VAE or its copy on another GPU, every step (Arch.grad_vae: some
        families hand it a bf16 copy of its own, and then this one parks), or a VAE that is not on a GPU."""
        from .blockswap import _set

        if getattr(self, "vae", None) is None or getattr(self, "vae_parked", None) is not None \
                or (getattr(self, "id_loss", None) is not None and not self.id_vae_own):
            return
        home = norm_device(self.vae.device)
        if not home.startswith("cuda"):
            return
        # the copies on the other GPUs (data parallel, parallel_jobs) are dropped: _vae_on makes them again from the
        # parked VAE for the next render, and kept they held a whole VAE on each of those GPUs for the rest of training
        self.vaes.clear()
        if getattr(self, "vae_park_rows", None) is None:
            self.vae_park_rows = pinned_rows(self.vae)
        for mod, name, is_buf, cpu in self.vae_park_rows:
            _set(mod, name, is_buf, cpu)  # the GPU copies are freed (the allocator reuses them for training)
        self.vae_parked = home

    def _park_body_models(self) -> None:
        """The body scorer's models to RAM before a training step (the next picture it scores brings them back)."""
        if self.body_parking is not None:
            self.body_parking.park()

    def _home_vae(self):
        """The sampling VAE itself, on its own GPU (brought back from RAM if it is parked)."""
        self._unpark_vae()
        return self.vae

    @torch.no_grad()
    def _unpark_vae(self) -> None:
        from .blockswap import _set

        if getattr(self, "vae_parked", None) is None:
            return
        dev = torch.device(self.vae_parked)
        for mod, name, is_buf, cpu in self.vae_park_rows:
            _set(mod, name, is_buf, cpu.to(dev, non_blocking=cpu.is_pinned()))
        self.vae_parked = None

    # ------------------------------------------------------------ stages
    def _needs_face_analysis(self) -> bool:
        cfg = self.cfg
        return bool(cfg.wants_regions() or (cfg.crop_augment or "none") != "none" or cfg.likeness_curriculum
                    or (cfg.isolation and cfg.isolation_pairs > 0))  # pairs crop the subject around the face

    def _materialize_link(self, cfg) -> None:
        """transformer_link -> the downloaded file (rulztrainer.modellink.materialize_links, into models/linked/): this
        run's config gets transformer_file = that file and no link, config.yaml is saved again with it (an
        out-of-memory restart or a resume then reads the same bytes without the network or a token), and
        model_link.json says which file the link was (the pinned link and its sha256)."""
        from . import modellink

        self.status.update(stage="model link")
        record = modellink.materialize_links(cfg, progress=self._stage_progress,
                                             cancel=lambda: self.stop_file.exists())
        if record:
            cfg.save(self.job_dir / "config.yaml")
            modellink.write_record(self.job_dir, record)
            log.info("transformer_link: %s (sha256 %s) -> %s", record["link"], record["sha256"], record["file"])

    def _stage_progress(self, text: str, frac=None) -> None:
        """A loader's progress(text, fraction) callback: the stage line, and how far it is (0-1) when it says."""
        try:
            frac = None if frac is None else max(0.0, min(1.0, float(frac)))
        except (TypeError, ValueError):
            frac = None
        self.status.update(stage=text, stage_frac=frac)

    def _likeness_notice(self, text: str, first: bool = False) -> None:
        """Add a sentence to the Monitor's likeness notice (status likeness_notice): which scoring is off in this run,
        why and what to do."""
        self._add_notice("likeness_notice", text, first)

    def _training_notice(self, text: str) -> None:
        """Add a sentence to the Monitor's training notice (status training_notice): which settings of this run are off
        or have no effect, why and what to do."""
        self._add_notice("training_notice", text)

    def _add_notice(self, key: str, text: str, first: bool = False) -> None:
        """Add a sentence to a notice of the status. Keeps what is there, never the same sentence twice; no status,
        nothing to show. first: before what is there (the Monitor shows one line until it is clicked, so the worst news
        leads)."""
        status = getattr(self, "status", None)
        if status is None:
            return
        data = getattr(status, "data", None)
        notes = self.__dict__.setdefault("_notes", {})  # what a status without data (a test's) cannot give back
        mine = notes.get(key, [])
        old = str(data.get(key) or "") if isinstance(data, dict) else " ".join(mine)
        if text in old:
            return
        notes[key] = [text, *mine] if first else [*mine, text]
        status.update(**{key: " ".join(filter(None, [text, old] if first else [old, text]))})

    def _setting_off(self, names: list[str], why, fix: str = "", effect: str = "") -> None:
        """The training notice for settings this run was asked for and goes on without. names: as in config.yaml;
        why: the error, or a text; fix: what to do (default: what fits the error); effect: what follows from it."""
        if not names:
            return
        reason, download = (why, False) if isinstance(why, str) else self._notice_why(why)
        fix = fix or (RETRY_FIX if download else "fix this and start the run again")
        effect = effect or "Training goes on without " + ("it" if len(names) == 1 else "them")
        self._training_notice(f"Off in this run: {', '.join(names)} ({reason.rstrip('.')}). {effect}. To change that, "
                              f"{fix}.")

    def _row_configs(self) -> list:
        """The configurations that train: a race's rows, else the run's own."""
        return [r[1] for r in self.race_rows] if self.race_rows is not None else [self.cfg]

    def _note_dropout(self) -> None:
        """lora_dropout on an adapter that has nothing to drop: said, not refused (older configs hold it)."""
        kinds = sorted({c.network_type for c in self._row_configs() if dropout_unused(c)})
        if kinds:
            text = (f"lora_dropout has no effect with network_type {', '.join(kinds)}: it acts only on a LoRA part, "
                    "DeLoRA and PSOFT. Training goes on without dropout. Set lora_dropout to 0, or use module_dropout.")
            log.warning("%s", text)
            self._training_notice(text)

    def _no_person_masks(self, why) -> None:
        """No backend could make the person masks: name the settings that read them."""
        rows, names = self._row_configs(), []
        if any(c.region_weights for c in rows):
            names += ["body_loss_weight", "background_loss_weight"]
        names += [k for k in ("attn_localize", "body_align") if any(getattr(c, k) for c in rows)]
        if any(c.keel_face_gain > 0 and c.keel_body_weight > 0 and effective_optimizer(c)[0] in KEEL_FB for c in rows):
            names.append("keel_body_weight")
        self._setting_off(names, why, effect=(
            "There are no person masks, so these settings cannot tell the body from the background; only the face, "
            "where one was found, still counts"))

    def _no_parts_maps(self, why) -> None:
        """The picture parser could not start: name the settings of this run that need it."""
        rows = self._row_configs()
        # (a race has no region watch and no steering anyway)
        names = [k for k in (*(("region_watch", "region_steer") if self.race_rows is None else ()),
                             "region_class_weights", "element_boost", "region_sweep_every", "holdout_images",
                             "holdout_percent") if any(getattr(c, k) for c in rows)]
        held = any(c.holds_out() for c in rows)
        self._setting_off(names, why, effect="Training goes on without them" + (
            ", and no photo is held out: every photo trains" if held else ""))

    @staticmethod
    def _notice_why(err) -> tuple[str, bool]:
        """(a short plain reason, whether a download is the cause) for a scorer that did not load. A download that
        failed says so in its own error (rulztrainer.downloads), or is a network error of the libraries' own."""
        import http.client
        import urllib.error

        text = " ".join(str(err).split()) or type(err).__name__
        text = text if len(text) <= 200 else text[:197] + "..."
        chain = [err, getattr(err, "__cause__", None), getattr(err, "__context__", None)]
        net = any(isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException))
                  or type(e).__module__.split(".")[0] in ("httpx", "requests")  # what huggingface_hub raises
                  or type(e).__name__ == "LocalEntryNotFoundError" for e in chain if e is not None)
        return text, net or "could not be downloaded" in str(err)

    def _scoring_off(self, what: str, why: str, download: bool = False, libs: bool = False) -> None:
        """The likeness notice for scoring that could not start (`what`: "face" or "body"); training goes on."""
        fix = ("install them and start the run again" if libs else
               RETRY_FIX if download else
               "fix this and start the run again")
        self._likeness_notice(f"No {what} scores in this run: {why}. Training goes on. To get likeness scores, {fix}.")

    def _detector_off(self, why: str, fix: str) -> None:
        """The likeness notice for a face detector that did not load. Faces found in earlier runs (faces.json) still
        count, and what does not need a face goes on (region sweeps, say), so nothing is called off here."""
        self._likeness_notice(f"The face detector could not be loaded when the run needed it ({why}). Training goes "
                              f"on, but in photos it had not looked at in an earlier run the faces stay unknown to "
                              f"region weights, face crops, the curriculum and identity alignment. To fix that, {fix}.")

    def _ensure_face_detector(self):
        """A buffalo_l FaceScorer used as a detector (no references needed); the likeness scorer too, unless face_model
        picks another pack."""
        if self.face_detector is not None:
            return self.face_detector
        from . import facesim

        ok, msg = facesim.available()
        if not ok:
            log.warning("%s; face-based features (regions/crops/curriculum) disabled", msg)
            self._detector_off(self._notice_why(msg)[0], "install the face libraries and start the run again")
            return None
        try:
            self.face_detector = facesim.FaceScorer(self.cfg.face_provider, self.cfg.face_det_size,
                                                    progress=self._stage_progress)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not initialise the face detector (%s); face-based features disabled", e)
            why, download = self._notice_why(e)
            self._detector_off(why, RETRY_FIX if download else "fix this and start the run again")
            self._detector_download_failed = download
        return self.face_detector

    def _buffalo_detector(self):
        """A buffalo_l FaceScorer for what must keep buffalo_l's embeddings (the faces.json analysis cache, the identity
        loss's references): the likeness scorer itself, unless face_model picks another pack (None: unavailable)."""
        if self.face_scorer is not None and getattr(self.face_scorer, "model_name", "buffalo_l") == "buffalo_l":
            return self.face_scorer
        return self._ensure_face_detector()

    def analyze_dataset(self, items):
        """Face analysis cache, crop augmentation and region weight maps. Returns the (possibly extended) items."""
        from . import regions as R

        cfg = self.cfg
        if not self._needs_face_analysis():
            return items
        detector = self._ensure_face_detector()
        cache = cfg.resolved_cache_dir()
        self.status.update(stage="analysing faces in the dataset")
        self.face_analysis = R.analyze_faces(items, detector, cache / "faces.json",
                                             progress=lambda i, n: self.status.update(step=i, total=n),
                                             recache=cfg.recache, embeddings=cfg.id_align)
        if cfg.id_align:
            self.face_embs = {k: torch.tensor(r["emb"], dtype=torch.float32)
                              for k, r in self.face_analysis.items() if r.get("emb")}
            log.info("Identity alignment: %d of %d source images have a face embedding", len(self.face_embs),
                     len(self.face_analysis))
        if cfg.body_align:
            self._analyze_bodies(items, cache)
        n_face = sum(1 for r in self.face_analysis.values() if r.get("bbox"))
        log.info("Face analysis: %d of %d source images have a face", n_face, len(self.face_analysis))
        if (cfg.crop_augment or "none") != "none":
            items = augment_items(items, cfg, self.face_analysis)
        if cfg.wants_regions():
            person_fn = None
            holder = []
            if not cfg.wants_person_masks():
                pass  # identity loss / alignment only: face cells + landmarks are enough, no person masks
            elif cfg.body_backend == "mediapipe+sam3":
                try:
                    from .bodysim import SilhouetteScorer

                    sil = SilhouetteScorer(cfg.sam3_model, cfg.body_device,
                                           progress=self._stage_progress)
                    holder.append(sil)
                    person_fn = sil.person_mask
                except Exception as e:  # noqa: BLE001
                    log.warning("SAM 3 unavailable for person masks (%s); trying MediaPipe", e)
            if person_fn is None and cfg.wants_person_masks():
                try:
                    from .bodysim import BodyScorer, available

                    ok, msg = available()
                    if ok:
                        bs = BodyScorer(cfg.models_dir, progress=self._stage_progress)
                        holder.append(bs)

                        def person_fn(img, _bs=bs):
                            lm = _bs.landmarks_in(img)
                            if lm is None:
                                return None
                            return R.person_mask_from_landmarks(lm[0], lm[1], img.width, img.height)
                    else:
                        log.warning("No person-mask backend (mediapipe/SAM 3): body_loss_weight ignored")
                        self._no_person_masks(msg)
                except Exception as e:  # noqa: BLE001
                    log.warning("MediaPipe unavailable for person masks (%s); body_loss_weight ignored", e)
                    self._no_person_masks(e)
            parts_fn = None
            rows_cfg = self._row_configs()
            if any(c.wants_parts() for c in rows_cfg):
                parts_fn = R.PartsParser(cfg.models_dir, progress=self._stage_progress)
            elif any(c.wants_part_maps() for c in rows_cfg):  # the region watch, steering, fixed class weights
                try:
                    parts_fn = R.PartsParser(cfg.models_dir, progress=self._stage_progress)
                except Exception as e:  # noqa: BLE001
                    self.region_watch_off = f"{type(e).__name__}: {str(e)[:200]}"
                    log.warning("The region watch, region steering, region_class_weights and element boost are off: the "
                                "picture parser could not start (%s); training goes on without them",
                                self.region_watch_off)
                    self._no_parts_maps(e)
            self.status.update(stage="building region weight maps")
            fns = None
            side = self.side_devices()
            sam_gpu = bool(holder and person_fn == getattr(holder[0], "person_mask", None)
                           and holder[0].device != "cpu")
            if sam_gpu and len(side) > 1:  # SAM 3: one copy per GPU
                for d in [d for d in side if d != norm_device(holder[0].device)]:
                    self.status.update(stage=f"copying SAM 3 to {d}")
                    holder.append(holder[0].clone(d))
                fns = [(h.person_mask, h.device) for h in holder]
            counts = {}  # (a race whose every configuration turns the maps off has no job)
            with contextlib.ExitStack() as stack:
                if sam_gpu:  # keep SAM 3 resident for the whole batch instead of moving it per image
                    for h in holder:
                        stack.enter_context(h.hold())
                for rcfg, ritems in self._region_jobs(items):
                    counts = R.cache_region_maps(ritems, rcfg, self.face_analysis, person_fn,
                                                 progress=lambda i, n: self.status.update(step=i, total=n),
                                                 person_mask_fns=fns,
                                                 parts_fn=parts_fn if rcfg.wants_part_maps() else None)
                    if counts.get("mask_failed"):
                        self._training_notice(
                            f"{counts['mask_failed']} of {len(ritems)} training pictures have no person mask, because "
                            f"making it failed (train.log names them): in those the body counts as background. "
                            f"Training goes on. To try them again, start the run again.")
                    if rcfg.wants_parts():  # region_weights is refused here: Hull's gains are the only weighting
                        log.info("Region maps ready (new this run): %s; Hull gains body %.2g / background %.2g",
                                 counts, rcfg.hull_gain_body, rcfg.hull_gain_background)
                    else:
                        log.info("Region maps ready (new this run): %s; weights face %.2g / body %.2g / background "
                                 "%.2g", counts, rcfg.face_loss_weight, rcfg.body_loss_weight,
                                 rcfg.background_loss_weight)
            self.status.update(regions=counts)
            if thinning.share(getattr(cfg, "background_kept", "all")) is not None:
                backend = ("SAM 3" if sam_gpu or (holder and person_fn == getattr(holder[0], "person_mask", None))
                           else "MediaPipe's landmark hull" if person_fn is not None else "none")
                self._log_background_kept(items, backend)
            for obj in holder:
                unload_model(obj.model if hasattr(obj, "model") else obj)
            free_cuda()
        return items

    def _region_jobs(self, items) -> list[tuple]:
        """(config, items) per set of region weight maps to build: the run's own; in a race one per distinct set of
        region weights among the configurations that use maps (the run's own set in the usual folder, others in
        their own folder of the cache, remembered in race_region_dirs)."""
        if not self.race_rows:
            return [(self.cfg, items)]
        jobs, folders = [], {}
        own = race_mod.region_key(self.cfg)
        for name, vcfg, _ in self.race_rows:
            if not vcfg.wants_regions():
                continue
            key = race_mod.region_key(vcfg)
            if key not in folders:
                folder = None if key == own else self.cfg.resolved_cache_dir() / race_mod.region_dir(vcfg)
                folders[key] = folder
                if folder is not None:
                    folder.mkdir(parents=True, exist_ok=True)
                jobs.append((vcfg, items if folder is None else race_mod.variant_items(items, dataclasses.replace(
                    vcfg, flip_augment=True, crop_augment="face+bust"), folder)))
            self.race_region_dirs[name] = folders[key]
        return jobs

    def _check_pictures(self, cfg, items: list, broken: dict) -> list:
        """Every picture of the run that is not cached yet is decoded once, before anything is made from the items or
        loaded: drop_unreadable stops the run naming all that are cut off, or leaves them out (skip_unreadable_images),
        the regularisation pictures (self.reg_items) too. broken: scan_dataset's."""
        every = items + self.reg_items
        stamp = getattr(self.arch, "latent_fingerprint", None)  # (a stand-in arch has none)
        stamp = stamp(cfg, self.model_dir) if stamp is not None else None
        if stamp is not None:  # latents another encoder made go now: their pictures are encoded again, so read again
            drop_other_latents(every, self.arch.latent_tag, stamp)
        every = drop_unreadable(every, cfg, broken,
                                progress=lambda i, n: self._stage_progress("checking the pictures", i / n))
        self.reg_items = [it for it in every if it.reg]
        return [it for it in every if not it.reg]

    def prepare_cache(self, items):
        cfg = self.cfg
        prompts = [render_prompt(self, p, "sample") for p in SP.texts(cfg.sample_prompts)] \
            + ([render_negative(self, "sample")] if self._samples_on() else [])
        if cfg.probe_every > 0 or self._reward_probes():
            from . import promptcheck

            prompts += [render_prompt(self, p, "probe") for p in (cfg.probe_face_prompt, cfg.probe_body_prompt) if p]
            prompts += [render_negative(self, "probe"), self.negative_prompt()]
            # probe_checks: rendered, never scored
            prompts += [render_prompt(self, c.prompt, "probe") for c in promptcheck.extra_checks(cfg)]
            prompts += self._person_probe_prompts()
        if cfg.reward_steps > 0:
            prompts += list(cfg.reward_prompts) + [self.negative_prompt()]
        if cfg.selftrain:
            prompts += list(cfg.selftrain_prompts) + [self.negative_prompt()]
        prompts += self._trigger_off_prompts(cfg, items)
        from .dataset import audio_missing, conditions_missing, features_missing, small_missing

        stamp = getattr(self.arch, "latent_fingerprint", None)  # (a stand-in arch has none)
        stamp = stamp(cfg, self.model_dir) if stamp is not None else None
        if stamp is not None:  # latents another encoder made go first, so the check below finds them missing
            drop_other_latents(items, self.arch.latent_tag, stamp)
        need_latents = cfg.recache or any(
            not it.latent_path.exists() or (it.ref_latent_path and not it.ref_latent_path.exists())
            or (it.latent_flip_path and not it.latent_flip_path.exists()) or small_missing(it)
            or audio_missing(it) or features_missing(it, cfg, self.arch)
            or conditions_missing(it, cfg, self.arch) for it in items)  # (I2V: a T2V cache of the same latents)
        need_text = cfg.recache or not dropout_text_path(cfg).exists() or any(
            not it.text_path.exists() or (it.dop_text_path is not None and not it.dop_text_path.exists())
            or any(not p.exists() for p in it.alt_text_paths)  # caption_lines: its other lines
            for it in items) or any(
            not text_cache_path(cfg, p).exists() for p in prompts) or any(
            not p.exists() for p in dropout_texts(items, cfg))  # (a dataset's own trigger word alone)
        # a sampling model that reads text another way than the model that trains (Anima Turbo: its LLM adapter is not
        # Base's) renders from a cache of its own: the same prompts again, encoded by its text encoder
        sampling_cfg = getattr(self.arch, "sampling_text_cfg", None)  # (every Arch has it; a stand-in may not)
        scfg = sampling_cfg(cfg) if sampling_cfg is not None else cfg
        split = scfg is not cfg and text_cache_path(scfg, "") != text_cache_path(cfg, "")
        need_sampling_text = split and (cfg.recache or any(not text_cache_path(scfg, p).exists() for p in prompts))
        ref_jobs = self._setup_reference_images(cfg)  # (MiniMax H3 Ref2VA: sample prompts read with their pictures)
        if ref_jobs and (cfg.recache or any(not path.exists() for _, _, path in ref_jobs)):
            from .h3.reference import ensure_vision_weights

            ensure_vision_weights(cfg, self.model_dir)  # (a file without the tower, a missing shard: now, not later)
            need_text = True
        devices = self.side_devices()
        if need_latents:
            self.status.update(stage="caching latents")
            vae = self.arch.get_vae(cfg, self.model_dir)
            vaes = [vae]
            for d in devices:
                if d != norm_device(vae.device):
                    vaes.append(clone_to(vae, d).eval().requires_grad_(False))
            t0 = time.time()
            cache_latents(items, cfg, vae, progress=lambda i, n: self.status.update(step=i, total=n),
                          vaes=vaes if len(vaes) > 1 else None)
            log.info("Latent caching took %.1fs", time.time() - t0)
            for v in vaes:
                unload_model(v)
            del vaes, vae
            free_cuda()
        if need_text:
            self.status.update(stage="loading text encoder")
            t_load = time.time()
            te, tok = self.arch.get_text_encoder(cfg, self.model_dir)
            t_load = time.time() - t_load
            self.status.update(stage="caching text embeddings")
            t0 = time.time()
            encoders = self._extra_text_encoders(te, tok, items, prompts, devices, t_load)
            for subject in self.isolation or []:  # LoRA Isolation: does the fused word keep the class token whole?
                from .isolation import fusion_warning

                warn = fusion_warning(tok, subject)
                if warn:
                    log.warning("LoRA Isolation: %s", warn)
            cache_text(items, cfg, te, tok, extra_prompts=prompts,
                       progress=lambda i, n: self.status.update(step=i, total=n),
                       encoders=encoders if len(encoders) > 1 else None, encode_batch_fn=self.arch.encode_prompts)
            log.info("Text caching took %.1fs", time.time() - t0)
            for enc in encoders[1:]:  # (the copies on other GPUs first: the vision tower may need their room)
                unload_model(enc[0])
            del encoders
            free_cuda()
            if ref_jobs:  # while the encoder is loaded: the vision tower joins it, then goes
                from .h3 import reference

                self.status.update(stage="encoding sample reference pictures")
                reference.cache_reference_prompts(cfg, self.model_dir, te, tok, ref_jobs,
                                                  progress=lambda i, n: self.status.update(step=i, total=n),
                                                  devices=devices)
            unload_model(te)
            del te, tok
            free_cuda()
            log.info("Text encoder unloaded after caching")
        if need_sampling_text:
            self.status.update(stage="loading the sampling model's text encoder")
            log.info("Samples and probes render on %s, whose text cache is its own (%s, not %s): encoding their "
                     "%d prompts again with its text encoder", cfg.sample_model_path,
                     text_cache_path(scfg, "").name.split("_", 1)[-1], text_cache_path(cfg, "").name.split("_", 1)[-1],
                     len(prompts))
            te2, tok2 = self.arch.get_text_encoder(scfg, self.model_dir)
            self.status.update(stage="caching text embeddings (sampling model)")
            cache_text([], scfg, te2, tok2, extra_prompts=prompts,
                       progress=lambda i, n: self.status.update(step=i, total=n),
                       encode_batch_fn=self.arch.encode_prompts)
            unload_model(te2)
            del te2, tok2
            free_cuda()
        self._reference_snapshot = {}  # (the pictures are in the cache files from here on)

    def _extra_text_encoders(self, te, tok, items, prompts, devices, load_seconds: float) -> list[tuple]:
        """[(te, tokenizer, device), ...]: the loaded encoder plus a copy on every other GPU when it pays off.

        A copy only fits when the encoder sits wholly on one GPU (a quantized Qwen3.5-9B, ~10 GB; bf16 is 19 GB and
        is spread over several devices instead). Whether it pays off is measured: the first few prompts are encoded
        on the loaded copy, and a second copy is loaded only if the time it saves on the remaining prompts beats
        its load time (taken from how long the first copy took to load)."""
        import dataclasses

        from .dataset import text_jobs

        tensors = list(te.parameters()) + list(te.buffers())
        te_devs = {norm_device(t.device) for t in tensors if t.device.type != "meta"}
        primary = [(te, tok, next(iter(te_devs)) if len(te_devs) == 1 else "cpu")]
        if len(devices) < 2:
            return primary
        todo, _ = text_jobs(items, self.cfg, prompts)
        if len(te_devs) != 1 or not next(iter(te_devs)).startswith("cuda"):
            log.info("Text caching stays on one encoder: it is spread over %s (a quantized text encoder fits one GPU "
                     "per copy)", ", ".join(sorted(te_devs)))
            return primary
        if len(todo) <= TEXT_TIMING_PROMPTS * 2:
            return primary
        stamps = [(time.time(), 0)]  # (time, prompts done) after each batch
        cache_text(items, self.cfg, te, tok, extra_prompts=prompts, max_prompts=TEXT_TIMING_PROMPTS,
                   progress=lambda i, n: (stamps.append((time.time(), i)), self.status.update(step=i, total=len(todo))),
                   encode_batch_fn=self.arch.encode_prompts)
        (t0, _), (t1, n1), (t_end, n_end) = stamps[0], stamps[min(1, len(stamps) - 1)], stamps[-1]
        per_prompt = (t_end - t1) / max(1, n_end - n1)  # skips the first (warm-up) batch
        warm_up = max(0.0, t1 - t0 - per_prompt * n1)  # first-call cost, which a new copy pays again
        cost = load_seconds + warm_up
        remaining = len(todo) - TEXT_TIMING_PROMPTS
        saved = remaining * per_prompt * (1 - 1 / len(devices))
        if saved < cost * 1.2:
            log.info("Text caching stays on one encoder: %d prompts left at %.2fs each; a second copy would save "
                     "~%.0fs but costs ~%.0fs (load %.0fs + first-call warm-up %.0fs)", remaining, per_prompt, saved,
                     cost, load_seconds, warm_up)
            return primary
        log.info("Text caching: %d prompts left at %.2fs each; an encoder copy per GPU saves ~%.0fs (costs ~%.0fs)",
                 remaining, per_prompt, saved, cost)
        size = sum(t.numel() * t.element_size() for t in tensors)
        out = primary
        for d in devices:
            if d == primary[0][2]:
                continue
            free, _ = torch.cuda.mem_get_info(torch.device(d))
            if free < size * 1.15 + 1.5 * 2**30:
                log.info("Text caching: not enough free memory on %s for a second encoder (%.1f GB free, %.1f GB "
                         "needed)", d, free / 2**30, size / 2**30)
                continue
            self.status.update(stage=f"loading text encoder copy on {d}")
            te2, tok2 = self.arch.get_text_encoder(dataclasses.replace(self.cfg, text_encoder_device=d), self.model_dir)
            out.append((te2, tok2, d))
        return out

    # MiniMax H3 trained on stills only: the first 20 blocks carry motion. Training all 50 on photos cut motion by
    # about half in the community's tests (johndopamine, davidsnow1; Fizgig skips blocks 0-19 for photos)
    H3_STILL_BLOCKS = "20-49"

    def _resumed_layout(self, cfg: TrainConfig) -> dict | None:
        """The LoRA layout of the run a resume continues, {"lora_targets": [...] or None, "lora_blocks": "..."}, as
        that run recorded it: a training state's saved settings, or a LoRA file's rulztrainer_config. Those hold the
        layout after the trainer's own choices (a stills-only MiniMax H3 run's blocks 20-49, still_lora_targets /
        still_lora_blocks on a run without clips); config.yaml, written before them, holds what the run started from.
        None when nothing is recorded."""
        saved = None
        if cfg.resume_state:
            cached = getattr(self, "_resume_state_cache", None)  # (_preflight_resume read the state)
            st = cached[1] if isinstance(cached, tuple) and len(cached) == 2 else None
            saved = st.get("config") if isinstance(st, dict) else None
        elif cfg.resume_from:
            saved = lora_mod.recorded_config(cfg.resume_from)
        if not isinstance(saved, dict) or "lora_blocks" not in saved:
            return None
        targets = saved.get("lora_targets")
        return {"lora_blocks": str(saved.get("lora_blocks") or "").strip(),
                "lora_targets": [str(t) for t in targets] if isinstance(targets, (list, tuple)) else None}

    def _file_blocks(self, path) -> str:
        """MiniMax H3: the blocks a LoRA file trains, from its module names, for a file that records no settings (another
        trainer's): "" when it covers every block, else a lora_blocks value such as "20-49"."""
        found = {int(m.group(1)) for name in lora_mod.file_module_names(path)
                 for m in [re.match(r"blocks_(\d+)_", name)] if m}  # (token_refiner_blocks_N: the text refiner's)
        n = int(getattr(self.arch, "n_blocks", 0) or 50)
        if not found or found >= set(range(n)):
            return ""
        return lora_mod.format_blocks(found)

    def _resume_layout(self, cfg: TrainConfig) -> None:
        """A resume keeps the blocks of the LoRA it continues. With lora_blocks empty they come from the resumed run's
        record (_resumed_layout): config.yaml, which the out-of-memory restart and a resume set up from it read, holds
        the empty value the run started from, not the blocks the trainer picked (MiniMax H3's 20-49 on stills,
        still_lora_blocks without clips). Without this a training state refused to load (fewer modules than the run
        made) and a resume_from trained fresh layers in the blocks the LoRA had left out: H3's blocks 0-19, which carry
        its motion. A lora_blocks that is set ("all" included) stays as given."""
        if (not (cfg.resume_from or cfg.resume_state) or (cfg.lora_blocks or "").strip() or cfg.race or self.race_rows
                or cfg.finetune):
            return
        layout = self._resumed_layout(cfg)
        if layout is not None:
            blocks, source = layout["lora_blocks"], "as it recorded"
        elif cfg.resume_from and not cfg.resume_state and self.arch.name == "minimax_h3":
            try:
                blocks, source = self._file_blocks(cfg.resume_from), "from the file's layers"
            except Exception:  # noqa: BLE001 (an expert pair's name, or no file: loading says what is wrong)
                return
        else:
            return
        if blocks and blocks.lower() not in ("all", "*"):
            cfg.lora_blocks = blocks
            log.info("Resumed run: training blocks %s, the resumed LoRA's own (%s; set lora_blocks to all to train "
                     "every block)", blocks, source)

    def _h3_still_blocks(self, cfg: TrainConfig, clips: list, recordings: int = 0) -> None:
        """A MiniMax H3 run with no video clips and no lora_blocks trains blocks 20-49 (lora_blocks "all" keeps every
        block). Not on a resume, which keeps the blocks of the LoRA it continues (_resume_layout), or a race, whose
        LoRA layout is already set, nor with still_lora_targets / blocks (the stills' layers are already chosen).
        `clips`: the video clips alone: sound recordings (`recordings` of them) have no motion to protect, so pictures
        with recordings, or recordings alone, keep blocks 20-49; only real video trains every block."""
        if (self.arch.name != "minimax_h3" or [c for c in clips if not getattr(c, "audio_only", False)]
                or (cfg.lora_blocks or "").strip() or cfg.resume_from
                or cfg.resume_state or cfg.race or self.race_rows or cfg.still_masking()):
            return
        cfg.lora_blocks = self.H3_STILL_BLOCKS
        log.info("MiniMax H3 on %s only: training blocks %s to keep the video model's motion (set lora_blocks "
                 "to all to train every block)", "pictures and sound recordings" if recordings else "stills",
                 self.H3_STILL_BLOCKS)

    def _still_layout(self, cfg: TrainConfig, clips: list) -> None:
        """still_lora_targets / still_lora_blocks before the LoRA is made. Without clips every batch is stills, so
        they are the LoRA (lora_targets / lora_blocks): no layer is made that would never train. With clips the LoRA
        keeps its own layout and _still_gradless picks the part a batch of stills leaves alone."""
        self.still_gradless_names: list[str] = []
        if not cfg.still_masking():
            return
        unknown = [t for t in cfg.still_lora_targets if t not in self.arch.target_groups]
        if unknown:
            raise ValueError(f"still_lora_targets {unknown} do not exist for {self.arch.label} (its groups: "
                             f"{', '.join(self.arch.target_groups)})")
        if not getattr(self.arch, "supports_video", False):
            log.info("still_lora_targets / still_lora_blocks: %s trains stills only, so they are the LoRA's layout",
                     self.arch.label)
        if clips:
            return
        if cfg.resume_from or cfg.resume_state:  # the LoRA it continues keeps its layout (blocks: _resume_layout)
            layout = self._resumed_layout(cfg)
            if layout is not None and layout["lora_targets"] is not None:
                cfg.lora_targets = list(layout["lora_targets"])
                log.info("still_lora_targets / still_lora_blocks on a resumed run with no clips: the resumed LoRA's "
                         "layout stays: %s, blocks %s", ", ".join(cfg.resolved_lora_targets()),
                         (cfg.lora_blocks or "").strip() or "all")
            else:
                log.warning("still_lora_targets / still_lora_blocks on a resumed run with no clips: the resumed LoRA "
                            "records no layout, so lora_targets / lora_blocks stay as set")
            return
        if cfg.still_lora_targets:
            cfg.lora_targets = list(cfg.still_lora_targets)
        if (cfg.still_lora_blocks or "").strip():
            cfg.lora_blocks = cfg.still_lora_blocks
        log.info("No video clips: every batch is stills, so the LoRA trains the stills' layers alone: %s, blocks %s",
                 ", ".join(cfg.lora_targets), (cfg.lora_blocks or "").strip() or "all")

    def _still_keep(self, model, cfg: TrainConfig, clips: list) -> set[str] | None:
        """With clips and still_lora_targets / still_lora_blocks: the modules a batch of stills trains (their groups
        and blocks), read before the LoRA is made (the family's lookup skips modules already wrapped). None: off."""
        if not clips or not cfg.still_masking():
            return None
        targets = list(cfg.still_lora_targets) or list(cfg.lora_targets)
        spec = (cfg.still_lora_blocks or "").strip() or cfg.lora_blocks
        return set(self._filter_experts(self.arch.lora_module_names(
            model, targets, lora_mod.parse_blocks(spec, self._n_blocks(model)), cfg.train_text_embedder)))

    def _still_gradless(self, injected: dict, keep: set[str] | None, cfg: TrainConfig, clips: list) -> None:
        """The LoRA modules a batch of stills gives no gradient: every one outside `keep` (_still_keep). They still
        act in its forward."""
        if keep is None or not injected:
            return
        targets = list(cfg.still_lora_targets) or list(cfg.lora_targets)
        spec = (cfg.still_lora_blocks or "").strip() or cfg.lora_blocks
        self.still_gradless_names = [nm for nm in injected if nm not in keep]
        trained = len(injected) - len(self.still_gradless_names)
        if not trained:
            raise ValueError("still_lora_targets / still_lora_blocks leave a batch of stills nothing to train: none of "
                             "the LoRA's modules is in their groups and blocks")
        n_rec = sum(1 for c in clips if getattr(c, "audio_only", False))
        what = f"{len(clips) - n_rec} clips" + (f" and {n_rec} sound recordings" if n_rec else "") \
            if len(clips) > n_rec else f"{n_rec} sound recordings"
        log.info("Mixed dataset (%s): batches of stills train %d of the LoRA's %d modules (%s, blocks %s); the "
                 "other %d learn from the clips alone. Clips train all of them", what, trained, len(injected),
                 ", ".join(targets), spec or "all", len(self.still_gradless_names))

    def _still_mask(self, rinj: dict, batch, sound: bool | None = None):
        """The gradless block for one batch: a mixed run's batch of stills leaves still_gradless_names alone
        (lora.gradless); a batch without sound (stills, silent clips) of a family that trains sound leaves
        audio_gradless_names alone (the audio stream does not run, so they get no gradient; gradless keeps their
        .grad None, so the optimizer moves no weight decay or momentum on them); anything else trains the whole LoRA.
        A bucket holds one frame count and one has_audio, so a batch is all stills or all clips, all with sound or
        all without. sound: whether the batch's sound runs (its job carries it; audio_loss_weight 0 drops it, and the
        batch trains as a silent one); None: the items' has_audio."""
        names = []
        still = getattr(self, "still_gradless_names", None)
        if still and not any(getattr(it, "frames", 1) > 1 for it in batch):
            names += still
        silent = getattr(self, "audio_gradless_names", None)
        if sound is None:
            sound = any(getattr(it, "has_audio", False) for it in batch)
        if silent and not sound:
            names += silent
        if not names:
            return contextlib.nullcontext()
        return lora_mod.gradless([rinj[nm] for nm in dict.fromkeys(names) if nm in rinj])

    def _warn_silent_recordings(self) -> None:
        """A batch of sound recordings met a configuration whose audio loss is 0 (a race row at weight 0: the dataset is
        prepared once for every row): it counts as a zero contribution, once said."""
        if not self._silent_rec_warned:
            self._silent_rec_warned = True
            log.warning("Sound recordings train only the sound, and audio_loss_weight is 0 for this configuration: their "
                        "batches add nothing to its step (no forward, no backward)")

    def _audio_gradless(self, injected: dict) -> None:
        """audio_gradless_names: the LoRA modules of a family that trains sound (Arch.audio_module: its audio stream
        and the cross attention between the streams) that only a batch with sound trains."""
        audio_module = getattr(self.arch, "audio_module", None)
        self.audio_gradless_names = [nm for nm in injected if audio_module(nm)] if audio_module else []
        if self.audio_gradless_names:
            log.info("%d of the LoRA's %d modules belong to the audio stream (or its cross attention): only batches "
                     "of clips with sound train them", len(self.audio_gradless_names), len(injected))

    def run(self):
        try:
            self._run()
        except Exception as e:  # noqa: BLE001
            log.exception("Training failed")
            self._save_after_crash()
            self.status.update(stage="error", error=f"{type(e).__name__}: {e}", done=True)
            self._save_history("error")
            raise
        finally:
            self._close_probe_worker()
            self._close_remote()
            if getattr(self, "block_swap", None) is not None:
                try:  # prefetched weight copies still copying in are waited for before they can go (blockswap.py)
                    self.block_swap.reset()
                except Exception:  # noqa: BLE001 (after a CUDA error: the run's own error is the one to report)
                    log.warning("Block swap: waiting for the prefetched copies at the end of the run failed",
                                exc_info=True)
            if getattr(self, "ema", None) is not None:  # its background thread (ema_on_cpu) ends with the run
                try:
                    if not self.ema.close():
                        log.warning("Weight average: its background thread did not end within 30 s")
                except Exception:  # noqa: BLE001
                    log.warning("Weight average: ending its background thread failed", exc_info=True)

    def _forward(self, model, noisy, t, embeds, mask, refs, *, edit_batch=True, audio=None, keep=None):
        """The model on a batch. audio: a batch with sound's noised audio latents (a family that trains sound): the
        model then returns (video, audio) predictions; without it, the video prediction alone. keep: background_kept's
        image-token indices (the families in capabilities.BACKGROUND_KEPT, thinning.py): the prediction is then
        [1, C, 1, Kc], the kept tokens' cells (RegionBatch.keep's order)."""
        if self.cfg.has_edit_data() and edit_batch and refs is None:
            raise RuntimeError("edit batch is missing reference latents")
        if keep is not None and audio is not None:  # (the keep call below would drop the sound without a word)
            raise RuntimeError("background_kept cannot thin a batch with sound")
        if keep is not None:
            return model(noisy, t, embeds, mask, token_keep=keep, **self.arch.model_kwargs(refs))
        if getattr(self.arch, "i2v", False):  # Wan 2.2 I2V-A14B: `refs` holds the batch's first-frame condition
            if refs is None:
                raise RuntimeError("an image-to-video batch is missing its first-frame condition")
            return model(noisy, t, embeds, mask, **self.arch.model_kwargs(None, condition=refs))
        if audio is not None:
            return model(noisy, t, embeds, mask, **self.arch.model_kwargs(refs, audio=audio))
        return model(noisy, t, embeds, mask, **self.arch.model_kwargs(refs))

    def _run(self):
        cfg = self.cfg
        if cfg.transformer_link:  # a Civitai / Hugging Face link: the file first, before anything reads the model
            self._materialize_link(cfg)
        from . import runplan

        # an edit run's and Wan 2.2 A14B's settings and refusals, then validate() (the new UI's blocking runs the same
        # on a copy before a start)
        runplan.first_checks(cfg, say=lambda note: log.info("%s", note))
        for i, row in enumerate(lora_merge.rows(cfg), 1):  # (a malformed row raises): before any download
            if not Path(row["path"]).expanduser().is_file():
                raise FileNotFoundError(f"merge_loras row {i}: file not found: {row['path']}")
        from .runplan import check_state_paths

        check_state_paths(cfg)  # (validate() lets a state not written yet pass: a queued run waits for it)
        self._check_face_scoring()  # (before any download: a likeness run without face scores wastes the GPU)
        self._preflight_resume(cfg)  # safe load and the model/rank check, before the model is read
        rows = race_mod.variant_configs(cfg) if cfg.race else [("", cfg, {})]
        for row_name, row_cfg, _ in rows:
            name, lr, reason = effective_optimizer(row_cfg)
            if reason:
                log.warning("%s%s", f"{row_name}: " if row_name else "", reason)
            elif (row_cfg.isolation and float(row_cfg.dop_weight or 0) > 0 and name in AUTOMAGIC
                  and row_cfg.isolation_keep_optimizer):
                log.warning("%sIsolation with %s kept as picked (isolation_keep_optimizer; experimental, untested): "
                            "its rate stays in %g .. %g. On Automagic DOP's every-other-step pull-back drove the rate "
                            "to its floor; watch the lr in the log", f"{row_name}: " if row_name else "", name,
                            row_cfg.automagic_min_lr, row_cfg.automagic_max_lr)
        if not cfg.race:
            self.status.update(optimizer=effective_optimizer(cfg)[0])
        torch.manual_seed(cfg.seed)
        rng = random.Random(cfg.seed)
        gen = torch.Generator("cpu").manual_seed(cfg.seed)
        self.ts_strata = make_strata(cfg)
        from .comfy_files import planned_downloads, resolve_downloads

        try:  # (what the downloads will be, for remote render: the helper fetches those files itself)
            self.remote_plan = tuple(planned_downloads(cfg)) if cfg.remote_render == "auto" else ()
        except Exception:  # noqa: BLE001
            self.remote_plan = ()
        self.status.update(stage="model files")
        cfg = self.cfg = resolve_downloads(cfg, progress=self._stage_progress)
        self.arch = get_arch(cfg)  # a downloaded single file names its own family
        self.status.update(stage="resolving model")
        Q.set_int8_defaults(cfg.int8_matmul, cfg.int8_backward)  # every QuantLinear built from here on
        Q.set_nvfp4_default(cfg.nvfp4_matmul, cfg.nvfp4_backward)
        # nvfp4 layers quantized on load keep their top-r part in bf16; only with nvfp4_matmul, as the UI shows it
        Q.set_nvfp4_stabilizer(cfg.nvfp4_stabilizer_rank if cfg.nvfp4_matmul else 0)
        self.model_dir = self.arch.resolve_for_config(cfg)
        self.arch = detect_arch(cfg, self.model_dir)
        if self.model_dir is not None and not (cfg.model_source == "files" and cfg.transformer_file):
            # the first checks saw a repo id, now it is a folder: FastH3 is refused here and not by its loader, which
            # comes after the face analysis and the caching
            from .h3 import fasth3

            ref = str(cfg.model_path or "").strip().lower().endswith(fasth3.REF_SUFFIX)
            if problem := fasth3.problem(self.model_dir, ref):
                raise ValueError(f"model_path: {problem}")
        cfg.model_arch = self.arch.name
        for note in runplan.expert_pair_settings(cfg, self.arch):  # (again: a single file names its family only now)
            log.info("%s", note)
        if self.arch.name == "sdxl":  # found by its folder or file only now: validate() may have guessed another family
            cfg.validate_sdxl()
            self.ts_strata = make_strata(cfg)  # (validate_sdxl may move timestep_sampling to reference)
        if not self.arch.velocity_target:  # Ostris MGIT, the same way: what it cannot train is refused, race rows too
            for _, row_cfg, _ in race_mod.variant_configs(cfg) if cfg.race else [("", cfg, {})]:
                for msg in capabilities.violations(self.arch.name, row_cfg).values():
                    raise ValueError(msg)
            self.ts_strata = make_strata(cfg)  # (its reference draw takes timestep_buckets, the guessed family's may not)
        if cfg.sample_model_path and not cfg.finetune:  # (a fine-tune renders itself)
            self.arch.check_sample_model(cfg, cfg.sample_model_path)
        # background_kept again, for the family found: validate() guesses MOSS-Image for a folder that names no family,
        # and MOSS-Image takes it, so a model without token_keep would fail at its first step (nothing runs with all)
        cfg.validate_background_kept()
        if self.arch.max_text_tokens and cfg.max_token_length != self.arch.max_text_tokens:
            log.info("max_token_length %d -> %d: %s's text encoders read %d tokens", cfg.max_token_length,
                     self.arch.max_text_tokens, self.arch.label, self.arch.max_text_tokens)
            cfg.max_token_length = self.arch.max_text_tokens
        log.info("Model architecture: %s", self.arch.label)
        self._merge_preflight(cfg)  # merge_loras: refused here, before anything is cached or loaded
        attention.set_backend(cfg.attention_backend, cfg.device)
        log.info("Attention backend: %s%s", attention.backend_name(),
                 " (auto: cuDNN on a Blackwell GPU)" if cfg.attention_backend == "auto"
                 and attention.backend_name() == "cudnn" else "")
        int8_attention.configure(cfg.sample_int8_attention)
        alloc = os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        if alloc:
            log.info("CUDA allocator: %s", alloc)
        if not cfg.lora_targets:
            cfg.lora_targets = list(self.arch.default_targets)
            log.info("LoRA targets: the %s default (%s)", self.arch.label, ", ".join(cfg.lora_targets))
        self._check_resolved_resume(cfg)
        if cfg.race:  # the dataset is prepared for whatever any configuration of the race needs
            self.race_base = cfg
            cfg = self.cfg = self._race_prep_config(cfg)
        self._h3_sound_resume(cfg)  # (MiniMax H3: a state saved before sound training resumes without sound)
        broken: dict = {}  # (control pictures without a readable header: named below with the files that are cut off)
        items = scan_dataset(cfg, broken)
        id4_note = ideogram4_caption_warning(items, cfg)
        if id4_note:
            log.warning(id4_note)
        # the regularisation dataset (reg_dir): read now, so a folder without captions stops the run before the
        # analysis and the caching. Kept out of `items`: nothing below that reads the subject sees its pictures
        self.reg_items = scan_reg(cfg)
        items = self._check_pictures(cfg, items, broken)
        if self.reg_items:
            log.info("Regularisation dataset: %d pictures in %s at a loss weight of x%g; they train whole and plain "
                     "(their own captions, no trigger word, no caption dropout, crops, region weights, loss watch or "
                     "likeness references)", len({it.image for it in self.reg_items}), cfg.reg_dir, cfg.reg_weight)
        # video clips (train_frames above 1) skip what reads pictures: face analysis, crops, region maps, the
        # held-out photos, the look filter; their batches train on the plain loss (load_batch gives them no regions)
        # (a sound recording is a clip here too: neither is a picture, and both train the whole LoRA)
        all_clips = [it for it in items if it.frames > 1]
        items = [it for it in items if it.frames <= 1]
        clips = [it for it in all_clips if not it.audio_only]  # the video clips alone
        recordings = [it for it in all_clips if it.audio_only]
        self._resume_layout(cfg)
        self._still_layout(cfg, all_clips)
        self._h3_still_blocks(cfg, clips, len(recordings))
        log.info("Dataset: %d images%s%s in %s", len({it.image for it in items}),
                 f" and {len(clips)} video clips of {clips[0].frames} frames" if clips else "",
                 f" and {len(recordings)} sound recordings" if recordings else "",
                 ", ".join(spec.path for spec in cfg.dataset_specs()))
        self._sound_start_notes(cfg, all_clips)
        items = self.analyze_dataset(items)
        items = self._split_holdout(cfg, items)
        self.look_outliers = self._look_outlier_images(cfg, items)
        self._fill_sample_trigger(cfg, items)  # ({trigger} in the sample prompts; before the isolation fuses them)
        if cfg.isolation:
            raw_checks = list(cfg.probe_checks or [])  # (before the isolation writes them out for the first subject)
            items = self._isolation_prepare(cfg, items)
            self._plan_people(cfg, raw_checks)
        else:
            self._plan_people(cfg, [])  # (a resumed per-person state refuses a run without isolation)
        items = items + all_clips
        self.edit_pairs = edit_sample_pairs(items) if cfg.has_edit_data() else []
        if self.edit_pairs:
            log.info("Edit samples: %d pair(s) rendered at every sample point beside the sample prompts (%s)",
                     len(self.edit_pairs), ", ".join(Path(str(it.image)).name for it in self.edit_pairs))
        # (the held-out photos need latents and texts for their sweeps)
        if high_noise.enabled(cfg):  # smaller latents on high-noise steps: the pictures that get a small twin
            why = high_noise.refusal(cfg, self.arch, items + self.reg_items)
            if why:
                raise ValueError(why)
            n_small = high_noise.attach(items + self.reg_items, cfg, self.arch)
            log.info(high_noise.announce(cfg, n_small))
            blocked = [] if cfg.race else high_noise.config_reasons(cfg)  # (a race's configurations each have their own)
            if blocked:
                log.warning("high_noise_downscale: batches train at full size as long as this is active: %s. Turn it off "
                            "to train on the small latents, or set high_noise_downscale to 0",
                            ", ".join(blocked))
            if cfg.race_parallel:
                log.warning("high_noise_downscale: parallel race lanes train at full size (the setting acts in the "
                            "single-lane training loop)")
        self.prepare_cache(items + self.reg_items + self.holdout_items)

        self.status.update(stage="loading transformer", step=0, total=cfg.steps)
        # block swap: loaded in RAM, the swapped blocks' frozen weights stay there and the rest moves to the GPU
        model = self.arch.get_transformer(cfg, self.model_dir, device="cpu" if cfg.block_swap > 0 else None)
        self._merge_loaded(model, "the training model")
        model.gradient_checkpointing = cfg.gradient_checkpointing  # (an expert pair passes it to both experts)
        self.pair = model if getattr(self.arch, "expert_pair", False) else None
        if self.pair is not None:
            log.info("Wan 2.2 A14B: %s; both experts in RAM, one at a time on %s (boundary %g; the LoRA adapters of "
                     "both stay on the GPU)", self._experts_note(cfg), model.home, model.boundary)
        if hasattr(self.arch, "bind_model"):  # SDXL: what the loaded model predicts (sigma bounds, loss weight)
            self.arch.bind_model(cfg, model)
        n_quant = Q.configure_int8(model, cfg.int8_matmul, cfg.int8_backward)
        n_fp4 = Q.configure_nvfp4(model, cfg.nvfp4_matmul, cfg.nvfp4_backward, cache=self._nvfp4_cache_on())
        if n_quant - n_fp4:
            log.info("%d quantized Linear layers: int8 matmul %s (backward %s)", n_quant - n_fp4,
                     "on" if cfg.int8_matmul else "off", cfg.int8_backward)
        if n_fp4:
            self._log_nvfp4(n_fp4)
        self._note_dropout()
        blocks = lora_mod.parse_blocks(cfg.lora_blocks, self._n_blocks(model))
        if self.race_rows:  # wrappers over every configuration's modules
            blocks = self._race_lora_layout(model)
        unknown = [t for t in cfg.lora_targets if t not in self.arch.target_groups] if not self.race_rows else []
        if unknown:
            log.warning("LoRA targets %s do not exist for %s and are ignored", unknown, self.arch.label)
        if cfg.finetune:  # the targets' own weights train, by rotation (finetune.py); no adapter
            from .finetune import FineTuner, layout_of

            injected = {}
            names = self._lora_names(model, blocks)
            if not names:
                raise ValueError("No layers selected to fine-tune: check lora_targets / lora_blocks")
            self.ft = FineTuner(model, names, self.devices[0], log)
            kept = self.ft.kept_names(cfg.finetune_resume) if cfg.finetune_resume else []
            if kept:  # (now, before a training adapter wraps layers: the family's lookup skips wrapped ones)
                self.ft_layout = layout_of(self.arch, model, [*names, *kept], cfg.lora_targets, cfg.train_text_embedder,
                                           self._n_blocks(model))
            backprop = None  # a window spans every block: the backward runs through all of them
        else:
            still_keep = self._still_keep(model, cfg, all_clips)
            injected = lora_mod.inject_lora(model, cfg.lora_rank, cfg.lora_alpha, cfg.lora_targets,
                                            include_text_embedder=cfg.train_text_embedder, dropout=cfg.lora_dropout,
                                            blocks=blocks, names=self._lora_names(model, blocks),
                                            kind=cfg.network_type, factor=cfg.lokr_factor,
                                            block=cfg.oft_block_size, constraint=cfg.oft_constraint, dora=cfg.dora,
                                            stages=cfg.boft_stages, delora_lambda=cfg.delora_lambda)
            # blocks the backward runs from (None = all); a UNet's blocks are no chain (skip connections), so the
            # backward always runs through all of them; an expert pair has no one chain of blocks (each expert is one)
            backprop = (lora_mod.backprop_blocks(model, injected, blocks)
                        if self.arch.linear_blocks and self.pair is None else None)
            self._still_gradless(injected, still_keep, cfg, all_clips)
            self._audio_gradless(injected)
            if self.pair is not None:
                self.pair.home_adapters()  # the idle expert's wrappers were made on the CPU: every adapter on the GPU
                self.pair.set_active(self._expert_at(0))  # (the training loop puts the step's own expert in place)
                self.status.update(expert=self.pair.active, experts=list(self._trained_experts()))
        if blocks is not None:
            log.info("LoRA blocks: %s (%d of %d); %s", lora_mod.format_blocks(blocks), len(blocks),
                     self._n_blocks(model),
                     f"backward skips blocks before {min(blocks) if blocks else 'n/a'}" if backprop is not None else
                     "the backward runs through every block" if not self.arch.linear_blocks else
                     "LoRA before the blocks too (text fusion / projections), so the backward runs through every block")
        if not injected and not cfg.finetune:
            raise ValueError("No LoRA modules selected: check lora_targets / lora_blocks")
        if cfg.network_type == "psoft" and injected:  # the SVD of every layer, once (a resumed state holds the basis)
            dev = self.devices[0]
            psoft_mod.prepare(injected, psoft_mod.settings(cfg),
                              dev if str(dev).startswith("cuda") and torch.cuda.is_available() else "cpu",
                              resumed=bool(cfg.resume_state))
        self._attach_training_adapter(model, log_it=True)
        if self.pair is not None:  # Wan 2.2 A14B: its own draw, and a line naming what it leaves out
            self._log_pair_sigmas(cfg)
        else:
            for level, text in resolution_shift_note(cfg, self.arch):
                (log.warning if level == "warning" else log.info)("%s", text)
        if self.arch.reference_sigmas_exact:  # (each family's own wording: Arch.reference_exact_note)
            for level, text in self.arch.reference_exact_note(cfg):
                (log.warning if level == "warning" else log.info)("%s", text)
        self.replicas = [(model, injected, self.devices[0])]
        if cfg.multi_gpu == "data_parallel":
            from .multigpu import DataParallelLoRA

            reps = []
            for dev in self.devices[1:]:
                self.status.update(stage=f"loading model replica on {dev}")
                m = self.arch.get_transformer(cfg, self.model_dir, device=dev)
                lora_merge.require_merged(m, cfg, f"the model replica on {dev}", self._merged_ident())
                m.gradient_checkpointing = cfg.gradient_checkpointing
                Q.configure_int8(m, cfg.int8_matmul, cfg.int8_backward)
                Q.configure_nvfp4(m, cfg.nvfp4_matmul, cfg.nvfp4_backward, cache=self._nvfp4_cache_on())
                inj = lora_mod.inject_lora(m, cfg.lora_rank, cfg.lora_alpha, cfg.lora_targets,
                                           include_text_embedder=cfg.train_text_embedder, dropout=cfg.lora_dropout,
                                           blocks=blocks, names=self._lora_names(m, blocks),
                                           kind=cfg.network_type, factor=cfg.lokr_factor,
                                           block=cfg.oft_block_size, constraint=cfg.oft_constraint, dora=cfg.dora,
                                           stages=cfg.boft_stages, delora_lambda=cfg.delora_lambda)
                self._attach_training_adapter(m)
                reps.append((m, inj, dev))
                self.replicas.append((m, inj, dev))
            self.dp = DataParallelLoRA(injected, reps)
            log.info("Data parallel on %s: %d images per step, LoRA grads averaged (dp_balance %s)",
                     ", ".join(self.devices), cfg.batch_size * cfg.gradient_accumulation * len(self.devices),
                     cfg.dp_balance)
            # measures in every mode (the log reports each GPU's speed); dp_balance off never changes the split
            self.balancer = Balancer(len(self.replicas), cfg.gradient_accumulation, cfg.dp_balance)
        elif cfg.multi_gpu == "model_split":
            from .multigpu import split_model

            split_model(model, self.devices, trained=backprop, plan=cfg.split_plan)
        n_fused = lora_mod.configure_fused_lora(model, cfg.fused_lora)
        for m, _, _ in self.replicas[1:]:
            lora_mod.configure_fused_lora(m, cfg.fused_lora)
        n_fused4 = lora_mod.configure_nvfp4_fused_lora(model, cfg.nvfp4_fused_lora)
        for m, _, _ in self.replicas[1:]:
            lora_mod.configure_nvfp4_fused_lora(m, cfg.nvfp4_fused_lora)
        if cfg.nvfp4_fused_lora:
            log.info("nvfp4_fused_lora: %d plain-LoRA nvfp4 layers can run their LoRA%s inside the FP4 path (GPUs with "
                     "FP4 tensor cores only; elsewhere unfused)", n_fused4,
                     " and stabilizer" if cfg.nvfp4_stabilizer_rank else "")
        if cfg.fused_lora:
            if n_fused:
                log.info("fused_lora: the LoRA of %d int8 W8A8 layers runs inside their kernels (forward: rescale "
                         "pass; backward: grad_x GEMM)", n_fused)
            else:
                log.info("fused_lora does nothing in this run: it needs a plain LoRA (not DoRA, LoKr or OFT, not a "
                         "fine-tune) on int8 / int8_convrot layers with int8_matmul on")
        self._nora_init_start(cfg, injected)  # before resume_from: the layers its file covers take the file's weights
        if cfg.resume_from:
            n = self._load_resume_lora(injected, cfg.resume_from)
            log.info("Resumed %d LoRA modules from %s", n, cfg.resume_from)
        if cfg.block_swap > 0:
            self._setup_block_swap(cfg, model)
        self.act_offload = []
        if cfg.activation_offload:
            from .actoffload import ActivationOffload

            for m, _, _ in self.replicas:
                m.activation_offload = ActivationOffload(model=m)
                self.act_offload.append(m.activation_offload)
            log.warning("activation_offload is experimental (measured on an RTX 5090 only): checkpointed blocks' "
                        "inputs wait in pinned RAM until the backward. Check the step time and peak VRAM against a run "
                        "without it")
        if cfg.checkpoint_save_attention and self.arch.supports_kept_blocks:
            for m, _, _ in self.replicas:
                m.save_attention = True
            log.warning("checkpoint_save_attention is experimental: checkpointed blocks keep their "
                        "attention outputs, so the backward's recompute skips attention. Check the step time and peak "
                        "VRAM against a run without it")
            if self.block_swap is not None:
                log.info("checkpoint_save_attention: the %d block-swapped blocks use the plain checkpoint",
                         len(self.block_swap.indices))
        if cfg.ffn_chunk_rows and self.arch.name in capabilities.FFN_CHUNK_FAMILIES:
            self._setup_ffn_chunks(cfg)
        self._eva_start(cfg, items, injected, model)  # lora_init: eva (eva.py): before the optimizer and any compile
        self._nora_start(cfg, injected)  # lora_init: nora, nora_init (nora.py): before them too
        if self.ft is not None:
            params, optimizer, scheduler = self._finetune_setup(cfg, items)
        elif self.race_rows is None:
            params = list(lora_mod.lora_parameters(injected))
            n_params = sum(p.numel() for p in params)
            log.info("%s: %d modules, %.2fM trainable params%s", lora_mod.adapter_label(
                cfg.network_type, cfg.lora_rank, cfg.lora_alpha, cfg.lokr_factor, cfg.oft_block_size, cfg.dora,
                cfg.oft_constraint, cfg.boft_stages, cfg.delora_lambda), len(injected), n_params / 1e6,
                " (LoKr: w1 up to factor x factor per layer, w2 the rest)" if cfg.network_type == "lokr" else
                " (OFT: output channels rotated in blocks)" if cfg.network_type == "oft" else
                " (BOFT: output channels rotated in butterfly stages)" if cfg.network_type == "boft" else
                " (OFT + LoRA: output channels rotated in blocks, and a LoRA added; untested on real weights)"
                if cfg.network_type == "oftlora" else
                f" ({lora_mod.CB.display_name(cfg.network_type)}: " + " and ".join(
                    {"oft": "output channels rotated in blocks", "lora": "a LoRA added", "lokr": "a LoKr added"}[p]
                    for p in lora_mod.CB.parts_of(cfg.network_type)) + "; untested on real weights)"
                if lora_mod.CB.is_combined(cfg.network_type) else
                " (LoHa: the Hadamard product of two rank-r pairs)" if cfg.network_type == "loha" else
                " (GLoRA: a change that scales with the layer's weight, plus a low-rank part)"
                if cfg.network_type == "glora" else
                " (DeLoRA: untested on real weights; saved as a plain LoRA, resumes from the state folder)"
                if cfg.network_type == "delora" else
                " (PSOFT: a rotation inside each layer's top-r singular directions)" if cfg.network_type == "psoft"
                else
                " (HRA: Householder reflections on the layer's input; untested on real weights; saved as a plain LoRA "
                "of the weight change, resumes from the state folder)" if cfg.network_type == "hra" else "")
            optimizer, scheduler = self._make_optimizer(cfg, injected)
            if schedulefree.is_schedule_free(optimizer):  # saves, samples and probes use its average (_averaged)
                self.sf_optimizer = optimizer
        else:  # each configuration of the race builds its own on its first turn
            params, optimizer, scheduler = [], None, None
        step = 0
        if cfg.resume_state:
            step = self.load_state(cfg.resume_state, injected, optimizer, scheduler, gen, rng)
            log.info("Resumed training state from %s at step %d", cfg.resume_state, step)
        if cfg.lora_ema > 0 and self.ft is not None:
            log.info("Weight average (lora_ema) is not kept for a fine-tune; saves extract the deltas as they are")
        if cfg.lora_ema > 0 and self.race_rows is None and self.ft is None:
            per_step = cfg.batch_size * cfg.gradient_accumulation * len(self.replicas)
            self.ema = self._make_ema(cfg, injected)
            if hasattr(optimizer, "bind_ema"):  # (Hull moves the shadow with its factors: ema.shadow waits for the
                optimizer.bind_ema(self.ema)  # update in flight, so that works with the average in system memory too)
            if self.resumed_ema is not None:
                self.ema.load_state_dict(self.resumed_ema)
                log.info("Weight average restored from the training state (%d images averaged)", self.ema.images)
            elif cfg.resume_state:
                log.info("Weight average starts from the resumed weights (the state has none)")
            log.info("Weight average (EMA) of the LoRA for saves, samples and probes: decay %g per image (%.4f per "
                     "step of %d images), %.0f MB, kept %s", cfg.lora_ema, self.ema.steady_step_decay(per_step),
                     per_step, self.ema.nbytes() / 2**20,
                     f"in system memory ({self.ema_placement_why})" if self.ema.on_cpu
                     else f"on the GPU ({self.ema_placement_why})")
        self.resumed_ema = None  # (loaded, or not used by this run: a whole copy of the LoRA in RAM otherwise)
        if self.balancer is not None and self.resumed_dp_counts and len(self.resumed_dp_counts) == self.balancer.n:
            self.balancer.counts, self.balancer.decided_at = list(self.resumed_dp_counts), step
            log.info("Data parallel balance from the training state: %s batches per step",
                     "+".join(map(str, self.balancer.counts)))
        self.injected = injected
        self.sample_model = None
        if cfg.sample_model_path and self.ft is not None:
            log.warning("sample_model_path is ignored for a fine-tune: samples and probes render the fine-tuned model "
                        "itself")
            cfg.sample_model_path = ""
        for m, _, _ in self.replicas:  # (the reward stage renders on them even with a sampling model)
            self._set_preview_recipe(m)
        if not cfg.sample_model_path:
            for m, _, _ in self.replicas:
                self._attach_sampling_loras(m)
        self._check_sample_settings()
        if self._scores_pictures():
            self.vae = self.arch.get_vae(cfg, self.model_dir)
            self.face_scorer = self._make_face_scorer()
            self.body_scorer = self._make_body_scorer()
            self.controller = self._make_controller(items)
            self._resume_body_strangers(step)
        self.id_loss = self._make_id_loss()
        if self.id_loss is not None and self.resumed_id_loss is not None:
            self.id_loss.rng.setstate(self.resumed_id_loss["rng"])
            self.id_loss.n_eligible = self.resumed_id_loss["n_eligible"]
        if self.face_scorer is not None and self.face_detector is not None and self.face_detector is not self.face_scorer:
            # face_model antelopev2: buffalo_l's detector served the dataset analysis, the curriculum and the identity
            # loss's references. Not held for the whole run beside the R100 scorer (both on GPU 0 with face_provider
            # cuda); _ensure_face_detector makes it again if self-training analyses new pictures
            self.face_detector = None
            gc.collect()
        self._park_vae()  # to RAM until the first sample or probe (kept on the GPU if the identity loss uses it)
        self._park_body_models()
        if torch.cuda.is_available():
            from .multigpu import gpu_memory_summary

            log.info("GPU memory after model load: %s", gpu_memory_summary(self.devices))
        side = self.side_devices()
        if len(side) > 1:
            if cfg.multi_gpu == "model_split" and not cfg.sample_model_path:
                log.info("Samples and probes render on the split model one at a time (it spans %s); set a separate "
                         "sampling model to give each GPU its own images", ", ".join(side))
            else:
                log.info("Samples and probes split across %s (each GPU renders the next image in the queue)",
                         ", ".join(side))

        self._setup_alignment(cfg, items)
        self.resumed_alignment = None  # (its saved projectors: loaded, or not used by this run)
        do_compile, why = compiling.decide(cfg.compile_model, cfg.steps - step, self.devices)
        if do_compile and not self.arch.supports_compile:
            do_compile, why = False, f"{self.arch.label} runs eagerly (its blocks are not compiled)"
        if self.race_parallel and do_compile:
            do_compile, why = False, "race_parallel trains the model copies in threads at once"
        if self.ft is not None and do_compile:
            do_compile, why = False, "a fine-tune swaps its layers in and out of the model"
        if self.block_swap is not None and do_compile and not cfg.block_swap_compile:
            do_compile, why = False, ("block swap streams the blocks' weights in and out (block_swap_compile: true "
                                      "compiles with it, experimental)")
        elif self.block_swap is not None and do_compile:
            log.warning("block_swap_compile is experimental (measured on an RTX 5090 only): each block's forward is "
                        "compiled, the swap hooks run outside it. Check the compile report for recompiles and the step "
                        "time against a run without it")
        if do_compile and any(effective_optimizer(c)[0] in KEEL and c.keel_face_gain > 0 for c in
                              ([r[1] for r in self.race_rows] if self.race_rows is not None else [cfg])):
            do_compile, why = False, "Keel's face-token gain hooks the LoRA layers' outputs (keel_face_gain)"
        if do_compile and any(c.wants_parts() for c in
                              ([r[1] for r in self.race_rows] if self.race_rows is not None else [cfg])):
            do_compile, why = False, "Hull's region gains run a custom backward in the LoRA layers (hull_regions)"
        if do_compile and any(c.module_dropout > 0 and not module_dropout_reason(c) for c in
                              ([r[1] for r in self.race_rows] if self.race_rows is not None else [cfg])):
            do_compile, why = False, ("module dropout sets a different strength on each LoRA layer every batch, which a "
                                      "compiled block guards on and would recompile each step (module_dropout)")
        if do_compile and cfg.block_audit_every > 0:
            do_compile, why = False, ("the block audit switches LoRA layers off by their multiplier, which a compiled "
                                      "block guards on (block_audit_every)")
        if why:
            log.info("torch.compile %s (%s)", "on" if do_compile else "off", why)
        if do_compile:
            self.compile_dirs = compiling.cache_dirs(cfg.compile_cache, cfg.models_dir)
            got = compiling.load_cache(self.compile_dirs, self.replicas[0][2])
            if got is not None:
                log.info("compile_cache: loaded %s", got)
            for m, _, _ in self.replicas:
                self.compiled = self.compile(m, fall_back=cfg.compile_model == "auto",
                                             shape_swaps=self.race_rows is not None) or self.compiled
            if self.compiled and self.dp is not None:
                log.info("Data parallel + compile: replicas run one after another until compilation settles "
                         "(%d steps without a new graph), then in parallel", DP_COMPILE_QUIET_STEPS)
        self.all_items = items
        self._setup_start_images(cfg, items)  # (an image-to-video family: what its samples start from)
        self._setup_keyframe_images(cfg)  # (MiniMax H3: the pictures its sample clips start / end on, if any)
        self.copy_checker = self._make_copy_checker(items)
        self._check_near_duplicates(items)
        self.sides = cfg.training_sides()
        if cfg.resolution_step_up:
            if self.controller is None:
                raise ValueError("resolution_step_up needs working likeness probes (face/body references and their "
                                 "scoring packages); the controller could not be created")
            if len(self.sides) < 2:
                log.warning("resolution_step_up with a single resolution (%s): nothing to step up to; the stop "
                            "patience still applies", describe_sides(cfg))
            self.controller.enter_stage(self.res_stage)
            if self.person_likeness is not None:
                self.person_likeness.enter_stage(self.res_stage)
            if cfg.step_up_by_holdout():
                log.info("Resolution step-up: %s; next resolution after %d held-out sweep(s) without a better subject "
                         "score, stop after %d at the highest (step_up_holdout: the sweeps read at %g MP for the "
                         "whole run, whatever the stage)", describe_sides(cfg), cfg.step_up_patience,
                         cfg.step_up_stop_patience, side_to_mp(self.sides[-1]))
            elif cfg.lookahead_steps_up():
                log.info("Resolution step-up: %s; next resolution at each Keel lookahead pull "
                         "(keel_lookahead_step_up), stop after %d probe(s) without improvement at the highest",
                         describe_sides(cfg), cfg.step_up_stop_patience)
            else:
                log.info("Resolution step-up: %s; next resolution after %d probe(s) without improvement, stop after "
                         "%d at the highest", describe_sides(cfg), cfg.step_up_patience, cfg.step_up_stop_patience)
        elif len(self.sides) > 1:
            log.info("Training at %s mixed in every epoch", describe_sides(cfg))
        if cfg.keel_lookahead_step_up and not cfg.lookahead_steps_up():
            log.info("keel_lookahead_step_up is ignored: it needs %s", " and ".join(
                [n for n, on in (("a Keel optimizer with keel_lookahead on", cfg.lookahead_acts()),
                                 ("resolution_step_up", cfg.resolution_step_up)) if not on]))
        losses: list[float] = []
        grad_norms: list[float | None] = []  # each step's gradient norm before clipping, beside losses
        id_losses: list[list] = []  # [step, mean id loss] for steps that had eligible samples
        n_dev = len(self.replicas)

        def bind(v):
            """The loop's per-configuration values from the race configuration that trains now."""
            nonlocal cfg, injected, params, optimizer, scheduler, gen, rng, step, losses, grad_norms, id_losses
            nonlocal true_per_image_lr, id_w
            st = v.state
            cfg, injected, params = v.cfg, st["injected"], st["params"]
            optimizer, scheduler, gen, rng = st["optimizer"], st["scheduler"], st["gen"], st["rng"]
            step, losses, id_losses = st["step"], st["losses"], st["id_losses"]
            grad_norms = st["grad_norms"]  # (appended in place, like losses: the state keeps the same list)
            true_per_image_lr, id_w = st["true_per_image_lr"], st["id_w"]

        if self.race_rows is None:
            self._enter_stage(self.res_stage, step, initial=True)
            self.loss_watch = self._make_loss_watch(items, optimizer)
            if cfg.resume_state and self.loss_watch is not None:
                self._resume_loss_watch(step)
            self.region_watch = self._make_region_watch(items, step)
            # (a fine-tune stepping in the backward pass has stepped before the multiplier is known: per_image_lr
            # then weights the loss, as it does at a batch size above 1)
            true_per_image_lr = (self.loss_watch is not None and cfg.per_image_lr and cfg.batch_size == 1
                                 and cfg.gradient_accumulation == 1 and len(self.replicas) == 1
                                 and not cfg.steps_in_backward())
            id_w = idloss_weight(cfg.id_loss_weight)
            if cfg.resume_state and self.controller is not None:
                self._resume_controller()
        else:
            self.race_id_loss = self.id_loss
            self._race_setup(injected, items)
            if self.race_parallel:
                self._race_parallel_main(items, backprop)
                return
            bind(self.race.active)
        if self.dp is not None:
            self.dp.sync_weights()
        if cfg.selftrain:
            self._selftrain_setup(step)
        for path in (*cfg.soup_files, *cfg.noise_files):  # one that does not fit ends the run before anything renders
            self.arch.check_lora_file(path, model=model)
            with self._probe_lora(model, path):
                pass
        if cfg.soup_files:  # a greedy soup of finished LoRAs instead of training
            self._soup_stage(model)
            return
        if cfg.noise_files:  # the probes' own noise, measured on finished LoRAs instead of training
            self._noise_stage(model)
            return
        self._setup_remote_render()
        self._setup_maps(cfg, step)
        self._setup_sweep(cfg, step)
        self._su_setup(step)
        self._la_setup(cfg, optimizer, step)
        self._setup_probe_worker()  # (after the maps and the sweep: maps_async / sweep_async send it their pictures)
        if self.maps is not None and self.maps.due(step):  # the baseline (or a resumed run's starting point)
            self._side_job(f"Training maps at step {step}", lambda: self._capture_maps(model, injected, step))
        self._setup_block_audit(cfg, model, injected, step)
        if self.sweep is not None and self.sweep.due(step):  # the first sweep: what every later one is measured from
            self._side_job(f"Region sweep at step {step}", lambda: self._run_sweep(model, injected, step))
        if self._samples_on() and cfg.sample_before_training and step == 0:
            self.sample_images(model, step)
        at_start = self.controller is not None and step == 0 and self._probe_at_start()
        if at_start and self.remote is not None and self.person_likeness is None:  # the first probe interval (a
            self.remote.note_probe_step()  # delegated probe's deadline) starts here; per-person probes stay here
        if at_start and self.probe_worker is not None and self._probe_async_start(step, injected):
            pass  # the baseline renders on the probe GPU while training starts
        elif at_start:  # (also when the probe GPU's process could not take it: it renders here)
            self.run_probe(model, step, optimizer, scheduler, injected)
            if self.race is not None:  # every configuration starts from the same base model: one baseline for all
                for v in self.race.variants[1:]:
                    v.state["controller"].update(0, *self.last_probe)
        model.train()
        if self.dp is not None:
            self.dp.train(True)
        self._setup_loss_tools(cfg)  # (before the memory is measured: they stay on the GPU for the run)
        self._setup_checkpointing(items, backprop)
        if self.ft is not None:
            self._ft_mark_peak(optimizer)
        start = time.time()
        # train_started: when this launch began its training steps (after the setup and the step-0 probe). The Monitor
        # counts the elapsed time from it; `elapsed` below is only written at a step, so it stands still in a probe.
        self.status.update(stage="training", step=step, train_started=start)
        start_step = step
        # what pruning counts as the run this one carries on (0: a fresh run, or one resumed from another job's state:
        # an earlier run's files in this folder are then not its own)
        from .runplan import carries_on

        self.run_start_step = step if carries_on(self.job_dir, cfg.resume_state) else 0
        compute_done = 0  # optimizer steps of every configuration (a race trains several)
        lr_reader = LearningRateReader()
        step_times: list[float] = []  # seconds per optimizer step, training only (no saves, samples or probes)
        self.recent_step_times = step_times  # (sweep_split sizes a sweep from them)
        self.slowwatch = SlowWatch()  # steps getting slower than at their fastest (slowwatch.py)
        # background_kept (the families in capabilities.BACKGROUND_KEPT): None = all
        thin_frac = thinning.share(getattr(cfg, "background_kept", "all"))
        self.thin_stats = thinning.Stats(cfg.background_kept) if thin_frac is not None else None
        self.hn_stats = high_noise.Stats()  # batches trained on small latents (high_noise_downscale) and full size
        self._clock_begin(step, start_step)
        profile_at = profiling.requested_step()
        snapshot_at = profiling.requested_step("RULZ_MEMORY_SNAPSHOT_STEP")
        peak_ram = profiling.PeakRam().start()

        # what the loss and region watches see of a step's batches: handed over once the whole step has worked, since a
        # step redone after an error trains the same batches again

        def work(job, k=0):
            """Forward + backward for one model copy on its device (a mixed run's batch of stills inside _still_mask,
            module dropout's draw around the forward and the backward both: k is the batch's place among its copy's
            batches of the step). Returns (loss value, per-image multipliers, (identity loss value, samples, seconds)
            or None)."""
            with self._still_mask(job[0][1], job[1], sound=len(job) > 12), self._module_drop(cfg, job, k):
                return work_batch(job)

        def work_batch(job):
            (rmodel, rinj, rdev), batch, latents, embeds, mask, sigma, noise, regions, cur_step, n_total, dop, refs = job[:12]
            sound = job[12] if len(job) > 12 else None  # (audio latents [B, t, 128], their noise) or None
            audio_only = audio_only_batch(batch)  # sound recordings: the video side is zeros, never in the loss
            if audio_only and sound is None:  # no sound to train (audio_loss_weight 0, a race row at 0): a zero
                self._warn_silent_recordings()  # contribution, never a forward or a backward on the video
                return (0.0, [1.0] * len(batch), None)
            observe = getattr(optimizer, "observe", None)
            if observe is not None:  # Keel: this micro-batch's noise level (the CPU tensor: no sync); a replica's
                observe(sigma, hook=rmodel is model)  # gradient reaches take_replica, not the hook
            latents = latents.to(rdev, torch.float32)
            embeds, mask, sigma, noise = embeds.to(rdev), mask.to(rdev), sigma.to(rdev), noise.to(rdev)
            if cfg.signal_correction_noise > 0:  # here, not at the draw: a retry's job keeps the plain noise
                refuse_without_velocity(self.arch, "signal_correction_noise")
                noise = signal_correction(noise, latents, sigma, cfg.signal_correction_noise)
            # what the model is given and the target, by family (Arch.corrupt): the noised latents and the velocity;
            # Ostris MGIT: the codes with a share of them hidden, and no target (its loss_map reads the codes)
            noisy_in, target = self.arch.corrupt(latents, noise, sigma)
            refs = refs.to(rdev, noisy_in.dtype) if refs is not None else None
            taps = getattr(rmodel, "_rz_taps", None)
            use_attn = bool(cfg.attn_localize and taps is not None and regions is not None)
            use_align = bool((cfg.id_align or cfg.body_align) and taps is not None and regions is not None
                             and rmodel is model and self.id_aligner is not None)
            face_sink = (optimizer.face_energy if rmodel is model and getattr(optimizer, "face_gain", 0.0) > 0
                         else None)  # Keel's face gain (at 0 it ignores every report)
            use_body = bool(face_sink is not None and getattr(optimizer, "body_weight", 0.0) > 0)  # keel5_fb / keel3_fb
            use_face = bool(face_sink is not None and taps is not None and regions is not None
                            and any(rm.face_cells is not None or (use_body and rm.has_person) for rm in regions.meta))
            hull_arm = self._hull_arm(optimizer, taps, regions) if rmodel is model else None
            use_hull = hull_arm is not None
            if use_attn or use_align or use_face or use_hull:  # this forward records the trigger's attention / face
                taps.begin([self.trigger_pos.get(p, []) for p in regions.text_paths] if use_attn  # states / layout
                           else [[] for _ in batch], attention=use_attn)
            if face_sink is not None:  # the face tap: this batch's face (and body) tokens per sample (disarmed
                hh, ww = regions.prior.shape[-2:] if use_face else (0, 0)  # without a face or a body)
                lora_mod.arm_face_tap(rinj, [lora_mod.face_token_mask(rm.face_cells, hh, ww) for rm in regions.meta]
                                      if use_face else None, lambda: taps.layout, face_sink,
                                      body_masks=[lora_mod.body_token_mask(rm, hh, ww) for rm in regions.meta]
                                      if use_face and use_body else None)
            if use_hull:
                lora_mod.arm_hull(rinj, hull_arm)
            audio_in = audio_target = None
            if sound is not None:  # a batch with sound: its audio noised at the audio's own level, its own noise
                a_lat, a_noise = sound[0].to(rdev, torch.float32), sound[1].to(rdev, torch.float32)
                audio_in, audio_target = noise_audio(self.arch, sigma, a_lat, a_noise)
            audio_seed = placeholder_seed(rmodel)  # MiniMax H3: this forward's silent audio rows, for the LoRA-off pass
            # background_kept (thinning.py): the image tokens this step runs, drawn with the batch in the main loop
            keep = getattr(regions, "keep", None) if regions is not None else None
            # keep: the cells the loss reads; tkeep: the tokens the model runs (the same tensor at one cell per token)
            tkeep = getattr(regions, "token_keep", None)
            out = self._forward(rmodel, noisy_in, sigma * 1000.0, embeds, mask, refs,
                                edit_batch=any(it.ref is not None for it in batch), audio=audio_in, keep=tkeep)
            pred_audio = None
            if isinstance(out, tuple):
                out, pred_audio = out
            if audio_only and pred_audio is None:
                raise RuntimeError("a batch of sound recordings got no audio prediction: the model has no audio stream")
            pred = None if audio_only else out.float()  # (a recording's video prediction is never read)
            del out
            aux = feature_per = None
            if use_attn or use_align:
                taps.stop()  # later forwards (the prior pass, the backward's recompute) record nothing
                aux = self._alignment_losses(cfg, taps, batch, regions, use_attn, use_align)
            elif use_face or use_hull:
                taps.stop()
            if audio_only:  # no video loss: the zeros latent is no picture to learn
                sq = None
            elif keep is not None:  # the loss over the kept cells only ([B, C, 1, K], like the prediction)
                sq = elementwise_loss(cfg.loss_type, pred, thinning.take(target, keep), thinning.take(latents, keep),
                                      thinning.take(noise, keep), sigma)
            elif target is None:  # a family with a loss of its own (Ostris MGIT: the cross-entropy on the hidden codes,
                # and each picture's feature loss, which joins after the region weights and the loss watch)
                sq, feature_per = self.arch.loss_map(cfg, rmodel, pred, None, noisy_in, latents, noise, sigma,
                                                     refs=refs, tools=self.loss_tools.get(norm_device(rdev)))
            else:  # (Arch.loss_map's default, called here by its own name)
                sq = elementwise_loss(cfg.loss_type, pred, target, latents, noise, sigma)
            region_obs = class_w = None
            watch = self.region_watch
            parts = [rm.parts for rm in regions.meta] if regions is not None else None
            if watch is not None and parts is not None:  # read before any region weighting
                region_obs = regionwatch.region_losses(sq, regions.watched_parts())  # (never the ignored areas)
            if parts is not None and not self.region_watch_off:  # fixed class weights and this epoch's steered ones
                fixed = regionwatch.parse_class_weights(cfg.region_class_weights)
                steered = watch.gains([it.key for it in batch]) if watch is not None and watch.steering else None
                if fixed or steered:
                    class_w = regionwatch.weight_maps(
                        parts, [regionwatch.merge_gains(fixed, g) for g in steered or [None] * len(batch)], sq)
            if regions is not None and cfg.region_weights:  # region-weighted loss: face > person > background (mean 1)
                wmap = regions.weight.to(rdev)
                if keep is not None:  # the kept cells' weights, back to mean 1 over them (Fizgig's weighted_loss)
                    wmap = thinning.kept_weight(wmap, keep)
                if class_w is not None:  # with steering: multiplied, then back to mean 1 per sample
                    wmap = wmap * class_w
                    wmap = wmap / wmap.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
                sq = sq * wmap
            elif class_w is not None:
                sq = sq * class_w
            pair_masks = batch_loss_mask(batch)  # LoRA Isolation: a stranger's background stays out of the loss (the
            # subject's half trains whole), and so do a photo's ignored areas, with or without region_weights; the DOP
            # pass below is the plain preservation loss (towards the base model, not the photo) and is not masked
            if pair_masks is not None:
                if keep is not None:  # background_kept: sq holds the kept cells alone, so the mask must too
                    pair_masks = thinning.take(pair_masks, keep)
                sq = apply_loss_mask(sq, pair_masks)
                if feature_per is not None:  # (Ostris MGIT's feature loss sees the whole side-by-side picture, so a
                    whole = pair_masks.flatten(1).amin(1) >= 1.0  # picture with a masked part takes no part in it;
                    # nor does a photo with ignored areas)
                    feature_per = feature_per * whole.to(feature_per.device)
            if cfg.element_boost and not self.region_watch_off:  # Element boost (refused with the weightings above):
                at = regions.batch_index if regions is not None and regions.batch_index >= 0 \
                    else (cur_step - 1) * self.boost_per_step  # (this batch's own place in the run's batches)
                if sq is not None:  # (a batch of sound recordings has no picture loss to weight)
                    sq = elementboost.apply(sq, batch, regions, cfg, at, self.boost_bpe.get(id(cfg), 1))
            per = None if audio_only else sq.mean(dim=tuple(range(1, sq.ndim)))
            base_pred = None

            def lora_off_pred():  # (on the audio rows the prediction above saw)
                lora_mod.set_multiplier(rinj, 0.0)
                try:
                    with torch.no_grad(), same_placeholder_noise(rmodel, audio_seed):
                        return self._forward(rmodel, noisy_in, sigma * 1000.0, embeds, mask, refs,
                                             edit_batch=any(it.ref is not None for it in batch), keep=tkeep).float()
                finally:  # an out-of-memory retry must not train with the LoRA switched off
                    lora_mod.set_multiplier(rinj, 1.0)

            prior_cells = None
            if regions is not None and cfg.region_weights and cfg.region_prior_weight > 0:
                prior_cells = regions.prior if keep is None else thinning.take(regions.prior, keep)  # (kept cells)
                trains = getattr(regions, "trains", None)
                if trains is not None:  # a photo's ignored areas are left out of it too
                    prior_cells = prior_cells * (trains if keep is None else thinning.take(trains, keep))
            if prior_cells is not None and bool(prior_cells.any()):
                # prior preservation: keep background cells close to what the base model (LoRA off) predicts
                base_pred = lora_off_pred()
                pm = prior_cells.to(rdev).float()
                prior = ((pred - base_pred).pow(2) * pm).sum(dim=(1, 2, 3)) / (pm.sum(dim=(1, 2, 3)) * pred.shape[1]).clamp(min=1)
                per = per + cfg.region_prior_weight * prior
            if watch is not None and watch.prior_weight > 0 and parts is not None and self.ft is None:
                bg = regionwatch.background_mask(regions.watched_parts(), sq)  # region steering's prior: the parser's background cells
                if bg is not None:
                    base_pred = lora_off_pred() if base_pred is None else base_pred
                    prior = ((pred - base_pred).pow(2) * bg).sum(dim=(1, 2, 3)) / (bg.sum(dim=(1, 2, 3)) * pred.shape[1]).clamp(min=1)
                    per = per + watch.prior_weight * prior
            audio_per = None
            watched = per  # what the loss watch compares between pictures: the video's loss, without the sound's
            if pred_audio is not None:  # the sound's loss (Lightricks: mean over its sequence and channels per item),
                # added to the video's before the per-item weights, which then apply to both; a recording has the
                # sound's alone
                audio_per = (pred_audio.float() - audio_target).pow(2).mean(dim=(1, 2))
                per = float(cfg.audio_loss_weight) * audio_per if per is None else (
                    per + float(cfg.audio_loss_weight) * audio_per)
                del pred_audio
            if feature_per is not None:  # (Ostris MGIT: weighted with mgit_feature_weight already)
                per = per + feature_per
            weights = self.arch.loss_weight(cfg, sigma)
            look = self._look_factors(batch, cur_step, cfg, self.batcher,
                                      cfg.batch_size * cfg.gradient_accumulation * len(self.replicas))
            if look is not None:  # look_warmup: the look filter's outliers ease in
                weights = weights * torch.tensor(look, device=weights.device, dtype=weights.dtype)
            mults: list[float] = []
            if self.loss_watch is not None:
                per_cpu, sig_cpu = (per if watched is None else watched).detach().cpu().tolist(), sigma.detach().cpu().tolist()
                for it, lv, sv in zip(batch, per_cpu, sig_cpu):
                    # a regularisation picture, or a sound recording (its loss is the sound's, on another scale than
                    # the pictures'): never recorded, judged, throttled or excluded
                    if it.reg or getattr(it, "audio_only", False):
                        mults.append(1.0)
                        continue
                    self._watch_notes.append(functools.partial(self.loss_watch.observe, cur_step, it.key, float(lv),
                                                               float(sv)))
                    mults.append(self.loss_watch.multiplier(it.key))  # (changes at an epoch's end only)
                if cfg.per_image_lr and not true_per_image_lr:
                    weights = weights * torch.tensor(mults, device=weights.device, dtype=weights.dtype)
            if region_obs is not None:  # a dropped caption's loss is another quantity: counted, not read
                # (a regularisation picture is not the watch's: left out, so it does not count towards its epoch)
                own = [i for i, it in enumerate(batch) if not it.reg]
                sig_cpu = sigma.detach().cpu().tolist()
                if own:
                    self._watch_notes.append(functools.partial(
                        self.region_watch.observe, [batch[i].key for i in own], [sig_cpu[i] for i in own],
                        *([row[i] for i in own] for row in region_obs),
                        skip=[regions.text_paths[i] not in batch[i].all_text_paths() for i in own]))
            if any(it.loss_scale != 1.0 for it in batch):  # LoRA Isolation's side-by-side pairs, self-training's
                # pictures, the regularisation dataset's (reg_weight)
                weights = weights * torch.tensor([it.loss_scale for it in batch], device=weights.device,
                                                 dtype=weights.dtype)
            loss = (per * weights).mean() / n_total  # the step's update is the mean over all of its batches
            report = loss.detach()  # the diffusion loss alone for the log and the chart
            if audio_per is not None:  # the sound's part of it, for the log beside the whole (it is in `report`)
                self._audio_seen.append(float(((float(cfg.audio_loss_weight) * audio_per.detach()) * weights.detach())
                                              .mean() / n_total))
            if feature_per is not None:  # the log's loss is the cross-entropy alone; the feature loss stands beside it
                report = (watched.detach() * weights.detach()).mean() / n_total
                self._feature_seen.append(float((feature_per.detach() * weights.detach()).mean() / n_total))
            if aux is not None:
                loss = loss + aux.to(loss.device) / n_total
            result = None
            if self.id_loss is not None and regions is not None and rmodel is model:  # primary replica only
                t_id = time.time()
                id_val, n_id = self.id_loss(self.arch.noised(latents, noise, sigma), pred, sigma, regions.meta,
                                            self.id_ref)
                if id_val is not None:
                    (loss + id_w * id_val / n_total).backward()
                    if str(rdev).startswith("cuda"):
                        torch.cuda.synchronize(rdev)
                    result = (report.item(), mults, (id_val.item(), n_id, time.time() - t_id))
            if result is None:
                loss.backward()
                result = (report.item(), mults, None)
            if use_hull:
                lora_mod.arm_hull(rinj, None)
            if use_attn or use_align or use_face or use_hull:
                taps.end()
            if face_sink is not None:
                lora_mod.disarm_face_tap(rinj)  # the trigger-free pass and the next batch report nothing stale
            if dop is not None:  # LoRA Isolation: the trigger-free pass, after this batch's backward freed its graph
                del pred, sq, per, noisy_in
                if observe is not None:
                    observe(dop[3], hook=rmodel is model)
                self._dop_pass(rmodel, rinj, rdev, latents, len(batch), dop, n_total, cfg)
            if audio_keep_due(cfg, self.arch, batch, sound, cur_step):  # MiniMax H3: hold the sound it makes
                self._audio_keep_pass(rmodel, rinj, rdev, batch, embeds, mask, cur_step, n_total, cfg)
            return result

        def work_list(entry):
            """One model copy's batches of a step, one after another: [(work result, seconds, image tokens)]."""
            out = []
            for k, job in enumerate(entry[1]):
                t0 = time.perf_counter()
                res = work(job, k)  # its .item() waits for the GPU, so this is the batch's own time
                keep = getattr(job[7], "keep", None) if job[7] is not None else None
                # latent cells (all frames); background_kept: the cells that ran
                out.append((res, time.perf_counter() - t0, job[2][0, 0].numel() if keep is None else keep.numel()))
            return out

        def job_elements(job) -> int:
            """The latent elements a batch trains (SlowWatch divides the step's time by them): on a background_kept
            batch only its kept cells ran, so a thinned step is not counted as faster per element than it is."""
            keep = getattr(job[7], "keep", None) if job[7] is not None else None
            if keep is None:
                return int(getattr(job[2], "numel", lambda: 0)())
            return int(job[2].shape[0] * job[2].shape[1] * keep.numel())

        def ft_rotate(at_step: int) -> None:
            """A fine-tune's next window: the trained one written back, the next one up, a fresh optimizer."""
            nonlocal params, optimizer, scheduler
            # the old window's optimizer let go of first: still held while the next window comes up, its weights,
            # gradients and state (about 15 bytes per weight with Keel) sat beside the new window's on the GPU
            carry = optimizer_carry(optimizer)
            release_optimizer(optimizer)
            params, optimizer, scheduler = [], None, None
            params, optimizer, scheduler = self._finetune_rotate(cfg, at_step, carry)

        phase = None
        saved_lrs = None
        scheduler_done = False

        def crash_save():
            """After an error: the LoRA as it stands, with a training state to go on from where the run can have one."""
            if compute_done > 0:
                resumable = self.ft is None and self.race is None
                # the step's commit window: inside optimizer.step() the weights and moments may be half-updated, so
                # no state; once it returned, the step is finished here (lr restored, scheduler on) and saved as done
                if phase == "in_step" and resumable:
                    resumable = False
                    states = sorted(p for p in self.job_dir.glob("state_*") if (p / "train_state.pt").is_file())
                    log.warning("Optimizer step was interrupted; %s", f"resume from the last periodic state {states[-1]}"
                                if states else "there is no periodic state to resume from")
                if phase == "stepped" and resumable:
                    if saved_lrs is not None:
                        for g, lr0 in zip(optimizer.param_groups, saved_lrs):
                            g["lr"] = lr0
                    if not scheduler_done:
                        try:
                            scheduler.step()
                        except Exception:  # noqa: BLE001
                            log.exception("Could not advance the scheduler; no resumable crash state saved")
                            resumable = False
                self._emergency_save(injected, params, step, (optimizer, scheduler, gen, rng) if resumable else None,
                                     state_step=step + 1 if phase == "stepped" else step)

        def probe_safely(job):
            return self._side_job(f"The probe at step {step}", job, False)

        self.crash_save = crash_save
        retry_jobs = None  # (per_rep, step_images) of a step that ran out of memory, trained again as they were
        self._offer_requests()
        while step < cfg.steps or self._race_running():
            if (self.ft is not None and step > start_step and step % self.ft_rotate_steps == 0
                    and step != self.ft_rotated_at):  # (an out-of-memory retry of a step must not rotate twice)
                ft_rotate(step)
            self._park_body_models()
            if self.pair is not None:  # Wan 2.2 A14B: this step's expert, chosen once for all its micro-batches
                self._enter_expert(step)
            t_step = time.perf_counter()
            prof = profiling.StepProfile(self.job_dir, step + 1, self.devices) if step + 1 == profile_at else None
            if prof is not None:
                prof.start()
            snap = profiling.MemorySnapshot(self.job_dir, step + 1) if step + 1 == snapshot_at else None
            if snap is not None:
                snap.start()
            optimizer.zero_grad(set_to_none=True)
            in_backward = getattr(optimizer, "in_backward", False)  # finetune_step_in_backward: its layers step in
            if in_backward:  # the backward pass, so the step's lr factor (clean_share) is set before it
                optimizer.lr_scale = limit_step_mult(cfg, self._clean_lr_scale(
                    cfg, step, self.batcher, cfg.batch_size * cfg.gradient_accumulation * n_dev))
            if self.id_align_opt is not None:
                self.id_align_opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            self._audio_seen.clear()
            self._feature_seen.clear()
            self._watch_notes.clear()
            step_images = 0
            step_lr_mult = 1.0
            step_id: list[tuple] = []
            id_loss_snapshot = (self.id_loss.rng.getstate(), self.id_loss.n_eligible) if self.id_loss else None
            if self.id_loss is not None:
                self.id_ref = self.id_loss.pick_ref()  # one reference face per step
            retries0 = self._alloc_retries() if any(self.kept.values()) else None
            # batches per model copy this step: gradient_accumulation each in lockstep, split by speed with dp_balance
            counts = self.balancer.counts if self.balancer is not None else [cfg.gradient_accumulation] * n_dev
            n_total = sum(counts)
            if cfg.element_boost:
                self._note_element_boost(cfg, step)
            compiled_now = False
            if retry_jobs is not None:  # an out-of-memory retry trains the same batches with the same noise
                per_rep, step_images = retry_jobs
                retry_jobs = None
            else:
                per_rep: list[list] = [[] for _ in self.replicas]
                step_sigma = None  # keel_pair_sigma: the step's one sigma once drawn
                for bk, r in enumerate(job_order(counts)):  # every batch and its noise drawn in the main thread (shared RNG), in
                    batch = next(self.batch_iter)  # lockstep order: copy 0, copy 1, copy 0, ...
                    step_images += len(batch)
                    loaded = load_batch(batch, cfg, rng, **({"small": True} if high_noise.past_start(cfg, step, cfg.steps) else {}))
                    batch = train_batch(batch, loaded)  # (with the loss mask of its ignored areas, when it has any)
                    latents, embeds, mask, regions = loaded
                    if cfg.cep_gamma > 0:  # noise on the text features, from its own generator (`gen` is untouched)
                        embeds = cep.perturb(embeds, cfg.cep_gamma, torch.Generator().manual_seed(
                            cep.draw_seed(cfg.seed, step + 1, bk)), self.arch.text_parts)
                    if cfg.element_boost and regions is not None:  # Fizgig counts batches: each has its own place
                        regions.batch_index = step * self.boost_per_step + bk
                    refs = loaded.ref_latents
                    if getattr(loaded, "condition", None) is not None:
                        # an image-to-video family (Wan 2.2 I2V-A14B; no edit data): the first-frame condition rides
                        # where an edit batch's reference latents go, and _forward hands it to the model as condition=
                        # (Ostris MGIT's picture features ride there too, for its loss alone)
                        refs = loaded.condition
                    tok = latents.shape[-2] * latents.shape[-1]  # one frame's cells (the shifts are per picture)
                    shift = self.ts_logit_shift + self._clean_offset(
                        cfg, step, tok, self.batcher, cfg.batch_size * cfg.gradient_accumulation * n_dev)
                    sigma, step_sigma = draw_sigmas(self.ts_draw_cfg or cfg, latents.shape[0], gen, shift,
                                                    sigma_tokens(self.arch, latents), self.arch, step_sigma,
                                                    self.ts_strata,
                                                    expert=(self.pair.active, self.pair.boundary)
                                                    if self.pair is not None else None)
                    small = False
                    if high_noise.enabled(cfg):
                        # smaller latents on high-noise steps: the sigmas above were drawn with the native latent's
                        # token count; a batch whose sigmas are all above the gate (late enough in the run, no feature
                        # that reads the native grid) now trains on the small latents of the same pictures, and its
                        # noise is drawn at their shape. That draws fewer values from `gen` than a full-size batch
                        # would, so the noise of the later batches differs from a run without the setting (and from
                        # one with another factor); for a given seed, config and step it is the same every time,
                        # which a resume and an out-of-memory retry (the job keeps its latents and noise) rely on
                        why = high_noise.native_reason(
                            cfg, regions, id_loss_on=self.id_loss is not None,
                            region_watch_on=self.region_watch is not None and not self.region_watch_off,
                            face_gain_on=getattr(optimizer, "face_gain", 0.0) > 0,
                            thinning_on=thin_frac is not None, audio=getattr(loaded, "audio", None) is not None,
                            refs=refs is not None)
                        small = high_noise.trains_small(cfg, step, cfg.steps, sigma, loaded.small_latents, why)
                        if small:
                            latents = loaded.small_latents
                            if regions is not None:  # region weights alone: the maps on the small grid
                                regions = high_noise.resize_regions(regions, tuple(latents.shape[-2:]))
                        if high_noise.past_start(cfg, step, cfg.steps):
                            self.hn_stats.add(small, "" if small else high_noise.full_size_reason(
                                cfg, loaded.small_latents, why))
                    noise = self.arch.draw_noise(latents, gen)
                    if thin_frac is not None and regions is not None:  # background_kept: its own generator, so
                        self._draw_keep(regions, self.arch.thin_text_len(embeds, mask), thin_frac, step + 1, bk)
                        # (`gen` is untouched)
                    audio = getattr(loaded, "audio", None)  # a batch with sound: its own noise, drawn after the video's
                    sound = (audio, torch.randn(audio.shape, generator=gen)) if audio is not None else None
                    if not audio_trains(cfg):  # audio_loss_weight 0: trained as a silent batch (the noise is still
                        sound = None  # drawn, so the video noise of later batches stays the same at any weight)
                    dop = self._dop_job(self.ts_draw_cfg or cfg, batch, latents, step + 1, gen, shift, tok,
                                        step_sigma)  # LoRA Isolation
                    job = (self.replicas[r], batch, latents, embeds, mask, sigma, noise, regions, step + 1, n_total,
                           dop, refs)
                    per_rep[r].append(job if sound is None else job + (sound,))
            step_elements = sum(job_elements(j) for jobs in per_rep for j in jobs)  # latents trained (the kept ones)
            tried = StepTry(self)
            redo = False
            try:
                entries = list(enumerate(per_rep))
                if self.dp is not None:
                    # torch.compile + threads: a replica tracing a graph breaks the other replica's forward, so steps
                    # that may compile run serially; parallel steps run under a stance that never compiles (an unseen
                    # shape then runs that block eagerly once instead of tracing)
                    serial = self.compiled and (self.dp_quiet_steps < DP_COMPILE_QUIET_STEPS or not stance_available())
                    n_before = compile_count()
                    if self.compiled and not serial:
                        with no_recompile_stance():
                            lists = self.dp.run(work_list, entries, serial=False)
                    else:
                        lists = self.dp.run(work_list, entries, serial=serial)
                    compiled_now = compile_count() != n_before
                    if compiled_now:
                        if not serial:
                            log.warning("Data parallel: a graph compiled during a parallel step; running replicas "
                                        "one after another again until compilation settles")
                        self.dp_quiet_steps = 0
                    elif self.compiled and self.dp_quiet_steps < DP_COMPILE_QUIET_STEPS:
                        self.dp_quiet_steps += 1
                        if self.dp_quiet_steps == DP_COMPILE_QUIET_STEPS:
                            if not stance_available():
                                log.warning("Data parallel + compile: this torch has no torch.compiler.set_stance, so "
                                            "replicas keep running one after another (no parallel speed-up)")
                            else:
                                log.info("Data parallel: compilation settled, replicas now run in parallel "
                                         "(new shapes run uncompiled instead of recompiling)")
                else:
                    n_before = compile_count()
                    lists = [work_list(entries[0])]
                    compiled_now = compile_count() != n_before  # (a compiling step is not the card's speed: slowwatch)
                timed =[(r, sec, tok) for r, lst in enumerate(lists) for _, sec, tok in lst]
                results = [res for lst in lists for res, _, _ in lst]
                accum_loss += sum(r[0] for r in results)
                step_id += [r[2] for r in results if r[2] is not None]
                if true_per_image_lr and results[0][1]:
                    step_lr_mult = results[0][1][0]
            except torch.OutOfMemoryError:
                # blocks keeping their activations ran out of memory (a larger bucket, the identity loss, another
                # process): keep fewer and redo the step; partial gradients of the failed step are dropped
                optimizer.zero_grad(set_to_none=True)
                if self.dp is not None:
                    self.dp.zero_grads()  # the replicas' too: reduce_grads never ran for this step
                if prof is not None:
                    prof.stop(None)
                if snap is not None:
                    snap.stop("_oom")
                # the fp4 backward's kept W^T copies go first, then the blocks keeping their activations
                if not (self._drop_nvfp4_backward_caches(f"at step {step + 1}") or self._shrink_kept_blocks()):
                    raise
                redo = True
            except RuntimeError as e:
                # cuDNN's fused attention failed while it ran (PyTorch only falls back when cuDNN declines a call up
                # front): cuDNN attention off for the rest of the run, the step redone on PyTorch's pick
                if not attention.is_cudnn_failure(e) or not attention.fall_back(compiled=self.compiled):
                    raise
                log.warning("cuDNN attention failed at step %d (%s). It is switched off for the rest of this run and "
                            "the step is trained again on PyTorch's pick%s. Set attention_backend: torch to skip "
                            "this on the next run.", step + 1, str(e).split("  (")[0][:160],
                            "; the compiled blocks compile again" if self.compiled else "")
                optimizer.zero_grad(set_to_none=True)
                if self.dp is not None:
                    self.dp.zero_grads()
                if prof is not None:
                    prof.stop(None)
                if snap is not None:
                    snap.stop("_cudnn")
                if self.compiled:  # every graph was dropped: replicas compile one after another again, samples retrace
                    self.dp_quiet_steps = 0
                    self.sample_graphs = set()
                redo = True
            if redo:
                # after the except blocks: inside them the error's traceback still held the failed step's graph and
                # activations, so emptying the cache gave little back and the retry started with less memory
                retry_jobs = (per_rep, step_images)  # the same images, not the next ones from the iterator
                tried.undo()  # the failed batch's taps (they hold its graph), region gains and counts
                if id_loss_snapshot is not None:
                    self.id_loss.rng.setstate(id_loss_snapshot[0])
                    self.id_loss.n_eligible = id_loss_snapshot[1]
                if self.block_swap is not None:
                    self.block_swap.reset()  # prefetched copies of the aborted step are stale
                free_cuda()
                continue
            for note in self._watch_notes:
                note()
            if self.dp is not None:  # (Keel scales each replica's sum by the step's band and counts its vote)
                self.dp.reduce_grads(take=getattr(optimizer, "take_replica", None))
            # (called through the optimizer, never kept in a local: a bound method left in this loop's scope held a
            # fine-tune's old optimizer, and its window's fp32 weights, on the GPU through the next window's first step)
            if getattr(optimizer, "gather", None) is not None:  # Keel: the micro-batch sums join the replicas' on
                optimizer.gather()                              # p.grad for the clip
            if in_backward:  # every layer has stepped already: the norm and the layers left out are its report
                grad_norm, left_out, stepped = optimizer.step_report()
                bad = grad_norm is None  # a layer left out (or, never seen, no layer stepped at all)
            else:
                grad_norm = step_grad_norm(params, cfg.clip_norm)
                bad = bad_gradients(params, grad_norm)
            wn_stats = None  # weight_noise's norms, for the lines of this step that are logged
            saved_lrs = None
            scheduler_done = False
            taper = lrtaper.before_step(cfg, optimizer, step,  # (None outside the late taper)
                                        who=f"[{self.race.active.name}] " if self._race_running() else "")
            if bad:  # the step counts, but nothing of it reaches the LoRA (in the backward pass: the finite layers did)
                if getattr(optimizer, "disarm", None) is not None:  # Keel: no step() to end its accumulation
                    optimizer.disarm()                              # (zero_grad arms it again)
                self.bad_steps += 1
                self._skip_bad_step(step + 1, self.bad_steps, (left_out, stepped) if in_backward else None,
                                    pictures=bad_step_pictures(per_rep, lists))
                if not math.isfinite(accum_loss):  # (the chart and the running average stay readable)
                    accum_loss = losses[-1] if losses else 0.0
                phase = "stepped"
            else:
                self.bad_steps = 0
                if not in_backward:  # (in the backward pass it was optimizer.lr_scale, set before the pass)
                    step_lr_mult *= self._clean_lr_scale(  # clean_share: half the lr on the lower-share epochs
                        cfg, step, self.batcher, cfg.batch_size * cfg.gradient_accumulation * n_dev)
                step_lr_mult = limit_step_mult(cfg, step_lr_mult)
                phase = "in_step"  # (from the lr scaling on: a state saved before the restore would keep the scaled lr)
                if step_lr_mult != 1.0:  # true per-image lr: scale this step only (the scheduler restores it)
                    saved_lrs = [g["lr"] for g in optimizer.param_groups]
                    for g in optimizer.param_groups:
                        g["lr"] = g["lr"] * step_lr_mult
                optimizer.step()
                phase = "stepped"
                if self.ft is not None and cfg.finetune_anchor > 0:  # bounded drift: toward the original weights
                    self.ft.pull_to_base(lr_reader.read(optimizer, scheduler, compute_done) * cfg.finetune_anchor)
                if self.id_align_opt is not None and (cfg.id_align or cfg.body_align):
                    self.id_align_opt.step()
                if step_lr_mult != 1.0:
                    for g, lr0 in zip(optimizer.param_groups, saved_lrs):
                        g["lr"] = lr0
                    saved_lrs = None
                if effective_optimizer(cfg)[0] in AUTOMAGIC and cfg.automagic_lr_reset:
                    self._maybe_reset_lr(cfg, optimizer)
                if self.ema is not None:
                    self.ema.update(step_images)
                if cfg.weight_noise > 0:  # after the average, on the primary LoRA; sync_weights below copies it on
                    wn_stats = self._apply_weight_noise(  # (not on the audio layers a step without sound masked, nor
                        cfg, injected, step, (step + 1) % 5 == 0 or compute_done == 0,  # the idle expert's)
                        skip=(() if jobs_with_sound(per_rep) else tuple(getattr(self, "audio_gradless_names", ())))
                        + tuple(self._idle_names()))
            if taper is not None:
                lrtaper.after_step(cfg, optimizer, step, taper)
            scheduler.step()
            scheduler_done = True
            if retries0 is not None:
                self._ease_memory_pressure(retries0)
            if self.dp is not None:
                self.dp.sync_weights()
            step += 1
            self.la_now = step
            phase = None
            compute_done += 1
            if self.act_offload:
                self._log_act_offload(step, compute_done in (1, 3))  # (step 1 may include the checkpoint calibration)
            if prof is not None:
                prof.stop(time.perf_counter() - t_step)
            if snap is not None:
                snap.stop()
            step_times.append(time.perf_counter() - t_step)
            self._clock_tick(step, step_times[-1], time.time() - start)  # (the clock never alters step_times)
            # (Ostris MGIT: a step whose feature loss no picture took part in is about 40% shorter, not the run's speed)
            fair = not self._feature_seen or any(v > 0 for v in self._feature_seen)
            self._slow_check(step, step_times[-1], step_elements, fair and counts_step(compute_done, compiled_now))
            if self.balancer is not None:
                if compute_done > 2 and not compiled_now:  # warm-up and compiling steps are not the GPUs' speed
                    self.balancer.observe(timed)
                self._balance(step)
            if self.compiled and compute_done == 5:
                compiling.report("after 5 steps")
                self._save_compile_cache()
            losses.append(accum_loss)
            # (the sound's part of accum_loss)
            step_audio = readable_loss(sum(self._audio_seen), self.audio_losses) if self._audio_seen else None
            self.audio_losses.append(0.0 if step_audio is None else step_audio)
            if len(self.audio_losses) > 4000:
                del self.audio_losses[:-2000]
            # (not part of accum_loss)
            step_feature = readable_loss(sum(self._feature_seen), self.feature_losses) if self._feature_seen else None
            self.feature_losses.append(0.0 if step_feature is None else step_feature)
            if len(self.feature_losses) > 4000:
                del self.feature_losses[:-2000]
            grad_norms.append(grad_norm)
            avg = sum(losses[-50:]) / len(losses[-50:])
            elapsed = time.time() - start
            done_steps = max(1, compute_done)
            total_steps = self.race.estimate["total"] if self.race is not None else cfg.steps - start_step
            eta = elapsed / done_steps * max(0, total_steps - compute_done)
            racer = self.race.active.name if self.race is not None else ""
            lr_now = lr_reader.read(optimizer, scheduler, compute_done, at=step, who=racer,  # (Automagic: a real read
                                    force=step >= cfg.steps)                               # every 20 steps and at the end)
            reset_delta = 0
            if lr_reader.last_read == compute_done and effective_optimizer(cfg)[0] in AUTOMAGIC and cfg.automagic_lr_reset:
                reset_delta = self._poll_lr_resets(cfg, optimizer,
                                                   who=f"[{self.race.active.name}] " if self._race_running() else "")
            if effective_optimizer(cfg)[0] in AUTOMAGIC and not self._lr_floor_warned:
                if reset_delta > 0 or taper is not None:  # a ceiling reset or the late taper lowers the lr: no stall
                    self._lr_floor_steps = 0
                else:
                    self._lr_floor_steps = self._lr_floor_steps + 1 if lr_at_floor(optimizer, lr_now) else 0
                if self._lr_floor_steps >= LR_FLOOR_WARN_STEPS:
                    self._lr_floor_warned = True
                    log.warning("%s's adapted lr has sat on its floor (%.3g) for %d steps: learning may have "
                                "stalled. Check the samples; raise automagic_min_lr or switch to adamw if it has",
                                cfg.optimizer, lr_now, LR_FLOOR_WARN_STEPS)
            id_extra = {}
            if step_id:
                n_id = sum(r[1] for r in step_id)
                id_now = sum(r[0] * r[1] for r in step_id) / n_id
                self.id_time += sum(r[2] for r in step_id)
                self.id_count += n_id
                if math.isfinite(id_now):  # (one broken step made the log's average, and the chart's from there on, nan)
                    id_losses.append([step, id_now])
                    id_extra = {"id_losses": id_losses[-2000:], "id_loss": id_now}
            if step % 5 == 0 or compute_done == 1:
                id_s = ""
                if self.id_loss is not None and id_losses:
                    recent = [v for _, v in id_losses[-10:]]
                    id_s = (f" | id loss {sum(recent) / len(recent):.4f} ({self.id_count} samples, "
                            f"{self.id_time / max(1, self.id_count):.2f}s each incl. the step's backward, "
                            f"{self.id_time / done_steps:.2f}s/it")
                    if torch.cuda.is_available() and str(self.devices[0]).startswith("cuda"):
                        id_s += f", peak {torch.cuda.max_memory_allocated(self.devices[0]) / 1e9:.2f} GB"
                    id_s += ")"
                if self.dop_values:  # LoRA Isolation: the trigger-free passes since the last line
                    id_s += f" | dop {sum(self.dop_values) / len(self.dop_values):.4f}"
                    self.dop_values.clear()
                if self.audio_keep_values:  # MiniMax H3's audio preservation passes since the last line
                    id_s += f" | audio keep {sum(self.audio_keep_values) / len(self.audio_keep_values):.4f}"
                    self.audio_keep_values.clear()
                for key, label in (("attn", "trigger attention off the subject"), ("id", "identity alignment"),
                                   ("body", "body alignment")):
                    vals = self.align_values[key]
                    if vals:
                        id_s += f" | {label} {sum(vals) / len(vals):.3f}"
                        if key == "attn" and sum(self.align_values["pairs"]):
                            id_s += f" ({sum(self.align_values['pairs'])} Isolation pairs)"
                        vals.clear()
                self.align_values["pairs"].clear()
                last = step_times[-5:]
                who = f"[{self.race.active.name}] " if self._race_running() else ""
                lr_s = f"{lr_now:.2e}"
                if wn_stats is not None:
                    id_s += (f" | weight norm {wn_stats['weight_norm']:.4g}, noise norm {wn_stats['noise_norm']:.3g}")
                if self._lr_resets_total > 0:
                    id_s += f" | lr resets {self._lr_resets_total}"
                if step_audio is not None:  # the sound's part of the loss (clips with sound, recordings)
                    id_s += f" | audio {step_audio:.4f}"
                if step_feature is not None:  # Ostris MGIT's decoded-picture loss, beside the cross-entropy
                    id_s += f" | feature {step_feature:.4f}"
                if high_noise.enabled(cfg):
                    id_s += f" | {self.hn_stats.text(high_noise.start_step(cfg, cfg.steps))}"
                log.info("%sstep %d/%d loss %.4f avg %.4f lr %s grad %s %.1fs/it (last %d steps %.2fs each)%s", who,
                         step, cfg.steps, accum_loss, avg, lr_s, format_grad_norm(grad_norm, cfg.clip_norm),
                         elapsed / done_steps, len(last), sum(last) / len(last), id_s)
            peak = {str(d): round(torch.cuda.max_memory_allocated(torch.device(d)) / 1e9, 2) for d in self.devices
                    if str(d).startswith("cuda")} if torch.cuda.is_available() else {}
            if self.race is not None:  # progress over every configuration's steps; the race table separately
                id_extra = {**id_extra, "race": self._race_status(), "race_step": step}
            if wn_stats is not None:  # (the last logged step's, kept on the status until the next one)
                id_extra = {**id_extra, **wn_stats}
            if self._lr_resets_total > 0:
                id_extra = {**id_extra, "lr_resets": self._lr_resets_total}
            self.status.update(every=STATUS_STEP_SECONDS if step < cfg.steps else 0.0,  # (the last one always)
                               step=compute_done if self.race is not None else step,
                               total=self.race.estimate["total"] if self.race is not None else cfg.steps,
                               loss=accum_loss, avg_loss=avg, elapsed=elapsed, eta=eta, lr=lr_now,
                               losses=losses[-2000:],
                               **({"audio_loss": step_audio, "audio_losses": self.audio_losses[-2000:]}
                                  if self.audio_losses_on else {}),
                               **({"feature_loss": step_feature, "feature_losses": self.feature_losses[-2000:]}
                                  if self.loss_tools else {}), step_times=[round(t, 3) for t in step_times[-2000:]],
                               grad_norm=grad_norm, grad_norms=round_norms(grad_norms[-2000:]),
                               grad_clip=cfg.clip_norm, peak_mem=peak, peak_ram=peak_ram.peak_gb(),
                               **lr_reader.history.status(racer),
                               **self._second_gpu_status(), **self._clock_status(), **id_extra)
            if self.loss_watch is not None and self.loss_watch.epoch_complete():
                summary = self.loss_watch.end_epoch(step)
                log.info("Loss watch epoch %d: %s (median residual %.3f, %d/%d active)", summary["epoch"],
                         summary["counts"], summary["median"] or 0.0, summary["active"], summary["total"])
                self.status.update(loss_watch=summary)
                self._refresh_batcher_weights()
            if self.region_watch is not None and self.region_watch.epoch_complete():
                watched = self.region_watch.end_epoch(step)
                log.info("Region watch epoch %d: %s", watched["epoch"], regionwatch.describe(watched))
                self.status.update(region_watch=watched)
            asked = self._take_requests(step < cfg.steps)  # Save now / Sample now; one that falls on a scheduled save
            if cfg.save_every > 0 and step % cfg.save_every == 0 and step < cfg.steps:  # or round is that one
                if self.ft is not None and not self._finetune_cycle_done(step):
                    self.ft_pending_save = True  # saved at the end of the cycle: every window trained alike
                else:
                    self._periodic_save(injected, step)
            elif "save" in asked or self.ft_pending_save == "asked":
                if self.ft is not None and not self._finetune_cycle_done(step):
                    if not self.ft_pending_save:
                        self.ft_pending_save = "asked"  # (at the end of the cycle too)
                        log.info("Save now: a full fine-tune saves at the end of its cycle")
                elif step < cfg.steps:
                    self.ft_pending_save = False  # (first: a save that fails is not tried again at the next cycle)
                    self._asked_job(f"The save at step {step}", lambda: self.save(injected, step))
            elif self.ft is not None and self.ft_pending_save and self._finetune_cycle_done(step) and step < cfg.steps:
                self._periodic_save(injected, step)
            if self._samples_on() and cfg.sample_every > 0 and step % cfg.sample_every == 0 and step < cfg.steps:
                self._side_job(f"Sampling at step {step}", lambda: self._sample_round(model, step))
                model.train()
            elif "sample" in asked:
                self._asked_job(f"Sampling at step {step}", lambda: self._sample_round(model, step))
                model.train()
            if self.sample_worker is not None:  # sample_async: finish a sample round the second GPU has rendered
                self._side_job(f"The samples at step {step}", lambda: self._sample_take(step))
            if self.analysis_worker is not None:  # maps_async / sweep_async: record what the second GPU has finished
                self._side_job(f"The sweep and maps results at step {step}", lambda: self._analysis_take_all(step))
            if self.maps is not None and self.maps.due(step, last=step >= cfg.steps):
                self._side_job(f"Training maps at step {step}", lambda: self._capture_maps(model, injected, step))
                model.train()
            if self.sweep is not None and self.sweep.due(step, last=step >= cfg.steps):
                self._side_job(f"Region sweep at step {step}", lambda: self._run_sweep(model, injected, step))
                model.train()
            self._la_tick(step, optimizer)  # (Keel's lookahead on the held-out score: the sweeps that are in)
            self._su_tick(step)  # (step_up_holdout: the same sweeps step the resolution up, or stop at the highest)
            racing = self._race_running()
            final_too = self.race is not None and self.race.schedule.keeps_all  # scored at the end like the others
            last = step >= cfg.steps and not racing  # the final LoRA's own score, whatever probe_every
            rounds = self._selftrain_rounds(cfg)
            # probe_async: act on a probe the probe GPU has finished (a self-training round waits for it: its bar is
            # the latest score)
            stop = self.probe_worker is not None and probe_safely(
                lambda: self._probe_async_take(step, optimizer, scheduler, wait=step in rounds))
            if self.remote is not None:  # remote render: pictures the helper brought in, rounds it was too slow for
                stop = self._remote_poll(model, step, optimizer, scheduler, wait=step in rounds) or stop
            if self.controller is not None and (cfg.probe_every > 0 and step % cfg.probe_every == 0
                                                and (step < cfg.steps or racing or final_too) or last):
                if self.probe_worker is not None and not last:
                    stop = probe_safely(lambda: self._probe_async_take(step, optimizer, scheduler, wait=True)) or stop
                if self.probe_worker is not None and not last:  # queued on the probe GPU; training goes on
                    if not stop:
                        if probe_safely(lambda: self._probe_async_start(step, injected)):
                            if step in rounds:
                                stop = probe_safely(
                                    lambda: self._probe_async_take(step, optimizer, scheduler, wait=True))
                        else:  # the process could not take it (closed): this probe renders on the training GPU
                            stop = probe_safely(lambda: self.run_probe(model, step, optimizer, scheduler, injected))
                            model.train()
                elif self.remote is not None and self.person_likeness is None:  # a helper on the user's PC may
                    # render this one (or the instance does); per-person likeness probes always render here
                    stop = self._remote_probe_round(model, step, optimizer, scheduler, injected, last,
                                                    step in rounds, probe_safely) or stop
                    model.train()
                else:  # (also when the probe process failed: from then on probes render here)
                    stop = probe_safely(lambda: self.run_probe(model, step, optimizer, scheduler, injected))
                    model.train()
                if racing:  # the race decides who goes on: record, maybe drop, and switch configuration
                    stop = False
                    self.race.active.state.update(step=step, losses=losses, id_losses=id_losses)
                    bind(self._race_after_probe())
                    self._race_first_sweep(model, injected, step)  # (a configuration's first turn: its step 0 sweep)
            if stop and not last:
                log.info("Likeness controller: no improvement for %d probes%s, stopping at step %d",
                         cfg.step_up_stop_patience if cfg.resolution_step_up else cfg.likeness_patience,
                         " at the highest resolution" if cfg.resolution_step_up else "", step)
                break
            self._la_limit_tick(step, optimizer, stopping=stop or self.stop_file.exists())  # (a type's maximum steps)
            if step in rounds:  # in a race, the configuration training now: its own setting and its own steps
                self._side_job(f"The self-training round at step {step}",
                               lambda: self._self_train_round(model, step, rounds.index(step) + 1))
                model.train()
            if self._race_running() and self._race_manual_drops(step, losses, id_losses):
                bind(self.race.active)  # the configuration that trained was dropped: the next one takes over
                self._race_first_sweep(model, injected, step)
                model.train()
            state_every = cfg.save_state_every or cfg.save_every  # (after the probe: the state holds its result)
            if (cfg.save_state and state_every > 0 and step % state_every == 0 and step < cfg.steps
                    and self.race is None and self.ft is None):
                self._side_job(f"Saving the training state at step {step}",  # (a race keeps no states)
                               lambda: self.save_state(step, injected, optimizer, scheduler, gen, rng))
            elif ("save" in asked and cfg.save_state and not cfg.save_state_every  # Save now: with each LoRA save
                  and self.race is None and self.ft is None):  # is with this one too, so a resume finds that step
                self._asked_job(f"The training state at step {step}",
                                lambda: self.save_state(step, injected, optimizer, scheduler, gen, rng))
            if self.holdout_stop and step < cfg.steps:
                best = self.sweep.best if self.sweep is not None and self.sweep.best else (0.0, 0)
                if getattr(self, "su_stop", False):
                    log.info("Held-out pictures: no better subject score for %d sweep(s) at the highest resolution "
                             "(best %.1f%% at step %d), stopping at step %d", cfg.step_up_stop_patience,
                             100 * best[0], best[1], step)
                else:
                    log.info("Held-out pictures: no better subject score for %d sweeps (best %.1f%% at step %d), "
                             "stopping at step %d", cfg.holdout_patience, 100 * best[0], best[1], step)
                break
            if self.stop_file.exists():
                log.info("Stop requested at step %d", step)
                break
        self._offer_requests(False)
        self.la_closed = True  # (the loop is over: a result still out is recorded, but no switch is made)
        if self.probe_worker is not None:  # a probe still rendering when training stopped: its score still counts
            probe_safely(lambda: self._probe_async_take(step, optimizer, scheduler, wait=True))
        if self.sample_worker is not None:  # a sample round still out: its pictures are in before the final samples
            self._side_job("The samples at the end", lambda: self._sample_take(step, wait=True))
        if self.analysis_worker is not None:  # sweeps and maps still out (the final ones too): recorded before the save
            self._side_job("The sweep and maps results at the end",
                           lambda: self._analysis_take_all(step, wait=True))
        if self.remote is not None:  # a probe still out counts; the sample rounds are in before the final samples
            probe_safely(lambda: self._remote_probe_take(model, step, step, optimizer, scheduler, wait=True,
                                                         capped=True))
            self._remote_finish(model)
        if self.compiled:
            compiling.report("end of training")
            self._save_compile_cache()
        if self._race_running():
            log.warning("Stopped before the race was decided; the final save is %s's (the others are in race.json "
                        "and their _dropped files)", self.race.active.name)
        if self.ft is not None:
            self.ft.deactivate()  # the last window's update into the deltas before the final extraction
        self._la_finish_note()
        path = self.save(injected, step, final=True)
        self.crash_save = None
        if self.skipped_steps:
            log.warning("%d step(s) of this run were left out for non-finite gradients", self.skipped_steps)
        self._flush_lr_resets()
        if self._lr_resets_total > 0:
            log.info("LR resets at Max lr: %d", self._lr_resets_total)
            self.status.update(lr_resets=self._lr_resets_total)
        if cfg.save_state and self.race is None and self.ft is None:
            try:
                self.save_state(step, injected, optimizer, scheduler, gen, rng)
            except Exception:  # noqa: BLE001  (stopped at a step whose state is saved already: that one stands)
                state_dir = self.job_dir / f"state_{step:06d}"
                if str(state_dir) not in self.status.data["states"] or not (state_dir / "train_state.pt").is_file():
                    raise
                log.warning("The training state of step %d could not be written again; %s from the same step stays",
                            step, state_dir, exc_info=True)
        if self._samples_on():
            self._side_job("The final samples", lambda: self._final_samples(model, step))
        if self.race is not None:
            self._race_decide()
            self._race_report()
        self._log_hull_report(optimizer)
        peak_ram.stop()
        log.info("Peak RAM: %.1f GB (this process's private memory, block swap and caches included; the system and "
                 "the page cache need more)", peak_ram.peak_gb())
        if cfg.reward_steps > 0 and not self.stop_file.exists():
            release_optimizer(optimizer)  # the stage has its own: these moments would sit under all of its steps
            optimizer = scheduler = lr_reader.optimizer = None
            free_cuda()
            path = self._reward_stage(model, injected, step) or path
        if self.race is not None:  # a race's last probe may hand over after the loop's last status: the one that
            # trains on is the status's, with its own clock, step and losses together (the Time charts pair them)
            self.status.update(**self._clock_status(), race_step=step, losses=losses[-2000:],
                               grad_norms=round_norms(grad_norms[-2000:]), id_losses=id_losses[-2000:],
                               **lr_reader.history.status(self.race.active.name))
        self.status.update(stage="finished", done=True)
        self._save_history("finished" if step >= cfg.steps else "stopped")
        self._record_memory()
        log.info("Done. Final LoRA: %s", path)
        if cfg.run_report:
            self._run_report()

    def _record_memory(self) -> None:
        """The finished run's measured memory into the record the wizard's block swap plan reads (measured.py: what a
        step took at the start, held against the run's peak), with each GPU's size and each block's frozen weights
        beside it in status.json (gpu_total_gb, block_gb, GiB) so the record can be rebuilt from the job folder.
        Never fails the run."""
        try:
            from . import measured

            cards = {}
            if torch.cuda.is_available():
                cards = {str(d): round(torch.cuda.get_device_properties(torch.device(d)).total_memory / 2 ** 30, 2)
                         for d in self.devices if str(d).startswith("cuda")}
            if cards:
                self.status.update(gpu_total_gb=cards)
            try:  # each block's frozen weights: what one block more or fewer swapped changes (sizes only)
                from .blockswap import frozen_block_gb

                self.status.update(block_gb=frozen_block_gb(self.replicas[0][0]))
            except Exception as e:  # noqa: BLE001  (no model in memory: the plan adjusts with the estimate's size)
                log.debug("Block sizes not kept: %s", e)
            row, why = measured.measurement(self.cfg, self.status.data, folder=self.job_dir)
            if row is None:
                log.info("Memory not kept for the block swap plan: %s", why)
                return
            measured.add(row)
            log.info("Memory kept for the block swap plan: a step took %.2f GB at %d blocks swapped (%s; %s)",
                     row["step_gb"], row["block_swap"], row["step_from"], measured.RECORD_FILE)
        except Exception as e:  # noqa: BLE001
            log.debug("Memory not recorded: %s", e)

    def _run_report(self) -> None:
        """run_report: the run's summary picture and PDF into its job folder. Never fails the run."""
        try:
            from . import runreport

            done = runreport.generate(self.job_dir)
            log.info("Run report: %s", ", ".join(str(p) for p in done.values()))
        except Exception as e:  # noqa: BLE001
            log.warning("Run report not written (%s: %s). It can be made later: python -m rulztrainer.runreport %s",
                        type(e).__name__, e, self.job_dir)

    # ------------------------------------------------------------ full fine-tune (see finetune.py)
    def _finetune_setup(self, cfg, items):
        """Plan the windows for this card, activate the first and build its optimizer."""
        from . import finetune as ft_mod
        from .config import side_to_mp

        ft = self.ft
        if cfg.finetune_resume:
            n = ft.load_delta(cfg.finetune_resume)
            log.info("Fine-tune continues from %s: %d layers' deltas", cfg.finetune_resume, n)
            if ft.held:
                log.info("Fine-tune: %d more layers of that file are layers this run does not train (%s): their changes "
                         "stay in the model as they are and go into every save", len(ft.held),
                         ft_mod.describe_window(list(ft.held)))
            if ft.unmatched:
                log.warning("finetune_resume: %d deltas of the file are left out, and the next saves will not hold "
                            "them: this model has no layer of that name and size (%s)", len(ft.unmatched),
                            ft_mod.describe_window(ft.unmatched))
        dev = self.devices[0]
        free = torch.cuda.mem_get_info(torch.device(dev))[0] if str(dev).startswith("cuda") else 64 * 2**30
        # what the run holds before any window is up: the lower bound of _ft_replan's baseline (allocated <= reserved)
        self.ft_base_setup = torch.cuda.memory_allocated(torch.device(dev)) if str(dev).startswith("cuda") else 0
        max_mp = max((side_to_mp(s) for s in cfg.training_sides()), default=1.0)
        reserve = cfg.finetune_reserve_gb or ft_mod.default_reserve_gb(max_mp)
        budget = ft_mod.plan_budget(free, reserve, cfg.finetune_window_gb)
        bpp = (ft_mod.BACKWARD_ADAFACTOR_BYTES if cfg.steps_in_backward() else
               ft_mod.BYTES_PER_PARAM.get(cfg.optimizer.lower(), 18)) + (ft_mod.ANCHOR_BYTES if cfg.finetune_anchor > 0
                                                                         else 0)
        if cfg.optimizer.lower() in KEEL and cfg.keel_lookahead:
            bpp += 4  # the lookahead's fp32 anchor copy
        if cfg.optimizer.lower() in KEEL and cfg.keel_consensus > 0:  # the consensus vote's buffer for the step
            bpp += 4 if keel_consensus_mode(cfg.keel_consensus_mode, cfg.optimizer) == "magnitude" else 1
        ft.anchored = cfg.finetune_anchor > 0
        windows = ft.plan(budget, bpp)
        per_step = cfg.batch_size * cfg.gradient_accumulation
        self.ft_rotate_steps = ft_mod.epoch_steps(sum(max(1, int(it.repeats or 1)) for it in items), per_step,
                                                  cfg.finetune_rotate_epochs)
        self.ft_pending_save = False
        self.ft_window = 0
        log.info("Fine-tune: %.2fB weights in %d layers, %d window(s) of up to %.1f GiB (free %.1f GiB, %.1f GiB kept "
                 "for activations, %d bytes per weight with %s%s); each window trains %g epoch(s) = %d steps, a cycle "
                 "%d steps; saves extract rank %s", ft.n_params / 1e9, len(ft.slots), len(windows), budget / 2**30,
                 free / 2**30, reserve, bpp, cfg.optimizer,
                 " stepped in the backward pass" if cfg.steps_in_backward() else "", cfg.finetune_rotate_epochs,
                 self.ft_rotate_steps, self.ft_rotate_steps * len(windows),
                 ", ".join(map(str, cfg.finetune_extract_ranks)))
        if cfg.steps_in_backward():
            log.warning("finetune_step_in_backward: each layer steps as soon as its gradient is complete and the "
                        "gradient is freed, so max_grad_norm (%g) is not applied (Adafactor still clips each layer's "
                        "update), and a layer whose gradient is not finite is left out of its step while the others "
                        "step. Untested on a GPU in RulZ AI Trainer: compare a short run against plain adafactor",
                        cfg.max_grad_norm)
        for i, names in enumerate(windows):
            log.info("  window %d: %s (%.2fB weights)", i + 1, ft_mod.describe_window(names), ft.window_params(i) / 1e9)
        if cfg.finetune_anchor > 0:
            log.info("Fine-tune: the weights decay toward the original model's (finetune_anchor %g x lr per step), "
                     "not toward zero", cfg.finetune_anchor)
        if cfg.learning_rate > 5e-5 and cfg.optimizer.lower() not in AUTOMAGIC:
            log.warning("Learning rate %g is high for a fine-tune (Fizgig measured 1e-5 on Krea 2; 1e-4 overcooks): "
                        "the weights themselves move, not an adapter", cfg.learning_rate)
        # auto windows are measured on window 1 and the rest planned again (_ft_replan); a typed size is left alone
        self.ft_replan_pending = bool(not cfg.finetune_window_gb and str(dev).startswith("cuda") and len(windows) > 1)
        self.ft_bpp_estimate = bpp
        self.ft_peak_marked = False
        self.ft_anchor_at_mark = False
        return self._finetune_window(cfg, 0, 0)

    def _ft_mark_peak(self, optimizer) -> None:
        """Start of window 1's measured stretch: the peak counter reset (the checkpoint calibration and the baseline
        probe reset or fill it with passes that never stepped the optimizer), and whether Keel's lookahead anchor
        already exists (then every step of the stretch carries it)."""
        if not getattr(self, "ft_replan_pending", False):
            return
        dev = torch.device(self.devices[0])
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        self.ft_peak_marked = True
        self.ft_anchor_at_mark = getattr(optimizer, "anchor_score", None) is not None

    def _ft_replan(self, cfg, peak: int) -> None:
        """At window 1 -> 2 of cycle 1 (window 1 written back, no window up): the cost per weight window 1 really had,
        and the other windows packed again at it. `peak`: torch's peak reserved bytes read before window 1 was
        written back; reserved bytes on both sides. Keeps the old plan, and says why, when the figures cannot be
        trusted."""
        from . import finetune as ft_mod

        ft = self.ft
        self.ft_replan_pending = False  # once
        dev = torch.device(self.devices[0])
        held = torch.cuda.memory_reserved(dev)  # the trunk and the run with no window up (cache emptied: free_cuda)
        # what window 1 cost is measured from the lower of that and the setup's figure: something a side job kept on
        # the GPU during window 1 (after its peak) must not make the window look cheaper than it was
        base = min(held, getattr(self, "ft_base_setup", held) or held)
        free, total = torch.cuda.mem_get_info(dev)
        n0 = ft.window_params(0)
        est = self.ft_bpp_estimate
        if not self.ft_peak_marked or peak <= base or n0 <= 0:
            log.info("Fine-tune: window 1's memory was not measured (peak %.1f GiB, %.1f GiB held with no window up); "
                     "the %d windows stay as planned", peak / 2**30, held / 2**30, len(ft.windows))
            return
        bpp = (peak - base) / n0
        lazy = ""
        if cfg.optimizer.lower() in KEEL and cfg.keel_lookahead and not self.ft_anchor_at_mark:
            bpp += 4  # the fp32 anchor copy comes at the first probe that sets one: a later window may hold it
            lazy = ", +4 for Keel's lookahead anchor (not there for all of window 1)"
        # what is free now (other processes on the card included), less the headroom share of the whole card
        usable = int(free - total * (1 - ft_mod.REPLAN_HEADROOM))
        new, why = ft_mod.replan_windows(ft.slots, ft.windows, bpp, usable)
        head = (f"Fine-tune: window 1 measured {bpp:.1f} bytes per weight{lazy} (planned {est}; peak {peak / 2**30:.1f} "
                f"GiB, {held / 2**30:.1f} GiB held with no window up), limit {max(usable, 0) / 2**30:.1f} GiB = "
                f"{max(usable, 0) // bpp / 1e9:.2f}B weights per window ({free / 2**30:.1f} GiB free less "
                f"{1 - ft_mod.REPLAN_HEADROOM:.0%} of {total / 2**30:.1f} GiB)")
        if new is None:
            (log.warning if why.startswith("a layer") else log.info)("%s: %s; %d window(s) stay as planned", head, why,
                                                                      len(ft.windows))
            return
        old_n = len(ft.windows)
        ft.windows = new
        log.info("%s: %s; %d -> %d windows, a cycle %d steps (was %d)", head, why, old_n, len(new),
                 self.ft_rotate_steps * len(new), self.ft_rotate_steps * old_n)
        for i, names in enumerate(new):
            log.info("  window %d: %s (%.2fB weights)", i + 1, ft_mod.describe_window(names), ft.window_params(i) / 1e9)

    def _finetune_window(self, cfg, i: int, step: int, prev=None):
        params = self.ft.activate(i)
        self.ft_window = i
        lr = cfg.learning_rate
        if prev is not None and hasattr(prev, "get_avg_learning_rate"):  # Automagic: the adapted lr carries over
            lr = float(prev.get_avg_learning_rate())
            log.info("Fine-tune: the next window starts at the adapted lr %.2e", lr)
        # the optimizer's weight decay would shrink the model's weights toward zero: off (finetune_anchor instead)
        # (the carried lr is no start rate of the run's: read as one, each window set its floor to a fifth of it)
        optimizer = build_optimizer(dataclasses.replace(cfg, weight_decay=0.0),
                                    [{"params": params, "lr": lr, "name": "finetune"}], start_lr=lr)
        scheduler = build_scheduler(cfg, optimizer, offset=step)
        self.status.update(finetune={"window": i + 1, "windows": len(self.ft.windows), "cycle": self.ft.cycles + 1,
                                     "layers": len(self.ft.windows[i]), "rotate_steps": self.ft_rotate_steps})
        return params, optimizer, scheduler

    def _finetune_rotate(self, cfg, step: int, prev=None):
        ft = self.ft
        first_rotation = getattr(self, "ft_replan_pending", False) and ft.active == 0 and ft.cycles == 0
        # reserved, not allocated: the allocator's cached blocks count toward an out-of-memory too (read before the
        peak = torch.cuda.max_memory_reserved(torch.device(self.devices[0])) if first_rotation else 0
        ft.deactivate()  # write-back's own temporaries)
        free_cuda()
        if first_rotation:
            self._ft_replan(cfg, peak)  # before the next window is picked: the plan may have fewer windows
        self.ft_rotated_at = step
        nxt = (self.ft_window + 1) % len(ft.windows)
        if nxt == 0:
            log.info("Fine-tune: cycle %d complete at step %d (every window trained)", ft.cycles, step)
        from .finetune import describe_window

        log.info("Fine-tune: window %d of %d (%s) from step %d%s", nxt + 1, len(ft.windows),
                 describe_window(ft.windows[nxt]), step, self._ft_gpu_note())
        return self._finetune_window(cfg, nxt, step, prev)

    def _ft_gpu_note(self) -> str:
        """", 12.3 GiB in use on the GPU" between two windows: what the trunk and the run hold with no window up."""
        dev = self.devices[0]
        if not (str(dev).startswith("cuda") and torch.cuda.is_available()):
            return ""
        return f", {torch.cuda.memory_allocated(torch.device(dev)) / 2**30:.1f} GiB in use on the GPU"

    def _finetune_cycle_done(self, step: int) -> bool:
        """True at the steps that end a cycle (the last window's last step)."""
        n = len(self.ft.windows)
        return step % self.ft_rotate_steps == 0 and (step // self.ft_rotate_steps) % n == 0

    def _prune_saved(self, stem: str, step: int | None = None) -> None:
        """keep_checkpoints: delete the step checkpoints beyond the newest N (and forget them in the status); step:
        the step just saved (prune_checkpoints' up_to)."""
        for p in prune_checkpoints(self.job_dir, stem, self.cfg.keep_checkpoints, up_to=step,
                                   own=set(self.status.data.get("saved") or []),
                                   lineage=getattr(self, "run_start_step", 0)):
            log.info("Deleted the old checkpoint %s (keep_checkpoints %d)", p.name, self.cfg.keep_checkpoints)
            if str(p) in self.status.data["saved"]:
                self.status.data["saved"].remove(str(p))

    def _finetune_save(self, step: int, final: bool, label: str = "") -> Path:
        """Extract the deltas into a LoRA per rank (the usual file names; a second rank gets _r<rank>), and the deltas
        themselves when asked."""
        cfg = self.cfg
        ft = self.ft
        ranks = [int(r) for r in cfg.finetune_extract_ranks]
        settings, kept = public_config(cfg), ""
        if ft.held:  # the files hold layers this run did not train: they name the layout they hold, not the run's own, or
            settings.update(self.ft_layout)  # a LoRA run that continues from one leaves those layers out
            kept = f", {len(ft.held)} layers kept from the fine-tune it continued"
        meta = {"ss_base_model": base_model_name(cfg),
                "ss_steps": str(step), **arch_metadata(self.arch), **prediction_metadata(self.arch, cfg),
                **kohya_training_keys(cfg),
                "rulztrainer_config": json.dumps(settings),
                "rulztrainer_finetune": f"extracted at step {step}, cycle {ft.cycles}{kept}",
                "ss_blocks": settings.get("lora_blocks") or "all",
                **self._merge_meta()}  # (the merged LoRAs: the LoRAs and the deltas file name them)
        first = None
        t0 = time.time()
        for k, rank in enumerate(ranks):
            suffix = f"_r{rank}" if k else ""
            name = (f"{cfg.job_name}{label}{suffix}.safetensors" if final else
                    f"{cfg.job_name}{label}_{step:06d}{suffix}.safetensors")
            path = self.job_dir / name
            stubs = ft.extract(rank, device=self.devices[0], dtype=lora_mod.SAVE_DTYPES[cfg.lora_save_dtype])
            lora_mod.save_lora(stubs, path, metadata={**meta, "ss_network_dim": str(rank), "ss_network_alpha": str(rank)},
                               dtype=cfg.lora_save_dtype, fmt=self.arch.lora_format)
            log.info("Saved %s: rank %d LoRA extracted from %d fine-tuned layers (%.1fs)", path, rank, len(stubs),
                     time.time() - t0)
            del stubs  # (not held while the next rank is extracted or the deltas are saved)
            if str(path) not in self.status.data["saved"]:
                self.status.data["saved"].append(str(path))
            first = first or path
        if not final:
            self._prune_saved(f"{cfg.job_name}{label}", step)
        if cfg.finetune_save_delta:
            dpath = self.job_dir / f"{cfg.job_name}{label}_finetune.safetensors"
            ft.save_delta(dpath, {**meta, "lora_format": self.arch.lora_format})
            log.info("Saved the fine-tune's deltas %s (%.1f GB)", dpath, dpath.stat().st_size / 1e9)
            if str(dpath) not in self.status.data["saved"]:
                self.status.data["saved"].append(str(dpath))
        if not label:  # (a best file is no step checkpoint: one that waits for the end of the cycle still comes)
            self.ft_pending_save = False
        self.status.write()
        return first

    # ------------------------------------------------------------ saving
    @contextlib.contextmanager
    def _averaged(self, replicas: bool = False):
        """The weight average (lora_ema) in the LoRA while saving, sampling or probing; training goes on with the raw
        weights. replicas=True hands it to the data-parallel copies too (they render samples and probes) and the raw
        weights back afterwards. A no-op without an average, or inside another _averaged. The average is the EMA's
        (lora_ema) or, with prodigyplus, Schedule-Free's (schedulefree.applied: the optimizer's eval() / train()); every
        save, sample, probe, map, sweep and render goes through here, so each gets whichever the run has."""
        sf = getattr(self, "sf_optimizer", None)
        sf_in = sf is not None and not getattr(self, "_sf_applied", False)
        ema_in = self.ema is not None and not self.ema.applied_now
        if not sf_in and not ema_in:
            yield
            return
        try:
            with contextlib.ExitStack() as stack:
                if sf_in:  # (Schedule-Free's average first; an EMA, refused with it, would go on top)
                    stack.enter_context(schedulefree.applied(sf))
                    self._sf_applied = True
                    stack.callback(setattr, self, "_sf_applied", False)
                if ema_in:
                    stack.enter_context(self.ema.applied())
                if replicas and self.dp is not None:
                    self.dp.sync_weights()
                yield
        finally:
            if replicas and self.dp is not None:
                self.dp.sync_weights()

    def save(self, injected, step, final=False) -> Path:
        cfg = self.cfg
        if getattr(self, "ft", None) is not None:
            return self._finetune_save(step, final)
        tag = self._file_tag()  # a race's training configuration while the race runs
        name = f"{cfg.job_name}{tag}.safetensors" if final else f"{cfg.job_name}{tag}_{step:06d}.safetensors"
        path = self.job_dir / name
        meta = self._save_meta(step)
        with self._averaged():
            files = self._save_adapter(injected, path, meta, cfg.lora_save_dtype)
        for file in files:  # (an expert pair: one file per trained expert, one checkpoint)
            log.info("Saved %s (%s)", file, cfg.lora_save_dtype)
            self.status.data["saved"].append(str(file))
        if not final:
            self._prune_saved(f"{cfg.job_name}{tag}", step)
        self.status.write()
        return files[0]

    def _save_meta(self, step, variant=None) -> dict:
        """The metadata of every LoRA file of a run (a step checkpoint, the final save, the files saved at a timestep
        switch, the best files, a dropped race configuration's): the base model, the adapter's size, the step, the
        architecture, the training keys and the run's public settings. rulztrainer_ema says the weights are the
        average: whoever saves with an average running saves inside _averaged (or from a snapshot taken in it).
        variant: the race configuration the file is of, when that is not the one training: its settings, average and
        name."""
        cfg = self.cfg if variant is None else variant.cfg
        meta = {"ss_base_model": base_model_name(cfg),
                **network_metadata(cfg.network_type, cfg.lora_rank, cfg.lora_alpha, cfg.lokr_factor, cfg.oft_block_size,
                                   cfg.oft_constraint),
                "ss_steps": str(step), **arch_metadata(self.arch), **prediction_metadata(self.arch, cfg),
                **kohya_training_keys(cfg), "rulztrainer_config": json.dumps(public_config(cfg)),
                "ss_blocks": cfg.lora_blocks or "all"}
        if (self.ema if variant is None else variant.state.get("ema")) is not None:
            meta["rulztrainer_ema"] = f"{cfg.lora_ema:g}"
        if thinning.share(getattr(cfg, "background_kept", "all")) is not None:
            meta["rulztrainer_background_kept"] = str(cfg.background_kept)
        if self.race is not None:
            v = variant or self.race.active
            meta["rulztrainer_race"] = f"{v.name}: {race_mod.format_overrides(public_overrides(v.overrides))}"
        return meta

    @contextlib.contextmanager
    def _whole_folder(self, folder: Path):
        """`folder`, empty, for a training state to be written into; it goes again when the writing fails."""
        for left in self.job_dir.glob(".state_*"):  # (a killed save's)
            shutil.rmtree(left, ignore_errors=True)
        folder.mkdir(exist_ok=True)
        try:
            yield
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    @staticmethod
    def _swap_state(new: Path, state_dir: Path) -> bool:
        """Puts the finished state folder `new` in the place of `state_dir`: whole folders move, so new weights never
        sit beside an old optimizer. False when a lock stops it (Windows moves no folder with an open file in it; a
        scanner's brief lock is waited out): the old state then stays as it was."""
        def move(src: Path, dst: Path) -> None:
            for _ in range(STATE_MOVE_TRIES - 1):
                with contextlib.suppress(PermissionError):
                    return atomic._replace(src, dst)
            atomic._replace(src, dst)

        old = new.with_suffix(".old")
        try:
            move(state_dir, old)
        except OSError:
            shutil.rmtree(new, ignore_errors=True)
            return False
        try:
            move(new, state_dir)
        except OSError:
            move(old, state_dir)
            shutil.rmtree(new, ignore_errors=True)
            return False
        shutil.rmtree(old, ignore_errors=True)
        return True

    def save_state(self, step, injected, optimizer, scheduler, gen, rng) -> Path | None:
        """Write the training state of `step` (None when a state folder of that step is there and stays locked)."""
        state_dir = self.job_dir / f"state_{step:06d}"
        # a state of this step that is there already (a stop right after a save, a job name used again) stands until the
        # new one is whole
        folder = self.job_dir / f".{state_dir.name}.new" if state_dir.is_dir() else state_dir
        with self._whole_folder(folder):
            lora_mod.save_lora(self.arch.lora_file_view(injected), folder / "lora.safetensors", dtype=torch.float32,
                               fmt=self.arch.lora_format)
            # a converted kind's own tensors, since its LoRA file cannot resume it (each writes nothing for other kinds;
            # before train_state.pt)
            delora_mod.save_native(injected, folder / delora_mod.NATIVE_FILE)
            psoft_mod.save_native(injected, folder / psoft_mod.NATIVE_FILE)
            hra_mod.save_native(injected, folder / hra_mod.NATIVE_FILE)
            nora_mod.save_native(injected, folder / nora_mod.NATIVE_FILE)  # (NoRA: lora.safetensors holds Norm(A))
            controller = getattr(self, "controller", None)
            align_state = align_opt_state = align_layer = id_loss_state = None
            try:
                if getattr(self, "id_aligner", None) is not None:
                    align_state = self.id_aligner.state_dict()
                    align_opt_state = self.id_align_opt.state_dict() if self.id_align_opt is not None else None
                    align_layer = self.align_layer
            except Exception:  # noqa: BLE001
                log.exception("Could not save alignment state; it will start fresh on resume")
                align_state = align_opt_state = align_layer = None
            try:
                if getattr(self, "id_loss", None) is not None:
                    id_loss_state = {"rng": self.id_loss.rng.getstate(), "n_eligible": self.id_loss.n_eligible}
            except Exception:  # noqa: BLE001
                log.exception("Could not save identity loss state; it will start fresh on resume")
            with atomic.writing(folder / "train_state.pt") as tmp:  # written last: a folder that has it is complete
                torch.save({
                    "step": step, "res_stage": self.res_stage, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "torch_gen": gen.get_state(), "py_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                    "ts_strata": getattr(self, "ts_strata", None) and self.ts_strata.state_dict(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "config": self.cfg.to_dict(), "effective_optimizer": effective_optimizer(self.cfg)[0],
                    "merge_loras": self._merged_ident(),  # what the base had merged in (a resume needs the same)
                    "ema": self.ema.state_dict() if self.ema is not None else None,  # lora.safetensors: the raw weights
                    "dp_counts": self.balancer.counts if self.balancer is not None else None,
                    "controller": controller.resume_state() if controller is not None else None,
                    "loss_watch": (self.loss_watch.state_dict()
                                   if getattr(self, "loss_watch", None) is not None else None),
                    # the photos kept out of training, so a resumed run keeps out the same ones (_split_holdout); [] for none
                    "holdout": [list(regionsweep.photo_name(it)) for it in getattr(self, "holdout_items", None) or []],
                    # LoRA Isolation: what each subject trains as (isolation.resumed_subject); [] without it
                    "isolation_subjects": saved_subjects(getattr(self, "isolation", None)),
                    # per-person likeness: "controller" is the aggregate's, the people's are here (a resumed run keeps
                    # the mode it was saved with; states without the key are single-check runs)
                    # MiniMax H3: the audio_loss_weight this run trained with; a state without the key was saved before
                    # sound training existed and resumes without sound (_h3_sound_resume)
                    "sound_training": float(getattr(self.cfg, "audio_loss_weight", 0.0) or 0.0),
                    "likeness_mode": ("per_person" if getattr(self, "person_likeness", None) is not None
                                      else "single" if controller is not None else "none"),
                    "people_likeness": (self.person_likeness.resume_state()
                                        if getattr(self, "person_likeness", None) is not None else None),
                    "id_aligner": align_state, "id_align_opt": align_opt_state, "align_layer": align_layer,
                    "id_loss": id_loss_state,
                    "clock": self.clock.to_dict() if getattr(self, "clock", None) is not None else None,
                    "experts": self._experts_state(step),
                    "lookahead_stage": self._la_state(optimizer),  # Keel's timestep stage, source and progress mark
                }, tmp)
        if folder != state_dir and not self._swap_state(folder, state_dir):
            log.warning("Training state of step %d not saved: %s could not be replaced (a file in it is locked?)", step, state_dir)
            return None
        log.info("Saved training state %s", state_dir)
        if str(state_dir) not in self.status.data["states"]:  # (a run stopped at a step whose state was just saved)
            self.status.data["states"].append(str(state_dir))
        if self.cfg.keep_states > 0:
            # this run's states and those of the run it resumed (numbered up to its first step); an earlier run's in
            # the same job folder are left alone (see prune_checkpoints)
            own = set(self.status.data["states"]) | {str(state_dir)}
            lineage = getattr(self, "run_start_step", 0)
            states = sorted(p for p in self.job_dir.glob("state_*") if p.is_dir() and p.name[6:].isdigit()
                            and int(p.name[6:]) <= step and (str(p) in own or int(p.name[6:]) <= lineage))
            for old in states[: max(0, len(states) - self.cfg.keep_states)]:
                shutil.rmtree(old, ignore_errors=True)
                log.info("Removed old training state %s", old)
                if str(old) in self.status.data["states"]:
                    self.status.data["states"].remove(str(old))
        self.status.write()
        return state_dir

    @contextlib.contextmanager
    def _module_drop(self, cfg, job, k: int = 0, copy: int | None = None, silent: bool = False):
        """module_dropout around one batch's forward and backward of the configuration `cfg` (lora.module_dropped): the
        job's own model copy's LoRA modules, drawn from (the configuration's seed, the step, the copy, k). Nothing
        at module_dropout 0. The first batch of each configuration says in the log what is on (or why nothing is: a
        fine-tune) and how many modules it skipped. silent: a batch without sound outside _still_mask (a parallel race):
        the audio layers do not run, so none of them can be the module that always stays on."""
        p = float(getattr(cfg, "module_dropout", 0.0) or 0.0)
        if p <= 0:
            yield None
            return
        with _MD_LOCK:
            first = id(cfg) not in self._md_logged
            self._md_logged.add(id(cfg))
        why = module_dropout_reason(cfg)
        if why or self.ft is not None:
            if first:
                log.warning("module_dropout %g does nothing here: %s", p, why or "a fine-tune has no LoRA modules")
            yield None
            return
        rmodel, rinj, rdev = job[0]
        if copy is None:
            copy = next((i for i, r in enumerate(self.replicas) if r is job[0]), 0)
        if getattr(self, "pair", None) is not None:  # Wan 2.2 A14B: the idle expert's modules are not in this step
            idle = set(self._idle_names())
            rinj = {n: m for n, m in rinj.items() if n not in idle}
        unused = (getattr(self, "audio_gradless_names", None) or ()) if silent else ()
        with lora_mod.module_dropped(rinj, p, cfg.seed, int(job[8]), copy, k, unused) as drawn:
            if first and drawn is not None:
                log.info("Module dropout on: rate %g over %d LoRA modules, each skipped as a whole per batch; the "
                         "kept ones' output is multiplied by %.4g. The first batch skipped %d of %d. Drop-LoRA-Path "
                         "(Khanna, 2026); one draw per batch; not yet measured in RulZ AI Trainer",
                         p, drawn[1], 1.0 / (1.0 - p), drawn[0], drawn[1])
            yield drawn

    def _apply_weight_noise(self, cfg, injected, step: int, want_stats: bool, skip=()) -> dict | None:
        """weight_noise after one optimizer step of the configuration `cfg` (never called for a skipped bad step):
        noise on its LoRA / LoKr tensors, the norms when `want_stats`. The first call per configuration says in the
        log whether the noise is on or why it is not (a fine-tune, OFT; OFT + LoRA: on its LoRA half only). Seeded from (the configuration's seed, step)
        on a generator of its own, so no other random stream moves. skip: modules this step did not train (the audio
        layers on a step without sound), left as they are."""
        if skip:
            skip = set(skip)
            injected = {n: m for n, m in injected.items() if n not in skip}
        first = id(cfg) not in self._wn_logged
        self._wn_logged.add(id(cfg))
        why = weight_noise_reason(cfg)
        if first:
            if why:
                log.warning("weight_noise %g does nothing here: %s", cfg.weight_noise, why)
            else:
                log.info("Weight noise on: sigma %g (%s)%s, added to the adapter weights%s after every optimizer step. "
                         "Ported from ai-toolkit-perceptual; not yet measured in RulZ AI Trainer",
                         cfg.weight_noise, cfg.weight_noise_mode, ", norm bound to its pre-noise value"
                         if cfg.weight_noise_bound_norm else "",
                         " (the LoRA half only: the rotation blocks are left alone)"
                         if cfg.network_type == "oftlora" else
                         " (the adder tensors only: the rotation blocks are left alone)"
                         if lora_mod.CB.has_part(cfg.network_type, "oft") else "")
        if why or self.ft is not None:
            return None
        return weightnoise.apply_weight_noise(
            weightnoise.adapter_tensors(injected), cfg.weight_noise, cfg.weight_noise_mode,
            cfg.weight_noise_bound_norm, cfg.seed, step, stats=want_stats)

    def _maybe_reset_lr(self, cfg: TrainConfig, optimizer) -> None:
        """Reset any AUTOMAGIC param group that reached max_lr, tracking counts per optimizer object (never inside
        optimizer.state, which relays copy). No host sync."""
        reset_lr = float(cfg.automagic_lr_reset_to) if cfg.automagic_lr_reset_to > 0 else float(cfg.learning_rate)
        key = id(optimizer)
        entry = self._lr_reset_state.get(key)
        if entry is None or entry[0]() is not optimizer:
            if entry is not None and entry[1] is not None:  # a freed optimizer's id reused: keep its unread count
                self._lr_resets_total += max(0, int(entry[1].item()) - entry[2])
            entry = [weakref.ref(optimizer), None, 0]
            self._lr_reset_state[key] = entry
        idle = {id(p) for n in self._idle_names() for p in self.injected[n].adapter_params().values()} \
            if getattr(self, "pair", None) is not None else None
        entry[1] = reset_lr_at_ceiling(optimizer, reset_lr, entry[1], idle=idle)

    def _poll_lr_resets(self, cfg: TrainConfig, optimizer, who: str = "") -> int:
        """Read the on-device ceiling-reset counter for `optimizer` (one sync), log if it grew, return the delta."""
        entry = self._lr_reset_state.get(id(optimizer))
        if entry is None or entry[0]() is not optimizer or entry[1] is None:
            return 0
        cur = int(entry[1].item())
        delta = cur - entry[2]
        if delta > 0:
            entry[2] = cur
            self._lr_resets_total += delta
            groups = getattr(optimizer, "param_groups", None) or []
            floor = float(groups[0].get("min_lr", 0.0)) if groups else 0.0
            ceiling = float(groups[0].get("max_lr", cfg.automagic_max_lr)) if groups else float(cfg.automagic_max_lr)
            raw = float(cfg.automagic_lr_reset_to) if cfg.automagic_lr_reset_to > 0 else float(cfg.learning_rate)
            target = min(max(raw, floor), ceiling)
            log.info("%slr reached Max lr (%.1e): reset to %.1e (%d %s so far)",
                     who, ceiling, target, self._lr_resets_total,
                     "reset" if self._lr_resets_total == 1 else "resets")
        return delta

    def _flush_lr_resets(self) -> None:
        """Fold any unread on-device reset counts into the run total before the end summary."""
        for entry in self._lr_reset_state.values():
            if entry[1] is None:
                continue
            cur = int(entry[1].item())
            if cur > entry[2]:
                self._lr_resets_total += cur - entry[2]
                entry[2] = cur

    def _skip_bad_step(self, step: int, streak: int, partial: tuple[int, int] | None = None,
                       pictures: str = "") -> None:
        """A step with non-finite gradients is left out (streak: how many in a row, this one included). Many in a row
        end the run (its LoRA still healthy, which run() saves), as they do a race's winner training on alone; while
        a race is undecided it goes on, since the configuration's probes then drop it. `partial`: (layers left out,
        layers stepped) of a fine-tune stepping in the backward pass, whose finite layers have already stepped.
        `pictures`: what the step trained on (bad_step_pictures): one picture in every such line is the cause."""
        self.skipped_steps += 1
        named = f"; trained on: {pictures}" if pictures else ""
        if partial is not None and partial[1]:
            log.warning("Step %d: %d layer(s) left out, their gradients are not finite; the other %d stepped in the "
                        "backward pass (%d in a row)%s", step, partial[0], partial[1], streak, named)
        else:
            log.warning("Step %d left out: its gradients are not finite; the LoRA is unchanged (%d in a row)%s", step,
                        streak, named)
        self.status.update(skipped_steps=self.skipped_steps)
        if streak >= BAD_STEP_LIMIT and not self._race_running():
            raise RuntimeError(f"The gradients were not finite for {streak} steps in a row: the run is diverging. "
                               "Try a lower learning rate or another quantized backward")

    def _emergency_save(self, injected, params, step: int, state: tuple | None = None,
                        state_step: int | None = None) -> None:
        """The LoRA as it stands in a normal checkpoint file, and a training state to resume from when `state`
        (optimizer, scheduler, generator, rng) is given, numbered state_step (default: step)."""
        if not all(bool(torch.isfinite(p).all()) for p in params):
            log.error("Nothing saved after the error: the LoRA holds non-finite weights at step %d", step)
            return
        log.info("Saved the LoRA of step %d after the error: %s", step, self.save(injected, step))
        if state is not None:
            saved = self.save_state(step if state_step is None else state_step, injected, *state)
            if saved is not None:
                log.info("To continue, resume from %s", saved)

    def _save_after_crash(self) -> None:
        """The run failed: the weights are still in memory, so keep what it learned since the last save."""
        save, self.crash_save = self.crash_save, None
        if save is None:
            return
        self.status.update(stage="saving after the error")
        try:
            free_cuda()
            save()
        except Exception:  # noqa: BLE001
            log.exception("Could not save after the error")

    def _side_job(self, what: str, job, fallback=None):
        """Run a render between training steps (samples, a probe, a self-training round): when it fails, that round is
        lost and training goes on. The renders restore the model and the memory they took as they unwind."""
        kind = side_job_kind(what)
        try:
            result = job()
            if kind not in SIDE_JOBS_ELSEWHERE:
                self._side_job_worked(kind)
            return result
        except Exception as e:  # noqa: BLE001
            log.exception("%s failed; training goes on without it", what)
            self.status.update(stage="training",
                               side_job_error=self._side_job_errors(kind, f"{what}: {type(e).__name__}: {e}"))
        free_cuda()  # (after the except block: inside it the error's traceback still held the failed render's tensors)
        return fallback

    def _side_job_errors(self, kind: str, text: str) -> str:
        """Keep a side job's last error and return what the Monitor shows: the last one of every job that has not worked
        since, the newest last, so a failed save stays there when a probe fails after it."""
        errors, key = self.__dict__.setdefault("_side_errors", {}), self._side_job_key(kind)
        errors.pop(key, None)
        errors[key] = text
        return " | ".join(errors.values())

    def _side_job_key(self, kind: str) -> tuple:
        """A side job's own place among the errors: in a race each configuration's saves and probes are its own."""
        return getattr(getattr(getattr(self, "race", None), "active", None), "name", ""), kind

    def _side_job_worked(self, kind: str) -> None:
        """A side job worked again: its error leaves the Monitor, the other jobs' stay."""
        errors = self.__dict__.get("_side_errors")
        if not errors or errors.pop(self._side_job_key(kind), None) is None:
            return
        if errors:
            self.status.update(side_job_error=" | ".join(errors.values()))
        else:
            self.status.data.pop("side_job_error", None)  # (the pages show nothing for it then)
            self.status.update()

    # ------------------------------------------------------------ Save now and Sample now (livereq.py)
    def _offer_requests(self, on: bool = True, final_samples: bool = True) -> None:
        """Tell the web pages which of Save now and Sample now this run takes, for as long as it trains its steps. Off
        again after the last one: the final save and the final samples follow, so what was asked too late goes.
        final_samples False: only the save does (a race side by side that is stopped before it is decided)."""
        if on:
            offered = {"save": "", "sample": "" if self._samples_on() else livereq.NO_PROMPTS}
            self.status.update(requests=offered)
            return
        self.status.update(requests=None)
        for what in livereq.clear(self.job_dir):
            if what == "sample" and not final_samples:
                log.info("Sample now came too late: a race side by side stopped before it is decided renders no final "
                         "samples")
                continue
            log.info("%s now came after the last step: the final %s", what.capitalize(),
                     "samples come next" if what == "sample" and self._samples_on() else "save is next")

    def _take_requests(self, more_steps: bool) -> set:
        """What Save now and Sample now asked for since the last optimizer step, each once: its file is removed as it is
        taken, before the work, so a failure does not repeat it at every step. Nothing at the last step or once a Stop
        is there: the final save and the final samples come right after."""
        if not more_steps or self.stop_file.exists():
            return set()
        asked = set()
        for what, name in livereq.FILES.items():
            try:
                (self.job_dir / name).unlink()
            except FileNotFoundError:
                continue
            except OSError as e:  # Windows: held open by a scanner; taken at the next step
                log.debug("%s could not be taken yet: %s", name, e)
                continue
            asked.add(what)
            log.info("%s now: asked for", what.capitalize())
        if "sample" in asked and not self._samples_on():
            asked.discard("sample")
            log.warning("Sample now: %s Nothing is rendered.", livereq.NO_PROMPTS)
        return asked

    def _asked_job(self, what: str, job) -> None:
        """A save or a sample round somebody asked for: a failure never ends the run (_side_job), and the global random
        streams (dropout draws from them) go on where they were, so the run trains the same with and without it."""
        import numpy as np

        cards = sorted({torch.device(d).index or 0 for d in (*self.devices, self.device)
                        if torch.device(d).type == "cuda"})
        py, np_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=cards):
                self._side_job(what, job)
        finally:
            random.setstate(py)
            np.random.set_state(np_state)

    def _periodic_save(self, injected, step: int) -> None:
        """A step checkpoint while training goes on. A failed one (a full disk, a drive that was away for a moment)
        costs that file, not the run: the next one is due soon and the final save still raises. SAVE_FAIL_LIMIT in a
        row end the run after all, since the output folder is not coming back and more steps would only be lost too."""
        def job():
            self.save_fails += 1
            self.save(injected, step)
            self.save_fails = 0

        if self.save_fails >= SAVE_FAIL_LIMIT - 1:
            job()  # (raises when it fails again)
            self._side_job_worked("save")
            return
        self._side_job(f"Saving at step {step}", job)
        if self.save_fails and getattr(self, "ft", None) is not None:
            self.ft_pending_save = True  # tried again at the end of the next cycle

    def _save_compile_cache(self) -> None:
        t0 = time.time()
        f = compiling.save_cache(self.compile_dirs, self.replicas[0][2])
        if f is not None:
            log.info("compile_cache: saved %s (%.1f MB, %.1fs)", f, f.stat().st_size / 2**20, time.time() - t0)

    def compile(self, model, fall_back: bool = False, shape_swaps: bool = False) -> bool:
        try:
            import triton  # noqa: F401
        except ImportError:
            log.warning("compile_model requested but triton is not installed; running without compile")
            return False
        try:
            compiling.prepare(fall_back, shape_swaps)  # raised recompile limits, dynamo warnings in train.log
            blocks = [b for b in self.arch.compile_blocks(model) if not getattr(b, "_rz_tapped", False)]
            swapped = 0
            sac = bool(getattr(model, "save_attention", False))
            for block in blocks:
                block._rz_compiled = True  # checkpointed() never puts an eager selective checkpoint around it
                if hasattr(block, "_rz_swap_index"):
                    # block swap's hooks (CUDA streams, events, weights swapped in and out) must run eagerly:
                    # block.compile() would trace them with the forward, so only the forward is compiled
                    block.forward = torch.compile(block.forward, backend="inductor", dynamic=True)
                    swapped += 1
                else:
                    # the block itself: kept blocks, samples and probes call it directly
                    block.compile(backend="inductor", dynamic=True)
                    if sac:  # checkpointed training calls: the selective checkpoint inside its own compiled region
                        ckpt.compile_save_attention(block)
            log.info("Compiled %d DiT blocks with torch.compile (first steps will be slow)%s", len(blocks),
                     f"; {swapped} swapped blocks: their forward only" if swapped else "")
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("torch.compile failed (%s); running without compile", e)
            return False

    def _merge_preflight(self, cfg) -> None:
        """merge_loras' checks (lora_merge.preflight: file headers only) once the family is known, before anything is
        cached or loaded: an error stops the run; a warning is logged and shown (status merge_notice); what the model
        will have merged into it is logged (status merged_loras)."""
        if not lora_merge.rows(cfg):
            return
        problems = lora_merge.preflight(cfg, self.arch)
        errors = [m for level, m in problems if level == "error"]
        if errors:
            raise ValueError("merge_loras: " + "; ".join(errors))
        notes = [m for level, m in problems if level == "warning"]
        for m in notes:
            lora_merge.warn_once(m)
        merged = lora_merge.describe(lora_merge.identity(cfg))
        log.info("Merged into the %s as it loads (before any quantization; in while training, sampling and probing, "
                 "never part of the saved LoRA, whose metadata names them): %s", self.arch.label, merged)
        self.status.update(merged_loras=merged)
        self._merge_notice(notes)

    def _merge_notice(self, notes: list[str]) -> None:
        """Show the merge's warnings on the Monitor (status merge_notice), one sentence each and none twice. What comes
        later goes first: those are the layers a file did not fit as a model loaded, worse than what its header alone
        told, and the Monitor shows one line until it is clicked."""
        if not notes:
            return
        old = str(self.status.data.get("merge_notice") or "")
        new = [n.rstrip(".") + "." for n in notes if n.rstrip(".") not in old]
        if new:
            self.status.update(merge_notice=" ".join(new + [old] * bool(old)))

    def _merge_loaded(self, model, what: str) -> None:
        """After the training model loads: refuse one loaded without the config's merge (lora_merge.require_merged),
        and show the merge's own warnings (layers a file does not fit, text-encoder entries) in the status."""
        lora_merge.require_merged(model, self.cfg, what)
        self._merge_ident = lora_merge.stamp(model)  # what was merged, as it loaded: every save and later load uses it
        self._merge_notice(lora_merge.notes(model))

    def _merged_ident(self) -> list[dict]:
        """The training model's merge (its stamp, taken as it loaded: a merged file moved or replaced while the run
        trains changes nothing saved); before the load, or for a model loaded without one, the files as they are now."""
        got = getattr(self, "_merge_ident", None)
        return got if got is not None else lora_merge.identity(self.cfg)

    def _merge_meta(self) -> dict:
        """lora_merge.metadata of the training model's merge (_merged_ident); {} when nothing is merged."""
        return lora_merge.metadata(self.cfg, self._merged_ident()) if lora_merge.rows(self.cfg) else {}

    def _merge_resume_check(self, cfg, saved, what: str) -> None:
        """A training state (resume_state) or fine-tune (finetune_resume) continues only on the same merge: the same
        files (by content), strengths and experts, in the same order (saved: what it recorded, None = nothing)."""
        if not lora_merge.rows(cfg) and not saved:
            return
        now = lora_merge.identity(cfg)
        if not lora_merge.same(saved or [], now):  # (resume_force does not apply: other base weights, not a risk)
            raise ValueError(f"This {what} was trained on a model with other LoRAs merged into it (merge_loras: "
                             f"{lora_merge.describe(saved or [])}; this run: {lora_merge.describe(now)}). Continue it "
                             "with the same merge_loras list (files, strengths, experts, order), or start a new run")

    def _read_resume_state(self, path):
        """The training state for the checks before the model loads, kept in _resume_state_cache without its big
        entries (the optimizer's state, the weight average, the alignment projectors): they would sit in RAM through
        the text caching and the model load, where a run needs the most. load_state reads the file again for them."""
        st = load_train_state(path)
        if isinstance(st, dict):
            st = {k: v for k, v in st.items() if k not in ("optimizer", "ema", "id_aligner", "id_align_opt")}
        self._resume_state_cache = (state_cache_key(path), st)
        return st

    def _saved_state(self, cfg) -> dict | None:
        """The training state this run resumes, without its big entries; None for a fresh run."""
        if not getattr(cfg, "resume_state", ""):
            return None
        cached = getattr(self, "_resume_state_cache", None)
        st = cached[1] if isinstance(cached, tuple) and len(cached) == 2 else self._read_resume_state(cfg.resume_state)
        return st if isinstance(st, dict) else None

    def _preflight_resume(self, cfg) -> None:
        """Before the model is loaded: read the training state safely and refuse one that is a different model,
        network, rank or target set, unless resume_force is on (those become warnings). A different transformer
        file or quantization only warns. The settings it holds are kept for the later checks (_read_resume_state)."""
        if getattr(cfg, "finetune", False) and getattr(cfg, "finetune_resume", "") \
                and Path(cfg.finetune_resume).is_file():  # (its header: the merge its deltas were trained on)
            self._merge_resume_check(cfg, lora_merge.recorded_in(cfg.finetune_resume), "fine-tune delta")
        if not getattr(cfg, "resume_state", ""):
            self._resume_state_cache = None
            return
        from .runplan import resume_identity

        st = self._read_resume_state(cfg.resume_state)
        self._merge_resume_check(cfg, st.get("merge_loras") if isinstance(st, dict) else None, "training state")
        saved = st.get("config") if isinstance(st, dict) else None
        refusals, warnings = resume_identity(saved if isinstance(saved, dict) else {}, cfg,
                                              pulled=read_pulled_marker(state_folder(cfg.resume_state)) is not None)
        if refusals:
            raise ValueError("This training state does not match this run: " + " ".join(refusals))
        if warnings:
            text = " ".join(warnings)
            log.warning("Resume: %s", text)
            self.status.update(resume_notice=text)

    def _check_resolved_resume(self, cfg) -> None:
        """Check the detected family and its resolved targets before loading or writing model files."""
        cached = getattr(self, "_resume_state_cache", None)
        if not cached:
            return
        from .runplan import resume_identity

        state = cached[1]
        saved = state.get("config") if isinstance(state, dict) else None
        if getattr(getattr(self, "arch", None), "expert_pair", False):  # each expert's base weights, files resolved
            from .runplan import expert_source_problems, expert_sources

            experts = state.get("experts") if isinstance(state, dict) else None
            problems = expert_source_problems((experts or {}).get("sources"), expert_sources(cfg, self.model_dir),
                                              self._trained_experts())
            if problems:  # (resume_force does not apply: a LoRA on other base weights is wrong, not risky)
                raise ValueError("This training state does not match this run's experts: " + "; ".join(problems))
        refusals, warnings = resume_identity(saved if isinstance(saved, dict) else {}, cfg, arch_only=True)
        if refusals:
            raise ValueError("This training state does not match this run: " + " ".join(refusals))
        if warnings:
            text = " ".join(warnings)
            log.warning("Resume: %s", text)
            self.status.update(resume_notice=text)

    def load_state(self, path, injected, optimizer, scheduler, gen, rng) -> int:
        state_dir = Path(path)
        if state_dir.is_file():
            state_dir = state_dir.parent
        if getattr(self, "arch", None) is not None:  # (Anima: a state of the 2.9B's 40 blocks)
            self.arch.check_lora_file(state_dir / "lora.safetensors", cfg=getattr(self, "cfg", None))
        kinds = {getattr(m, "kind", "") for m in (injected.values() if hasattr(injected, "values") else ())}
        if "psoft" in kinds:  # PSOFT: the native rotation and basis, no SVD
            n = psoft_mod.load_native(injected, state_dir / psoft_mod.NATIVE_FILE)
        elif "delora" in kinds:  # DeLoRA: its own file, not the LoRA's (which holds only the converted change)
            n = delora_mod.load_native(injected, state_dir / delora_mod.NATIVE_FILE)
        elif "hra" in kinds:
            n = hra_mod.load_native(injected, state_dir / hra_mod.NATIVE_FILE)
        else:
            n = lora_mod.load_lora_weights(injected, state_dir / "lora.safetensors")
        if n != len(injected):
            raise ValueError(f"State has {n} LoRA modules but the model has {len(injected)}; same rank, targets and "
                             "blocks (lora_targets / lora_blocks)?")
        if any(getattr(m, "nora", False) for m in (injected.values() if hasattr(injected, "values") else ())):
            nora_mod.load_native(injected, state_dir / nora_mod.NATIVE_FILE)  # (the raw A, over the file's Norm(A))
        if getattr(self, "dp", None) is not None:
            self.dp.sync_weights()  # Native PSOFT basis must reach replicas before their first forward.
        self._resume_state_cache = None  # (the checks before the load had what they need of it)
        st = load_train_state(state_dir)
        # the optimizer the state holds (an isolation run's AdamW, effective_optimizer; older states: the one named)
        saved_opt = str(st.get("effective_optimizer")
                        or (st.get("config") or {}).get("optimizer", "") or "").lower()
        removed = saved_opt if saved_opt in REMOVED_OPTIMIZERS else None
        saved_opt = REMOVED_OPTIMIZERS.get(saved_opt, saved_opt)  # automagic4 / keel / keel_fb: their replacements
        if removed:
            log.info("Training state was saved with %s, which RulZ AI Trainer no longer has: it loads into %s (the "
                     "adapted lr carries over as each vote pool's median, the second moments too; the sign history and "
                     "the sensitivity reference go)", removed, saved_opt)
        now_opt = effective_optimizer(self.cfg)[0]
        if saved_opt in AUTOMAGIC and effective_optimizer(self.cfg)[2]:
            log.warning("Training state was saved with %s before isolation runs trained with AdamW: its LoRA "
                        "weights carry on, AdamW and its schedule start fresh at step %d", saved_opt,
                        int(st["step"]))
            sched = scheduler.state_dict()
            sched["last_epoch"], sched["_step_count"] = int(st["step"]), int(st["step"]) + 1  # on the run's step
            st = {**st, "optimizer": optimizer.state_dict(), "scheduler": sched}
            saved_opt = now_opt  # (nothing of the old optimizer is loaded below)
            fresh_at = int(st["step"])
        else:
            fresh_at = None
        saved_groups = len(st["optimizer"].get("param_groups", []))
        if saved_groups and saved_groups != len(optimizer.param_groups):
            saved_cfg = st.get("config", {})
            raise ValueError(f"Training state was saved with lora_plus_ratio={saved_cfg.get('lora_plus_ratio', 0)} "
                             f"and automagic_groups={saved_cfg.get('automagic_groups', 'single')} ({saved_groups} "
                             f"param groups); set the same values to resume")
        if saved_opt and saved_opt != now_opt:
            if saved_opt in AUTOMAGIC and now_opt in AUTOMAGIC:
                from_a5, to_a5 = saved_opt in ON_A5, now_opt in ON_A5
                what = ("the adapted lr and the optimizer state carry over" if from_a5 == to_a5 else
                        "the adapted lr and the second moments carry over; the sign history starts fresh" if from_a5
                        else "the adapted lr carries over as each vote pool's median, the second moments too; the "
                             "recent moves start fresh")
                log.info("Training state was saved with %s; continuing with %s (%s)", saved_opt, self.cfg.optimizer, what)
            else:
                raise ValueError(f"Training state was saved with optimizer {saved_opt} but the config says "
                                 f"{self.cfg.optimizer}; set optimizer: {saved_opt} to resume it (only Automagic 3, "
                                 f"5 and Keel states convert into each other)")
        if lrtaper.due(self.cfg, int(st["step"])):  # resumed within the late taper: Min lr as it stood there, or the
            lrtaper.set_floor(self.cfg, optimizer, int(st["step"]))  # load would lift the rate back to it
        # the config's weight decay, Adam betas and epsilon, which the load replaces with the saved ones (not Prodigy's
        # betas: its averaged weights are worked out from the saved weights with the beta they were trained at)
        keys = ("weight_decay", "betas", "eps") if now_opt in ("adamw", "adamw8bit") else ("weight_decay",)
        fresh = [{k: g[k] for k in keys if k in g} for g in optimizer.param_groups]
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        if fresh_at is None:
            self._rescale_resumed_alpha_lr(optimizer, scheduler, st.get("config") or {})
            self._rescale_resumed_rate(optimizer, scheduler, st.get("config") or {})
            self._restore_config_decay(optimizer, fresh)
        if fresh_at is not None and getattr(scheduler, "lr_lambdas", None):  # the schedule's rate at that step
            for g, base, fn in zip(optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas):
                g["lr"] = base * fn(fresh_at)
        gen.set_state(st["torch_gen"])
        self._la_resume(st.get("lookahead_stage"), optimizer)  # (a state without it: stage 0, followed the probes)
        if getattr(self, "ts_strata", None) is not None:  # (a state saved without buckets: a fresh deck)
            self.ts_strata.load_state_dict(st.get("ts_strata"))
        rng.setstate(st["py_rng"])
        torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(st["cuda_rng"])
            except Exception:  # noqa: BLE001
                pass
        self.res_stage = int(st.get("res_stage", 0))
        self.resumed_ema = st.get("ema")  # None in states saved without an average (or by an older version)
        self.resumed_alignment = (st.get("id_aligner"), st.get("id_align_opt"), st.get("align_layer"),
                                  st.get("config") or {}) if st.get("id_aligner") is not None else None
        self.resumed_id_loss = st.get("id_loss")
        self.resumed_dp_counts = st.get("dp_counts")
        self.resumed_controller = st.get("controller")
        self.resumed_loss_watch = st.get("loss_watch")
        self.resumed_people = st.get("people_likeness")  # None in a single-check run's state (and older ones)
        self.resumed_clock = st.get("clock")  # None in states saved before clocks existed
        self._check_experts_state(st.get("experts"), int(st["step"]))
        return int(st["step"])

    def _clock_begin(self, step: int, start_step: int) -> None:
        """The training loop starts (at `step`): the run's clock, restored from the resume state (a state without one:
        a partial clock from the resumed step) or fresh. A race's clocks are made per configuration as each starts."""
        if self.race is not None:
            return
        if self.clock is None:  # (a fine-tune's window rotation never comes back here: one clock for the loop)
            clock = Clock.from_dict(self.resumed_clock) if self.resumed_clock is not None else None
            if clock is None and start_step > 0:
                clock = Clock(start_step, partial=True)
            self.clock = clock or Clock(start_step)
        self.clock.begin_session()

    def _clock_tick(self, step: int, step_seconds: float, loop_wall_seconds: float) -> None:
        """One optimizer step done: tick the clock of what trained it (a race: that configuration, by its own step)."""
        if self.race is not None:
            active = self.race.active
            clock = self.race_clocks.get(active.name) if active is not None else None
        else:
            clock = self.clock
        if clock is not None:
            clock.tick(step, step_seconds, loop_wall_seconds)

    def _clock_status(self) -> dict:
        """The clock fields of a status update: the run's `clock`; in a race `clock_racers` by configuration name and
        `clock_of`, the configuration that trains now (after the race: the one that trains on), and no `clock`."""
        if self.race is not None:
            active = self.race.active
            return {"clock": None, "clock_racers": {n: c.to_dict() for n, c in self.race_clocks.items()},
                    "clock_of": active.name if active is not None else None}
        return {"clock": self.clock.to_dict()} if self.clock is not None else {}

    def _rescale_resumed_alpha_lr(self, optimizer, scheduler, saved_config: dict) -> None:
        """A state saved with lr_alpha_scale's factor different from now (the toggle switched, or a state from before
        it: factor 1): loading it brought back the saved rates and weight decay, so move them to the current factor.
        The rates (and the schedule's base rates) go up by now / saved, the weight decay down by the same."""
        saved = _saved_alpha_cfg(saved_config)
        saved_f = alpha_lr_factor(saved) if saved is not None else 1.0
        now_f = alpha_lr_factor(self.cfg)
        if abs(now_f - saved_f) <= 1e-12 * max(now_f, saved_f):
            return
        r = now_f / saved_f
        for g in optimizer.param_groups:
            g["lr"] = g["lr"] * r
            if "initial_lr" in g:
                g["initial_lr"] = g["initial_lr"] * r
            if g.get("weight_decay"):
                g["weight_decay"] = g["weight_decay"] / r
        if getattr(scheduler, "base_lrs", None):
            scheduler.base_lrs = [b * r for b in scheduler.base_lrs]
        log.info("Training state was saved with Scale LR to alpha = rank at x%g, now x%g: its rates are scaled by "
                 "x%g and its weight decay by 1/%g", saved_f, now_f, r, r)

    def _rescale_resumed_rate(self, optimizer, scheduler, saved_config: dict) -> None:
        """A state saved at another learning_rate (hull_rho with Hull) than the config's: loading it brought back the
        saved rates, so every group's rate and the schedule's base rates move by now / saved, at the same point of the
        schedule and keeping what the run did to them (LoRA+ and adapter ratios, the likeness controller's factor).
        Automagic, Keel and Prodigy + Schedule-Free find their own rate: theirs stays. lr_alpha_scale's factor is
        _rescale_resumed_alpha_lr's."""
        name, now, _ = effective_optimizer(self.cfg)
        key = "learning_rate"
        if name == "hull":
            key, now = "hull_rho", self.cfg.hull_rho
        elif name in SELF_SETTING_RATE:
            return
        if not saved_config.get(key):  # (a state that does not say what it was saved at)
            return
        if name == "hull":
            saved = float(saved_config[key])
        else:
            old = _saved_alpha_cfg(saved_config)
            if old is None:
                return
            saved = effective_optimizer(old)[1]  # (isolation's AdamW may train at another rate than the field's)
        now = float(now)
        if saved <= 0 or now <= 0 or abs(now - saved) <= 1e-9 * max(now, saved):
            return
        r = now / saved
        for g in optimizer.param_groups:
            g["lr"] = g["lr"] * r
            if "initial_lr" in g:
                g["initial_lr"] = g["initial_lr"] * r
        if getattr(scheduler, "base_lrs", None):
            scheduler.base_lrs = [b * r for b in scheduler.base_lrs]
        log.info("Training state was saved with %s %g, the config says %g: the run goes on at %g", key, saved, now, now)

    def _restore_config_decay(self, optimizer, fresh: list[dict]) -> None:
        """Puts the config's weight decay, Adam betas and epsilon (`fresh`: each group's, as built) back after a load,
        which brought back the saved ones. Runs after _rescale_resumed_alpha_lr: the built weight decay already holds
        lr_alpha_scale's factor."""
        changed = {}
        for g, new in zip(optimizer.param_groups, fresh):
            for k, v in new.items():
                old = g.get(k)
                pair = (old, v) if k == "betas" else ([old or 0.0], [v or 0.0])
                if len(pair[0]) != len(pair[1]) or not all(
                        math.isclose(a, b, rel_tol=1e-9) for a, b in zip(*pair)):
                    changed.setdefault(k, (old, v))
                g[k] = v
        for k, (old, v) in changed.items():
            log.info("The config's %s changed since this training state was saved: %s, now %s",
                     {"betas": "Adam betas", "eps": "adam_eps"}.get(k, k), old, v)

    def _resume_controller(self) -> None:
        """A resumed run carries on with the likeness controller it had: its scale, best scores, patience, smoothing
        and what it was doing to the run. The best files in the job folder count too, so a state saved before them
        (or by an older version, which kept no controller) cannot replace them with a worse one."""
        ctrl, cfg = self.controller, self.cfg
        if self.resumed_controller:
            ctrl.load_resume_state(self.resumed_controller)
            if ctrl.id_loss_vetoed:
                self.id_loss = None
            if ctrl.face_bias:
                self._apply_face_bias(ctrl.face_bias)
            log.info("Likeness controller restored from the training state: %d probes, best %s at step %s", ctrl.n_probes,
                     ctrl.best, ctrl.best_step)
        else:
            log.warning("This training state has no likeness controller (an older version saved it): the likeness "
                        "scale, patience and smoothing start over")
        for kind in ("", "face", "body"):
            name = f"{cfg.job_name}{self._best_tag()}_best{'_' + kind if kind else ''}.safetensors"
            key = f"likeness_best_{kind}" if kind else "likeness_best"
            from . import ckptnames

            # (an expert pair's files carry the same scores; a pair whose files are from different saves counts as none)
            meta = ckptnames.checkpoint_metadata(self.job_dir / name, self._trained_experts()
                                                 if getattr(self, "pair", None) is not None else None)
            try:
                if meta is None:
                    raise OSError(name)
                ctrl.note_saved_best(float(meta[key]), int(meta["ss_steps"]), kind)
            except (OSError, KeyError, ValueError):  # no such file yet (or not one a probe wrote)
                continue
        pl = getattr(self, "person_likeness", None)
        if pl is not None:
            self._resume_people(pl)
            self.status.update(likeness=pl.state())
            return
        self.status.update(likeness=ctrl.state())

    def _resume_people(self, pl) -> None:
        """Per-person likeness on resume: each person's controller from the training state (a person it had nothing
        for starts fresh), and each person's best files in the job folder count too (<job>_best_<person>,
        _best_face_<person>, _best_body_<person>)."""
        cfg = self.cfg
        fresh = pl.load_resume_state(self.resumed_people)
        if fresh:
            log.warning("Per-person likeness: the training state has nothing for %s; %s likeness scale, smoothing and "
                        "best start over", ", ".join(fresh), "its" if len(fresh) == 1 else "their")
        for key, c in pl.controllers.items():
            for kind in ("", "face", "body"):
                name = f"{cfg.job_name}{self._best_tag()}_best{'_' + kind if kind else ''}_{key}.safetensors"
                meta_key = f"likeness_best_{kind}" if kind else "likeness_best"
                from . import ckptnames

                # (an expert pair's files carry the same scores; a pair whose files are from different saves: none)
                meta = ckptnames.checkpoint_metadata(self.job_dir / name, self._trained_experts()
                                                     if getattr(self, "pair", None) is not None else None)
                try:
                    if meta is None:
                        raise OSError(name)
                    c.note_saved_best(float(meta[meta_key]), int(meta["ss_steps"]), kind)
                except (OSError, KeyError, ValueError):
                    continue
        log.info("Per-person likeness restored from the training state: %s", ", ".join(
            f"{k} best {c.best if c.best is None else round(c.best, 1)} at step {c.best_step}"
            for k, c in pl.controllers.items()))

    # ------------------------------------------------------------ sampling
    def _lora_names(self, model, blocks) -> list[str]:
        if self.race_union_names is not None:  # a race: wrappers over every configuration's modules
            return list(self.race_union_names)
        return self._filter_experts(
            self.arch.lora_module_names(model, self.cfg.lora_targets, blocks, self.cfg.train_text_embedder))

    # ------------------------------------------------------------ Wan 2.2 A14B's expert pair (wan22/pair.py)
    def _n_blocks(self, model) -> int:
        """The blocks lora_blocks counts: the model's own, or each expert's for an expert pair (Arch.n_blocks)."""
        if getattr(self, "pair", None) is not None and model is self.pair:
            return len(model.high.blocks)
        return len(model.layers)

    def _trained_experts(self) -> tuple[str, ...]:
        experts = str(getattr(self.cfg, "wan_experts", "both") or "both")
        return ("high", "low") if experts == "both" else (experts,)

    def _filter_experts(self, names: list[str]) -> list[str]:
        """An expert pair's LoRA module names of the experts wan_experts trains (the family's lookup gives both)."""
        if getattr(self, "pair", None) is None:
            return names
        from .wan22.pair import expert_of_name

        keep = set(self._trained_experts())
        return [n for n in names if expert_of_name(n) in keep]

    # the noise-level settings Wan 2.2 A14B's draw leaves out (wan22.pair.expert_sigmas: uniform inside the expert's range)
    PAIR_IGNORED_SIGMA_KEYS = ("timestep_sampling", "timestep_shift", "sigma_min", "sigma_max", "resolution_shift",
                               "logit_mean", "logit_std", "sigmoid_scale", "content_power", "logsnr_mean",
                               "logsnr_std", "clean_share", "likeness_curriculum")

    def _log_pair_sigmas(self, cfg) -> None:
        """One line at the start: how an expert pair draws its noise levels, and which settings that move them on the
        other families were set here and are ignored."""
        defaults = {f.name: f.default for f in dataclasses.fields(TrainConfig)
                    if f.default is not dataclasses.MISSING}
        changed = [f"{k} {getattr(cfg, k)!r}" for k in self.PAIR_IGNORED_SIGMA_KEYS
                   if k in defaults and hasattr(cfg, k) and getattr(cfg, k) != defaults[k]]
        b = self.pair.boundary
        log.info("Wan 2.2 A14B noise levels: uniform inside the training expert's range (high [%g, 1], low [0, %g)), "
                 "on the 1000-step grid%s", b, b,
                 f"; set here and ignored for Wan 2.2 A14B: {', '.join(changed)}" if changed else
                 "; timestep_sampling, timestep_shift, sigma_min / sigma_max, resolution_shift and the curriculum "
                 "shift do not apply")

    def _expert_at(self, step: int) -> str:
        """The expert that trains optimizer step `step` (0-based): wan22.pair.expert_at."""
        from .wan22.pair import expert_at

        return expert_at(step, getattr(self.cfg, "wan_experts", "both"), getattr(self.cfg, "expert_switch_every", 10))

    def _experts_note(self, cfg) -> str:
        experts = str(getattr(cfg, "wan_experts", "both") or "both")
        if experts == "both":
            return (f"both experts train, a LoRA each, {int(getattr(cfg, 'expert_switch_every', 10))} optimizer steps "
                    "each in turn (high first)")
        return f"the {experts}-noise expert trains alone"

    def _idle_names(self) -> list[str]:
        """The LoRA modules of the expert that does not train this step (left out of weight noise)."""
        if self.pair is None or self.pair.active is None:
            return []
        from .wan22.pair import expert_of_name

        return [n for n in self.injected if expert_of_name(n) != self.pair.active]

    def _enter_expert(self, step: int) -> None:
        """At an optimizer step's start: the expert of this step on the GPU (a swap at a stretch's start only)."""
        want = self._expert_at(step)
        if self.pair.active == want:
            return
        t0 = time.time()
        before = self.pair.active
        self.pair.set_active(want)
        log.info("Expert pair: step %d trains the %s-noise expert%s (%.1fs)", step + 1, want,
                 f" (the {before}-noise one to RAM)" if before else "", time.time() - t0)
        self.status.update(expert=want)

    def _lora_init_meta(self, cfg=None) -> dict:
        """rulztrainer_lora_init for a file of an EVA or NoRA run (eva.metadata, nora.metadata); nothing for a default
        run's."""
        meta = ((eva.metadata(cfg or self.cfg, getattr(self, "eva_result", None)) or nora_mod.metadata(cfg or self.cfg))
                if getattr(self, "ft", None) is None else None)
        return {"rulztrainer_lora_init": json.dumps(meta)} if meta else {}

    # ------------------------------------------------------------ lora_init: nora, nora_init (nora.py)

    def _nora_start(self, cfg, injected) -> None:
        """After the usual random start, before the optimizer and any compile: nora turns the flag on in every model
        copy's layers (on a resume_state too: its raw A is loaded later); nora_init's own step came before
        (_nora_init_start). No random number is drawn. A race's rows carry their own (race.swap_in, _race_setup)."""
        if self.ft is not None or cfg.soup_files or cfg.noise_files:
            return
        cfgs = [v for _, v, _ in self.race_rows] if self.race_rows is not None else [cfg]
        for init in sorted({str(c.lora_init) for c in cfgs if nora_mod.wants_nora(c) or nora_mod.wants_nora_init(c)}):
            log.warning(nora_mod.LR_WARNING, init)
        if getattr(self, "pair", None) is not None and any(nora_mod.wants_nora(c) for c in cfgs):
            # (model_arch auto: validate could not know the family)
            raise ValueError("lora_init: nora does not work on the Wan 2.2 A14B expert pair yet: set lora_init to "
                             "nora_init or default")
        if self.race_rows is not None:
            return
        if nora_mod.wants_nora(cfg):
            for _, inj, _ in self.replicas:
                for m in inj.values():
                    m.nora = True

    def _nora_init_start(self, cfg, injected) -> None:
        """lora_init: nora_init: lora_down normalised once, right after its random start. A resume_from file is loaded
        after this, so a layer the file does not cover starts normalised too; a resume_state brings every layer."""
        if (self.ft is not None or cfg.soup_files or cfg.noise_files or self.race_rows is not None or cfg.resume_state
                or not nora_mod.wants_nora_init(cfg)):
            return
        with torch.no_grad():
            for m in injected.values():
                m.lora_down.weight.copy_(nora_mod.normalize(m.lora_down.weight))

    # ------------------------------------------------------------ lora_init: eva (eva.py)

    def _eva_start(self, cfg, items, injected, model) -> None:
        """The EVA start: a pass over the data reads each LoRA layer's inputs, and the layers start from their top
        principal directions (eva.py). Once, after the adapter, block swap, model split and activation offload are in
        place and before the optimizer and any compile. It leaves the run's batches, noise and random streams as they
        would be without it. A race runs one pass for its EVA rows (their lora_down is set in _race_setup)."""
        rows = [(n, v) for n, v, _ in self.race_rows if eva.wants_eva(v)] if self.race_rows is not None else None
        if self.ft is not None or cfg.soup_files or cfg.noise_files:
            return
        if rows is None and not eva.wants_eva(cfg):
            return
        if rows is not None and not rows:
            return
        refuse_without_velocity(self.arch, "lora_init: eva")
        if self.pair is not None:
            raise ValueError("lora_init: eva does not work on the Wan 2.2 A14B expert pair yet: set lora_init to default")
        if rows is None and (cfg.resume_from or cfg.resume_state):
            if cfg.resume_state:  # the state's LoRA has its own ranks: the layers take them before the optimizer is built
                path = state_folder(cfg.resume_state) / "lora.safetensors"
                resized = lora_mod.fit_ranks_to_file(injected, path)
                log.info("lora_init eva: %d layers take the ranks of %s", resized, path)
            log.info("lora_init eva: resuming, so the start pass is skipped (the LoRA's own weights carry on)")
            return
        self.status.update(stage="EVA start (reading the data)")
        if rows is None:
            wrappers, ranks, rho = injected, None, float(cfg.eva_rho)
            batches, tau = int(cfg.eva_batches), float(cfg.eva_tau)
        else:  # the union of the EVA rows' layers, each wanting the most directions any row takes there
            ranks = {}
            for (name, vcfg, _), (_, names) in zip(self.race_rows, self.race_layouts):
                if eva.wants_eva(vcfg):
                    for nm in names:
                        ranks[nm] = max(ranks.get(nm, 0), int(vcfg.lora_rank))
            wrappers = {nm: injected[nm] for nm in ranks if nm in injected}
            rho = 1.0
            batches = max(int(v.eva_batches) for _, v in rows)
            tau = max(float(v.eva_tau) for _, v in rows)
        pool = list(items)
        if not pool:
            raise ValueError("lora_init: eva has no training pictures to read")
        devs = [d for d in self.devices if str(d).startswith("cuda")]
        cuda = [torch.device(d).index or 0 for d in devs]
        audio_seed = placeholder_seed(model)  # MiniMax H3's placeholder noise counter: the pass must not move it
        run = self._eva_batches(cfg, pool, model)
        try:
            with torch.random.fork_rng(devices=cuda):
                res = eva.collect(wrappers, run, rho=rho, tau=tau, max_batches=batches, seed=cfg.seed + eva.EVA_SEED_OFFSET,
                                  devices=self.devices, ranks=ranks)
        finally:
            if audio_seed is not None and hasattr(model, "audio_noise_seed"):
                model.audio_noise_seed = audio_seed
        if rows is None:
            stats = eva.apply_eva(res, injected, cfg.eva_whiten)
            eva.log_result(res, stats, cfg.eva_whiten)
            res.components.clear()  # copied into the adapters: the directions would hold device memory all run
            res.singular.clear()
        else:
            eva.log_result(res, {}, False, applied=False)
            seen = {}
            for nm, t in list(res.components.items()):  # parked on the CPU: the rows copy from there
                res.components[nm] = seen.setdefault(id(t), t.detach().to("cpu"))
            seen = {}
            for nm, t in list(res.singular.items()):
                res.singular[nm] = seen.setdefault(id(t), t.detach().to("cpu"))
            self.eva_race = res
        self.eva_result = res
        self.status.update(eva=eva.summary(res))

    def _eva_batches(self, cfg, pool, model):
        """run(i): batch i of the start pass, forwarded once with no gradient. Its batches, noise levels and noise come
        from generators of its own (seeded cfg.seed + eva.EVA_SEED_OFFSET), a fresh timestep deck and its own batcher over
        the subject's pictures, so the run's batch order, sigmas, noise and RNG streams are untouched."""
        sides = cfg.training_sides()
        if cfg.resolution_step_up:
            pool = items_for_side(pool, sides[0])
        seed = cfg.seed + eva.EVA_SEED_OFFSET
        it = iter(BucketBatcher(pool, cfg.batch_size, seed))
        rng, gen = random.Random(seed), torch.Generator("cpu").manual_seed(seed)
        strata = TimestepStrata(self.ts_strata.n) if getattr(self, "ts_strata", None) is not None else None
        dev = self.devices[0]

        def run(i: int) -> bool:
            batch = next(it)
            loaded = load_batch(batch, cfg, rng)
            latents, embeds, mask, _ = loaded
            refs = loaded.ref_latents
            if getattr(loaded, "condition", None) is not None:  # an image-to-video family: its first-frame condition
                refs = loaded.condition
            sigma, _ = draw_sigmas(cfg, latents.shape[0], gen, self.ts_logit_shift, sigma_tokens(self.arch, latents),
                                   self.arch, None, strata)
            noise = torch.randn(latents.shape, generator=gen)
            audio = getattr(loaded, "audio", None)
            if audio is not None and not audio_trains(cfg):  # (as in the step: no sound at weight 0)
                audio = None
            if audio is None and getattr(loaded, "audio_only", False):
                return True  # a recording with no sound to train adds nothing: skipped (the video side is zeros)
            audio_noise = torch.randn(audio.shape, generator=gen) if audio is not None else None
            latents, noise = latents.to(dev, torch.float32), noise.to(dev)
            embeds, mask, sigma = embeds.to(dev), mask.to(dev), sigma.to(dev)
            s = sigma.view(-1, *([1] * (latents.ndim - 1)))
            noisy_in = ((1 - s) * latents + s * noise).to(torch.bfloat16)
            refs = refs.to(dev, noisy_in.dtype) if refs is not None else None
            audio_in = None
            if audio is not None and audio_trains(cfg):
                audio_in, _ = noise_audio(self.arch, sigma, audio.to(dev, torch.float32), audio_noise.to(dev))
            with torch.no_grad(), self._still_mask(self.replicas[0][1], batch, sound=audio_in is not None):
                self._forward(model, noisy_in, sigma * 1000.0, embeds, mask, refs,
                              edit_batch=any(x.ref is not None for x in batch), audio=audio_in)
            return True

        return run

    def _save_adapter(self, injected, path, metadata: dict, dtype) -> list[Path]:
        """save_lora, once per file: an expert pair writes each trained expert's adapter, its names as one expert's
        (ComfyUI's and the Lightning LoRA's: diffusion_model.blocks.N...), into <stem>_high_noise / _low_noise with
        its expert and the boundary in the metadata. Returns the files written."""
        metadata = {**metadata, **self._lora_init_meta(), **self._merge_meta()}  # (merge_loras: named)
        if self.pair is None:
            lora_mod.save_lora(self.arch.lora_file_view(injected), path, metadata=metadata, dtype=dtype,
                               fmt=self.arch.lora_format)
            return [Path(path)]
        import uuid

        from . import ckptnames
        from .wan22.pair import split_adapter

        parts = split_adapter(injected)
        # one save, one stamp on every file: a pair whose files carry different stamps is not one checkpoint
        # (ckptnames.pair_problem). Every file is written under a temporary name first and takes its own name only
        # once all of them are written: a crash or error part-way leaves the previous pair whole
        stamp = {ckptnames.PAIR_ID_KEY: uuid.uuid4().hex, ckptnames.PAIR_STEP_KEY: str(metadata.get("ss_steps", ""))}
        out = []
        with contextlib.ExitStack() as stack:
            for expert in self._trained_experts():
                file = ckptnames.expert_file(path, expert)
                tmp = stack.enter_context(atomic.writing(file))
                lora_mod.save_lora(parts[expert], tmp, dtype=dtype, fmt=self.arch.lora_format,
                                   metadata={**metadata, **stamp, "rz_expert": f"{expert}_noise",
                                             "rz_boundary": f"{self.pair.boundary:g}",
                                             "rz_experts": ",".join(self._trained_experts())})
                out.append(file)
        return out

    START_IMAGES = 3  # I2V samples without sample_start_images: the first frames of the first 3 training clips

    def _setup_start_images(self, cfg, items) -> None:
        """An image-to-video family's sample start pictures: sample_start_images (one per sample prompt, by index,
        repeated when there are fewer), else the first frames of the first START_IMAGES training clips (or, without
        clips, the first training pictures). Probes start from the first one. Nothing for the other families."""
        self.start_images = []
        if not getattr(self.arch, "i2v", False):
            return
        given = [str(p) for p in (getattr(cfg, "sample_start_images", None) or [])]
        missing = [p for p in given if not Path(p).is_file()]
        if missing:
            raise ValueError(f"sample_start_images: {', '.join(missing[:3])} not found")
        if given:
            self.start_images = given
            how = "sample_start_images"
        else:
            # (a sound recording is no start picture: it has no picture to open)
            own = [it for it in items if not getattr(it, "reg", False) and not getattr(it, "audio_only", False)]
            pick = [it for it in own if it.frames > 1] or [it for it in own if it.frames <= 1]
            seen = []
            for it in pick:
                if str(it.image) not in seen:
                    seen.append(str(it.image))
            self.start_images = seen[: self.START_IMAGES]
            how = "the first frames of the first training clips" if any(it.frames > 1 for it in own) else \
                "the first training pictures"
        if not self.start_images and (self._samples_on() or cfg.probe_every > 0):
            raise ValueError(f"{self.arch.label} renders samples and probes from a start picture: set "
                             "sample_start_images, or train on pictures or clips")
        if self.start_images:
            log.info("%s start pictures for samples (%s; probes use the first): %s", self.arch.label, how,
                     ", ".join(Path(p).name for p in self.start_images))

    def _setup_keyframe_images(self, cfg) -> None:
        """MiniMax H3's sample clips on a first (and last) frame: sample_start_images / sample_end_images, one per
        sample prompt by index (repeated when there are fewer). Nothing when sample_start_images is empty (text-only
        clips, as before), for stills, probes, the Ref2VA base and every other family (config.validate_h3_keyframes
        warns about pictures it leaves out)."""
        self.keyframe_starts, self.keyframe_ends = [], []
        if not getattr(self.arch, "keyframe_samples", False) or not cfg.h3_keyframes_on():
            return  # (left-over pictures on stills or the Ref2VA base: config.validate warned, the run is as before)
        starts = [str(p) for p in cfg.sample_start_images]
        ends = [str(p) for p in (getattr(cfg, "sample_end_images", None) or [])]
        missing = [p for p in starts + ends if not Path(p).is_file()]
        if missing:
            raise ValueError(f"sample_start_images / sample_end_images: {', '.join(missing[:3])} not found")
        self.keyframe_starts, self.keyframe_ends = starts, ends
        log.info("%s sample clips start on %s%s (first / last frame rows; the prompt is encoded as text only, without "
                 "the pictures; probes stay text-only)", self.arch.label,
                 ", ".join(Path(p).name for p in starts),
                 f" and end on {', '.join(Path(p).name for p in ends)}" if ends else "")

    def _keyframe_render_kwargs(self, slot, job) -> dict:
        """A MiniMax H3 sample clip's keyframes for the sampler: [(pixel frame, latent)], the first frame at 0 and
        the last at -1 (the clip's last frame), encoded at the render's size; {} for every other render."""
        if not (getattr(self.arch, "keyframe_samples", False) and job.frames > 1 and job.start_image):
            return {}
        cache = self.__dict__.setdefault("_keyframe_latents", {})
        out = []
        for idx, path in ((0, job.start_image), (-1, job.end_image)):
            if not path:
                continue
            key = (path, job.width, job.height, Path(path).stat().st_mtime_ns)
            if key not in cache:
                cache[key] = self.arch.encode_keyframe(slot.vae, path, job.width, job.height)
            out.append((idx, cache[key]))
        return {"keyframes": out}

    def _setup_reference_images(self, cfg) -> list[tuple]:
        """MiniMax H3's Ref2VA sample clips on reference pictures: sample_reference_images, one entry per sample prompt
        by index (an empty or missing entry: that prompt renders text-only; entries are never repeated). The pictures
        are read once, here, sized for the sample (h3/reference.snapshot): the text encoder's vision tower and, through
        the cache file, the VAE at render time see these pixels, whatever happens to the files during the run. Sets
        reference_jobs (prompt index -> {"refs", "keys", "sizes", "path"}) and returns [(the prompt as rendered,
        [(path, file key, picture), ...], cache path), ...] for the text caching. Nothing when the setting is empty or
        left out (stills, the FL2VA base, another family: config.validate warned), or when no samples render."""
        from .h3 import reference

        self.reference_jobs, self._reference_snapshot = {}, {}
        if (not getattr(self.arch, "reference_samples", False) or not cfg.h3_references_on()
                or not self._samples_on()):
            return []
        lists = cfg.h3_reference_lists()
        picked = {i: lists[i] for i in range(min(len(lists), len(cfg.sample_prompts))) if lists[i]}
        missing = sorted({p for refs in picked.values() for p in refs if not Path(p).is_file()})
        if missing:
            raise ValueError(f"sample_reference_images: {', '.join(missing[:3])} not found")
        if any(lists[len(cfg.sample_prompts):]):
            log.warning("sample_reference_images has %d entries for %d sample prompts: the extra entries are ignored",
                        len(lists), len(cfg.sample_prompts))
        snap = reference.snapshot([p for refs in picked.values() for p in refs], cfg.sample_width, cfg.sample_height)
        out = []
        for i, refs in picked.items():
            prompt = render_prompt(self, SP.prompt_text(cfg.sample_prompts[i]), "sample")
            keys = [snap[p][0] for p in refs]
            path = reference.reference_cache_path(cfg, prompt, keys, cfg.sample_width, cfg.sample_height)
            self.reference_jobs[i] = {"refs": list(refs), "keys": keys, "path": path,
                                      "sizes": [tuple(snap[p][1].size) for p in refs]}
            out.append((prompt, [(p, snap[p][0], snap[p][1]) for p in refs], path))
        self._reference_snapshot = snap
        log.info("%s Ref2VA sample clips on reference pictures: %s (each read by the text encoder's vision tower as "
                 "<Picture 1> / <Picture 2> and packed as reference rows, as read now; probes stay text-only)",
                 self.arch.label, "; ".join(f"prompt {i + 1}: {', '.join(Path(p).name for p in job['refs'])}"
                                            for i, job in self.reference_jobs.items()))
        return out

    def _reference_job_fields(self, cfg, i: int, prompt: str, frames: int) -> dict:
        """A sample RenderJob's Ref2VA fields: its pictures, their sizes and the cache file of the features read with
        them, as frozen at start-up ({} otherwise)."""
        job = (getattr(self, "reference_jobs", None) or {}).get(i)
        if not job or frames <= 1:
            return {}
        return {"ref_images": tuple(job["refs"]), "ref_sizes": tuple(job["sizes"]), "text_path": job["path"]}

    def _reference_render_kwargs(self, slot, job) -> dict:
        """A Ref2VA sample clip's reference latents (the start-up pixels kept in its cache file, each encoded once) and
        its text row tags, for the sampler; {} for every other render. A picture file changed since start-up is said
        once in the log: these samples keep using the pictures as they were."""
        if not (getattr(self.arch, "reference_samples", False) and job.frames > 1 and job.ref_images
                and job.text_path is not None):
            return {}
        import json

        from safetensors import safe_open
        from safetensors.torch import load_file

        from .h3 import reference

        data = load_file(str(job.text_path))
        with safe_open(str(job.text_path), "pt") as h:
            keys = json.loads((h.metadata() or {}).get("file_keys", "[]"))
        warned = self.__dict__.setdefault("_reference_changed", set())
        for path, key in zip(job.ref_images, keys):
            if path not in warned and reference.file_changed(path, key):
                warned.add(path)
                log.info("Reference picture %s changed (or went) since the run started: the samples keep the picture "
                         "as it was then (restart the run to use the new one)", path)
        cache = self.__dict__.setdefault("_reference_latents", {})
        refs = []
        for j in range(len(job.ref_images)):
            ck = (str(job.text_path), j)
            if ck not in cache:
                cache[ck] = self.arch.encode_reference(slot.vae, data[f"pixels_{j}"])
            refs.append(cache[ck])
        return {"refs": refs, "pos_tags": data["tags"]}

    def _start_condition(self, vae, path: str, frames: int, width: int, height: int) -> torch.Tensor:
        """I2V's [1, 20, T, h, w] condition of a start picture (a video: its first frame), fitted to the render's size
        as a training picture is ([1, 20, h, w] for a still). Encoded once per picture file, size and VAE placement: the
        last START_CONDITIONS are kept on the CPU, and every call gets a copy of its own."""
        frames, key = max(1, int(frames)), None
        try:
            stat, weight = Path(path).stat(), next(vae.parameters())
            key = (str(path), stat.st_mtime_ns, stat.st_size, frames, int(width), int(height), str(weight.device),
                   weight.dtype)
        except (OSError, AttributeError, StopIteration):  # a file that is gone fails below; a stand-in VAE keeps nothing
            pass
        kept = self.__dict__.setdefault("_start_conditions", {})
        with _START_LOCK:
            found = kept.get(key)
        if found is not None:
            return found[0].to(found[1], copy=True)
        cond = self._encode_start(vae, path, frames, width, height)
        # (a file written in the last moments may be written again within the same tick of the clock, at the same size)
        if key is not None and time.time_ns() - key[1] > START_SETTLED_NS:
            with _START_LOCK:
                kept[key] = (cond.detach().to("cpu", copy=True), cond.device)
                while len(kept) > START_CONDITIONS:
                    del kept[next(iter(kept))]
        return cond

    def _encode_start(self, vae, path: str, frames: int, width: int, height: int) -> torch.Tensor:
        """_start_condition's picture read, fitted and encoded."""
        from .config import VIDEO_EXTS
        from .dataset import load_image_fit

        if Path(path).suffix.lower() in VIDEO_EXTS:
            from PIL import ImageOps

            from . import clips

            img = ImageOps.fit(clips.first_frame(path), (width, height), method=Image.Resampling.LANCZOS,
                               centering=(0.5, 0.5))
        else:
            img = load_image_fit(Path(path), width, height)
        import numpy as np

        pixels = torch.from_numpy(np.asarray(img.convert("RGB")).copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        cond = self.arch.condition_latent(vae, pixels.unsqueeze(0), frames, height, width)
        return cond[:, :, 0] if frames <= 1 else cond

    def _pair_render_kwargs(self, slot, job) -> dict:
        """An expert pair's extra sampler arguments: the Lightning pair's schedule (4 steps, shift 5; CFG 1) when it is
        attached, and an I2V render's first-frame condition."""
        out = {}
        if getattr(slot.model, "turbo_lora_attached", False) and hasattr(self.arch, "lightning_sigmas"):
            out["sigmas"] = self.arch.lightning_sigmas()
        if getattr(self.arch, "i2v", False):
            start = job.start_image or (self.start_images[0] if self.start_images else "")
            if not start:
                raise ValueError(f"{self.arch.label}: no start picture for {job.label}")
            out["condition"] = self._start_condition(slot.vae, start, job.frames, job.width, job.height)
        return out

    def _note_saved(self, files) -> None:
        """A saved LoRA (a path, or _save_adapter's list of an expert pair's files) into the status's saved list."""
        for f in files if isinstance(files, (list, tuple)) else [files]:
            if str(f) not in self.status.data["saved"]:
                self.status.data["saved"].append(str(f))

    @staticmethod
    def _shown_files(files) -> str:
        return ", ".join(str(f) for f in files) if isinstance(files, (list, tuple)) else str(files)

    def _experts_state(self, step: int) -> dict | None:
        """What a training state records of an expert pair: which experts train, how often they switch, and where in
        its stretch step `step` (the next one to run) falls. The expert of a step follows from the step itself
        (expert_at), so this is for the resume's check, not to set anything. None for every other family."""
        if getattr(self, "pair", None) is None:
            return None
        from .wan22.pair import stretch_position

        cfg = self.cfg
        experts, every = str(getattr(cfg, "wan_experts", "both")), int(getattr(cfg, "expert_switch_every", 10))
        from .runplan import expert_sources

        return {"wan_experts": experts, "expert_switch_every": every, "boundary": self.pair.boundary,
                "sources": expert_sources(cfg, getattr(self, "model_dir", None)),
                **stretch_position(step, experts, every)}

    def _check_experts_state(self, saved: dict | None, step: int) -> None:
        """A resumed expert pair: the state's experts and switch period must be this run's (resume_identity refuses
        it before the model loads; checked again here, against the state itself)."""
        if getattr(self, "pair", None) is None:
            return
        now = self._experts_state(step)
        if not saved:
            raise ValueError("This training state holds no expert pair: it was not saved by a Wan 2.2 A14B run")
        for key in ("wan_experts", "expert_switch_every"):
            if key == "expert_switch_every" and now["wan_experts"] != "both":
                continue
            if saved.get(key) != now[key]:
                raise ValueError(f"This training state was saved with {key} {saved.get(key)}, this run has {now[key]}: "
                                 "set the same to resume it")
        log.info("Expert pair resumed at step %d: the %s-noise expert, %d step(s) into its stretch", step,
                 now["expert"], now["in_stretch"])

    def _merge_resume_from_note(self, path) -> None:
        """resume_from: a LoRA trained on a model with other LoRAs merged into it (its rulztrainer_merged_loras) than
        this run merges is a warning (it continues, on other base weights)."""
        files = [Path(path)] if Path(path).is_file() else sorted(Path(path).parent.glob(Path(path).stem + "*.safetensors"))
        if not files:
            return
        saved = lora_merge.recorded_in(files[0])
        now = self._merged_ident()
        if saved is not None and not lora_merge.same(saved, now):
            text = (f"resume_from {files[0].name} was trained with merge_loras {lora_merge.describe(saved)}; this run "
                    f"merges {lora_merge.describe(now)}: it continues on other base weights")
            log.warning("%s", text)
            old = self.status.data.get("resume_notice") or ""
            self.status.update(resume_notice=(old + " " + text).strip())

    def _load_resume_lora(self, injected, path) -> int:
        """resume_from: a LoRA file into the adapter (an expert pair: each expert's file into its own modules)."""
        self._merge_resume_from_note(path)
        if any(m.kind in lora_mod.CONVERTED_KINDS for m in injected.values()):
            raise ValueError(f"resume_from {Path(str(path)).name}: a {self.cfg.network_type} run cannot continue from a "
                             "LoRA file, which holds only the converted change, not the layers' own parameters. Use "
                             "resume_state with a state_<step> folder (it holds adapter_native.safetensors)")
        if self.pair is None:
            self.arch.check_lora_file(path, cfg=self.cfg)  # (Anima: not a LoRA of the 2.9B's 40 blocks, none on the adapter)
            if eva.wants_eva(self.cfg):  # an EVA LoRA has a rank per layer: the layers take the file's before it loads
                resized = lora_mod.fit_ranks_to_file(injected, path)
                if resized:
                    log.info("lora_init eva: %d layers take the ranks of %s", resized, Path(str(path)).name)
            n = lora_mod.load_lora_weights(injected, path)
            self._check_resume_cover(injected, path, n)
            return n
        from . import ckptnames
        from .wan22.pair import split_adapter

        parts = split_adapter(injected)
        stem, _ = ckptnames.split_expert(Path(path).name[: -len(ckptnames.SUFFIX)])
        base = Path(path).with_name(stem + ckptnames.SUFFIX)
        loaded = 0
        files = [ckptnames.expert_file(base, e) for e in parts]
        missing = [f.name for f in files if not f.is_file()]
        if missing:
            raise ValueError(f"resume_from: {', '.join(missing)} is not there (an expert pair resumes from both "
                             "experts' files, <name>_high_noise / _low_noise.safetensors, for the experts it trains)")
        problem = ckptnames.pair_problem(files)
        if problem:
            raise ValueError(f"resume_from: {base.name}'s expert files are not one checkpoint: {problem}. Resume from "
                             "a pair saved together (a step checkpoint), or from a training state")
        for e, sub in parts.items():
            file = ckptnames.expert_file(base, e)
            n = lora_mod.load_lora_weights(sub, file)
            if n == 0:
                raise ValueError(f"resume_from: {file.name} matches none of the {e}-noise expert's LoRA modules")
            loaded += n
        return loaded

    @staticmethod
    def _check_resume_cover(injected, path, loaded: int) -> None:
        """resume_from: a file that matches none of the run's LoRA modules is refused (a LoRA of another model, or
        another network type: the run trained from zero before, saying only "Resumed 0 LoRA modules"); one that
        covers part of the run's modules, or holds modules the run does not make, is said in the log with how
        many."""
        name = Path(str(path)).name
        if loaded == 0:
            raise ValueError(f"resume_from: {name} matches none of this run's {len(injected)} LoRA modules (a LoRA "
                             "for another model, or of another network type?)")
        live = sum(1 for m in injected.values() if getattr(m, "trainable", True))
        held = len(lora_mod.file_module_names(path))
        if held > loaded:
            log.warning("resume_from: %d of the %d LoRA modules in %s match no layer of this run and are left out "
                        "(this run's lora_targets / lora_blocks are narrower than the file's)", held - loaded, held,
                        name)
        if live > loaded:
            log.warning("resume_from: %d of this run's %d LoRA modules are not in %s and train from zero (this run's "
                        "lora_targets / lora_blocks are wider than the file's)", live - loaded, live, name)

    # ------------------------------------------------------------ selective checkpointing

    def _nvfp4_cache_on(self) -> bool:
        """nvfp4_backward_cache, unless the model moves its weights off the GPU between uses (a Wan 2.2 expert pair
        parks one expert in RAM; the kept copies would stay on the GPU). block_swap is refused in the config."""
        cfg = self.cfg
        if not cfg.nvfp4_backward_cache:
            return False
        rows = cfg.race_configs if cfg.race else []
        if cfg.nvfp4_backward != "fp4" and not any(isinstance(r, dict) and str(r.get("nvfp4_backward")) == "fp4"
                                                   for r in rows):
            log.info("nvfp4_backward_cache is set but nothing trains with nvfp4_backward fp4: nothing kept")
            return False
        if getattr(self, "pair", None) is not None:
            log.warning("nvfp4_backward_cache is off for this run: a Wan 2.2 expert pair moves its experts' weights "
                        "between RAM and the GPU, and the kept copies would stay on the GPU")
            return False
        return True

    def _build_nvfp4_backward_caches(self, blocks) -> None:
        """nvfp4_backward_cache: every layer's requantized W^T, built now so the memory measured next (kept blocks,
        verification) already holds it instead of the run growing by it in its first backward. Only layers in blocks a
        backward runs through (blocks: the trained blocks, as _setup_checkpointing gets them). status.json's
        nvfp4_backward_cache says whether copies were really kept, so the run's measured memory holds them (the memory
        record reads it): False when the option is on but nothing was built."""
        if self.cfg.nvfp4_backward_cache:
            self.status.update(nvfp4_backward_cache=False)
        if not any(getattr(m, "nvfp4_backward_cache", False) for r in self.replicas for m in r[0].modules()):
            return
        layers = total = 0
        try:
            for m, _, _ in self.replicas:
                layers_of = getattr(m, "layers", None)
                trained = ckpt.trained_block_indices(len(layers_of), blocks) if layers_of is not None else None
                n, b = Q.build_nvfp4_backward_caches(m, trained)
                layers, total = layers + n, total + b
        except torch.OutOfMemoryError:
            self._drop_nvfp4_backward_caches("building them")
            return
        if layers:
            self.status.update(nvfp4_backward_cache=True)
            log.info("nvfp4_backward_cache: kept W^T of %d nvfp4 layers for the fp4 backward (%.2f GB of GPU memory)",
                     layers, total / 2 ** 30)
        else:
            for m, _, _ in self.replicas:
                Q.drop_nvfp4_backward_caches(m)  # no lazy copies later either: they would not be in the measurement
            log.info("nvfp4_backward_cache: no layer takes the fp4 backward here (it needs FP4 tensor cores and "
                     "triton); nothing kept")

    def _drop_nvfp4_backward_caches(self, when: str) -> bool:
        """Out of GPU memory: let the kept W^T copies go (nvfp4_backward_cache off for the rest of the run). False when
        none were kept."""
        if not any(getattr(m, "nvfp4_backward_cache", False) for r in self.replicas for m in r[0].modules()):
            return False
        for m, _, _ in self.replicas:
            Q.drop_nvfp4_backward_caches(m)
        # (status.json's nvfp4_backward_cache stays as it was: the memory measured so far held the copies)
        free_cuda()
        log.warning("nvfp4_backward_cache: out of GPU memory %s; the kept W^T copies are let go and the run goes on "
                    "without them (W^T is requantized every backward)", when)
        return True

    def _setup_loss_tools(self, cfg) -> None:
        """The frozen models a family's loss runs on every training device (Arch.loss_tools): Ostris MGIT's image
        tokenizer and SigLIP 2, when the run (or any configuration of a race) has the feature loss on."""
        self.loss_tools = {}
        rows = [r[1] for r in self.race_rows] if self.race_rows is not None else [cfg]
        want = next((c for c in rows if self.arch.wants_features(c)), None)
        if want is None:
            return
        self.status.update(stage="loading the feature loss")
        for _, _, dev in self.replicas:
            dev = norm_device(dev)
            if dev not in self.loss_tools:
                self.loss_tools[dev] = self.arch.loss_tools(want, self.model_dir, dev)
        log.info("Feature loss: the decoded pictures are compared on %s", ", ".join(self.loss_tools))

    def _setup_checkpointing(self, items, blocks) -> None:
        """Pick the blocks that keep their activations (see rulztrainer.checkpointing)."""
        cfg = self.cfg
        self._build_nvfp4_backward_caches(blocks)  # first: the memory measured below must already hold them
        if getattr(self, "pair", None) is not None:  # an expert pair: every block checkpointed (no layers to measure)
            self.kept = {}
            return
        n_blocks = len(self.replicas[0][0].layers)
        candidates = ckpt.trained_block_indices(n_blocks, blocks)
        if self.block_swap is not None:  # swapped blocks must stay checkpointed (or their weights stay on the GPU)
            swapped = set(self.block_swap.indices)
            candidates = [c for c in candidates if c not in swapped]
        self.kept = {}
        if not self.arch.supports_kept_blocks:  # SDXL: diffusers' checkpointing is all or nothing; no measuring run
            return
        if not cfg.gradient_checkpointing or cfg.checkpoint_keep_blocks == 0 or not candidates:
            return
        if cfg.checkpoint_keep_blocks > 0:
            keep = ckpt.kept_indices(candidates, cfg.checkpoint_keep_blocks)
            for m, _, _ in self.replicas:
                self.kept[id(m)] = keep
                ckpt.set_kept_blocks(m, keep)
            log.info("Checkpointing: %d of %d blocks keep their activations (checkpoint_keep_blocks)", len(keep),
                     n_blocks)
            return
        if not torch.cuda.is_available() or not all(str(d).startswith("cuda") for d in self.devices):
            return
        self.status.update(stage="measuring activation memory")
        self._park_body_models()  # (the step-0 probe may have scored with them; no training step has them on the GPU)
        try:
            # (the regularisation pictures too: the largest bucket may be one of theirs)
            self._calibrate_checkpointing(list(items) + list(getattr(self, "reg_items", None) or []), candidates,
                                          n_blocks)
        except Exception as e:  # noqa: BLE001  (an OOM while measuring included: then nothing is kept)
            log.warning("Checkpointing calibration failed (%s: %s); every block is checkpointed",
                        type(e).__name__, str(e)[:200])
            for m, _, _ in self.replicas:
                ckpt.set_kept_blocks(m, [])
            self.kept = {}
            if isinstance(e, torch.OutOfMemoryError):  # the kept W^T copies go too: the step did not fit with them
                self._drop_nvfp4_backward_caches("while measuring the kept blocks")
        finally:
            for _, inj, _ in self.replicas:
                for p in lora_mod.lora_parameters(inj):
                    p.grad = None
            free_cuda()

    def _calibrate_checkpointing(self, items, candidates: list[int], n_blocks: int) -> None:
        """Measure one forward+backward on the largest bucket with every block checkpointed, then with a few blocks
        kept per GPU, and keep as many of the last trained blocks as the free memory allows."""
        cfg = self.cfg
        rng, gen = random.Random(0), torch.Generator("cpu").manual_seed(0)  # the run's own streams stay untouched
        big = max(items, key=lambda it: it.model_tokens)  # (a video clip counts every latent frame)
        # the worst case: the most image tokens with the longest caption (the blocks see text and image tokens)
        big = dataclasses.replace(big, text_path=_longest_text_path(items, self.arch.pad_embeds))
        loaded = load_batch([big] * cfg.batch_size, dataclasses.replace(cfg, caption_dropout=0.0), rng)
        latents, embeds, mask, _ = loaded
        refs = loaded.ref_latents
        if getattr(loaded, "condition", None) is not None and self.loss_tools:
            refs = loaded.condition  # (the features the loss reads, as in the step)
        noise = self.arch.draw_noise(latents, gen)
        sigma = torch.full((latents.shape[0],), self.arch.calibration_sigma(cfg))
        tokens = big.model_tokens + mask.shape[1]
        figures: dict = {}  # per GPU, for status.json (checkpoint_memory)

        for m, inj, dev in self.replicas:
            dev = norm_device(dev)
            assignment = [norm_device(d) for d in getattr(m, "split_assignment", None) or [dev] * n_blocks]
            devices = list(dict.fromkeys(assignment))
            per_dev = {d: [i for i in candidates if assignment[i] == d] for d in devices}

            def step_once() -> None:
                noisy, _ = self.arch.corrupt(latents, noise, sigma)
                noisy = noisy.to(dev)
                rrefs = refs.to(dev, noisy.dtype) if refs is not None else None
                pred = self._forward(m, noisy, sigma.to(dev) * 1000.0, embeds.to(dev), mask.to(dev), rrefs,
                                     edit_batch=big.ref is not None).float()
                self.arch.calibration_loss(cfg, m, pred, noisy, latents, refs=rrefs,
                                           tools=self.loss_tools.get(dev)).backward()
                del pred

            def clear_grads() -> None:
                """Every gradient of this model copy (a fine-tune's own weights too), as a real step starts without."""
                for p in list(m.parameters()) + list(lora_mod.lora_parameters(inj)):
                    p.grad = None

            def keep_counts(n_kept) -> None:
                """Keep the last n_kept candidate blocks of every GPU (n_kept: one number, or one per GPU)."""
                per = n_kept if isinstance(n_kept, dict) else dict.fromkeys(devices, n_kept)
                ckpt.set_kept_blocks(m, [i for d, c in per_dev.items() for i in ckpt.kept_indices(c, per.get(d, 0))])

            def measure(n_kept) -> dict[str, tuple[int, int]]:
                """Keep the last n_kept candidate blocks of every GPU (n_kept: one number, or a dict GPU -> number);
                (peak reserved, peak allocated) per GPU."""
                keep_counts(n_kept)
                free_cuda()  # an empty cache, so the reserved peak shows this pattern's fragmentation too
                for d in devices:
                    torch.cuda.synchronize(d)
                    torch.cuda.reset_peak_memory_stats(d)
                step_once()
                for d in devices:
                    torch.cuda.synchronize(d)
                clear_grads()
                return {d: (torch.cuda.max_memory_reserved(d), torch.cuda.max_memory_allocated(d)) for d in devices}

            def verify_round(counts: dict, searching: list) -> dict[str, bool]:
                """Two forward+backward passes back to back at these per-GPU counts (no emptied cache between them, so
                the side-stream copies of activation_offload show their timing). Per searching GPU: passed or not
                (verify_outcomes). An out-of-memory error is caught here, not by the caller's catch-all."""
                keep_counts(counts)
                for d in devices:
                    torch.cuda.synchronize(d)
                free_cuda()
                caps = {}  # what the budget counted on: our own cache plus what is free, never above the card
                for d in devices:
                    free, total = torch.cuda.mem_get_info(d)
                    caps[d] = min(free + torch.cuda.memory_reserved(d), total)
                    torch.cuda.reset_peak_memory_stats(d)
                counters0 = {d: torch.cuda.memory_stats(d) for d in devices}
                oom = False
                try:
                    step_once()
                    clear_grads()  # a real step starts without gradients
                    step_once()
                except torch.OutOfMemoryError:
                    oom = True
                for d in devices:  # (activation_offload's side-stream copies may still run after an error)
                    torch.cuda.synchronize(d)
                if oom and self.block_swap is not None:
                    self.block_swap.reset()  # prefetched copies of the aborted step are stale
                after = {d: torch.cuda.memory_stats(d) for d in devices}
                stats = {d: (torch.cuda.max_memory_reserved(d),
                             after[d].get("num_alloc_retries", 0) - counters0[d].get("num_alloc_retries", 0), caps[d],
                             after[d].get("num_ooms", 0) - counters0[d].get("num_ooms", 0)) for d in devices}
                clear_grads()  # after the except block, so its traceback no longer holds the failed step's tensors
                free_cuda()
                return ckpt.verify_outcomes(searching, stats, oom, identity_loss=self.id_loss is not None,
                                            thinning=thinning.share(getattr(cfg, "background_kept", "all")) is not None)

            if self.compiled:
                measure(0)  # compile first: the peaks below are then the compiled blocks' own, not compilation's
                if getattr(m, "save_attention", False):
                    # checkpoint_save_attention: measure(0) only compiled the checkpointed graph (_rz_sac_call); a
                    # kept block runs the block's own compiled graph, which would otherwise compile inside measure(1)
                    measure(1)
            one, three = measure(1), measure(3)
            predicted, per_gpu = {}, {}  # per GPU: the predicted count, and the figures it came from
            for d in devices:
                n = len(per_dev[d])
                if not n:
                    continue
                kept_three = min(3, n)
                # per extra block: the allocated slope (clean); peak: reserved (includes fragmentation)
                per_block = ((three[d][1] - one[d][1]) / (kept_three - 1)) if kept_three > 1 else 0.0
                peak_one = one[d][0]
                free, total = torch.cuda.mem_get_info(d)
                budget = min(free + torch.cuda.memory_reserved(d), total) - ckpt.memory_margin(
                    total, identity_loss=self.id_loss is not None,
                    thinning=thinning.share(getattr(cfg, "background_kept", "all")) is not None)
                predicted[d] = ckpt.choose_kept_blocks(n, peak_one, per_block, budget)
                per_gpu[d] = (n, peak_one, per_block, budget, total)
            # Above the measured counts the prediction is an extrapolation, and activation_offload makes the slope
            # read too low (its copies are still in flight): run the prediction for real and step it down if needed.
            final = dict(predicted)
            if any(k > ckpt.MEASURED_KEPT for k in predicted.values()):
                known = {d: min(ckpt.MEASURED_KEPT, v[0]) for d, v in per_gpu.items()}
                final = ckpt.verify_kept_counts(predicted, known, verify_round)
                for d in devices:  # a failed round's peak must not become the run's peak (status.json peak_mem)
                    torch.cuda.reset_peak_memory_stats(d)
            keep, notes = [], []
            for d, (n, peak_one, per_block, budget, total) in per_gpu.items():
                k = final[d]
                keep += ckpt.kept_indices(per_dev[d], k)
                peak_k = peak_one + max(0, k - 1) * per_block
                self._note_calibration(figures, d, k, n, peak_one, per_block, budget, total, one[d][1])
                # (measured.py reads the figures by their wording: the verified note goes after the closing bracket)
                verified = f" verified: {predicted[d]} -> {k}" if k != predicted[d] else ""
                notes.append(f"{d}: {k} of {n} ({per_block / ckpt.GB:.2f} GB per extra block, peak "
                             f"{peak_k / ckpt.GB:.1f} of {total / ckpt.GB:.0f} GB, budget {budget / ckpt.GB:.1f})"
                             + verified)
            self.kept[id(m)] = sorted(keep)
            ckpt.set_kept_blocks(m, keep)
            log.info("Checkpointing: %d of %d blocks keep their activations, measured at %d tokens (%s)", len(keep),
                     n_blocks, tokens, "; ".join(notes))

    def _note_calibration(self, figures: dict, device, kept: int, candidates: int, peak_one: float, per_block: float,
                          budget: float, total: float, alloc_one: float | None = None) -> None:
        """One GPU's calibration figures into status.json (checkpoint_memory): what a step took with one block kept,
        before the spare memory went to kept blocks. The wizard's block swap plan is made from them once the run has
        finished (measured.py). Never fails the calibration."""
        try:
            from . import measured

            figures[str(device)] = measured.calibration(kept, candidates, peak_one, per_block, budget, total,
                                                        alloc_one)
            self.status.update(checkpoint_memory=dict(figures))
        except Exception as e:  # noqa: BLE001
            log.debug("Calibration figures not kept: %s", e)

    def _log_act_offload(self, step: int, due: bool) -> None:
        """What activation_offload sent to RAM in this step and the RAM it holds for it: when due, and whenever a step
        needed more RAM than those before it."""
        sent = sum(o.take_bytes() for o in self.act_offload)
        held = tuple(sum(n) for n in zip(*(o.ram_bytes() for o in self.act_offload)))
        if not due and held == self.act_ram:
            return
        self.act_ram = held
        log.info("Activation offload: %.2f GB of block inputs sent to RAM in step %d"
                 " (%.2f GB of RAM page-locked for them%s)", sent / 1e9, step, held[0] / 1e9,
                 f", {held[1] / 1e9:.2f} GB of ordinary RAM" if held[1] else "")

    def _alloc_retries(self) -> dict[str, int]:
        """cudaMalloc retries per training GPU so far: the allocator ran out, freed its cache and tried again (slow)."""
        return {d: torch.cuda.memory_stats(d).get("num_alloc_retries", 0) for d in self.devices
                if str(d).startswith("cuda")}

    def _ease_memory_pressure(self, before: dict[str, int]) -> None:
        """A step with allocator retries is slower than recomputing a block: give one kept block back on every GPU
        that retried (the earliest kept one there), until the steps run without retries."""
        after = self._alloc_retries()
        hit = {norm_device(d) for d, n in after.items() if n > before.get(d, 0)}
        if not hit:
            return
        for m, _, rep_dev in self.replicas:
            keep = self.kept.get(id(m), [])
            assignment = [norm_device(d) for d in getattr(m, "split_assignment", None) or []]
            home = norm_device(rep_dev)  # data parallel: a replica's blocks are all on its own GPU
            for d in hit:
                on_d = [i for i in keep if (assignment[i] if assignment else home) == d]
                if on_d:
                    keep.remove(on_d[0])
            self.kept[id(m)] = keep
            ckpt.set_kept_blocks(m, keep)
        log.info("Checkpointing: memory allocator retries on %s; now %s", ", ".join(sorted(hit)),
                 ", ".join(f"{len(v)} kept" for v in self.kept.values()))

    # ------------------------------------------------------------ configuration race (see race.py)
    def _race_prep_config(self, cfg):
        """The race's configurations, and the config the dataset is prepared with: flips, crops, region maps, face
        analysis and the identity loss whenever any configuration needs them."""
        rows = race_mod.variant_configs(cfg)
        self.race_rows = rows
        crops = {(r[1].crop_augment or "none").lower() for r in rows}
        crop = "face+bust" if "face+bust" in crops else ("face" if "face" in crops else "none")
        prep = dataclasses.replace(cfg, flip_augment=any(r[1].flip_augment for r in rows), crop_augment=crop,
                                   region_weights=any(r[1].region_weights for r in rows),
                                   race_prep_regions=any(r[1].wants_regions() for r in rows),
                                   attn_localize=any(r[1].attn_localize for r in rows),
                                   id_align=any(r[1].id_align for r in rows),
                                   body_align=any(r[1].body_align for r in rows),
                                   selftrain=any(r[1].selftrain for r in rows),
                                   id_loss_weight=max(r[1].id_loss_weight for r in rows),
                                   # sound recordings are scanned when any row trains sound: a row at 0 meets their
                                   # batches as a zero contribution (work_batch, race_parallel)
                                   audio_loss_weight=max(float(r[1].audio_loss_weight) for r in rows),
                                   likeness_curriculum=any(r[1].likeness_curriculum for r in rows),
                                   # (Ostris MGIT: the picture features are cached when any row's loss reads them)
                                   mgit_feature_weight=max(float(r[1].mgit_feature_weight) for r in rows))
        self.race_parallel = bool(cfg.race_parallel)
        if self.race_parallel:
            log.info("Race in parallel: one configuration per GPU at the same time; a lone one left over trains over "
                     "every GPU when that is faster, else on the first (no torch.compile, no identity loss)")
        est = race_mod.estimate_steps(len(rows), cfg.race_warmup_probes, cfg.probe_every, cfg.steps,
                                      cfg.race_drop_lowest and not cfg.race_follow)
        if cfg.race_follow:
            log.info("Relay race: %d configurations, a probe every %d steps; after each round everyone continues from "
                     "the round's winner (its LoRA, optimizer state, weight average and likeness history) with its "
                     "own settings, seed, image order and noise. %d training steps in all (%.0fx one %d-step run); "
                     "the last round's winner is the run's LoRA", len(rows), cfg.probe_every, est["total"],
                     est["ratio"], cfg.steps)
            if cfg.race_pick:
                log.info("Relay race: you pick the leader after each round on the Monitor (%s; then the highest score "
                         "leads)", f"waiting up to {cfg.race_pick_minutes:g} minutes" if cfg.race_pick_minutes > 0
                         else "waiting until you pick")
        elif cfg.race_drop_lowest:
            log.info("Configuration race: %d configurations, %d warm-up probe round(s), a probe every %d steps: %d "
                     "rounds and %d probes, about %d training steps in all (%.1fx one %d-step run)", len(rows),
                     cfg.race_warmup_probes, cfg.probe_every, est["rounds"], est["probes"], est["total"], est["ratio"],
                     cfg.steps)
        else:
            log.info("Configuration race without dropping the lowest: %d configurations, a probe every %d steps; each "
                     "trains up to %d steps of its own, at most %d training steps in all (%.1fx one run)", len(rows),
                     cfg.probe_every, cfg.steps, est["total"], est["ratio"])
        if cfg.race_patience_drop and not cfg.race_follow:
            log.info("Race: a configuration leaves after %d probes of its own without improvement; the winner is the "
                     "highest smoothed score any configuration reached", cfg.race_patience)
            if cfg.race_patience_rising:
                log.info("Race: one out of patience stays while its smoothed score is still rising from its last "
                         "probe")
        for name, _, over in rows:
            log.info("  %s: %s", name, race_mod.format_overrides(over) or "the run's own settings")
        return prep

    def _race_lora_layout(self, model) -> list[int] | None:
        """Every configuration's LoRA modules; the trainer's wrappers cover their union. Returns the union of their
        blocks (None = all)."""
        n = len(model.layers)
        layouts = []
        for name, vcfg, _ in self.race_rows:
            unknown = [t for t in vcfg.lora_targets if t not in self.arch.target_groups]
            if unknown:
                log.warning("Race configuration %s: LoRA targets %s do not exist for %s and are ignored", name,
                            unknown, self.arch.label)
            b = lora_mod.parse_blocks(vcfg.lora_blocks, n)
            names = self.arch.lora_module_names(model, vcfg.lora_targets, b, vcfg.train_text_embedder)
            if not names:
                raise ValueError(f"Race configuration {name}: no LoRA modules selected (check its targets / blocks)")
            layouts.append((b, names))
        order = {name: i for i, (name, _) in enumerate(model.named_modules())}
        self.race_union_names = sorted({nm for _, ns in layouts for nm in ns}, key=order.get)
        self.race_layouts = layouts
        return None if any(b is None for b, _ in layouts) else sorted({i for b, _ in layouts for i in b})

    def _race_setup(self, wrappers: dict, items) -> None:
        """Build the race's configurations (LoRA weights on the CPU, own controller and items) and start the first."""
        from .likeness import LikenessController

        if self.controller is None:
            raise ValueError("The configuration race needs working likeness probes (face/body references and their "
                             "scoring packages); the probe controller could not be created")
        base = self.race_base
        variants = []
        for i, ((name, vcfg, over), (_, names)) in enumerate(zip(self.race_rows, self.race_layouts)):
            v = race_mod.Variant(i, name, vcfg, over, names)
            v.init_lora(wrappers, vcfg.seed)  # the run's seed unless the row sets its own
            if nora_mod.wants_nora_init(vcfg):  # lora_down: the row's own random start, normalised once
                for parts in v.weights.values():
                    parts["lora_down"] = nora_mod.normalize(parts["lora_down"])
            if eva.wants_eva(vcfg) and getattr(self, "eva_race", None) is not None:  # lora_down: the data's directions
                started = eva.init_variant(v, self.eva_race, bool(vcfg.eva_whiten))
                log.info("Race configuration %s: lora_init eva, %d of %d layers start from the data's directions "
                         "(the rest keep the default start)", name, started, len(names))
            v.state["items"] = race_mod.variant_items(items, vcfg, self.race_region_dirs.get(name))
            v.state["controller"] = LikenessController(vcfg, **self._controller_ceilings())
            n_w = v.n_weights
            log.info("Race configuration %s: %d modules, %.2fM weights (%s), %d dataset items",
                     name, len(names), n_w / 1e6, v.label, len(v.state["items"]))
            variants.append(v)
        est = race_mod.estimate_steps(len(variants), base.race_warmup_probes, base.probe_every, base.steps,
                                      base.race_drop_lowest and not base.race_follow)
        sched = race_mod.RaceSchedule([v.name for v in variants], base.race_warmup_probes, base.race_drop_lowest,
                                      base.race_patience if base.race_patience_drop else 0, base.steps,
                                      follow=base.race_follow, rising=base.race_patience_rising,
                                      confidence=base.race_drop_confidence, max_close=base.race_max_close_rounds,
                                      drift=base.race_drop_drift, drift_probes=base.race_drop_drift_probes,
                                      pick=base.race_pick, margin=base.race_drop_margin)
        if sched.drop_lowest:
            log.info("Race: %s", race_mod.noise_note(sched.margin))
        if sched.drift > 0:
            log.info("Race: a configuration whose probes leave their prompts' frame (prompt check drift at or over "
                     "%.0f%%) for %d of its own probes in a row is dropped; the last one never is",
                     100 * sched.drift, sched.drift_probes)
        self.race = race_mod.RaceRun(variants, sched, wrappers, base, est)
        self._race_sweep_plan(items)
        if self.race_parallel:  # every configuration trains on its own parameters (race_parallel.py)
            self.race.active = variants[0]
        else:
            self._race_activate(variants[0])
        self._race_report()

    def _race_activate(self, v) -> None:
        """Swap configuration v in: its LoRA, settings and per-run state (built on its first turn)."""
        race_mod.swap_in(v, self.race.wrappers)
        if self.dp is not None:
            self.dp.sync_weights()  # replicas follow the wrappers' shapes, scale and on/off
        self.cfg = v.cfg
        race_mod.configure_backward(v.cfg, [m for m, _, _ in self.replicas])
        st = v.state
        if not v.started:
            self._race_start_variant(v)
        else:
            race_mod.onload_optimizer(st["optimizer"], v.offloaded)
            v.offloaded = []
            race_mod.move_average(st["ema"], to_cpu=False)
        self.ema, self.loss_watch, self.controller = st["ema"], st["loss_watch"], st["controller"]
        self.batcher, self.batch_iter = st["batcher"], st["batch_iter"]
        self.curriculum_w, self.ts_logit_shift = st["curriculum_w"], st["ts_logit_shift"]
        self.ts_strata = st["ts_strata"]
        self.all_items, self.injected = st["items"], st["injected"]
        self.sweep = st.get("sweep")  # this configuration's own region sweep (None: off)
        self.id_aligner, self.id_align_opt = st.get("id_aligner"), st.get("id_align_opt")
        for vals in self.align_values.values():  # the log reports this configuration's values only
            vals.clear()
        il = self.race_id_loss
        self.id_loss = il if il is not None and v.cfg.id_loss_weight > 0 and not st.get("id_vetoed") else None
        if self.id_loss is not None:  # the shared identity loss with this configuration's settings and counters
            il.sigma_max, il.every = float(v.cfg.id_loss_sigma_max), max(1, int(v.cfg.id_loss_every))
            il.margin, il.min_cells = max(0, int(v.cfg.id_loss_margin_cells)), max(1, int(v.cfg.id_loss_min_face_cells))
            il.random_ref = v.cfg.id_loss_random_ref
            il.rng = st.setdefault("id_rng", random.Random(v.cfg.seed))
            il.n_eligible = st.get("id_n_eligible", 0)
        if self.compiled:  # new guards (rank, scale, on/off): let dynamo compile this configuration's graphs
            self.dp_quiet_steps = 0
            self.sample_graphs = set()
        self.race.active = v
        self.status.update(race=self._race_status())

    def _race_start_variant(self, v) -> None:
        """A configuration's first turn: its optimizer, schedule, weight average, image queue and loss watch."""
        cfg, st = v.cfg, v.state
        st["injected"] = v.master if self.race_parallel else {name: self.race.wrappers[name] for name in v.names}
        st["params"] = list(lora_mod.lora_parameters(st["injected"]))
        st["optimizer"], st["scheduler"] = self._make_optimizer(cfg, st["injected"])
        st["ema"] = self._make_ema(cfg, st["injected"], allow_cpu=False)
        if hasattr(st["optimizer"], "bind_ema"):
            st["optimizer"].bind_ema(st["ema"])
        st["rng"], st["gen"] = random.Random(cfg.seed), torch.Generator("cpu").manual_seed(cfg.seed)
        st["step"], st["losses"], st["grad_norms"], st["id_losses"] = 0, [], [], []
        self.race_clocks.setdefault(v.name, Clock(0, shared=bool(self.race_parallel)))  # (on the trainer: _race_drop clears v.state)
        st["ts_strata"] = make_strata(cfg)
        st["curriculum_w"], st["ts_logit_shift"] = None, 0.0
        self.all_items, self.curriculum_w, self.ts_logit_shift, self.loss_watch = st["items"], None, 0.0, None
        # its own image queue, seeded like every other configuration's (self.batcher is still the configuration
        # before it: its regularisation pass is not this one's to go on with)
        self._enter_stage(0, 0, initial=True, carry_reg=False)
        st["batcher"], st["batch_iter"] = self.batcher, self.batch_iter
        st["loss_watch"] = self._make_loss_watch(st["items"], st["optimizer"])
        st["true_per_image_lr"] = (st["loss_watch"] is not None and cfg.per_image_lr and cfg.batch_size == 1
                                   and cfg.gradient_accumulation == 1 and len(self.replicas) == 1)
        st["id_w"] = idloss_weight(cfg.id_loss_weight)
        st["id_aligner"], st["id_align_opt"] = self._make_id_aligner(cfg)
        self.id_aligner, self.id_align_opt = st["id_aligner"], st["id_align_opt"]
        self._race_make_sweep(v)  # (its own region sweep, when they are on: measured from its own step 0)
        v.started = True

    def _race_park(self, v) -> None:
        """Park the configuration that trained: its weights, optimizer state and weight average go to the CPU."""
        st = v.state
        st.update(curriculum_w=self.curriculum_w, ts_logit_shift=self.ts_logit_shift, batcher=self.batcher,
                  batch_iter=self.batch_iter, loss_watch=self.loss_watch)
        if self.id_loss is not None:
            st["id_n_eligible"] = self.id_loss.n_eligible
        race_mod.swap_out(v, self.race.wrappers)
        v.offloaded = race_mod.offload_optimizer(st["optimizer"])
        race_mod.move_average(st["ema"], to_cpu=True)

    def _race_after_probe(self):
        """After the training configuration's probe: record its smoothed combined score, drop the lowest when the
        round is complete, and switch to the configuration whose turn it is. Returns that configuration."""
        rr = self.race
        cur = rr.active
        rounds = len(rr.schedule.history)
        self._race_record(cur, self.controller)
        if rr.schedule.awaiting is not None:  # race_pick: the round is over; you pick who everyone continues from
            log.info("Race round %s", race_mod.describe_round(rr.schedule.history[-1], rr.schedule))
            self._race_wait_pick()
        if len(rr.schedule.history) > rounds:
            log.info("Race round %s", race_mod.describe_round(rr.schedule.history[-1], rr.schedule))
        for i in rr.schedule.just_dropped:
            self._race_drop(rr.variants[i])
        nxt = rr.variants[rr.schedule.current]
        relay = rr.schedule.follow and len(rr.schedule.history) > rounds and not rr.schedule.done
        if nxt is not cur:
            if cur.alive:
                self._race_park(cur)
            if relay:
                self._race_follow(rr.variants[rr.schedule.leader])
            self._race_activate(nxt)
            free_cuda()
        if rr.schedule.done:
            self._race_finish()
        self._race_report()
        return nxt

    def _race_wait_pick(self, poll: float = 2.0) -> None:
        """A relay race with race_pick, at the end of a round (everyone probed, nobody continuing from anyone yet):
        wait for the Monitor's pick (RACE_PICK in the job folder: the racer's name), at most race_pick_minutes (0 =
        until you pick). No pick in time, or a stop, leaves the lead to the highest score."""
        rr = self.race
        sched = rr.schedule
        minutes = float(getattr(rr.base_cfg, "race_pick_minutes", 0) or 0)
        deadline = time.time() + 60 * minutes if minutes > 0 else None
        request = self.job_dir / "RACE_PICK"
        suggested = sched.names[sched.awaiting]
        log.info("Relay race: round %d is over; pick the racer everyone continues from on the Monitor (%s scored "
                 "highest; %s)", sched.history[-1]["round"], suggested,
                 f"it leads if you do not pick within {minutes:g} minutes" if deadline else "waiting until you pick")
        self._race_report()
        self.status.update(stage="waiting for your relay pick",  # (no steps now: what is asked would come after one)
                           requests=dict.fromkeys(livereq.FILES, livereq.PICK_FIRST))
        idx, how = None, "waited"
        while True:
            if request.exists():
                try:
                    name = request.read_text(encoding="utf-8").strip().splitlines()[-1].strip()
                    request.unlink()
                except (OSError, IndexError):
                    name = ""
                if name in sched.names and sched.names.index(name) in sched.alive:
                    idx, how = sched.names.index(name), "you"
                    break
                log.warning("Relay race: cannot continue from %r (not a racer still in the race)", name)
            if self.stop_file.exists():
                how = "stopped"
                break
            if deadline is not None and time.time() >= deadline:
                break
            time.sleep(poll)
        sched.choose(idx, how)
        self.status.update(stage="training")
        self._offer_requests()

    def _race_follow(self, win) -> None:
        """A relay race's round is over (everyone parked): every other configuration continues from the winner."""
        self.sampled_moment = None  # other weights at the same step: the final samples render again (_final_samples)
        for v in self.race.variants:
            if v is not win and v.alive and v.started:
                for note in race_mod.follow_leader(win, v):
                    log.warning("Relay race: %s", note)
        log.info("Relay race: everyone continues from %s's LoRA (step %s)", win.name, win.state.get("step"))

    def _race_keeps_best(self, kind: str, score) -> bool:
        """A relay race shares one lineage, so its best checkpoints are shared too: a configuration's new best of its
        own is saved only when it beats the best saved by any of them (kind: "" combined, "face", "body")."""
        rr = self.race
        if rr is None or not rr.schedule.follow or not self._race_running() or score is None:
            return True
        prev = rr.best_saved.get(kind)
        if prev is not None and score <= prev:
            return False
        rr.best_saved[kind] = score
        return True

    def _race_record(self, v, controller) -> None:
        """Record a configuration's probe in the schedule: its smoothed score, its best and its probes since the best."""
        c = controller
        self.race.schedule.record(v.idx, c.combined_ema if c is not None else None,
                                  c.last_step if c is not None else v.state.get("step"),
                                  best=c.best if c is not None else None, best_step=c.best_step if c is not None else None,
                                  since_improve=c.since_improve if c is not None else None,
                                  seeds=getattr(c, "last_seeds", None), drift=getattr(c, "last_drift", None))

    def _race_decide(self) -> None:
        """At the end of a race that keeps every configuration's chance (patience drops, or no lowest drops): the
        winner is the highest best score any configuration reached. Its best checkpoint becomes <job>_best and its
        settings <job>_winner.yaml."""
        import shutil

        rr = self.race
        if rr is None or not rr.schedule.keeps_all or not rr.schedule.done or rr.schedule.champion is not None:
            return
        sched = rr.schedule
        bests = {v.idx: v.state["controller"].best for v in rr.variants if v.state.get("controller") is not None}
        steps = {v.idx: v.state["controller"].best_step for v in rr.variants if v.state.get("controller") is not None}
        sched.best_step.update({i: s for i, s in steps.items() if bests.get(i) is not None})
        win = rr.variants[sched.decide(bests)]
        cfg = rr.base_cfg
        last = rr.variants[sched.alive[0]] if sched.alive else None
        best = self.job_dir / f"{cfg.job_name}_{win.name}_best.safetensors"
        if best.exists():  # the last one racing kept its own best file too (_best_tag)
            shutil.copyfile(best, self.job_dir / f"{cfg.job_name}_best.safetensors")
        dataclasses.replace(win.cfg, race=False, race_configs=[], race_warmup_probes=0, race_patience_drop=False,
                            race_drop_lowest=True).save(self.job_dir / f"{cfg.job_name}_winner.yaml")
        fmt = lambda b: "n/a" if b is None else f"{b:.1f}%"  # noqa: E731
        log.info("Race decided: %s wins with the best smoothed score %s at its step %s (%s); %s", win.name,
                 fmt(sched.best.get(win.idx)), sched.best_step.get(win.idx),
                 ", ".join(f"{v.name} {fmt(sched.best.get(v.idx))}" for v in rr.variants),
                 f"its best checkpoint is {cfg.job_name}_best.safetensors" + (
                     f" ({cfg.job_name}.safetensors is {last.name}'s, the last one racing)"
                     if last is not None and win is not last else ""))
        self._race_report()

    def _race_manual_drops(self, step: int, losses, id_losses) -> bool:
        """Drop the configurations the Monitor's Drop button asked for (RACE_DROP in the job folder, one name per
        line, read once and removed): each is saved like any dropped configuration and the race goes on without it.
        A dropped configuration that is training now hands over to the next one at once; one left is the winner.
        Returns True when the configuration that trains changed."""
        request = self.job_dir / "RACE_DROP"
        if not request.exists():
            return False
        try:
            names = [x.strip() for x in request.read_text(encoding="utf-8").splitlines() if x.strip()]
            request.unlink()
        except OSError:
            return False
        rr = self.race
        switched = False
        for name in names:
            v = next((x for x in rr.variants if x.name == name), None)
            if v is None or not v.alive or rr.schedule.done:
                log.warning("Race: cannot drop %r (not in the race any more)", name)
                continue
            was_active = v is rr.active
            if was_active:
                v.state.update(step=step, losses=losses, id_losses=id_losses)
            rr.schedule.drop(v.idx)
            log.info("Race: %s dropped by request at step %d (its own step count)", v.name, v.state.get("step", 0))
            self._race_drop(v)
            if rr.schedule.awaiting is not None:  # race_pick: it was the last to be probed of a relay's last round
                self._race_wait_pick()
            for i in rr.schedule.just_dropped:  # that round over: the others have trained all their steps
                self._race_drop(rr.variants[i])
            if was_active:
                self._race_activate(rr.variants[rr.schedule.current])  # the dropped one is gone: nothing to park
                switched = True
            if rr.schedule.done:
                self._race_finish()
                break
        if names:
            free_cuda()
            self._race_report()
        return switched

    def _race_drop(self, v) -> None:
        """Save a dropped configuration's LoRA (its weight average when it has one) and free its state."""
        cfg = self.race.base_cfg
        sched = self.race.schedule
        finished = v.idx in sched.finished
        path = self.job_dir / f"{cfg.job_name}_{v.name}_{'final' if finished else 'dropped'}.safetensors"
        meta = {**self._save_meta(v.state.get("step", 0), v), **self._lora_init_meta(v.cfg), **self._merge_meta()}
        if v is self.race.active and not self.race_parallel:
            with self._averaged():
                lora_mod.save_lora(self.arch.lora_file_view(v.state["injected"]), path, metadata=meta,
                                   dtype=cfg.lora_save_dtype, fmt=self.arch.lora_format)
        else:
            lora_mod.save_lora(self.arch.lora_file_view(v.view(use_average=True)), path, metadata=meta,
                               dtype=cfg.lora_save_dtype, fmt=self.arch.lora_format)
        why = (" (by hand)" if v.idx in sched.manual else
               f" ({sched.patience} probes without improvement)" if v.idx in sched.stale else
               f" (its probes left their prompts' frame {sched.drift_probes} probes in a row)"
               if v.idx in sched.drifted else "")
        if finished:
            log.info("Race: %s finished its %d steps in round %d -> %s", v.name, v.state.get("step", 0),
                     sched.dropped[v.idx], path.name)
        else:
            log.info("Race: %s dropped after round %d%s -> %s", v.name, sched.dropped[v.idx], why, path.name)
        if str(path) not in self.status.data["saved"]:
            self.status.data["saved"].append(str(path))
        v.alive = False
        self._race_sweep_publish(v, **({"finished": True} if finished else {"dropped": True}))
        self._log_hull_rates(f"{v.name}: ", v.state.get("optimizer"), v.cfg)  # (its state goes: the end cannot say it)
        keep = {k: v.state[k] for k in ("step", "controller", "sweep", "sweep_epoch") if k in v.state}
        v.state.clear()
        v.state.update(keep)
        v.down, v.up = {}, {}
        if self.race_parallel:  # its own parameters (and their GPU memory) go with it
            v.weights, v.master = {}, {}
            free_cuda()

    def _race_finish(self) -> None:
        """One configuration left: it trains on as the run, with the run's own file names."""
        import shutil

        rr = self.race
        win = rr.active
        cfg = rr.base_cfg
        win_cfg = dataclasses.replace(win.cfg, race=False, race_configs=[], race_warmup_probes=0,
                                      race_patience_drop=False, race_drop_lowest=True)
        win.cfg = win_cfg
        self.cfg = win_cfg
        if rr.schedule.keeps_all:
            log.info("Race: %s is the last one racing (%s); it trains on to step %d with the run's own file names. "
                     "The winner is decided at the end: the highest smoothed score any configuration reached",
                     win.name, race_mod.format_overrides(win.overrides) or "the run's own settings", cfg.steps)
            return  # its best file stays its own until the end decides the winner (_race_decide)
        best = self.job_dir / f"{cfg.job_name}_{win.name}_best.safetensors"
        if best.exists():
            shutil.copyfile(best, self.job_dir / f"{cfg.job_name}_best.safetensors")
        win_cfg.save(self.job_dir / f"{cfg.job_name}_winner.yaml")
        if rr.schedule.follow:
            log.info("Relay race over: %s won the last round (%s); its LoRA is the run's, the others' are their "
                     "_final files, and the best checkpoint any of them reached is %s_best.safetensors", win.name,
                     race_mod.format_overrides(win.overrides) or "the run's own settings", cfg.job_name)
            return
        log.info("Race over: %s wins (%s); it trains on to step %d with the run's own file names (its settings: %s)",
                 win.name, race_mod.format_overrides(win.overrides) or "the run's own settings", cfg.steps,
                 f"{cfg.job_name}_winner.yaml")

    def _race_status(self) -> dict:
        rr = self.race
        out = rr.schedule.state()
        out["active"] = rr.active.name if rr.active is not None else None
        out["lanes"] = [v.name for v, _ in getattr(self, "rp_lanes", [])] if getattr(self, "race_parallel", False) else []
        out["parallel"] = getattr(self, "race_parallel", False)
        out["steps"] = {v.name: (v.state.get("step", 0) if (v is not rr.active or getattr(self, "race_parallel", False)) else None)
                        for v in rr.variants}
        out["scores"] = {v.name: (v.state["controller"].combined_ema if "controller" in v.state else None)
                         for v in rr.variants}
        out["score_steps"] = {v.name: (v.state["controller"].last_step if "controller" in v.state else None)
                              for v in rr.variants}  # the step each configuration's score is from
        # the smoothed face and body behind the combined score: [normalized, raw] (raw twice without normalization)
        out["face"], out["body"] = {}, {}
        for v in rr.variants:
            c = v.state.get("controller")
            if c is None:
                continue
            out["face"][v.name] = [c.norm("face", c.face_ema), c.face_ema]
            out["body"][v.name] = [c.norm("body", c.body_ema), c.body_ema]
        # the prompt check's latest drift share per configuration (None: nothing counted)
        out["prompt_drift"] = {v.name: getattr(v.state.get("controller"), "last_drift", None) for v in rr.variants}
        out["settings"] = {v.name: race_mod.format_overrides(v.overrides) for v in rr.variants}
        out["estimate"] = rr.estimate
        out["clarity"] = _race_clarity(rr.variants)  # logged only (clarity.py)
        return out

    def _race_report(self) -> None:
        rr = self.race
        race_mod.write_report(self.job_dir / "race.json", rr.schedule, rr.variants,
                              {"estimate": rr.estimate, "clarity": _race_clarity(rr.variants)})
        self.status.update(race=self._race_status())

    def _race_running(self) -> bool:
        return self.race is not None and self.race.running

    def _file_tag(self) -> str:
        """While a race runs, files of the training configuration carry its name; the reward stage's carry _reward."""
        return (f"_{self.race.active.name}" if self._race_running() else "") + getattr(self, "stage_tag", "")

    def _best_tag(self) -> str:
        """Best checkpoints' tag: a relay race's racers share one lineage and so one <job>_best file. In a race decided
        at the end, the last one racing keeps its own <job>_<name>_best until then: the winner's is copied to <job>_best."""
        rr = self.race
        if self._race_running() and rr.schedule.follow:
            return getattr(self, "stage_tag", "")
        active = getattr(rr, "active", None)
        if rr is not None and active is not None and rr.schedule.keeps_all and rr.schedule.champion is None:
            return f"_{active.name}" + getattr(self, "stage_tag", "")
        return self._file_tag()

    def _image_prefix(self) -> str:
        return f"{self.race.active.name}_" if self._race_running() else ""

    def _make_optimizer(self, cfg, injected):
        name, lr, _ = trained_optimizer(cfg)  # (lr_alpha_scale: the rate the groups train at)
        note = alpha_lr_note(cfg)
        if note is not None:
            log.info("%s", note[0])
        # The two combined-kind lr ratios, once for every path: a self-tuning optimizer (they adapt each group's own
        # rate) never applies them, and says so once per ratio that is not 1 on a kind that has that part.
        oft_ratio, lokr_ratio = float(cfg.oftlora_oft_lr_ratio), float(cfg.combined_lokr_lr_ratio)
        if name in AUTOMAGIC + ("hull",):
            if lora_mod.CB.has_part(cfg.network_type, "oft") and oft_ratio != 1.0:
                log.warning("oftlora_oft_lr_ratio is ignored with %s (it sets its own step sizes)", cfg.optimizer)
            if lora_mod.CB.has_part(cfg.network_type, "lokr") and lokr_ratio != 1.0:
                log.warning("combined_lokr_lr_ratio is ignored with %s (it sets its own step sizes)", cfg.optimizer)
            oft_ratio = lokr_ratio = 1.0
        if getattr(self, "pair", None) is not None:  # Wan 2.2 A14B: each expert's adapter in param groups of its own
            groups = pair_param_groups(injected, cfg, name, lr, self.arch.param_group_of, oft_ratio, lokr_ratio)
            log.info("Expert pair: %d param groups (%s)", len(groups), ", ".join(
                f"{g['name']} {sum(p.numel() for p in g['params']) / 1e6:.1f}M" for g in groups))
        elif name in AUTOMAGIC and cfg.automagic_groups == "by_type":
            groups = lora_mod.lora_param_groups_by(injected, cfg.learning_rate, self.arch.param_group_of)
            log.info("%s: an adaptive lr per layer type (%s)", cfg.optimizer, ", ".join(
                f"{g['name']} {sum(p.numel() for p in g['params']) / 1e6:.1f}M" for g in groups))
        else:
            oft_scaled = bool(cfg.oft_scaled_lr) and name not in AUTOMAGIC + ("hull",)
            combined = lora_mod.CB.is_combined(cfg.network_type)
            has_oft = lora_mod.CB.has_part(cfg.network_type, "oft")
            if cfg.oft_scaled_lr and not oft_scaled and (cfg.network_type in lora_mod.ROTATION_KINDS or has_oft):
                log.warning("oft_scaled_lr is ignored with %s (it sets its own step sizes)", cfg.optimizer)
            groups = lora_mod.lora_param_groups(injected, lr, cfg.lora_plus_ratio, oft_scaled=oft_scaled,
                                                oft_ratio=oft_ratio, lokr_ratio=lokr_ratio)
            named = {g["name"]: g for g in groups}
            label = lora_mod.CB.display_name(cfg.network_type)
            if combined and "oft" in named:
                log.info("%s: the rotation blocks' lr = %.2e (x%g of the LoRA's %.2e)", label, named["oft"]["lr"],
                         oft_ratio, lr)
            if combined and "lokr" in named:
                log.info("%s: the LoKr tensors' lr = %.2e (x%g of the base %.2e)", label, named["lokr"]["lr"],
                         lokr_ratio, lr)
            if "lora_up" in named:
                log.info("LoRA+: lora_up lr = %.2e (x%g), lora_down lr = %.2e", named["lora_up"]["lr"],
                         cfg.lora_plus_ratio, named["lora_down"]["lr"])
            oft_groups = [g for g in groups if g["name"].startswith("oft_b")]
            if oft_groups:
                if cfg.network_type == "boft":  # BOFT's blocks are grouped by their block size too
                    log.info("Scaled BOFT (experimental): %s", ", ".join(
                        f"block {g['name'][5:]} lr {g['lr']:.2e} ({len(g['params'])} layers)" for g in oft_groups))
                elif combined:  # (the lr shown includes oftlora_oft_lr_ratio)
                    log.info("Scaled %s rotation (experimental): %s", label, ", ".join(
                        f"block {g['name'][5:]} lr {g['lr']:.2e} ({len(g['params'])} layers)" for g in oft_groups))
                else:
                    log.info("Scaled OFT (experimental): %s", ", ".join(
                        f"block {g['name'][5:]} lr {g['lr']:.2e} ({len(g['params'])} layers)" for g in oft_groups))
        hull = self._hull_inputs(injected) if cfg.optimizer.lower() == "hull" else {}
        optimizer = build_optimizer(cfg, groups, pairs=lora_mod.lora_pairs(injected), **hull)
        return optimizer, build_scheduler(cfg, optimizer)

    def _hull_inputs(self, injected) -> dict:
        """Each LoRA pair's frozen-weight norm and alpha / rank, in lora_pairs' order. A race's master views have no
        frozen layer, so the norm comes from the shared wrapper of that name."""
        wrappers = self.race.wrappers if self.race is not None else injected
        layers = [(name, m) for name, m in injected.items() if m.kind == "lora"]
        return {"ref_norms": [wrappers[name].weight_col_norm().norm().item() for name, _ in layers],
                "scales": [m.alpha / m.rank for _, m in layers]}

    def _log_hull_report(self, optimizer) -> None:
        """Hull's cap and frame rates at the end of a run, one line per race configuration still held (_race_drop logged
        those that left)."""
        rows = [(f"{v.name}: ", v.state.get("optimizer"), v.cfg) for v in self.race.variants] \
            if self.race is not None else [("", optimizer, self.cfg)]
        for who, opt, rcfg in rows:
            self._log_hull_rates(who, opt, rcfg)

    @staticmethod
    def _log_hull_rates(who: str, opt, rcfg) -> None:
        report = getattr(opt, "report", None)
        if report is None:
            return
        r = report()
        log.info("%sHull: safety cap bound on %.2f%% of layer-steps after step 20, factor cap on %.2f%% of all "
                 "%d, %d frame fallbacks", who, 100 * r["safety_rate"], 100 * r["factor_rate"],
                 r["layer_steps"], r["frame_fallbacks"])
        if "armed_share" in r:
            log.info("%sHull regions: %.1f%% of layer-steps gained, mean gain cosine %.3f, lowest excess scale "
                     "%.3f", who, 100 * r["armed_share"], r["gain_cosine"], r["excess_scale"])
        elif rcfg.wants_parts():
            log.warning("%sHull regions were on, but no step was gained: this ran as plain Hull", who)

    def _make_ema(self, cfg, injected, allow_cpu: bool = True):
        """The weight average. Its fp32 copy goes to system memory by the ema_on_cpu rule (ema.ema_placement); a race
        keeps every configuration's on the card (allow_cpu False: it parks them on the CPU between turns itself)."""
        if cfg.lora_ema <= 0:
            return None
        per_step = cfg.batch_size * cfg.gradient_accumulation * (1 if self.race_parallel else len(self.replicas))
        params = [p for m in injected.values() for p in m.adapter_params().values()]
        on_cpu, why = ema_placement(cfg.ema_on_cpu, 4 * sum(p.numel() for p in params),
                                    swaps_blocks=getattr(self, "block_swap", None) is not None,
                                    cuda=allow_cpu and any(p.is_cuda for p in params))
        if not allow_cpu and str(cfg.ema_on_cpu).lower() == "on":
            why = "a race keeps its averages on the card"
        self.ema_placement_why = why
        return LoraEMA(injected, cfg.lora_ema, total_images=cfg.steps * per_step, on_cpu=on_cpu)

    def _balance(self, step: int) -> None:
        """dp_balance: take a new split of the batches when the measured speeds call for one, and once point out
        `grow` when auto cannot split the step (too few batches) but the GPUs differ enough for it to pay."""
        bal = self.balancer
        lock = [bal.base] * bal.n
        new = bal.update(step)
        if new is not None:
            log.info("Data parallel balance: %s batches per step on %s (measured %s s per batch of 1 MP), %.2f s per "
                     "image instead of %.2f in lockstep", "+".join(map(str, new)), ", ".join(self.devices),
                     " / ".join(f"{t:.2f}" for t in bal.meter.times()), bal.per_image(new), bal.per_image(lock))
            self.status.update(dp_counts=new)
        if not self.balance_hinted and bal.meter.ready():
            self.balance_hinted = True
            times = bal.meter.times()
            log.info("Data parallel: measured %s s per batch of 1 MP on %s", " / ".join(f"{t:.2f}" for t in times),
                     " / ".join(self.devices))
            grow = choose_counts(times, bal.base, "grow")
            if self.cfg.dp_balance == "auto" and bal.counts == lock and grow != lock:
                log.info("Data parallel: the GPUs take %s s per batch of 1 MP. dp_balance: grow would run %s batches "
                         "per step at %.2f s per image instead of %.2f (more images per step, so lower steps to "
                         "match), or gradient_accumulation 3 or more lets auto split the step",
                         " / ".join(f"{t:.2f}" for t in times), "+".join(map(str, grow)),
                         step_seconds(times, grow) / sum(grow), step_seconds(times, lock) / sum(lock))

    def _shrink_kept_blocks(self) -> bool:
        """After an out-of-memory step: halve the kept blocks of every model copy. False when none were kept."""
        if not any(self.kept.values()):
            return False
        for m, _, _ in self.replicas:
            keep = self.kept.get(id(m), [])
            keep = keep[len(keep) - len(keep) // 2:] if len(keep) > 1 else []
            self.kept[id(m)] = keep
            ckpt.set_kept_blocks(m, keep)
        log.warning("Out of GPU memory with blocks keeping their activations: now %s",
                    ", ".join(f"{len(v)} kept" for v in self.kept.values()))
        return True

    def _log_nvfp4(self, n: int) -> None:
        """How the nvfp4 layers compute on each training GPU, and a hint when another GPU has FP4 tensor cores."""
        if not self.cfg.nvfp4_matmul:
            log.info("%d nvfp4 layers: weights dequantized to bf16 (nvfp4_matmul off)", n)
            return
        native = [d for d in self.devices if Q.fp4_tensor_cores(d)]
        other = [d for d in self.devices if d not in native]
        if native:
            log.info("%d nvfp4 layers: native FP4 matmul (W4A4, %s backward) on %s", n,
                     "FP4" if self.cfg.nvfp4_backward == "fp4" else "exact bf16", ", ".join(native))
        if other:
            log.info("%d nvfp4 layers dequantize to bf16 on %s (no FP4 tensor cores)", n, ", ".join(other))
            capable = [f"cuda:{i} ({torch.cuda.get_device_name(i)})" for i in range(torch.cuda.device_count())
                       if Q.fp4_tensor_cores(f"cuda:{i}") and f"cuda:{i}" not in self.devices]
            if capable:
                log.info("Native FP4 is available on %s: train there for faster nvfp4 steps", ", ".join(capable))

    def _attach_training_adapter(self, model, log_it: bool = False) -> None:
        """Attach the training adapter (a LoRA on while training, off while sampling, never saved) to a model."""
        cfg = self.cfg
        if not cfg.training_adapter or cfg.training_adapter == "auto":
            return
        if self.ft is not None and not training_adapter_in_finetune(self.arch.name, cfg):
            if log_it:
                log.info("Training adapter %s is not used by a fine-tune (it trains the weights themselves)",
                         cfg.training_adapter)
            return
        targets = [model.high, model.low] if getattr(self, "pair", None) is not None and model is self.pair \
            else [model]  # (an expert pair: the file's single-expert names onto each expert)
        n = sum(lora_mod.attach_training_adapter(m, cfg.training_adapter, cfg.training_adapter_strength,
                                                 rename=getattr(self.arch, "lora_module_name", None),
                                                 convert=getattr(self.arch, "extra_lora_converter", None))
                for m in targets)
        if log_it:
            log.info("Training adapter %s: matched %d modules (strength %g; on while training, off for samples and "
                     "probes, not saved)%s", cfg.training_adapter, n, cfg.training_adapter_strength,
                     "; kept in this fine-tune, as Fizgig trains it (frozen, never in the deltas)"
                     if self.ft is not None else "")
        if not n:
            raise ValueError(f"The training adapter {cfg.training_adapter} matches no layer of this {self.arch.label} "
                             "model: pick one made for it, or clear training_adapter")

    def _attach_lightning_pair(self, pair) -> None:
        """Wan 2.2 A14B: the Lightning LoRA pair, sampling only: turbo_lora onto the high-noise expert, turbo_lora_2 onto
        the low-noise one (diffusion_model. stripped, lora_down / lora_up / alpha read as any turbo LoRA), never merged
        into the trained LoRA; with both on, samples and probes use the 4-step schedule at CFG 1 (_render_round)."""
        cfg = self.cfg
        files = {"high": cfg.turbo_lora, "low": getattr(cfg, "turbo_lora_2", "")}
        files = {e: p for e, p in files.items() if p and p != "auto"}
        if not files:
            return
        if len(files) == 1:
            raise ValueError(f"The Lightning LoRA of {self.arch.label} is a pair: turbo_lora (the high-noise expert's) "
                             f"and turbo_lora_2 (the low-noise one's); only the {next(iter(files))}-noise one is set. "
                             "Set both, or both to auto, or clear both")
        for expert, path in files.items():
            n = lora_mod.attach_extra_lora(pair.expert(expert), path, cfg.turbo_lora_strength)
            log.info("Lightning LoRA (%s-noise expert) %s: matched %d modules (strength %g, sampling only)", expert,
                     path, n, cfg.turbo_lora_strength)
            if not n:
                raise ValueError(f"The Lightning LoRA {path} matches no layer of the {expert}-noise expert of "
                                 f"{self.arch.label}: pick the pair made for it, or set turbo_lora / turbo_lora_2 to "
                                 "auto or none")
        pair.turbo_lora_attached = True
        self.lightning = dict(files)

    def _set_preview_recipe(self, model) -> None:
        """Tell a model which preview recipe it renders with (the samplers and arch.sample_sigmas read it, as they read
        turbo_lora_attached). Nothing is set for the trainer's own recipe ("")."""
        recipe = getattr(self.cfg, "preview_recipe", "")
        if recipe and getattr(self.arch, "name", "") in PREVIEW_SAMPLER_FAMILIES:
            model.preview_recipe = recipe

    def _attach_sampling_loras(self, model) -> None:
        """Attach the sampling-only LoRAs (turbo + optional secondary) to a model."""
        cfg = self.cfg
        self._set_preview_recipe(model)
        if getattr(self, "pair", None) is not None and model is self.pair:
            self._attach_lightning_pair(model)
            if cfg.sample_lora and cfg.sample_lora != "auto":
                for expert in ("high", "low"):
                    n = lora_mod.attach_extra_lora(model.expert(expert), cfg.sample_lora, cfg.sample_lora_strength)
                    log.info("Sampling LoRA %s on the %s-noise expert: matched %d modules (strength %g, sampling "
                             "only)", cfg.sample_lora, expert, n, cfg.sample_lora_strength)
            return
        for label, path, strength in (("Turbo LoRA", cfg.turbo_lora, cfg.turbo_lora_strength),
                                      ("Sampling LoRA", cfg.sample_lora, cfg.sample_lora_strength)):
            if path and path != "auto":  # auto: resolve_downloads picks the file (or none) before the model loads
                self.arch.check_lora_file(path, model=model)
                # a preview recipe applies MiniMax H3's AdaLN layers to a pruned model too, as Fizgig does
                h3 = getattr(self.arch, "name", "") == "minimax_h3"
                adaln = {"adaln": True} if h3 and getattr(cfg, "preview_recipe", "") else {}
                rename = (self.arch.sampling_lora_rename(cfg) if getattr(cfg, "preview_recipe", "")
                          else getattr(self.arch, "lora_module_name", None))
                n = lora_mod.attach_extra_lora(model, path, strength, rename=rename,
                                               convert=getattr(self.arch, "extra_lora_converter", None), **adaln)
                log.info("%s %s: matched %d modules (strength %g, sampling only)", label, path, n, strength)
                if not n:  # a LoRA of another model (a Krea 2 turbo LoRA kept after switching to MOSS-Image)
                    raise ValueError(f"The {label} {path} matches no layer of this {self.arch.label} model: pick one "
                                     f"made for it, or set it to auto / none")
                if label == "Turbo LoRA" and n:
                    model.turbo_lora_attached = True  # the Krea 2 sampler then uses the distilled schedule
                    if getattr(model, "is_distilled", False):
                        log.warning("Turbo LoRA %s is applied to a model that is already distilled (Turbo): it distils "
                                    "it twice, so samples and probes do not match how the LoRA is used; set "
                                    "turbo_lora to \"\" (auto picks none for a Turbo model)", path)

        path = cfg.guidance_lora if getattr(self.arch, "name", "") in ARCH_GUIDANCE_LORA else ""
        if path and path != "auto":
            self.arch.check_lora_file(path, model=model)
            n = lora_mod.attach_guidance_lora(model, path, rename=getattr(self.arch, "lora_module_name", None),
                                              convert=getattr(self.arch, "extra_lora_converter", None))
            log.info("Guidance LoRA %s: matched %d modules (on in the text-free guidance pass of samples and probes "
                     "only)", path, n)
            if not n:
                raise ValueError(f"The Guidance LoRA {path} matches no layer of this {self.arch.label} model: pick one "
                                 "made for it, or set guidance_lora to auto / none")

    def _check_sample_settings(self) -> None:
        """Warn about sample / probe settings that give unusable images: guidance on a distilled (turbo) sampler burns
        them, a few steps or no guidance without one leaves them unfinished."""
        cfg = self.cfg
        distilled = bool(cfg.turbo_lora) or cfg.samples_on_distilled_model()
        recipe = preview_recipe_for(getattr(self.arch, "name", ""), getattr(cfg, "preview_recipe", ""))
        full = recipe.get("full")  # (its own settings without a turbo LoRA: never warned about)
        steps0, cfg0 = full or (self.arch.default_sample_steps, self.arch.default_sample_cfg)
        turbo_cfg = recipe.get("turbo", {}).get("cfg") if cfg.turbo_lora else None  # (MOSS-Image's turbo uses CFG 2)
        grid = getattr(self.arch, "distilled_sample_steps", None)
        sampling = bool(cfg.sample_prompts) or bool(getattr(self, "edit_pairs", None))
        levels = cfg.sample_levels()
        if sampling and levels:
            self._log_sample_levels(levels)
        for what, steps, guidance, on in (("Samples", len(levels) - 1 if levels else cfg.sample_steps, cfg.sample_cfg,
                                           sampling),
                                          ("Probes", cfg.probe_steps, cfg.probe_cfg, cfg.probe_every > 0)):
            if not on:
                continue
            if grid and steps != grid:
                log.warning(distilled_steps_message(what, steps, grid, self.arch.label))
            if distilled and guidance != 1.0 and guidance != turbo_cfg:
                log.warning("%s use CFG %g with a turbo (distilled) sampler, which samples without guidance: set CFG "
                            "1 or the images come out overcooked", what, guidance)
            elif not distilled and (steps < 12 or guidance <= 1.0) and (steps, guidance) != full:
                log.warning("%s render %d steps at CFG %g without a turbo LoRA or turbo sampling model, so they come "
                            "out unfinished; %s samples at %d steps, CFG %g", what, steps, guidance, self.arch.label,
                            steps0, cfg0)

    def _log_sample_levels(self, levels) -> None:
        """One line at the start: the noise levels sample_sigmas gives the samples, what they replace and what keeps
        the model's own schedule; a warning when they do not start at the noise the picture starts from."""
        from . import samplesigmas

        experts = ""
        if getattr(self.arch, "expert_pair", False):  # Wan 2.2 A14B: each step runs the expert its level belongs to
            from .wan22.pair import lightning_steps_note

            experts = f"; experts by step: {lightning_steps_note(levels, self.arch.boundary)}"
        log.info("sample_sigmas: samples render %d steps at the noise levels %s, with no shift on top; sample_steps (%d) "
                 "is not used%s. Likeness probes, self-training pictures and LoRA tests keep the model's own schedule",
                 len(levels) - 1, samplesigmas.shown(levels), self.cfg.sample_steps, experts)
        if samplesigmas.low_start(levels):  # (said on the pages before the run too)
            log.warning("%s", samplesigmas.low_start(levels))

    def _get_sample_model(self):
        """Lazily load the separate sampling model (kept on CPU between samplings) with matching LoRA slots."""
        cfg = self.cfg
        if self.sample_model is None:
            log.info("Loading sampling model %s (quant=%s)", cfg.sample_model_path, cfg.sample_model_quant)
            # (merge_loras merged into it too, by the training model's rules: a file that fits none of it raises a
            # ValueError, which fails the render that asked for this model; one that fits only some of it warns)
            m = lora_merge.load_sample(self.arch, cfg, cfg.sample_model_path, "cpu", cfg.sample_model_quant,
                                       cfg.models_dir)
            lora_merge.require_merged(m, cfg, "the sampling model", self._merged_ident())
            self._merge_notice(lora_merge.notes(m))
            blocks = lora_mod.parse_blocks(cfg.lora_blocks, len(m.layers))
            inj = lora_mod.inject_lora(m, cfg.lora_rank, cfg.lora_alpha, cfg.lora_targets,
                                       include_text_embedder=cfg.train_text_embedder, blocks=blocks,
                                       names=self._lora_names(m, blocks), kind=cfg.network_type,
                                       factor=cfg.lokr_factor, block=cfg.oft_block_size,
                                       constraint=cfg.oft_constraint, dora=cfg.dora, stages=cfg.boft_stages,
                                       delora_lambda=cfg.delora_lambda)
            source = self.race.wrappers if self.race is not None else self.injected
            if set(inj) != set(source):
                raise ValueError("Sampling model has different LoRA targets than the training model")
            self._attach_sampling_loras(m)
            self.sample_model, self.sample_injected = m, inj
        # the current LoRA (in a race: the training configuration's, with every other layer switched off)
        lora_mod.mirror_lora(self.race.wrappers if self.race is not None else self.injected, self.sample_injected)
        return self.sample_model

    @contextlib.contextmanager
    def _sampling_slots(self, model, step):
        """Yield one SampleSlot per GPU that renders this round (several only with multi_gpu + parallel_jobs).

        Without a separate sampling model the training copies render: one per GPU in data parallel, the split model
        (one slot) in model_split. With sample_model_path every training copy is moved to the CPU and the sampling
        model gets a copy on each GPU instead."""
        cfg = self.cfg
        devices = self.side_devices()
        if not cfg.sample_model_path:
            if cfg.multi_gpu == "data_parallel" and len(devices) > 1:
                pairs = [(m, norm_device(d)) for m, _, d in self.replicas]
            else:
                pairs = [(model, norm_device(self.device))]
            modes = [m.training for m, _ in pairs]
            slots = [SampleSlot(m, d, self._vae_on(d), compiled=self.compiled) for m, d in pairs]
            # an expert pair swaps experts as a render crosses the boundary; the training expert is back afterwards
            expert_pair = self.pair.sampling() if getattr(self, "pair", None) is not None else contextlib.nullcontext()
            try:
                with expert_pair:
                    yield slots
            finally:
                for s in slots:  # (the caller still holds the list: the VAE copies on the other GPUs go now)
                    s.vae = None
                for (m, _), mode in zip(pairs, modes):
                    m.train(mode)
                self._park_vae()  # back to RAM until the next round
            return
        self.status.update(stage=f"swapping in sampling model (step {step})")
        train_models = [(m, d) for m, _, d in self.replicas] or [(model, str(self.device))]
        for m, _ in train_models:
            m.to("cpu")
        free_cuda()
        base, copies, slots = None, [], []
        try:  # (a sampling model that cannot load still puts the training copies back below)
            base = self._get_sample_model()  # on the CPU, with the current LoRA weights
            for d in devices[1:]:
                self.status.update(stage=f"copying sampling model to {d} (step {step})")
                copies.append(clone_to(base, d))
            base.to(devices[0])
            slots = [SampleSlot(base, devices[0], self._vae_on(devices[0]))]
            slots += [SampleSlot(c, d, self._vae_on(d)) for c, d in zip(copies, devices[1:])]
            yield slots
        finally:
            for s in slots:  # the caller still holds the list: emptied, or the copies would stay on the other GPUs
                s.model = s.vae = None  # while the training model moves back
            copies.clear()
            if base is not None:
                base.to("cpu")
            self._park_vae()
            free_cuda()
            for m, d in train_models:
                if getattr(m, "split_assignment", None):  # straight back to its GPUs (it may not fit one)
                    from .multigpu import apply_assignment

                    apply_assignment(m, m.split_assignment)
                elif self.block_swap is not None and m is self.block_swap.model:
                    self.block_swap.reoffload()  # all but the swapped blocks' weights back (it may not fit the GPU)
                else:
                    m.to(d)

    def _render_round(self, slots, jobs, neg_e, neg_m, board, on_done=None, guard=None) -> list[str]:
        """Render every job, each GPU pulling the next one; returns the image paths in job order. The first failure ends
        the round (guard: _render_samples' wrapper around each render, which makes a failed picture None instead)."""
        cfg = self.cfg

        def render(slot, job):
            from safetensors.torch import load_file

            # an edit sample: its own cached features (read with the control picture) and the control's latent
            emb = load_file(str(job.text_path))["embeds"] if job.text_path is not None \
                else load_text_embeds(cfg, job.prompt)
            edit = {} if job.context_path is None else {
                "context_latents": [load_file(str(job.context_path))["latent"][None].float()]}
            pos_e, pos_m = self.arch.pad_embeds([emb])
            steps, guidance = job.steps, job.cfg_scale
            if getattr(self.arch, "expert_pair", False):  # Wan 2.2 A14B: the pair's own recipe and I2V's start picture
                edit = {**edit, **self._pair_render_kwargs(slot, job)}
                if "sigmas" in edit:  # the Lightning pair: its 4 steps at CFG 1, whatever sample_steps / sample_cfg
                    steps, guidance = len(edit["sigmas"]) - 1, 1.0
            if job.sigmas:  # (sample_sigmas; the Lightning pair keeps its CFG 1, only its 4 levels make way)
                steps, edit = len(job.sigmas) - 1, {**edit, "sigmas": torch.tensor(job.sigmas, dtype=torch.float32)}
            edit = {**edit, **self._keyframe_render_kwargs(slot, job)}  # (MiniMax H3: a clip on its first frame)
            edit = {**edit, **self._reference_render_kwargs(slot, job)}  # (MiniMax H3 Ref2VA: on its pictures)
            options = getattr(self.arch, "sample_options", None)  # (Ostris MGIT's temperatures; a stand-in has none)
            edit = {**edit, **(options(cfg) if options is not None else {})}
            log.info("%s on %s (seed %d, %d steps, %dx%d): %s", job.label[:1].upper() + job.label[1:], slot.device,
                     job.seed, steps, job.width, job.height, (job.shown or job.prompt)[:80])
            board.set(slot.device, f"{job.label} | step 0/{steps}")

            def on_progress(k, total, _slot=slot, _job=job):
                board.step(_slot.device, f"{_job.label} | step {k}/{total}", k, total)

            clip = {"frames": job.frames} if job.frames > 1 else {}
            if job.boost:  # (only H3 Image samples: no other family's sampler is passed the key)
                edit = {**edit, "boost": True}
            if getattr(self.arch, "name", "") == "minimax_h3_image" and cfg.sample_sampler != "euler":
                # (sample_sampler: only H3 Image's sampler takes the keys; every render of the run asks, probes too)
                edit = {**edit, "sampler": cfg.sample_sampler, "lcm_noise": cfg.sample_lcm_noise,
                        "lcm_noise_end": cfg.sample_lcm_noise_end}
            if clip and job.audio:  # (only a family that makes sound gets such a job: LTX-2.3)
                clip["with_audio"] = True
            lat = self.arch.sample(slot.model, pos_e, pos_m, neg_e, neg_m, width=job.width, height=job.height,
                                   steps=steps, cfg=guidance, shift=cfg.sample_shift, seed=job.seed,
                                   skip_layer=cfg.sample_skip_layer, device=slot.device, progress=on_progress, **clip,
                                   **edit)
            sound = None
            if isinstance(lat, tuple):
                lat, sound = lat
            if clip:  # the clip beside its middle frame, which is the picture everything else reads
                from . import clips

                frames = clips.to_uint8(self.arch.decode_video(slot.vae, lat))
                clips.save_clip(clips.clip_path(job.out_path), frames, self.arch.video_fps)  # first: the gallery
                if sound is not None:
                    self._save_sound_clip(slot, job, frames, sound)
                Image.fromarray(frames[clips.still_index(len(frames))]).save(  # watches the stills
                    job.out_path, compress_level=RENDER_PNG_LEVEL)
            else:
                img = self.arch.decode_latents(slot.vae, lat)[0]
                arr = ((img.permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype("uint8")
                # sample_downscale: samples and likeness probes are saved (and scored) at 1/n of the rendered size;
                # self-training pictures train at the size they render, so they keep it
                factor = 1 if job.kind == "selftrain" else cfg.sample_downscale
                reduce_render(Image.fromarray(arr), factor).save(job.out_path, compress_level=RENDER_PNG_LEVEL)
            board.set(slot.device, f"{job.label} done")
            return str(job.out_path)

        if guard is not None:
            render = guard(render)
        if len(slots) > 1 and any(sl.compiled for sl in slots):
            # A compiled model traces new graphs for sampling shapes, and two threads tracing at once crash dynamo.
            # The first round of each shape runs serially (job i on GPU i % n); later rounds run in parallel under
            # a stance that never compiles.
            needed = {(sl.device, j.shape_key) for sl in slots for j in jobs}
            if not needed <= self.sample_graphs or not stance_available():
                res = run_queue(slots, jobs, render, serial=True, on_done=on_done)
                self.sample_graphs |= {(slots[i % len(slots)].device, j.shape_key) for i, j in enumerate(jobs)
                                       if res[i] is not None}  # (a failed picture traced nothing to count on)
                return res
            with (no_recompile_stance() or contextlib.nullcontext()):
                return run_queue(slots, jobs, render, on_done=on_done)
        return run_queue(slots, jobs, render, on_done=on_done)

    def _render_samples(self, slots, jobs, neg_e, neg_m, board, on_done=None, oom_ends=False) -> list[str]:
        """_render_round for a sample round: a picture that fails is logged with its prompt and left out, and the others
        still render (after OneTrainer, #1688). Returns the paths of the ones that did, in job order; when none did,
        the first error is raised and the round fails. Samples only: a probe's score compares a fixed set of pictures.

        A GPU that ran out of memory gets no other picture of that size or larger in this round: it would fail the same
        way, maybe only at the end of a whole render. A GPU that still has the room renders them. oom_ends: running out
        of memory is raised at once (the second GPU's process: the trainer answers that by rendering everything on the
        training GPU from there on)."""
        done: dict[str, str] = {}  # out_path -> the picture
        errors: dict[str, Exception] = {}  # out_path -> why it is not there (yet)
        lost: set[str] = set()  # failed for another reason than memory: not tried again
        full: dict[str, int] = {}  # GPU -> the smallest size it ran out of memory on

        def size(job) -> int:
            return job.width * job.height * job.frames

        def fits(slot, job) -> bool:
            return size(job) < full.get(slot.device, math.inf)

        def guarded(render):
            def one(slot, job):
                if not fits(slot, job):
                    return None
                key = str(job.out_path)
                try:
                    return render(slot, job)
                except Exception as e:  # noqa: BLE001
                    oom = isinstance(e, torch.OutOfMemoryError)
                    if oom and oom_ends:
                        raise
                    log.exception("%s failed on %s, the round goes on without it: %s", job.label[:1].upper()
                                  + job.label[1:], slot.device, (job.shown or job.prompt)[:80])
                    if oom:
                        full[slot.device] = min(size(job), full.get(slot.device, size(job)))
                    else:
                        lost.add(key)
                    errors.setdefault(key, without_frames(e))
                free_cuda()  # (after the handler, as in _side_job: the next picture finds the memory)
                return None

            return one

        said = None if on_done is None else lambda i, job, path: on_done(i, job, path) if path is not None else None
        left = list(jobs)
        while left:  # once; again only for pictures one GPU had no room for and another has
            able = [sl for sl in slots if any(fits(sl, j) for j in left)]
            got = self._render_round(able, left, neg_e, neg_m, board, on_done=said, guard=guarded)
            done.update({str(j.out_path): path for j, path in zip(left, got) if path is not None})
            left = [j for j in left if str(j.out_path) not in done and str(j.out_path) not in lost
                    and any(fits(sl, j) for sl in slots)]
        paths = [done[str(j.out_path)] for j in jobs if str(j.out_path) in done]
        if len(paths) < len(jobs):
            first = next((e for j in jobs if (e := errors.get(str(j.out_path))) is not None
                          and str(j.out_path) not in done), next(iter(errors.values())))
            if not paths:
                raise first
            self._samples_missing(jobs, paths, f"{type(first).__name__}: {first}")
        else:
            self._side_job_worked("samples")
        return paths

    def _samples_missing(self, jobs, paths, why: str) -> None:
        """Say that a sample round came in without some of its pictures. When they are all there, an earlier round's
        error is over."""
        if len(paths) >= len(jobs):
            self._side_job_worked("samples")
            return
        there = set(paths)
        gone = [(j.shown or j.prompt)[:80] for j in jobs if str(j.out_path) not in there]
        log.warning("%d of %d samples did not render (%s); the others are kept. Missing: %s", len(gone), len(jobs), why,
                    " | ".join(gone))
        self.status.update(side_job_error=self._side_job_errors(
            "samples", f"{len(gone)} of {len(jobs)} samples did not render: {why}"))

    def _save_sound_clip(self, slot, job, frames, sound) -> None:
        """The clip with its sound as an MP4 beside the animated WebP (the same name, .mp4). A sound or encoder
        problem is logged once per run and the WebP stays: the sample is not lost for it."""
        try:
            from .ltx2.audio import write_mp4

            wave = self.arch.decode_audio(slot.vae, sound[0])
            fit = getattr(self.arch, "fit_audio", None)
            if fit is not None:  # (MiniMax H3: the sound is exactly the clip's length, not the audio latents')
                wave = fit(wave, len(frames))
            write_mp4(Path(job.out_path).with_suffix(".mp4"), frames.transpose(0, 3, 1, 2), self.arch.video_fps,
                      wave, getattr(self.arch, "audio_rate", 48000))
        except Exception as e:  # noqa: BLE001
            if not getattr(self, "_mp4_warned", False):
                self._mp4_warned = True
                log.warning("Sample clips are saved without sound (the MP4 could not be written: %s: %s); the "
                            "animated WebP is there", type(e).__name__, str(e)[:200])

    @torch.no_grad()
    def _free_for_rendering(self) -> None:
        """Before samples / probes: drop the finished step's gradients (the next step clears them anyway) and hand the
        allocator's cached blocks back, so a large render finds the memory training freed."""
        for m, _, _ in self.replicas:
            for p in m.parameters():
                p.grad = None
        free_cuda()

    def _samples_on(self) -> bool:
        """Sample rounds render something: sample prompts, or an edit run's pairs (edit_sample_pairs)."""
        return bool(self.cfg.sample_prompts) or bool(getattr(self, "edit_pairs", None))

    def _scores_pictures(self) -> bool:
        """The run renders or trains on pictures it scores for likeness (samples, probes, the identity loss, the
        reward stage, self-training, soups, the noise check): the face and body scorers are made after the model."""
        cfg = self.cfg
        return (self._samples_on() or cfg.probe_every > 0 or cfg.id_loss_weight > 0 or cfg.reward_steps > 0
                or bool(cfg.selftrain) or bool(cfg.soup_files) or bool(cfg.noise_files))

    def _check_face_scoring(self) -> None:
        """A run with face_refs that scores its pictures needs face scoring: refused before the model loads when the
        face libraries cannot load (a broken install: both onnxruntime builds at once, say), instead of training with
        face scores n/a. Face scoring that loads but finds no face in the references still only warns
        (_make_face_scorer)."""
        cfg = self.cfg
        if not cfg.face_refs or not self._scores_pictures():
            return
        from . import facesim

        ok, msg = facesim.available()
        if not ok:
            raise RuntimeError(f"face_refs is set, but face scoring cannot load: {msg}. Repair the trainer's install "
                               f"(run install.sh or install.bat again), or clear face_refs to train without face "
                               f"scores")

    def _sample_moment(self, step: int) -> tuple:
        """The weights a sample round at `step` shows, by name: the configuration training now (in a race), the step,
        and the lookahead's pulls so far (a pull moves the weights at a probe, after that step's samples)."""
        racer = self._image_prefix() if getattr(self, "race", None) is not None else ""
        return racer, step, getattr(self, "la_pulls", 0)

    def _final_samples(self, model, step: int) -> None:
        """The samples at the end of a run. Not a second time when the run stopped at a step that sampled (a stop
        while its samples rendered, mostly) and every picture of that round is in: the weights are the same ones. A
        full fine-tune renders them always: its last window has gone back into the frozen model since."""
        if getattr(self, "ft", None) is None and getattr(self, "sampled_moment", None) == self._sample_moment(step):
            there = {Path(p) for p in self.status.data["samples"]}
            if all(Path(j.out_path) in there for j in self._sample_jobs(step)):
                log.info("The samples of step %d are already there, from the same weights: not rendered again", step)
                return
        self.sample_images(model, step)

    def sample_images(self, model, step):
        self.sampled_moment = self._sample_moment(step)
        self._free_for_rendering()
        with self._averaged(replicas=True), lora_mod.frozen_adapters(), self._sampling_slots(model, step) as slots:
            return self._sample_with(slots, step)

    # ------------------------------------------------------------ per-image loss watch
    def _make_loss_watch(self, items, optimizer):
        cfg = self.cfg
        if not (cfg.loss_watch or cfg.per_image_lr):
            return None
        items = [it for it in items if not getattr(it, "audio_only", False)]  # (sound recordings are not judged)
        if not items:
            return None
        from .losswatch import LossWatch

        if cfg.per_image_lr and effective_optimizer(cfg)[0] in AUTOMAGIC:
            log.warning("per_image_lr is not supported with %s (its step normalisation absorbs the scaling); "
                        "the loss watch will only observe", cfg.optimizer)
            cfg.per_image_lr = False
        watch = LossWatch(cfg, items, self.job_dir, cfg.resolved_cache_dir() / "excluded.json")
        Trainer._loss_watch_epoch(self, watch)
        mode = ("true per-image lr" if cfg.per_image_lr and cfg.batch_size == 1 and cfg.gradient_accumulation == 1
                else "per-sample loss weights" if cfg.per_image_lr else "observe only")
        log.info("Loss watch on: %d images, %d sigma buckets, %s; exclusion after %s", len(items),
                 cfg.loss_watch_buckets, mode, cfg.loss_watch_exclude_after or "never")
        if watch.active_count() < len(items):
            self.loss_watch = watch  # (the weights are read from it: images excluded earlier sit out from the start)
            self._refresh_batcher_weights()
        return watch

    def _resume_loss_watch(self, step: int) -> None:
        """The loss watch goes on where the resumed training state left it, so a throttled image is not trained at the
        full rate again for the epochs its verdict takes to come back."""
        state, self.resumed_loss_watch = self.resumed_loss_watch, None
        if not state:
            log.info("Loss watch: the training state holds no record of it (saved without it, or by an earlier "
                     "version), so every image starts as new")
            return
        kept = self.loss_watch.load_state_dict(state)
        log.info("Loss watch: %d of %d images go on with their record from the training state (epoch %d)%s", kept,
                 len(self.loss_watch.stats), self.loss_watch.epoch,
                 "" if kept == len(self.loss_watch.stats) else "; the others start as new (new here, or their caption "
                                                               "changed)")
        self._refresh_batcher_weights()  # (images excluded since then sit out)
        self.status.update(loss_watch=self.loss_watch.summary(step))

    def _split_holdout(self, cfg, items) -> list:
        """holdout_images: the photos kept out of training leave `items` (with everything made from them) and wait in
        self.holdout_items for the sweeps. Raises ValueError when the set is too small for it. In a race this runs
        once over the shared items, before each configuration's items are made from them: the same photos are held out
        of every configuration. A resumed run holds out the photos its training state names (regionsweep.keep_holdout)."""
        self.holdout_items = []
        if not cfg.holds_out():
            return items
        if self.region_watch_off:
            log.warning("Held-out pictures are off: no parts maps (%s); every photo trains", self.region_watch_off)
            return items
        photos = len({str(it.image) for it in items if regionsweep.whole_photo(it)})
        n = cfg.holdout_count(photos)
        regionsweep.check_holdout(
            photos, n, "holdout_percent" if cfg.holdout_percent > 0 else "holdout_images")
        state = self._saved_state(cfg)
        saved = state.get("holdout") if state else None  # (None: a fresh run, or a state from before they were kept)
        same = None
        if saved:
            was = state.get("config") or {}
            same = regionsweep.keep_holdout(items, saved, n, changed=any(
                float(was.get(k) or 0) != float(getattr(cfg, k)) for k in ("holdout_images", "holdout_percent")))
        elif cfg.holdout_percent > 0:
            log.info("Held out %g%% of %d photos = %d", cfg.holdout_percent, photos, n)
        train, held = regionsweep.split_holdout(items, n, same)
        self.holdout_items = held
        if state is not None:
            self._holdout_resume_note(cfg, items, {str(it.image) for it in held}, saved)
        names = sorted({Path(str(it.image)).name for it in held})
        log.info("Held out of training: %d photos (%s), with %d items made from them; %d items train", len(names),
                 ", ".join(names), len(items) - len(train) - len(held), len(train))
        return train

    def _holdout_resume_note(self, cfg, items, held: set[str], saved) -> None:
        """A warning when a resumed run holds out other photos than the run its training state comes from. saved: the
        state's own list; None in a state from before it was kept: that run's last sweep says which it held out."""
        if saved is not None:
            what = regionsweep.holdout_changes(items, held, saved)
        else:
            swept = (regionsweep.read(state_folder(cfg.resume_state).parent) or {}).get("held") or []
            what = regionsweep.swept_changes(held, swept)
        if what:
            log.warning("Held-out photos: not the same as in the run this training state comes from (%s)", what)

    def _setup_sweep(self, cfg, step: int) -> None:
        """The region sweep over the training pictures and the held-out ones, or nothing when it is off or cannot
        run. In a race every configuration owns one (_race_make_sweep, built when it starts); this takes the one of
        the configuration that trains now."""
        self.sweep = None
        if not cfg.wants_region_sweep():
            return
        if self.race_rows is not None:
            active = getattr(getattr(self, "race", None), "active", None)
            self.sweep = None if active is None else active.state.get("sweep")
            return
        if self.region_watch_off or self.batcher is None:
            return
        resume = bool(cfg.resume_state) and step > 0
        if not resume:  # (a plain run's sweep is fresh: no race configuration's files from an earlier run)
            self._clear_sweep_files(plain=False)
        self.sweep = self._make_sweep(cfg, resume=resume, resume_step=step if resume else None)

    def _sweep_pictures(self, train_items, cfg) -> tuple[list, list]:
        """(the training pictures, the held-out ones) a sweep reads: every photo once (not its crops or flips), the
        held-out ones of the training pictures' resolution when there are some."""
        def unique(pictures) -> list:
            seen, out = set(), []
            for it in pictures:
                if regionsweep.whole_photo(it) and str(it.key) not in seen:
                    seen.add(str(it.key))
                    out.append(it)
            return out

        pinned = Trainer._sweep_side(self, cfg)
        if pinned is not None:  # (step_up_holdout: one resolution for the whole run, not the stage's)
            every = list(getattr(self, "all_items", None) or []) + list(getattr(self, "reg_items", None) or [])
            train_items = [it for it in every or train_items if it.side == pinned]
        train = [] if cfg.region_sweep_pictures < 0 else unique(train_items)
        side = pinned or (train[0].side if train else (train_items[0].side if train_items else 0))
        held = unique([it for it in self.holdout_items if it.side == side] or self.holdout_items)
        return train, held

    def _sweep_side(self, cfg) -> int | None:
        """The one resolution (side) the sweeps read at when the run's own changes: with step_up_holdout the highest of
        the run's, from the first step to the last, so every reading stays against a first sweep at that size. None:
        the batcher's pictures, as without it."""
        sides = list(getattr(self, "sides", None) or [])
        return int(sides[-1]) if cfg.step_up_by_holdout() and sides else None

    def _make_sweep(self, cfg, resume: bool = False, tag: str = "", extra: dict | None = None, label: str = "",
                    copies: int | None = None, resume_step: int | None = None):
        """A RegionSweep over the batcher's training pictures and the held-out ones, or None when it cannot run
        (logged). tag / extra / label: a race configuration's own sweep (its files, its row keys, its name in the log);
        copies: see _maps_epoch_steps. resume_step: the step a resumed run goes on from."""
        from .regions import load_region_map

        reader = reader_of(getattr(self, "arch", None))  # (how this family's model is read: noise, or hidden codes)
        try:
            def probe(it, held: bool) -> dict:
                rm = load_region_map(it.region_path) if it.region_path is not None else None
                parts = None if rm is None else rm.parts
                ignore = getattr(it, "ignore_mask", None)
                if ignore is not None:  # (what is painted over never trains: a sweep reads the rest alone, or its
                    # region would look as if it lagged; the photo is read unmirrored here)
                    parts = trained_parts(parts, ignore_cells(ignore, it.width, it.height, it.src_box))

                # (the paths: the second GPU's process rebuilds `load` from them, maps_async / sweep_async)
                return {"key": str(it.key), "held": held, "parts": parts,
                        "load": lambda: regionsweep.load_picture(self.arch, it.latent_path, it.text_path),
                        "latent_path": str(it.latent_path), "text_path": str(it.text_path)}

            train, held = self._sweep_pictures(self.batcher.items, cfg)
            probes = [probe(it, False) for it in train] + [probe(it, True) for it in held]
            every = cfg.region_sweep_steps(self._maps_epoch_steps(copies)[0])
            # (a race's sweeps are report only: no patience, so none of them ever asks to stop)
            levels = regionsweep.LOOKAHEAD_SIGMAS if not tag and cfg.lookahead_holdout_on() else regionsweep.SIGMAS
            staged = not tag and cfg.step_up_by_holdout()  # (its stop replaces holdout_patience, as the probes' does
            #                                                  likeness_patience; never in a race, which refuses it)
            sweep = regionsweep.RegionSweep(self.job_dir, probes, every, rotate=max(0, cfg.region_sweep_pictures),
                                            resume=resume,
                                            patience=0 if tag or staged else cfg.holdout_patience, tag=tag,
                                            extra=extra, sigmas=levels, reader=reader,
                                            side=self._sweep_side(cfg) if staged else None, stages=staged,
                                            resume_step=resume_step)
            missing = len(probes) - len(sweep.probes)
            log.info("Region sweep on%s: %d training pictures%s and %d held-out, every %d steps%s at %d fixed %ss%s%s",
                     f" for {label}" if label else "", len([p for p in sweep.probes if not p["held"]]),
                     f" ({cfg.region_sweep_pictures} in turn per sweep)" if cfg.region_sweep_pictures > 0 else "",
                     len([p for p in sweep.probes if p["held"]]), every, " of its own" if label else "",
                     len(sweep.sigmas), reader.level_noun,
                     f"; {missing} without a parts map left out" if missing else "",
                     "; no saved state for this resume, so it counts from here" if sweep.late else "")
            if staged:
                log.info("Region sweep: every picture is read at %g MP, the highest resolution, at every stage "
                         "(step_up_holdout)%s", side_to_mp(sweep.side),
                         "; holdout_patience is replaced by step_up_stop_patience at the highest resolution"
                         if cfg.holdout_patience > 0 else "")
            return sweep if sweep.probes else None
        except Exception as e:  # noqa: BLE001
            log.warning("Region sweeps%s could not start; training goes on without them (%s: %s)",
                        f" of {label}" if label else "", type(e).__name__, str(e)[:200])
            return None

    def _setup_block_audit(self, cfg, model, injected, step: int) -> None:
        """The block audit (blockaudit.py), or nothing when it is off or cannot run. Its groups are cut from the
        trained model's blocks and apply to every copy that renders by module name."""
        from .likeness import probe_seed_count

        self.block_audit = None
        if cfg.block_audit_every <= 0:
            return
        if self.controller is None or (self.face_scorer is None and self.body_scorer is None):
            log.warning("block_audit_every is on, but there are no working likeness probes to read: no block audit")
            return
        try:
            groups = blockaudit.build_groups(blockaudit.block_map(self.arch.compile_blocks(model), injected),
                                             cfg.block_audit_groups)
            if not groups:
                log.warning("Block audit: the model has no adapter layers to switch off: no block audit")
                return
            audit = blockaudit.BlockAudit(self.job_dir, cfg.block_audit_every, cfg.block_audit_groups,
                                          cfg.block_audit_seeds, resume=bool(cfg.resume_state) and step > 0)
            kept = audit.set_groups(groups, step)
            n = probe_seed_count(cfg, 1)
            seeds = min(n, cfg.block_audit_seeds or n)
            kinds = sum(1 for k, sc in (("face", self.face_scorer), ("body", self.body_scorer)) if sc is not None
                        and getattr(cfg, f"probe_{k}_prompt"))
            log.info("Block audit on: after every %d probe(s) the likeness prompts render again with each of %d "
                     "groups (%s) switched off, %d seed(s) each: %d extra renders per audit. Report only, training "
                     "does not change%s%s", audit.every, len(groups),
                     ", ".join(f"{g['name']} {g['span']}" for g in groups), seeds, len(groups) * seeds * kinds,
                     f" (the probe's seeds are {n}: the audit uses its first {seeds})" if cfg.block_audit_seeds > n
                     else "", "" if kept else "; the saved audits were cut differently, so they start again")
            self.block_audit = audit
        except Exception as e:  # noqa: BLE001
            self.block_audit = None
            log.warning("The block audit could not start; training goes on without it (%s: %s)", type(e).__name__,
                        str(e)[:200])

    def _block_audit_after_probe(self, model, step: int) -> None:
        """Right after a normal probe was scored and acted on (in the weight average's context): the audit when it is
        due. Never raises; a failure turns the audits off."""
        audit = self.block_audit
        if audit is None or self.last_probe is None or not audit.tick(step):
            return
        try:
            self._run_block_audit(model, step)
        except Exception as e:  # noqa: BLE001
            audit.fail(step, e)
        finally:
            free_cuda()
            self.status.update(stage="training")

    @torch.no_grad()
    def _run_block_audit(self, model, step: int) -> None:
        """Render the likeness prompts once per block group with that group off, at the normal probe's seeds, and keep
        each group's credit (the probe's score less the ablated one, per seed, paired). Changes nothing else: no
        controller update, no record, no weights."""
        from . import promptcheck
        from .likeness import probe_seed_count

        audit, cfg = self.block_audit, self.cfg
        t0 = time.time()
        _, _, _, normal_seeds = self.last_probe
        n = probe_seed_count(cfg, step)
        n_seeds = min(n, cfg.block_audit_seeds or n)
        normal = {k: list(normal_seeds.get(k) or [])[:n_seeds] for k in ("face", "body", "gold")}
        specs = [c for c in promptcheck.checks(cfg) if not c.extra and c.expect]
        refs = getattr(self.controller, "check_ref", None) or None
        frames = {k: v[:n_seeds] for k, v in (normal_seeds.get("frames") or {}).items() if k in ("face", "body")}
        base = promptcheck.tally(specs, frames, refs) if specs and frames else {}
        norm = self.controller.norm if self.controller.normalize else None
        out, renders = [], 0
        self.status.update(stage=f"block audit (step {step})")
        self._free_for_rendering()
        with lora_mod.frozen_adapters(), self._sampling_slots(model, step) as slots:
            # the slots' own models (the training copies, or the sampling model and its copies): same names in each
            wrappers = [{name: m for name, m in sl.model.named_modules() if isinstance(m, lora_mod.LoRALinear)}
                        for sl in slots]
            for g in audit.groups:  # a name missing on a rendering copy would leave its layers on: a credit of ~0
                lost = sum(1 for w in wrappers for n in g["modules"] if n not in w)
                if lost:
                    raise RuntimeError(f"{lost} of group {g['name']}'s adapter layers are not on a model that renders")
            for i, g in enumerate(audit.groups, 1):
                with lora_mod.switched_off(wrappers, g["modules"]):
                    _, _, images, got = self._probe_with(slots, step, tag=blockaudit.image_tag(i, step),
                                                         n_seeds=n_seeds, check=bool(base))
                renders += len(images)
                check = promptcheck.tally(specs, got.get("frames") or {}, refs) if base else {}
                out.append({"name": g["name"], "span": g["span"], "blocks": g["blocks"], "modules": len(g["modules"]),
                            "credit": blockaudit.credit(normal, got, norm),
                            "frame": blockaudit.frame_credit(base.get("drift_share"), check.get("drift_share"))})
            wrappers = None  # (they hold the sampling copies' weights, which go as the slots close)
        means = {k: [x for x in vals if x is not None] for k, vals in normal.items()}
        row = {"step": int(step), "seeds": n_seeds, "renders": renders, "seconds": round(time.time() - t0, 1),
               "normal": {k: round(sum(v) / len(v), 3) for k, v in means.items() if v},
               "normalized": norm is not None, "groups": out}
        row["line"] = blockaudit.describe(row)
        audit.record(row)
        log.info("Block audit at step %d: %s", step, row["line"])
        self.status.update(block_audit={**row, "history": [{"step": r["step"], "groups": [
            {"name": g["name"], "credit": {k: v.get("mean") for k, v in (g.get("credit") or {}).items()}}
            for g in r["groups"]]} for r in audit.history[-100:]]})

    def _run_sweep(self, model, injected, step: int) -> None:
        """One sweep, then what follows from it: the watch's sweep readings, the held-out best file, the stop. With
        sweep_async it is queued on the second GPU instead and followed when its readings are in."""
        if self.sweep is None:
            return
        if self.sweep.tag and self.race is not None and self.race.active is not None:
            # a race configuration's own sweep, read while it is swapped in: in-process, report only (see _race_sweep_run)
            self._race_sweep_run(self.race.active, model, step, averaged=self._averaged)
            return
        if self._analysis_start("sweep", step, injected, model=model):
            return
        self.status.update(stage=f"region sweep (step {step})")
        self._free_for_rendering()
        try:
            row = self.sweep.run(step, step / self._maps_epoch_steps()[0], model, norm_device(self.replicas[0][2]),
                                 averaged=self._averaged)
        finally:
            free_cuda()
            self.status.update(stage="training")
        if row is None:
            return
        self._sweep_after(row, injected, step)

    # ------------------------------------------------------------ region sweeps in a race (report only)
    def _race_sweep_plan(self, items) -> None:
        """At the start of a race: what its region sweeps cost, and what stays off. Every configuration gets its own
        sweep (_race_make_sweep) over the same pictures and the same held-out photos."""
        cfg = self.race_base
        if not cfg.wants_region_sweep():
            return
        self._clear_sweep_files(plain=True)  # (a race starts fresh: nothing of an earlier run in this folder)
        if self.region_watch_off:
            log.warning("Region sweeps are off: no parts maps (%s)", self.region_watch_off)
            return
        train, held = self._sweep_pictures(items, cfg)
        n = len(self.race.variants)
        log.info("Region sweeps in the race: %d configurations, each with its own sweep of %d training pictures%s and "
                 "%d held-out, every %s of its own steps (%d forward passes per sweep of each), measured "
                 "against its own first sweep. Report only: they never stop or steer the race, and the winner's "
                 "goes on in its own region_sweep.race<i> files after the others leave", n, len(train),
                 f" ({cfg.region_sweep_pictures} in turn per sweep)" if cfg.region_sweep_pictures > 0 else "",
                 len(held), cfg.region_sweep_text(),
                 ((min(len(train), cfg.region_sweep_pictures) if cfg.region_sweep_pictures > 0 else len(train))
                  + len(held)) * len(regionsweep.SIGMAS))
        if cfg.holdout_patience > 0 or cfg.holdout_track_best:
            log.info("In a race holdout_patience and holdout_track_best are off (the sweeps only report), and they "
                     "stay off for the winner that trains on alone")
        if cfg.sweep_async:
            log.info("Race sweeps run on the training GPU (sweep_async is not used in a race)")

    def _race_first_sweep(self, model, injected, step: int) -> None:
        """A configuration that has just taken over (turn-taking race): its first sweep, at its own step 0, before it
        trains. Later sweeps follow the main loop's schedule on its own step count."""
        if self.sweep is not None and self.sweep.due(step):
            self._side_job(f"Region sweep at step {step}", lambda: self._run_sweep(model, injected, step))
            model.train()

    def _race_make_sweep(self, v) -> None:
        """A race configuration's own sweep, built when it starts (its image queue is there): its first sweep is at its
        own step 0, then every sweep_every_epochs of its own epochs. Region watch and steering stay off in a race, so
        nothing reads it but the Monitor and the report."""
        cfg = v.cfg
        if not cfg.wants_region_sweep() or self.region_watch_off or self.batcher is None:
            return
        copies = 1 if getattr(self, "race_parallel", False) else None
        sweep = self._make_sweep(cfg, tag=f"race{v.idx}", extra={"config": v.name, "index": v.idx}, label=v.name,
                                 copies=copies)
        v.state["sweep"] = sweep
        v.state["sweep_epoch"] = self._maps_epoch_steps(copies)[0]

    def _race_sweep_run(self, v, model, step: int, averaged=None) -> None:
        """One sweep of race configuration v, at its own step: the configuration's weights are in the model's wrappers
        (swapped in, with `averaged` its weight average; or loaded by _rp_load_render). A failure turns off this
        configuration's sweeps only."""
        sweep = v.state.get("sweep")
        if sweep is None:
            return
        try:
            self.status.update(stage=f"region sweep of {v.name} (step {step})")
            self._free_for_rendering()
            try:
                row = sweep.run(step, step / max(1, v.state.get("sweep_epoch", 1)), model,
                                norm_device(self.replicas[0][2]), averaged=averaged)
            finally:
                free_cuda()
                self.status.update(stage="training")
            if row is None:
                self._race_sweep_publish(v)  # (the entry says the sweeps are off now)
                return
            log.info("Region sweep [%s] at step %d: %s", v.name, step, regionsweep.describe(row))
            self._race_sweep_publish(v, row)
        except Exception as e:  # noqa: BLE001
            self._race_sweep_failed(v, step, e)

    def _race_sweep_failed(self, v, step: int, e) -> None:
        """Anything going wrong around a race sweep (reading, loading weights, publishing): this configuration's
        sweeps are off for the rest of the run, with the usual warning; training goes on."""
        sweep = v.state.get("sweep")
        if sweep is None:
            return
        if not sweep.failed:
            sweep.fail(step, e)
        with contextlib.suppress(Exception):
            self._race_sweep_publish(v)

    def _clear_sweep_files(self, plain: bool, race: bool = True) -> None:
        """Delete old sweep files from the job folder (a reused folder must not show an earlier run's sweeps as this
        run's): the race configurations' region_sweep.race*.json / .jsonl, and with plain the plain pair too. Only
        this folder, never on a resume."""
        names = []
        if race:
            names += [p.name for pat in ("region_sweep.race*.json", "region_sweep.race*.jsonl")
                      for p in self.job_dir.glob(pat)]
        if plain:
            names += list(regionsweep.file_names())
        for name in names:
            with contextlib.suppress(OSError):
                (self.job_dir / name).unlink()

    def _race_sweep_publish(self, v, row: dict | None = None, **flags) -> None:
        """status.json region_sweep_race: {"configs": [{"index", "config", the latest sweep's row, "line", "history"}]},
        one entry per configuration that has swept, updated after each of its sweeps (the others kept). A dropped
        configuration keeps its entry, marked "dropped" (or "finished" when it trained all its steps)."""
        sweep = v.state.get("sweep")
        if sweep is None:
            return
        entries = self.__dict__.setdefault("race_sweep_entries", {})
        entry = entries.get(v.idx, {"index": v.idx, "config": v.name})
        if row is not None:
            entry.update(row)
            entry.update(line=regionsweep.describe(row),
                         history=[{k: r[k] for k in ("step", "train", "held")} for r in sweep.history[-200:]])
        if sweep.failed:
            entry["failed"] = True
        entry.update(flags)
        if len(entry) > 2:
            entries[v.idx] = entry
        self.status.update(region_sweep_race={"configs": [entries[i] for i in sorted(entries)]})

    def _sweep_after(self, row: dict, injected, step: int, state: dict | None = None, where: str = "",
                     split: dict | None = None) -> None:
        """What follows a recorded sweep (here, or read on the second GPU: `state` is then the LoRA it read, `where`
        says so in the log): the log line, the Monitor, the region watch, the held-out best file, the stop. split
        (sweep_split): how its pictures were divided, for the Monitor."""
        cfg = self.cfg
        log.info("Region sweep at step %d%s: %s", step, where, regionsweep.describe(row))
        self.status.update(region_sweep={**row, "line": regionsweep.describe(row),
                                         **({"split": split} if split else {}),
                                         "history": [{k: r[k] for k in ("step", "train", "held")}
                                                     for r in self.sweep.history[-200:]]})
        if self.region_watch is not None:
            self.region_watch.set_sweep(self.sweep.contrasts(), row["gap"], row["flat"],
                                        learned=regionsweep.learned_by_picture(self.sweep))
        if row["new_best"] and cfg.holdout_track_best:
            if state is None:
                self._save_holdout_best(injected, step, row["best"][0])
            else:  # the best is the weights that were read, not training's newer ones (already the average)
                live = lora_mod.lora_state(injected)
                lora_mod.mirror_lora(lora_mod.lora_snapshots(state), injected)
                try:
                    self._save_holdout_best(injected, step, row["best"][0], averaged=False)
                finally:
                    lora_mod.mirror_lora(lora_mod.lora_snapshots(live), injected)
        if row["stop"]:
            self.holdout_stop = True
        if row.get("stage_counts"):  # step_up_holdout follows this: the loop acts on it (_su_tick)
            self.su_queue.append((step, row))
        if getattr(self, "la_source", "probes") == "holdout":  # Keel's lookahead follows this: the loop acts on it
            self.la_queue.append((step, row, state))  # (with the live weights in place, not here)

    def _save_holdout_best(self, injected, step: int, score: float, averaged: bool = True) -> None:
        """Write the held-out best LoRA: the weight average of `injected`, or with averaged=False its weights as they
        are (they already are the scored average)."""
        cfg = self.cfg
        if getattr(self, "ft", None) is not None:
            path = self._finetune_save(step, True, label="_holdout_best")
        else:
            path = self.job_dir / f"{cfg.job_name}_holdout_best.safetensors"
            with self._averaged() if averaged else contextlib.nullcontext():
                path = self._save_adapter(injected, path, {**self._save_meta(step), "holdout_best": f"{score:.4f}"},
                                          cfg.lora_save_dtype)
        log.info("New best held-out subject score %.1f%% at step %d -> %s", 100 * score, step,
                 self._shown_files(path))
        self._note_saved(path)

    def _boost_epoch_batches(self, cfg) -> int:
        """Batches in an epoch for Element boost's schedule, fixed for the whole run as Fizgig's len(loader) is: the
        first resolution stage's batcher, built the same way on a resume (nothing is stored; the dataset and the
        settings give it again). A resume into a later step-up stage builds the first stage's batcher aside."""
        if cfg.resolution_step_up and self.res_stage != 0 and self.sides:
            items = items_for_side(self.all_items, self.sides[0])
            reg = items_for_side(list(getattr(self, "reg_items", None) or []), self.sides[0])
            lg = logging.getLogger(BucketBatcher.__module__)  # (the batcher says its buckets: not twice)
            level = lg.level
            lg.setLevel(logging.WARNING)
            try:
                first = BucketBatcher(items + reg, cfg.batch_size, cfg.seed, reg_per_epoch=cfg.reg_per_epoch,
                                      dataset_samples={str(Path(sp.path)): sp.samples for sp in cfg.dataset_specs()
                                                       if sp.samples > 0})
            finally:
                lg.setLevel(level)
            n = first.batches_per_epoch()
        else:
            n = self.batcher.batches_per_epoch() if self.batcher is not None else 1
        log.info("Element boost: an epoch is %d batches (counted once, at the start of the run)", n)
        return n

    def _note_element_boost(self, cfg, step: int) -> None:
        """Element boost, once per step in the main loop: the batches in an epoch for the schedule (work_batch reads
        it), and one log line when the boost turns on or off, ends, or (the first step, a resume too) where it stands."""
        if self.region_watch_off:
            return
        self.boost_per_step = per = max(1, cfg.gradient_accumulation * len(self.replicas))
        bpe = self.boost_bpe.get(id(cfg))
        if bpe is None:
            bpe = self.boost_bpe[id(cfg)] = self._boost_epoch_batches(cfg)
        batch = step * per
        ph = elementboost.phase(batch, bpe, cfg)
        key = id(cfg)
        if self.boost_phase.get(key) == ph:
            return
        first = key not in self.boost_phase
        self.boost_phase[key] = ph
        where = f"step {step + 1} (batch {batch + 1}, epoch {batch // bpe + 1})"
        if ph == "on":
            log.info("Element boost: on at %s, %s x%g, %d batches%s", where, "+".join(elementboost.parse_areas(
                cfg.element_boost_areas)), cfg.element_boost_weight, elementboost.stretch_batches(bpe, cfg),
                " (a resumed run carries on its schedule)" if first and step else "")
        elif ph == "normal":
            log.info("Element boost: off at %s for %d batches (a normal stretch)", where,
                     elementboost.stretch_batches(bpe, cfg))
        else:
            log.info("Element boost: ended at %s, the rest of the run trains without it", where)

    def _make_region_watch(self, items, step: int):
        """The region watch (observe only), or None: off, a race, or no parser for the parts maps."""
        cfg = self.cfg
        fixed = regionwatch.parse_class_weights(cfg.region_class_weights)
        if fixed and not self.region_watch_off:
            log.info("Region class weights on: %s (mean 1 per picture; a region left out stays at 1)",
                     ", ".join(f"{r} x{w:g}" for r, w in fixed.items()))
        if not cfg.wants_region_watch():
            return None
        refuse_without_velocity(getattr(self, "arch", None), "region_watch")
        if self.race_rows is not None:
            log.info("Region watch%s is off for a race (its configurations take turns on one model)",
                     " and region steering" if cfg.region_steer else "")
            return None
        if self.region_watch_off:
            return None
        steer = cfg.region_steer_settings()
        resume = bool(cfg.resume_state) and step > 0
        watch = regionwatch.RegionWatch(items, self.job_dir, resume=resume, steer=steer,
                                        resume_step=step if resume else None)
        rules = [] if not watch.steer else [text for text, on in (
            (f"cap {steer['cap']:g}", steer["cap"] > 0), (f"ahead {steer['ahead']:g}", steer["ahead"] > 0),
            (f"boost {steer['boost']:g}", steer["boost"] > 0), (f"prior {steer['prior']:g}", steer["prior"] > 0),
            (f"holdout {steer['holdout']:g}", steer["holdout"] > 0),
            (f"subject ahead {steer['subject_ahead']:g}", steer["subject_ahead"] > 0),
            ("reading the sweeps", steer["signal"] == "sweep")) if on]
        log.info("Region watch on: %d pictures, the loss per region read from the training steps (%s)%s",
                 len(watch.stats),
                 f"steering {' and '.join(steer['regions'])}: {', '.join(rules)}, lowest weight {steer['min']:g}, "
                 f"step {steer['step']:g}" if watch.steer else "observe only",
                 "; no saved state for this resume, so it counts from here" if watch.late else "")
        if watch.steer_off:
            log.warning("Region steering is off for this run (%s): the watch still observes", watch.steer_off)
        return watch

    # ------------------------------------------------------------ training resolutions
    def _stage_label(self) -> str:
        side = self.sides[self.res_stage] if self.sides else self.cfg.resolution
        if self.cfg.resolution_step_up:
            return f"{side_to_mp(side):g} MP (stage {self.res_stage + 1}/{len(self.sides)})"
        return describe_sides(self.cfg)

    def _log_background_kept(self, items, backend: str) -> None:
        """background_kept's start-of-run line: how many pictures have a person mask to thin around (read from the
        region maps' metadata alone), and which backend made the masks built this run."""
        from . import regions as R

        cfg = self.cfg
        n_all = n_person = 0
        for it in items:
            path = getattr(it, "region_path", None)
            if path is None or getattr(it, "frames", 1) > 1:
                continue
            n_all += 1
            meta = R._map_meta(path) if path.exists() else None
            n_person += bool(meta and meta.get("has_person") == "1")
        if n_person == 0:
            log.warning("background_kept %s has no person masks to thin around (person masks: %s): every step runs "
                        "every token", cfg.background_kept, backend)
            return
        patch = _thin_patch(self)  # (MiniMax-H3-Image / P-H3-Image: the ring is counted in their 2x2-cell tokens)
        ring = (f"{thinning.RING}-cell ring" if patch == 1 else
                f"{thinning.RING}-token ring, {thinning.RING * patch} cells wide: a token is {patch} x {patch} cells")
        log.info("Background kept: %s, re-drawn every step (the person and a %s always run); %d of %d "
                 "pictures have a person mask (person masks: %s) and are thinned, the others train whole",
                 thinning.WORDS.get(cfg.background_kept, cfg.background_kept), ring, n_person, n_all, backend)

    def _draw_keep(self, regions, text_len: int, frac: float, step: int, bk: int) -> None:
        """background_kept: set regions.keep, this batch's kept image tokens (thinning.pick), or None when it trains
        whole: no person mask in its region map (a face box alone, nothing found, a regularisation picture's uniform
        map), or nothing would be left out. Drawn on the CPU maps from a generator of its own (thinning.draw_seed), so
        the run's noise and sigmas are the same as with all, and a resume or a retried step draws the same tokens.

        The picker works on the model's token grid (the family's patch factor, capabilities.BACKGROUND_KEPT):
        regions.token_keep is the tokens the model runs, regions.keep their cells in the model's output order (the
        same tensor at one cell per token). A cell grid that does not divide into tokens trains whole."""
        stats = self.thin_stats
        regions.keep = regions.token_keep = None
        patch = _thin_patch(self)
        whole = len(regions.meta) != 1 or not regions.meta[0].has_person
        if not whole:  # (the maps are read only for a picture with a person mask, as before the patch factor)
            cells = ~regions.prior[0, 0]  # the person's cells and the face box (regions.build_weight_map)
            whole = bool(cells.shape[-2] % patch or cells.shape[-1] % patch)  # (H3 buckets are whole tokens: a guard)
        if whole:
            if stats is not None:
                stats.whole += 1
            return
        subject = thinning.token_subject(cells, patch)  # on the token grid
        gen = torch.Generator().manual_seed(thinning.draw_seed(self.cfg.seed, step, bk))
        keep = thinning.pick(subject, text_len, frac, gen)
        regions.token_keep = keep
        regions.keep = None if keep is None else thinning.token_cells(keep, subject.shape[-1], patch)
        total = int(subject.numel())  # (tokens: the log line's "image tokens")
        kept = total if keep is None else int(keep.numel())
        weight = 1.0 if keep is None else thinning.kept_weight_share(regions.weight, regions.keep)
        if stats is not None:
            stats.add(kept, total, float(subject.float().mean()), weight)
            if stats.due():
                log.info("%s", stats.line(kept, total, text_len, weight))

    def _slow_check(self, step: int, seconds: float, elements: int, counts: bool) -> None:
        """Feed a finished step to the slowdown watch; on a new level, log it and tell the status. Off for races (their
        configurations differ in speed, and parallel lanes share one lockstep time). Never stops a run."""
        try:
            watch = getattr(self, "slowwatch", None)
            if watch is None or not counts or self.race_parallel or self.race is not None:
                return
            level = watch.feed(seconds, elements)
            if level is None:
                return
            text = slow_message(watch.seconds_now, watch.ratio)
            log.warning(text)
            self.status.update(slowdown={"level": level, "ratio": round(watch.ratio, 2),
                                         "seconds": round(watch.seconds_now, 2), "step": step, "message": text})
        except Exception as e:  # noqa: BLE001
            log.debug("slowdown watch skipped: %s", e)

    def _every_to_steps(self, cfg) -> None:
        """Each of save_every, save_state_every, sample_every and probe_every whose own unit is epochs becomes steps,
        once, from the first batcher this run builds (a later one, a resolution step-up's, keeps them). The values are
        changed on the live config only (the unit then reads steps, so nothing converts twice): config.yaml was written
        before and keeps the user's epochs, so a resume or restart converts again from the same numbers."""
        if all(getattr(cfg, unit) != "epochs" for unit in EVERY_KEYS.values()):
            return
        spe = self._maps_epoch_steps()[0]
        notes = []
        for key, label in (("save_every", "Saves"), ("save_state_every", "Training states"),
                           ("sample_every", "Samples"), ("probe_every", "Likeness probes")):
            n = int(getattr(cfg, key) or 0)
            if getattr(cfg, EVERY_KEYS[key]) == "epochs" and n > 0:
                setattr(cfg, key, cfg.every_in_steps(key, spe))
                notes.append(f"{label.lower()} every {n} epoch{'s' if n != 1 else ''} = {getattr(cfg, key)} steps")
            setattr(cfg, EVERY_KEYS[key], "steps")
        if notes:
            log.info("%s (%d steps per epoch)", "; ".join(notes).capitalize(), spe)
        self.status.update(steps_per_epoch=spe)

    def _enter_stage(self, stage: int, step: int, initial: bool = False, carry_reg: bool = True) -> None:
        """Build the batcher for a resolution stage (all resolutions at once unless resolution_step_up). carry_reg:
        the regularisation pictures go on with the pass the queue before this one was in (a rebuild of the same
        run's queue); off for a race configuration's first queue, which the queue before it is not its own."""
        cfg = self.cfg
        self.res_stage = max(0, min(stage, len(self.sides) - 1))
        if not initial and getattr(self, "slowwatch", None) is not None:
            self.slowwatch.reset()  # a new resolution is a new baseline: the last stage's warning goes too
            with contextlib.suppress(Exception):
                self.status.update(slowdown=None)
        if cfg.resolution_step_up:
            items = items_for_side(self.all_items, self.sides[self.res_stage])
            if not items:
                raise ValueError(f"No dataset items for resolution stage {self.res_stage}")
        else:
            items = self.all_items
        reg = list(getattr(self, "reg_items", None) or [])  # the regularisation dataset's pictures of this stage
        if reg and cfg.resolution_step_up:
            reg = items_for_side(reg, self.sides[self.res_stage])
        old = getattr(self, "batcher", None)
        self.batcher = BucketBatcher(items + reg, cfg.batch_size, cfg.seed + step, reg_per_epoch=cfg.reg_per_epoch,
                                     dataset_samples={str(Path(sp.path)): sp.samples for sp in cfg.dataset_specs()
                                                      if sp.samples > 0})
        if reg:
            if carry_reg:
                self.batcher.carry_reg_pass(old)
            n_reg, n_all = self.batcher.reg_images(), self.batcher.epoch_images()
            log.info("Regularisation: an epoch trains %d subject and %d regularisation pictures (of %d in the folder "
                     "at this size, a different handful each epoch): %.0f%% of the steps go to regularisation "
                     "pictures, so the subject trains on %.0f%% of the steps it would without them", n_all - n_reg,
                     n_reg, len(reg), 100 * n_reg / max(1, n_all), 100 * (n_all - n_reg) / max(1, n_all))
            self.status.update(reg_images=len({it.image for it in reg}), reg_per_epoch=n_reg)
        self.batch_iter = iter(self.batcher)
        self._refresh_batcher_weights()
        # (as functions: tests call _enter_stage on a stand-in)
        Trainer._loss_watch_epoch(self, getattr(self, "loss_watch", None))
        Trainer._every_to_steps(self, cfg)
        if self.balancer is not None and not initial:  # a new resolution changes the GPUs' speeds: measure again
            self.balancer.reset()
            self.status.update(dp_counts=self.balancer.counts)
        if cfg.resolution_step_up and not initial:
            log.info("Resolution step-up: now training at %s from step %d (%d items)", self._stage_label(), step,
                     len(items))
        self.status.update(resolution=self._stage_label(), res_stage=self.res_stage, res_stages=len(self.sides))

    def _loss_watch_epoch(self, watch) -> None:
        """The loss watch's epoch is one epoch of the image queue that trains now: every resolution and repeat of a
        picture, the present stage's resolution alone in a resolution step-up, at most its cap of a dataset that has
        one."""
        if watch is not None and getattr(self, "batcher", None) is not None:
            watch.set_queue(self.batcher.samples_per_epoch())

    # ------------------------------------------------------------ block swap (see blockswap.py)
    def _setup_block_swap(self, cfg, model) -> None:
        from .blockswap import BlockSwap

        n = len(model.layers)
        k = min(int(cfg.block_swap), n - 1)
        if k < cfg.block_swap:
            log.warning("block_swap %d is more than the %d blocks allow: %d swapped", cfg.block_swap, n, k)
        self.status.update(stage="setting up block swap")
        self.block_swap = BlockSwap(model, range(k), self.devices[0])
        model._rz_block_swap = self.block_swap  # set_extras_enabled resets its prefetch (rulztrainer.lora)
        log.info("Block swap: the frozen weights of blocks 0-%d (%d of %d) stay in RAM, %.1f GB pinned, and stream to "
                 "%s as each block runs (prefetching the next; %.1f GB swapped, %.1f GB of page-locked RAM taken)",
                 k - 1, k, n, self.block_swap.pinned_bytes / 1e9, self.devices[0], self.block_swap.bytes / 1e9,
                 self.block_swap.locked_bytes / 1e9)

    def _setup_ffn_chunks(self, cfg) -> int:
        """ffn_chunk_rows (MiniMax H3 family, h3/model.py MLP): the main blocks' feed-forward runs that many tokens at a
        time, each piece recomputed in the backward. Not in block-swapped blocks: their weights go back to RAM as the
        block's forward ends, and a piece's recompute runs later, in the block's backward. Returns the number of
        blocks chunked per model copy."""
        n_on = n_swapped = 0
        for r, (m, _, _) in enumerate(self.replicas):
            for blk in getattr(m, "blocks", ()):
                mlp = getattr(blk, "mlp", None)
                if not hasattr(mlp, "chunk_rows"):
                    continue
                if hasattr(blk, "_rz_swap_index"):
                    mlp.chunk_rows = 0
                    n_swapped += r == 0
                else:
                    mlp.chunk_rows = int(cfg.ffn_chunk_rows)
                    n_on += r == 0
        log.warning("ffn_chunk_rows is experimental: the feed-forward of %d main blocks runs %d tokens at a time and "
                    "recomputes each piece in the backward%s (not in compiled blocks, nor while Keel's face gain or "
                    "Hull's region gains are on). Check the step time and peak VRAM against a run without it", n_on,
                    cfg.ffn_chunk_rows, f"; the {n_swapped} block-swapped blocks run it whole" if n_swapped else "")
        return n_on

    def _fill_sample_trigger(self, cfg, items) -> None:
        """{trigger} in the sample prompts (sampleprompts.fill_trigger): the run's trigger word, else the first
        dataset's (triggers.run_trigger), else the first word of the first caption (Fizgig's fallback); none of them
        takes it out. A race's configurations get the same prompts. The config saved in the run folder keeps the
        placeholder."""
        if not any(SP.SLOT in SP.prompt_text(p) for p in cfg.sample_prompts):
            return
        word = run_trigger(cfg)
        source = "the trigger word" if str(cfg.trigger_word or "").strip() else "the dataset's trigger word"
        if not word:
            word = SP.caption_trigger(it.caption for it in items if it.category == "image")
            source = "the first word of the first caption"
        cfgs = [cfg] + ([self.race_base] if self.race_base is not None else []) + [r[1] for r in self.race_rows or []]
        for c in {id(c): c for c in cfgs}.values():
            c.sample_prompts = [SP.fill_trigger(p, word) for p in c.sample_prompts]
        if word:
            log.info("Sample prompts: {trigger} reads '%s' (%s)", word, source)
        else:
            log.info("Sample prompts: no trigger word and no caption to take one from: {trigger} is left out")

    # ------------------------------------------------------------ LoRA Isolation (see isolation.py)
    def _isolation_prepare(self, cfg, items):
        """Fused triggers, trigger-free DOP captions, balanced subjects and the side-by-side pairs; the sample and
        probe prompts read with the fused triggers too."""
        from . import isolation as iso
        from .dataset import Item, _hash, bucket_size

        specs = cfg.dataset_specs()
        subjects, by_ds = [], {}
        for spec in specs:
            root = str(Path(spec.path))
            trigger = spec.trigger or cfg.trigger_word
            if not trigger:
                log.info("LoRA Isolation: %s has no trigger word: it trains as it is, not as a subject", spec.path)
                continue
            caps = [it.caption for it in items if it.dataset == root and it.category == "image"]
            was = iso.resumed_subject(self._saved_state(cfg), spec, trigger, caps)
            try:
                s = iso.settings_subject(cfg, spec, trigger, caps)
            except ValueError:
                if was is None:
                    raise
                s = was
            if was is not None and s.fused != was.fused:
                log.info("LoRA Isolation: the resumed run trained %s as '%s', so it carries on with that word (from its "
                         "settings now it would be '%s', which a new run trains on)", s.trigger, was.fused, s.fused)
                s = was
            subjects.append(s)
            by_ds[root] = (s, spec)
        if not subjects:
            raise ValueError("LoRA Isolation needs a trigger word: set trigger_word, or a trigger on each subject "
                             "dataset")
        rules = [r for s in subjects for r in s.rules]
        dop_pairs = [s.dop_pair for s in subjects] + [(s.trigger, s.phrase) for s in subjects if s.rules]
        for it in items:
            if it.dataset in by_ds:
                it.trigger = by_ds[it.dataset][0].fused  # (what its dropped caption trains on)
            it.caption = iso.fuse(it.caption, rules)
            it.text_path = text_cache_path(cfg, it.caption)
            if it.alt_captions:  # caption_lines: every line is fused (its DOP caption comes from the first line)
                it.alt_captions = [iso.fuse(c, rules) for c in it.alt_captions]
                it.alt_text_paths = [text_cache_path(cfg, c) for c in it.alt_captions]
        if cfg.isolation_balance and len(by_ds) > 1:
            counts = {d: len({it.image for it in items if it.dataset == d and it.category == "image"}) for d in by_ds}
            # each picture weighed by its folder's repeats (folder_repeats), which stay on top of the balance
            weights = {d: sum({it.image: it.repeat_mult for it in items
                               if it.dataset == d and it.category == "image"}.values()) for d in by_ds}
            reps = iso.balance_repeats(weights, {d: spec.repeats for d, (_, spec) in by_ds.items()})
            for it in items:
                if it.dataset in reps:
                    it.repeats = reps[it.dataset] * it.repeat_mult  # (folder_repeats keeps its folder's share)
            log.info("LoRA Isolation: subjects balanced: %s", ", ".join(
                f"{by_ds[d][0].fused} {counts[d]} images x{r}" for d, r in reps.items()))
        n_pairs = 0
        people = None
        for d, (s, spec) in by_ds.items():
            if s.kind != "person" or cfg.isolation_pairs <= 0:
                continue
            if people is None:
                people = iso.strangers(cfg.models_dir)
            photos = sorted({it.image for it in items if it.dataset == d and it.category == "image"})
            painted = {it.image for it in items if it.ignore_mask is not None}  # (a pair would show the ignored parts:
            if painted & set(photos):  # its loss mask covers the stranger's half alone)
                n_all, photos = len(photos), [p for p in photos if p not in painted]
                if photos:
                    log.info("LoRA Isolation: %d of %s's %d pictures have ignored areas and are left out of the "
                             "side-by-side pairs", n_all - len(photos), s.trigger, n_all)
                else:
                    log.warning("LoRA Isolation: every picture of %s has ignored areas, so it gets no side-by-side "
                                "pairs. Leave a few pictures unpainted to have them", s.trigger)
            cache = cfg.dataset_cache_dir(Path(d))
            pairs = iso.build_pairs(s, photos, cache / "isolation" / s.fused, people, cfg.isolation_pairs, cfg.seed,
                                    getattr(self, "face_analysis", None))
            reps = next((it.repeats // max(1, it.repeat_mult) for it in items if it.dataset == d), spec.repeats)
            tag = get_arch(cfg).latent_tag
            for png, caption, loss_mask in pairs:
                caption = iso.fuse(caption, rules)
                for side in cfg.dataset_sides(spec):
                    bw, bh = bucket_size(2 * iso.PANEL, iso.PANEL, cfg, side)
                    stem = _hash(f"{png.resolve()}|{png.stat().st_mtime_ns}") + f"_{bw}x{bh}"
                    items.append(Item(image=png, caption=caption, width=bw, height=bh,
                                      latent_path=cache / "latents" / f"{stem}{tag}.safetensors", latent_flip_path=None,
                                      text_path=text_cache_path(cfg, caption), category="pair", side=side,
                                      repeats=reps, dataset=d,
                                      loss_scale=cfg.isolation_pair_weight * float(spec.weight),  # x its dataset's
                                      pair_side=iso.pair_side(caption, s.fused), loss_mask=loss_mask,
                                      trigger=s.fused))
                    n_pairs += 1
        n_dop = 0
        for it in items:
            dc = iso.dop_caption(it.caption, dop_pairs)
            it.dop_caption = dc
            it.dop_text_path = text_cache_path(cfg, dc) if dc is not None else None
            n_dop += dc is not None
        cfg.sample_prompts = [SP.map_text(p, lambda t: iso.fuse(t, rules)) for p in cfg.sample_prompts]  # (not the flags)
        cfg.probe_face_prompt = iso.fuse(cfg.probe_face_prompt, rules)
        cfg.probe_body_prompt = iso.fuse(cfg.probe_body_prompt, rules)
        if cfg.probe_checks:  # the extra prompts of the prompt check, written out so the fused words stay in them
            from . import promptcheck

            cfg.probe_checks = [{**row, "prompt": iso.fuse(row["prompt"], rules)} for row in
                                promptcheck.normalize_checks(cfg.probe_checks, run_trigger(cfg),
                                                             promptcheck.subject_of(cfg))]
        cfg.reward_prompts = [iso.fuse(p, rules) for p in cfg.reward_prompts]
        cfg.selftrain_prompts = [iso.fuse(p, rules) for p in cfg.selftrain_prompts]
        self.isolation = subjects
        self.isolation_sets, self.isolation_rules = by_ds, rules  # (per-person likeness: _plan_people)
        for s in subjects:
            log.info("LoRA Isolation: %s (%s) trains as '%s'%s; prompt with '%s'", s.trigger, s.kind, s.fused,
                     f", its trigger-free caption says '{s.phrase}'" if s.phrase else ", dropped from the trigger-free "
                     "caption", s.fused)
        log.info("LoRA Isolation: %d side-by-side pair item(s) at x%g, DOP on %d item(s) every %d step(s) at x%g",
                 n_pairs, cfg.isolation_pair_weight, n_dop, cfg.dop_every, cfg.dop_weight)
        return items

    def _h3_sound_resume(self, cfg) -> None:
        """MiniMax H3 resume: a training state saved before 4.121.0 knows no sound ("sound_training" is missing), so
        its run stays silent as it was (audio_loss_weight 0, before the dataset is scanned: recordings are left out and
        clips train on the silence placeholder). A state whose marker is 0 (that run's later saves) stays silent too; one above 0 trains sound. resume_from (a LoRA only)
        trains sound normally. LTX and the other families are untouched."""
        if self.arch.name != "minimax_h3" or not getattr(cfg, "resume_state", ""):
            return
        cached = getattr(self, "_resume_state_cache", None)
        if isinstance(cached, tuple) and len(cached) == 2 and isinstance(cached[1], dict):
            st = cached[1]
        else:
            st = self._read_resume_state(cfg.resume_state)
        if float(st.get("sound_training") or 0.0) > 0:
            return
        if float(cfg.audio_loss_weight) > 0:  # (a state at 0 stays silent too: a run resumed twice must not start it)
            log.info("Resuming a MiniMax H3 training state of a run without sound: it keeps training without "
                     "sound (audio_loss_weight set to 0; sound recordings are left out). To train sound, start a new run "
                     "or set resume_from to the LoRA instead of resume_state")
            cfg.audio_loss_weight = 0.0

    def _sound_start_notes(self, cfg, clips: list) -> None:
        """Start-time notes on training sound: samples of one frame carry none (suggest 56 or more)."""
        if not getattr(self.arch, "trains_audio", False) or not audio_trains(cfg):
            return
        if not any(it.has_audio for it in clips):
            return
        self.audio_losses_on = True
        if int(getattr(cfg, "sample_frames", 1) or 1) <= 1 and cfg.sample_prompts:
            log.warning("Sound is trained, but sample_frames is 1: the samples are single pictures and carry no sound. "
                        "Set sample_frames to 56 or more (2.3 s) to hear the voice")

    def _resumed_likeness_mode(self, cfg) -> str | None:
        """The likeness mode the resumed training state was saved with ("per_person" / "single"; a state from before
        per-person checks with a controller: "single"), None for a fresh run and for a state saved without a likeness
        controller (mode "none", or none saved): undecided."""
        if not getattr(cfg, "resume_state", ""):
            return None
        cached = getattr(self, "_resume_state_cache", None)
        if isinstance(cached, tuple) and len(cached) == 2 and isinstance(cached[1], dict):
            st = cached[1]
        else:
            st = self._read_resume_state(cfg.resume_state)
        mode = str(st.get("likeness_mode") or "")
        if mode == "none" or (not mode and not st.get("controller")):
            return None  # saved without likeness probes: nothing decided yet, the run decides now
        return mode or "single"

    def _plan_people(self, cfg, raw_checks) -> None:
        """Per-person likeness (personlikeness.py): with LoRA Isolation, two or more people and probes, each person's
        references, probe prompts and checks, planned before the text cache (their prompts are cached with the rest);
        the v1 refusals and every reference / prompt problem are start errors. A resumed run keeps the mode its
        training state was saved with."""
        from . import personlikeness as PL

        by_ds = (getattr(self, "isolation_sets", None) or {}) if cfg.isolation else {}
        n_people = PL.count_people(by_ds)  # (the people's file names are checked only once the mode is on)
        on = PL.mode_on(cfg, n_people)
        resumed = self._resumed_likeness_mode(cfg)
        if resumed == "single" and on:
            log.info("Per-person likeness: the resumed training state was saved with one likeness check over every "
                     "person's references, so this run carries on with it (a new run gets one check per person)")
            on = False
        elif resumed == "per_person" and not on:
            raise ValueError("The resumed training state was saved with per-person likeness checks (LoRA Isolation, "
                             "two or more people, probes on, likeness_per_person auto), which this run does not have: "
                             "resume it with the same datasets, references and settings")
        if not on:
            if n_people >= 2 and cfg.probe_every > 0 and cfg.likeness_per_person == "off":
                log.info("likeness_per_person off: one likeness check over the %d people's references mixed",
                         n_people)
            return
        errors = PL.refusals(cfg, race=getattr(self, "race_base", None) is not None)
        if errors:
            raise ValueError("\n".join(errors))
        if cfg.likeness_curriculum and cfg.likeness_curriculum_framing > 0 and not cfg.likeness_framing:
            log.info("Per-person likeness: likeness_curriculum_framing is not used in this mode (the curriculum reads "
                     "the weakest person's smoothed scores; turn likeness_framing on to count lost body renders)")
        self.person_plan = PL.plan(cfg, by_ds, getattr(self, "isolation_rules", None) or [], raw_checks)
        for p in self.person_plan:
            log.info("Per-person likeness: %s: %d face and %d body reference(s); face probe %r; body probe %r%s",
                     p.key, len(p.face_refs), len(p.body_refs), p.face_prompt, p.body_prompt,
                     f"; {len(p.checks)} prompt-check prompt(s)" if p.checks else "")
        log.info("Per-person likeness on for %d people: probe time grows with the number of people (about %dx the probe "
                 "renders and scoring of one person, plus each face render scored against the others for bleed)",
                 len(self.person_plan), len(self.person_plan))

    def _dop_job(self, cfg, batch, latents, cur_step: int, gen, shift: float, tokens: int, step_sigma=None):
        """The step's trigger-free pass for a batch, drawn in the main thread with the run's random streams: (the
        batch rows with a DOP caption, their text features and mask, fresh sigmas and noise), or None. `step_sigma`:
        the step's shared sigma (keel_pair_sigma), used instead of fresh ones."""
        if not cfg.isolation or self.isolation is None or cfg.dop_weight <= 0 or cur_step % max(1, cfg.dop_every):
            return None
        sel = [i for i, it in enumerate(batch) if it.dop_text_path is not None]
        if not sel:
            return None
        refuse_without_velocity(getattr(self, "arch", None), "dop_weight (LoRA Isolation's trigger-free pass)")
        from safetensors.torch import load_file
        emb, mask = self.arch.pad_embeds([load_file(str(batch[i].dop_text_path))["embeds"] for i in sel])
        sigma = (step_sigma.expand(len(sel)).clone() if step_sigma is not None
                 else sample_sigmas(cfg, len(sel), gen, shift, tokens=tokens, arch=self.arch))
        noise = torch.randn((len(sel), *latents.shape[1:]), generator=gen)
        return sel, emb, mask, sigma, noise

    def _dop_pass(self, rmodel, rinj, rdev, latents, n_batch: int, dop, n_total: int, cfg) -> None:
        """DOP (Differential Output Preservation, Ostris's AI-Toolkit): a fresh noising of the pictures with the
        trigger swapped for its class, held to the model's own prediction there with the LoRA at 0, so without the
        trigger the LoRA learns to change nothing. Backpropagated here."""
        sel, emb, mask, sigma, noise = dop
        lat = latents[sel]
        s = sigma.to(rdev).view(-1, 1, 1, 1)
        noisy = ((1 - s) * lat + s * noise.to(rdev, torch.float32)).to(torch.bfloat16)
        t = sigma.to(rdev) * 1000.0
        emb, mask = emb.to(rdev), mask.to(rdev)
        audio_seed = placeholder_seed(rmodel)  # MiniMax H3: the target's silent audio rows, the prediction's too
        lora_mod.set_multiplier(rinj, 0.0)
        try:
            with torch.no_grad():
                target = rmodel(noisy, t, emb, mask).float()
        finally:
            lora_mod.set_multiplier(rinj, 1.0)
        with same_placeholder_noise(rmodel, audio_seed):
            pred = rmodel(noisy, t, emb, mask).float()
        arch = getattr(self, "arch", None)
        if arch is not None and arch.weighted_dop:  # SDXL: the facade's velocity error is not the model's own loss
            per = (pred - target).pow(2).mean(dim=tuple(range(1, pred.ndim)))  # without its weight
            loss = (per * arch.loss_weight(cfg, sigma.to(rdev).float())).mean()
        else:
            loss = torch.nn.functional.mse_loss(pred, target)
        (loss * (cfg.dop_weight * len(sel) / max(1, n_batch) / n_total)).backward()
        self.dop_values.append(float(loss.detach()))

    def _audio_keep_pass(self, rmodel, rinj, rdev, batch, embeds, mask, step: int, n_total: int, cfg) -> None:
        """MiniMax H3's audio preservation (audio_preservation_weight; after AkaneTendo25's musubi-tuner, 28f905a). A
        LoRA trained on pictures or silent clips never sees sound, yet every layer it changes also carries the audio
        stream (H3 has no audio-only layers), so the sound the model makes with its videos can wear down. After such
        a batch the model is given made-up sound at a random level on a short silent clip with the batch's captions
        (audio_keep_inputs), and its audio prediction is held to the one it makes there with the LoRA at 0. Its video
        side is never in the loss. Backpropagated here, weighted like the batch's own loss (1 / n_total)."""
        n_frames = int(self.arch.latent_frames(AUDIO_KEEP_FRAMES))
        rows = int(rmodel.audio_frames_for(n_frames)) * 2  # (AUDIO_CHANNELS: stereo rows, channel-major)
        video, audio, sigma = audio_keep_inputs(cfg.seed, step, [getattr(it, "key", i) for i, it in enumerate(batch)],
                                                n_frames, rows, int(rmodel.audio_channels), AUDIO_KEEP_SIDE, self.arch)
        video, audio, t = video.to(rdev), audio.to(rdev), sigma.to(rdev) * 1000.0
        lora_mod.set_multiplier(rinj, 0.0)
        try:
            with torch.no_grad():
                target = rmodel(video, t, embeds, mask, audio_states=audio, return_audio=True)[1].float()
        finally:  # an out-of-memory retry must not train with the LoRA switched off
            lora_mod.set_multiplier(rinj, 1.0)
        pred = rmodel(video, t, embeds, mask, audio_states=audio, return_audio=True)[1].float()
        loss = torch.nn.functional.mse_loss(pred, target)
        (loss * (float(cfg.audio_preservation_weight) / n_total)).backward()
        self.audio_keep_values.append(float(loss.detach()))

    def _epoch_images(self, batcher) -> int:
        """Images in one epoch of an image queue (repeats counted)."""
        size = getattr(batcher, "_rz_epoch_images", None)  # on the queue: a rebuilt one may reuse a freed one's id()
        if size is None:
            count = getattr(batcher, "epoch_images", None)  # (BucketBatcher: with the epoch's share of the
            size = max(1, count() if count is not None else  # regularisation pictures, not all of them)
                       sum(max(1, int(it.repeats or 1)) for it in batcher.items))
            try:
                batcher._rz_epoch_images = size
            except AttributeError:  # a queue that takes no attributes: counted again next time (cheap)
                pass
        return size

    def _clean_schedule(self, cfg, batcher, images_per_step: int):
        """clean_share: (the configuration's schedule, the images in one of its epochs), or None when unset. One
        schedule per configuration (a race has several). A full fine-tune counts rotations: a cycle of every window."""
        if not cfg.clean_share or batcher is None:
            return None
        from .clean_share import CleanShare

        shares = self.__dict__.setdefault("_clean_shares", {})
        cs = shares.get(id(cfg))
        if cs is None:
            cs = shares[id(cfg)] = CleanShare(cfg, self.arch, log)
            if effective_optimizer(cfg)[0] in AUTOMAGIC:  # (as per_image_lr: its own per-parameter lr ignores group["lr"])
                log.warning("clean_share with %s: its lower-share epochs train at the full learning rate, not half "
                            "(the optimizer sets its own per-parameter rate); the shares of steps still apply",
                            cfg.optimizer)
        ft = self.__dict__.get("ft")
        if ft is not None and ft.windows:
            cs.unit = "rotation"
            return cs, self.ft_rotate_steps * len(ft.windows) * images_per_step
        return cs, self._epoch_images(batcher)

    def _clean_offset(self, cfg, steps_done: int, tokens: int, batcher, images_per_step: int) -> float:
        """clean_share: the logit offset that puts the epoch's clean-end share of steps below sigma 0.5 (0 when
        unset)."""
        sched = self._clean_schedule(cfg, batcher, images_per_step)
        if sched is None:
            return 0.0
        cs, unit_images = sched
        return cs.offset(steps_done * images_per_step, unit_images, tokens)

    def _clean_lr_scale(self, cfg, steps_done: int, batcher, images_per_step: int) -> float:
        """clean_share: half the learning rate on the lower-share epochs after the slide, else 1."""
        sched = self._clean_schedule(cfg, batcher, images_per_step)
        if sched is None:
            return 1.0
        cs, unit_images = sched
        return cs.lr_scale(steps_done * images_per_step, unit_images)

    def _look_outlier_images(self, cfg, items) -> set[str]:
        """look_warmup: the images (as the items name them) that the look consistency filter's saved scan puts under
        its fence, in every dataset of the run."""
        race_rows = self.race_rows or []
        if not (cfg.look_warmup or any(r[1].look_warmup for r in race_rows)):
            return set()
        from . import lookfilter

        found, scanned = set(), 0
        for spec in cfg.dataset_specs():
            if any(lookfilter.load_scores(spec.path, k) is not None for k in lookfilter.KINDS):
                scanned += 1
            found |= lookfilter.outliers(spec.path)
        if not scanned:
            log.warning("look_warmup: no look consistency scan in the dataset folder(s) (look_scores.json / look_scores_body.json): "
                        "run the Look consistency filter on the Dataset tab first; warm-up off this run")
            return set()
        names = {str(it.image) for it in items if str(Path(it.image).resolve()) in found}
        log.info("look_warmup: %d look outlier image(s) start at a loss weight of x%g, full after %g epoch(s)",
                 len(names), cfg.look_warmup_start, cfg.look_warmup_epochs)
        return names

    def _look_factors(self, batch, cur_step: int, cfg, batcher, images_per_step: int) -> list[float] | None:
        """Each batch item's look warm-up loss weight (None: all 1). The epoch is the images trained so far over the
        images of one epoch (repeats counted) of the configuration's own image queue."""
        if not getattr(self, "look_outliers", None) or not cfg.look_warmup or batcher is None:
            return None
        size = self._epoch_images(batcher)
        from .lookfilter import warmup_factor

        f = warmup_factor((cur_step - 1) * images_per_step / size, cfg.look_warmup_start, cfg.look_warmup_epochs)
        if f >= 1.0:
            return None
        return [f if str(it.image) in self.look_outliers else 1.0 for it in batch]

    def _refresh_batcher_weights(self) -> None:
        """Combine curriculum weights with loss-watch exclusions into the batcher."""
        if self.batcher is None:
            return
        weights: dict[str, float] | None = dict(self.curriculum_w) if self.curriculum_w else None
        if (self.cfg.crop_augment or "none") != "none" and self.cfg.crop_augment_weight != 1.0:
            weights = weights or {}
            # the crops alone (not a clip, a recording or a self-training picture); an item per training resolution shares one key
            for key in {it.key for it in self.batcher.items if it.category in ("face_crop", "bust_crop")}:
                weights[key] = weights.get(key, 1.0) * self.cfg.crop_augment_weight
        if self.loss_watch is not None:
            mask = self.loss_watch.sampling_mask()
            if any(v == 0.0 for v in mask.values()):
                weights = {k: (weights.get(k, 1.0) if weights else 1.0) * m for k, m in mask.items()}
                if not any(weights.values()):
                    log.warning("Loss watch excluded every image; ignoring exclusions")
                    weights = dict(self.curriculum_w) if self.curriculum_w else None
        self.batcher.set_weights(weights)

    # ------------------------------------------------------------ likeness probes
    def _reward_probes(self) -> bool:
        """The reward stage probes on its own cadence (reward_probe_every > 0 with a stage to run): the controller then
        exists even with probe_every 0, and the probe prompts are cached."""
        return self.cfg.reward_probe_every > 0 and self.cfg.reward_steps > 0

    def _make_controller(self, items):
        cfg = self.cfg
        if cfg.has_edit_data():  # (edit_run_settings turned the probes off and said so at the start)
            return None
        if cfg.probe_every <= 0 and not self._reward_probes():
            return None
        if self.face_scorer is None and self.body_scorer is None:
            log.warning("Likeness probes need face_refs and/or body_refs (with the scoring packages); probes disabled")
            return None
        plan = getattr(self, "person_plan", None)
        if not (cfg.probe_face_prompt or cfg.probe_body_prompt) and not plan:
            log.warning("Likeness probes need a face and/or body probe prompt; probes disabled")
            return None
        from .likeness import LikenessController, classify_counts, face_area_fractions

        if plan:  # per-person likeness: the aggregate decides for the run (the person controllers beside it)
            ctrl = self._make_person_likeness(plan)
        else:
            ctrl = LikenessController(cfg, **self._controller_ceilings())
        if cfg.likeness_curriculum:
            detector = self._buffalo_detector() if self.face_scorer is not None else None
            if detector is None:
                log.warning("Curriculum needs face_refs (face detector); curriculum disabled")
            else:
                self.status.update(stage="classifying dataset images (face area)")
                self.item_face_frac = face_area_fractions(
                    detector, items, cfg.resolved_cache_dir() / "faces.json",
                    progress=lambda i, n: self.status.update(step=i, total=n), recache=cfg.recache)
                nf, nb = classify_counts(self.item_face_frac)
                log.info("Curriculum: %d face-heavy and %d body/other images in the dataset", nf, nb)
        every = (f"probe every {cfg.every_text('probe_every')}" if cfg.probe_every > 0
                 else "no probes during the steps but the last") \
            + (f", every {cfg.reward_probe_every} reward steps" if self._reward_probes() else "")
        log.info("Likeness controller on: %s (%s), best=%s patience=%d lr_control=%s curriculum=%s",
                 every, "+".join(k for k, p in (("face", cfg.probe_face_prompt), ("body", cfg.probe_body_prompt)) if p),
                 cfg.likeness_track_best, cfg.likeness_patience, cfg.likeness_lr_control, cfg.likeness_curriculum)
        return ctrl

    def _person_probe_prompts(self) -> list[str]:
        """Per-person likeness: every person's probe and prompt-check prompts as the text cache holds them."""
        from . import personlikeness as PL
        from . import promptcheck

        out = []
        for p in getattr(self, "person_plan", None) or []:
            pcfg = PL.person_config(self.cfg, p)
            out += [render_prompt(self, x, "probe") for x in (p.face_prompt, p.body_prompt) if x]
            out += [render_prompt(self, c.prompt, "probe") for c in promptcheck.extra_checks(pcfg)]
        return out

    def _make_person_likeness(self, plan):
        """Per-person likeness: each person's scorers (shallow copies of the run's with that person's references: the
        models load once), its controller and the aggregate (returned: it is self.controller). The run's own scorers
        then refuse to score (they hold everyone's references mixed); they stay the dataset's detectors."""
        from . import personlikeness as PL

        scorers, ceilings, status = {}, {}, {}
        for p in plan:
            face = body = None
            if self.face_scorer is not None and p.face_refs:
                self.status.update(stage=f"face references of {p.key}")
                face = PL.scorer_copy(self.face_scorer, p.face_refs)
                if not face.refs:
                    log.warning("Per-person likeness: no face found in any face reference of %s; no face score for "
                                "it", p.key)
                    face = None
                elif getattr(face, "gold", None) is not None and getattr(face, "gold_refs", None) is None:
                    face.gold = None  # (the copy's own attribute: the run's scorer and the others keep theirs)
                    log.warning("Per-person likeness: the gold face scorer found no usable reference face of %s; its "
                                "probes judge with ArcFace alone (no gold face in its decisions)", p.key)
            if self.body_scorer is not None and p.body_refs:
                self.status.update(stage=f"body references of {p.key}")
                body = PL.scorer_copy(self.body_scorer, p.body_refs)
                if not body.ready:
                    log.warning("Per-person likeness: no usable body in any body reference of %s; no body score "
                                "for it", p.key)
                    body = None
            if not ((face is not None and p.face_prompt) or (body is not None and p.body_prompt)):
                raise ValueError(f"Per-person likeness: {p.fused} has nothing to be scored on: "
                                 f"{len(p.face_refs)} face reference(s) ({'usable' if face is not None else 'none usable'}"
                                 f", face probe prompt {'set' if p.face_prompt else 'empty'}) and {len(p.body_refs)} "
                                 f"body reference(s) ({'usable' if body is not None else 'none usable'}, body probe "
                                 f"prompt {'set' if p.body_prompt else 'empty'}). Tick photos where its face or body "
                                 f"shows, or give it a probe prompt, {PL.OFF_HINT}")
            scorers[p.key] = (face, body)
            ceilings[p.key] = PL.ceilings_of(face, body)
            status[p.key] = {"fused": p.fused, "face_refs": len(face.refs) if face is not None else 0,
                             "body_refs": getattr(body, "ref_count", 0) if body is not None else 0,
                             "face_ref_similarity": getattr(face, "ref_self_similarity", None),
                             "body_ref_similarity": getattr(body, "ref_self_similarity", None),
                             "face_prompt": p.face_prompt, "body_prompt": p.body_prompt}
        for base, kind in ((self.face_scorer, "face"), (self.body_scorer, "body")):
            if base is not None:
                PL.guard_scorer(base, kind)
        self.person_scorers = scorers
        self.person_likeness = PL.PersonLikeness(self.cfg, plan, ceilings)
        self.status.update(likeness_people=status)
        return self.person_likeness.aggregate

    def _setup_alignment(self, cfg, items) -> None:
        """Attention localization / identity alignment: taps on every model copy, the trigger's token positions in
        every cached text, and the alignment's projector (a race: whenever any configuration uses them)."""
        from . import alignment as A

        rows = [r[1] for r in self.race_rows] if self.race_rows is not None else [cfg]
        attn, align = any(c.attn_localize for c in rows), any(c.id_align or c.body_align for c in rows)
        if attn or align:
            refuse_without_velocity(getattr(self, "arch", None), "attn_localize, id_align or body_align")
        if not (attn or align):
            if self.race_rows is None and getattr(self, "resumed_alignment", None) is not None:
                log.info("Alignment is off; saved projectors start fresh")
            if (any((effective_optimizer(c)[0] in KEEL and c.keel_face_gain > 0) or c.wants_parts() for c in rows)
                    and self.ft is None and not self.race_parallel):
                for m, _, _ in self.replicas:
                    m._rz_taps = A.Taps()  # the token layout alone, for Keel's face tap and Hull's region gains
            return
        if self.ft is not None:
            log.warning("Attention localization and identity alignment are adapter training losses; a fine-tune "
                        "trains without them")
            return
        if self.race_parallel:
            log.warning("The parallel race trains without attention localization and identity alignment; run the "
                        "race one configuration at a time to compare them")
            return
        model = self.replicas[0][0]
        n = len(model.layers)
        attn_layers = []
        if attn:
            attn_layers = A.parse_layers(cfg.attn_localize_layers, n) or A.auto_attn_layers(
                self.arch.name, n, getattr(model, "injection_layer_ids", ()))
        self.align_layer = (int(cfg.id_align_layer) if cfg.id_align_layer >= 0 else A.auto_hidden_layer(n)) \
            if align else None
        if self.align_layer is not None and not 0 <= self.align_layer < n:
            raise ValueError(f"id_align_layer {self.align_layer} is outside the model's {n} blocks")
        for m, _, _ in self.replicas:
            taps = A.Taps([self.align_layer] if align else [], attn_layers)
            m._rz_taps = taps
            for i in attn_layers:
                block = m.layers[i]
                module = A.attention_module(block)
                if module is None:
                    raise ValueError(f"block {i} has no attention that reads the caption token by token (FIBO 2.0: "
                                     f"use its injection blocks {list(getattr(m, 'injection_layer_ids', ()))})")
                module._rz_tap = A.AttnTap(taps, i)
                block._rz_tapped = True  # runs uncompiled: the tap is Python
        if attn:
            self.trigger_pos = self._trigger_positions(items, rows)
            n_pos = sum(1 for p in self.trigger_pos.values() if p)
            log.info("Attention localization: weight %g in blocks %s; the trigger's tokens found in %d of %d cached "
                     "texts", cfg.attn_localize_weight, ",".join(map(str, attn_layers)), n_pos, len(self.trigger_pos))
            if not n_pos:
                log.warning("Attention localization: the trigger word is in none of the captions; nothing to localize")
        if align:
            if self.race_rows is None:
                self.id_aligner, self.id_align_opt = self._make_id_aligner(cfg)
                self._restore_alignment(cfg)
            dim = A.model_dim(model)
            for on, what, weight, out in ((any(c.id_align for c in rows), "face tokens", cfg.id_align_weight,
                                           "photo's ArcFace embedding", ),
                                          (any(c.body_align for c in rows), "person's tokens outside the face",
                                           cfg.body_align_weight, "photo's DINOv2 body-window embedding")):
                if on:
                    log.info("Alignment: weight %g, the %s after block %d mapped onto each %s by a projector that is "
                             "saved in training states but not in the LoRA", weight, what, self.align_layer, out)

    def _restore_alignment(self, cfg) -> None:
        if getattr(self, "resumed_alignment", None) is None:
            return
        state, opt_state, layer, saved_cfg = self.resumed_alignment
        if self.id_aligner is None:
            log.info("Alignment is off; saved projectors start fresh")
            return
        if layer != self.align_layer or any(saved_cfg.get(k) != getattr(cfg, k)
                                            for k in ("face_model", "id_align", "body_align")):
            log.info("Alignment settings changed; projectors start fresh")
            return
        import copy

        fresh = copy.deepcopy(self.id_aligner.state_dict())
        try:
            self.id_aligner.load_state_dict(state)
        except Exception:  # noqa: BLE001
            self.id_aligner.load_state_dict(fresh)
            log.exception("Could not restore alignment projectors; starting fresh")
            return
        if opt_state is not None and self.id_align_opt is not None:
            try:
                self.id_align_opt.load_state_dict(opt_state)
            except Exception:  # noqa: BLE001
                log.exception("Could not restore alignment optimizer; starting it fresh")

    def _make_id_aligner(self, cfg):
        """(projectors, their AdamW) for face / body alignment, or (None, None)."""
        from . import alignment as A

        if not (cfg.id_align or cfg.body_align) or self.align_layer is None:
            return None, None
        proj = A.Aligners(A.model_dim(self.replicas[0][0]), cfg.id_align, cfg.body_align).to(self.devices[0])
        return proj, torch.optim.AdamW(proj.parameters(), lr=1e-4, weight_decay=0.0)

    def _analyze_bodies(self, items, cache) -> None:
        """Body alignment's targets: each source photo's DINOv2 body-window embedding (cached in bodies.json)."""
        from . import bodysim
        from . import regions as R

        ok, msg = bodysim.available()
        if not ok:
            log.warning("%s; body alignment has no targets", msg)
            self._setting_off(["body_align"], msg, "install the body libraries and start the run again")
            return
        self.status.update(stage="embedding the photos' bodies")
        scorer = bodysim.AppearanceScorer(self.cfg.models_dir, self.cfg.body_device,
                                          progress=self._stage_progress)

        def embed(path):
            win = scorer.window(path)
            if win is None or win[1] < bodysim.WINDOW_MIN_SCORE_COVER:
                return None
            return scorer._embed(win[0])

        try:
            found = R.analyze_bodies(items, embed, cache / "bodies.json",
                                     progress=lambda i, n: self.status.update(step=i, total=n),
                                     recache=self.cfg.recache)
        finally:
            if scorer.model is not None:
                unload_model(scorer.model)
            del scorer
            free_cuda()
        self.body_embs = {k: torch.tensor(v, dtype=torch.float32) for k, v in found.items() if v}
        log.info("Body alignment: %d of %d source images show the body from the neck to mid-thigh", len(self.body_embs),
                 len(found))

    def _trigger_words(self, rows) -> list[str]:
        """Every trigger word training reads: the run's, each dataset's, LoRA Isolation's fused words."""
        triggers = {c.trigger_word for c in rows} | {sp.trigger for sp in self.cfg.dataset_specs()}
        for s in self.isolation or []:
            triggers |= {getattr(s, "fused", ""), getattr(s, "trigger", "")}
        return sorted(t for t in triggers if t)

    # ------------------------------------------------------------ training maps (trainmaps.py)
    def _maps_epoch_steps(self, copies: int | None = None) -> tuple[int, int]:
        """(steps in one epoch, images per step) for the batcher training reads now. copies: the model copies one step
        trains over (None: all of them; a parallel race's configuration trains on one copy's batches)."""
        cfg = self.cfg
        per_step = max(1, cfg.batch_size * cfg.gradient_accumulation * (len(self.replicas) if copies is None else copies))
        images = 0
        if self.batcher is not None:  # (the capped epoch: samples; with its regularisation pictures, which wait
            sizes = getattr(self.batcher, "bucket_sizes", None)  # outside the buckets)
            images = (sum(sizes.values()) if sizes is not None else
                      sum(len(v) for v in self.batcher.buckets.values())) + sum(
                (getattr(self.batcher, "reg_quota", None) or {}).values())
        return max(1, -(-images // per_step)), per_step

    def _map_triggers(self, cfg, items) -> dict[str, dict[str, list[int]]]:
        """{item key: {trigger word: its token positions in that item's cached text}} for the map pictures whose
        caption names a trigger; {} when none does or the tokenizer can't be read (the other maps go on)."""
        from . import alignment as A

        words = self._trigger_words([cfg])
        if not words:
            return {}
        try:
            tok = self.arch.get_tokenizer(cfg, self.model_dir)
            out = {}
            for it in items:
                text, offsets, drop, length = self.arch.prompt_tokens(tok, it.caption, cfg.max_token_length)
                cached = self._cached_text_length(it.text_path)
                if cached is not None and cached != length:
                    continue  # the cache was made another way: positions would point at the wrong tokens
                per = {}
                for w in words:
                    pos = [p for p in A.token_positions(text, offsets, [w], drop) if p < length]
                    if pos:
                        per[w] = pos
                if per:
                    out[str(it.key)] = per
            return out
        except Exception as e:  # noqa: BLE001
            log.warning("Training maps: no trigger-word map for this run (%s: %s)", type(e).__name__, str(e)[:160])
            return {}

    def _trigger_off_prompts(self, cfg, items) -> list[str]:
        """training_maps_trigger_off: the map pictures' captions without their trigger word, to be cached with the
        other texts (the text encoder is gone by the time the maps are set up)."""
        from . import trainmaps

        if not (cfg.training_maps and cfg.training_maps_trigger_off) or self.race_rows is not None:
            return []
        words = self._trigger_words([cfg])
        held = {str(it.key) for it in self.holdout_items}
        # the subject's pictures only, as _setup_maps picks them (items is everything to cache: the regularisation
        # dataset's pictures too, which are never mapped)
        chosen = trainmaps.pick_items([it for it in items if str(it.key) not in held and not it.reg],
                                      cfg.training_maps_images)
        return sorted({s for s, it in ((trainmaps.strip_trigger(it.caption, words), it) for it in chosen)
                       if s and s != it.caption})

    def _setup_maps(self, cfg, step: int) -> None:
        """The map pictures (their latents, texts, trigger positions and bucket crops), or nothing when training
        maps are off or this run can't have them."""
        from safetensors.torch import load_file

        from . import trainmaps
        from .dataset import load_image_fit

        self.maps = None
        if not cfg.training_maps:
            return
        if self.race_rows is not None:
            log.info("Training maps are off for a race (its configurations take turns on one model)")
            return
        if self.batcher is None:
            return
        try:
            chosen = trainmaps.pick_items(self.batcher.items, cfg.training_maps_images)
            triggers = self._map_triggers(cfg, chosen)
            probes, pictures = [], {}
            for n, it in enumerate(chosen):
                pid = str(n)
                latents = load_file(str(it.latent_path))["latent"][None].float()
                embeds, mask = self.arch.pad_embeds([load_file(str(it.text_path))["embeds"]])
                probes.append({"id": pid, "item": it, "latents": latents, "embeds": embeds, "mask": mask,
                               "trigger": triggers.get(str(it.key), {})})
                if cfg.training_maps_trigger_off and self.ft is None:  # the same caption without its trigger word
                    plain = trainmaps.strip_trigger(it.caption, self._trigger_words([cfg]))
                    cached = text_cache_path(cfg, plain)
                    if plain and plain != it.caption and cached.exists():
                        e_off, m_off = self.arch.pad_embeds([load_file(str(cached))["embeds"]])
                        probes[-1]["off"] = {"embeds": e_off, "mask": m_off}
                try:
                    pictures[pid] = load_image_fit(Path(it.image), it.width, it.height, it.src_box)
                except OSError:
                    log.warning("Training maps: could not read %s for the viewer", it.image)
            if not probes:
                log.warning("Training maps: no whole photos to map in this dataset")
                return
            every = cfg.training_maps_steps(self._maps_epoch_steps()[0])
            if cfg.training_maps_every_unit == "epochs" and cfg.training_maps_every > 0:
                log.info("Training maps every %d epoch%s = %d steps", cfg.training_maps_every,
                         "" if cfg.training_maps_every == 1 else "s", every)
            self.maps = trainmaps.TrainingMaps(self.job_dir, probes, every, reader=reader_of(self.arch))
            self.maps.start(step, resume=bool(cfg.resume_state) and step > 0, pictures=pictures,
                            words=self._trigger_words([cfg]))
            if self.ft is not None:
                log.info("Training maps: a fine-tune has no adapter to switch off, so no 'Where the LoRA acts' map")
            elif cfg.training_maps_trigger_off:
                n_off = sum(1 for pr in probes if pr.get("off"))
                log.info("Training maps: the trigger-off pass on %d of %d picture(s)%s", n_off, len(probes),
                         "" if n_off == len(probes) else " (the others' captions have no trigger word, or its text "
                                                         "was not cached)")
        except Exception as e:  # noqa: BLE001
            self.maps = None
            log.warning("Training maps could not start; training goes on without them (%s: %s)", type(e).__name__,
                        str(e)[:200])

    def _capture_maps(self, model, injected, step: int) -> None:
        if self.maps is None:
            return
        if self._analysis_start("maps", step, injected):  # maps_async: captured on the second GPU instead
            return
        steps, per_step = self._maps_epoch_steps()
        epoch = step / steps
        self.status.update(stage=f"training maps (step {step})")
        self._free_for_rendering()
        try:
            self.maps.capture(step, epoch, model, injected, norm_device(self.replicas[0][2]),
                              averaged=self._averaged)
        finally:
            free_cuda()
            self.status.update(stage="training", training_maps=self.maps.last_step,
                               training_maps_bleed=self.maps.last_bleed)

    def _trigger_positions(self, items, rows) -> dict[str, list[int]]:
        """{cached text path: the trigger's token positions in it} for every caption training reads (each dataset's
        trigger, LoRA Isolation's fused words, caption dropout's prompt)."""
        from . import alignment as A
        from .dataset import dropout_prompt, dropout_texts, text_cache_path

        cfg = self.cfg
        triggers = self._trigger_words(rows)
        captions = {str(text_cache_path(cfg, it.caption)): it.caption for it in items}
        for it in items:  # caption_lines: every line of a picture
            captions.update({str(p): c for c, p in zip(it.alt_captions, it.alt_text_paths)})
        for c in rows:
            captions[str(text_cache_path(c, dropout_prompt(c)))] = dropout_prompt(c)
            captions.update({str(p): text for p, text in dropout_texts(items, c).items()})
        tok = self.arch.get_tokenizer(cfg, self.model_dir)
        out, mismatched = {}, 0
        for path, caption in captions.items():
            text, offsets, drop, length = self.arch.prompt_tokens(tok, caption, cfg.max_token_length)
            pos = A.token_positions(text, offsets, triggers, drop)
            if Path(path).exists():
                cached = self._cached_text_length(path)
                if cached is not None and cached != length:
                    mismatched += 1
                    pos = []  # the cache was made another way: positions would point at the wrong tokens
            out[path] = [p for p in pos if p < length]
        if mismatched:
            log.warning("Attention localization: %d cached texts do not have the length their caption tokenizes to "
                        "(recache to include them)", mismatched)
        return out

    def _cached_text_length(self, path) -> int | None:
        from safetensors import safe_open

        try:
            with safe_open(str(path), "pt") as f:
                shape = f.get_slice("embeds").get_shape()
        except Exception:  # noqa: BLE001
            return None
        return int(shape[1]) if self.arch.name == "fibo2" else int(shape[0])

    def _alignment_losses(self, cfg, taps, batch, regions, use_attn: bool, use_align: bool):
        """The weighted sum of this batch's attention localization and identity alignment losses (None when no
        sample had what they need)."""
        from . import alignment as A

        painted = [getattr(it, "ignore_mask", None) is not None for it in batch]
        if any(painted):  # photos with ignored areas: these losses read the whole subject, painted parts included
            regions = dataclasses.replace(regions, meta=[
                dataclasses.replace(rm, face_cells=None, has_person=False) if off else rm
                for rm, off in zip(regions.meta, painted)])
        terms = []
        if use_attn:
            hh, ww = regions.prior.shape[-2:]  # a pair's subject is its own panel; the stranger's counts as leakage
            val, _ = A.localization_loss(taps, regions, [A.panel_mask(getattr(it, "pair_side", ""), hh, ww)
                                                         for it in batch])
            if val is not None:
                self.align_values["attn"].append(float(val.detach()))
                self.align_values["pairs"].append(sum(1 for it in batch if getattr(it, "pair_side", "")))
                terms.append(cfg.attn_localize_weight * val)
        if use_align:
            for key, on, proj, embs, weight in (("id", cfg.id_align, self.id_aligner.face, self.face_embs,
                                                 cfg.id_align_weight),
                                                ("body", cfg.body_align, self.id_aligner.body, self.body_embs,
                                                 cfg.body_align_weight)):
                if not on or proj is None:
                    continue
                targets = [embs.get(str(it.image.resolve())) for it in batch]
                val, _ = proj.loss(taps, self.align_layer, regions, targets)
                if val is not None:
                    self.align_values[key].append(float(val.detach()))
                    terms.append(weight * val)
        if not terms:
            return None
        return sum(t.to(terms[0].device) for t in terms[1:]) + terms[0] if len(terms) > 1 else terms[0]

    # ------------------------------------------------------------ likeness reward fine-tuning (see reward.py)
    def _reward_stage(self, model, injected, step0: int):
        """The optional second stage: reward_steps policy-gradient updates on the likeness of the LoRA's own pictures
        (Flow-GRPO). Starts from the LoRA the steps saved (their weight average), saves <job>_reward_<step> files and
        <job>_reward.safetensors, and keeps probing. Returns the final file."""
        from . import reward as RW
        from .likeness import probe_body_size

        refuse_without_velocity(getattr(self, "arch", None), "reward_steps")
        cfg = self.cfg
        if self.face_scorer is None and self.body_scorer is None:
            log.warning("Reward stage skipped: no face or body scorer (references and the scoring packages)")
            return None
        if self.dp is not None:
            log.info("Reward stage: renders and trains on %s alone (the other GPUs wait)", self.devices[0])
        if self.ema is not None:  # start from the averaged LoRA: the one the steps saved
            with torch.no_grad():
                for p, s in zip(self.ema.params, self.ema.shadow):
                    p.copy_(s)
            self.ema = None
        params = list(lora_mod.lora_parameters(injected))
        ref = [p.detach().clone() for p in params]  # the KL reference: the LoRA as the stage starts
        opt = torch.optim.AdamW(params, lr=cfg.reward_lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
        dropouts = {name: m.dropout for name, m in injected.items()}
        for m in injected.values():
            m.dropout = torch.nn.Identity()  # the policy must be the same function when it renders and when it trains
        scale = self._likeness_scale()
        steps_t = cfg.reward_sample_steps or cfg.probe_steps
        dev = norm_device(self.device)
        skip = [cfg.sample_skip_layer] if self.arch.name == "moss_image" and cfg.sample_skip_layer >= 0 else None
        if getattr(model, "preview_recipe", "") and getattr(model, "turbo_lora_attached", False):
            skip = None  # Fizgig's turbo previews skip no layer
        neg_row = load_text_embeds(policy_text_cfg(cfg), self.negative_prompt())  # (the policy is the model that trains)
        out_dir = self.job_dir / "reward"
        out_dir.mkdir(exist_ok=True)
        rng = random.Random(cfg.seed + 7)
        group = int(cfg.reward_group)
        total = step0 + cfg.reward_steps
        log.info("Reward stage: %d steps of %d images (%d denoising steps, guidance %g, noise %.2g), %d of them trained "
                 "per update, lr %.1e, KL %g, %d prompts; scored by %s", cfg.reward_steps, group, steps_t,
                 cfg.probe_cfg, cfg.reward_noise, min(cfg.reward_train_steps, steps_t - 1), cfg.reward_lr,
                 cfg.reward_kl, len(cfg.reward_prompts),
                 " + ".join(k for k, s in (("face", self.face_scorer), ("body", self.body_scorer)) if s is not None))
        self.stage_tag = "_reward"
        self._gold_gap0, self._gold_gap_warned = self._gold_gap(), False  # the gold check's starting point
        self.status.update(stage="reward fine-tuning", total=total)
        model.train()
        lora_mod.set_extras_enabled(model, True)  # the policy is the sampler the probes use: turbo LoRA included
        kept = ckpt.kept_blocks(model)  # measured for one training image; an update's guidance pass needs more:
        ckpt.set_kept_blocks(model, [])  # every block recomputes during the stage
        history = self.status.data.get("rewards", [])
        # reward_probe_every: the probes on the stage's own cadence, a watch only, with the change since the stage began
        watch = cfg.reward_probe_every > 0 and self.controller is not None
        every = cfg.reward_probe_every if watch else cfg.probe_every
        change_hist = self.status.data.get("reward_change", [])
        base = None
        self._reward_body_seen = self._reward_body_low = 0  # for the clothing / framing mismatch warning
        s = probed = 0
        t0 = time.time()
        try:
            if watch:
                base = self._reward_baseline(model, step0, opt, sched, injected)
            for s in range(1, cfg.reward_steps + 1):
                if self.stop_file.exists():
                    log.info("Reward stage stopped at step %d", s - 1)
                    s -= 1
                    break
                prompt = cfg.reward_prompts[(s - 1) % len(cfg.reward_prompts)]
                size = cfg.reward_size or cfg.probe_size
                w, h = probe_body_size(size) if RW.is_full_body(prompt) else (size, size)
                pos_e, pos_m = self.arch.pad_embeds([load_text_embeds(policy_text_cfg(cfg), prompt)] * group)
                pos_e, pos_m = pos_e.to(dev), pos_m.to(dev)
                neg_e = neg_m = None
                if cfg.probe_cfg != 1.0:
                    neg_e, neg_m = self.arch.pad_embeds([neg_row] * group)
                    neg_e, neg_m = neg_e.to(dev), neg_m.to(dev)
                sigmas = self.arch.sample_sigmas(model, steps_t, h, w, cfg.sample_shift)
                sig = [float(x) for x in sigmas]
                seeds = [cfg.seed * 100_003 + s * 97 + k for k in range(group)]
                self.status.update(stage=f"reward fine-tuning {s}/{cfg.reward_steps}: rendering {group} images")
                with lora_mod.frozen_adapters():
                    xs, stds = RW.sample_group(model, sigmas, pos_e, pos_m, neg_e, neg_m, cfg_scale=cfg.probe_cfg,
                                               noise_level=cfg.reward_noise, seeds=seeds,
                                               shape=(model.latent_channels, h // 16, w // 16), device=dev, skip=skip,
                                               init_scale=self.arch.init_noise_scale(sig[0]))
                rewards = []
                vae = self._home_vae()  # parked again once the group is decoded
                for k in range(group):
                    img = self.arch.decode_latents(vae, xs[-1][k:k + 1])[0]
                    arr = ((img.permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).round().clip(0, 255)
                    path = out_dir / f"step{step0 + s:06d}_{k}.png"
                    Image.fromarray(arr.astype("uint8")).save(path, compress_level=RENDER_PNG_LEVEL)
                    rewards.append(self._reward_of(path, prompt, scale))
                vae = None
                self._park_vae()
                self._park_body_models()
                adv = RW.advantages(rewards)
                kl_val = None
                if adv is not None:
                    self.status.update(stage=f"reward fine-tuning {s}/{cfg.reward_steps}: updating")
                    idx = [j for j, sd in enumerate(stds) if sd > 0]
                    idx = sorted(rng.sample(idx, min(int(cfg.reward_train_steps), len(idx))))
                    opt.zero_grad(set_to_none=True)
                    adv_d, kls = adv.to(dev), []
                    for j in idx:
                        for k in range(group):  # one picture at a time: a training step's memory
                            one = slice(k, k + 1)
                            x_j, x_next = xs[j][one], xs[j + 1][one]
                            ne = None if neg_e is None else neg_e[one]
                            nm = None if neg_m is None else neg_m[one]
                            v = RW.velocity(model, x_j, sig[j], pos_e[one], pos_m[one], ne, nm, cfg.probe_cfg, skip)
                            mean, std = RW.sde_step_stats(x_j, v, sig[j], sig[j + 1], sig[1], cfg.reward_noise)
                            lp = RW.log_prob(x_next, mean, std)
                            with torch.no_grad():
                                self._swap_weights(params, ref)
                                try:
                                    v_ref = RW.velocity(model, x_j, sig[j], pos_e[one], pos_m[one], ne, nm,
                                                        cfg.probe_cfg, skip)
                                finally:
                                    self._swap_weights(params, ref)
                                mean_ref, _ = RW.sde_step_stats(x_j, v_ref, sig[j], sig[j + 1], sig[1],
                                                                cfg.reward_noise)
                            kl = RW.kl_to(mean, mean_ref, std)
                            ratio = torch.exp(lp - lp.detach())  # 1 on-policy; its gradient is the log-probability's
                            ((-(adv_d[k] * ratio) + cfg.reward_kl * kl).sum() / (len(idx) * group)).backward()
                            kls.append(float(kl.mean()))
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    kl_val = sum(kls) / len(kls)
                mean_r = sum(rewards) / len(rewards)
                history.append([step0 + s, round(mean_r * 100, 2)])
                log.info("Reward step %d/%d: likeness %s (mean %.1f) for \"%s\"%s | %.1fs/step", s, cfg.reward_steps,
                         " / ".join(f"{r * 100:.0f}" for r in rewards), mean_r * 100, prompt[:60],
                         f" | KL {kl_val:.4f}" if kl_val is not None else " | all alike: no update",
                         (time.time() - t0) / s)
                self.status.update(step=step0 + s, total=total, rewards=history[-2000:],
                                   stage=f"reward fine-tuning {s}/{cfg.reward_steps}")
                if cfg.save_every > 0 and s % cfg.save_every == 0 and s < cfg.reward_steps:
                    self._periodic_save(injected, step0 + s)
                if self.controller is not None and every > 0 and s % every == 0:
                    lora_mod.set_extras_enabled(model, False)
                    stop = self.run_probe(model, step0 + s, opt, sched, injected)
                    probed = s
                    model.train()
                    lora_mod.set_extras_enabled(model, True)
                    if watch:  # a watch only: the probes never end the stage (the best checkpoint is still kept)
                        self._reward_change(step0 + s, base, change_hist)
                    elif stop:
                        log.info("Reward stage: the likeness probes stopped improving; ending at step %d", s)
                        break
        finally:
            lora_mod.set_extras_enabled(model, False)
            ckpt.set_kept_blocks(model, kept)
            for name, m in injected.items():
                m.dropout = dropouts[name]
        if s > probed and not self.stop_file.exists():
            self._reward_final_probe(model, step0 + s, opt, sched, injected)
            if watch:
                self._reward_change(step0 + s, base, change_hist)
        path = self.save(injected, step0 + s, final=True)
        self.stage_tag = ""
        log.info("Reward stage done: %s (the first stage's LoRA is %s.safetensors)", path.name, cfg.job_name)
        return path

    def _reward_baseline(self, model, step0: int, opt, sched, injected) -> dict | None:
        """The LoRA as the reward stage starts (reward.probe_snapshot of a probe: combined / face / body likeness and
        the pictures), the point the change readout counts from. The last probe is reused when it scored these very
        weights: it was taken at step0 (the first stage's closing probe, or the step-0 probe of a steps 0 + resume_from
        run) and rendered here (probes score the weight average, and that average is what the stage was just handed;
        an asynchronous probe's weights are not known to be the same). Otherwise one probe runs now, after the
        average went into the weights, so it scores exactly what the stage starts from. None when there is no
        controller record to take (the readout is then off)."""
        from . import reward as RW

        rec = getattr(self, "last_probe_rec", None)
        if (rec is not None and getattr(self, "last_probe_step", None) == step0 and self.probe_worker is None
                and getattr(rec, "images", None)):
            log.info("Reward stage: the likeness probe of step %d is the baseline for the change readout", step0)
            return RW.probe_snapshot(rec)
        if step0 == 0 and getattr(self.controller, "normalize", False) and not getattr(self.controller, "n_probes", 1):
            log.warning("Reward stage: the baseline probe is the controller's first (step 0), so a normalized scale "
                        "takes its zero from this LoRA's pictures, not from the base model's")
        log.info("Reward stage: probing the LoRA as the stage starts (step %d), the baseline for the change readout",
                 step0)
        self.status.update(stage="reward fine-tuning: baseline likeness probe")
        lora_mod.set_extras_enabled(model, False)
        self.run_probe(model, step0, opt, sched, injected)
        model.train()
        lora_mod.set_extras_enabled(model, True)
        rec = getattr(self, "last_probe_rec", None)
        return RW.probe_snapshot(rec) if rec is not None else None

    def _reward_change(self, step: int, base: dict | None, history: list) -> None:
        """After a probe of the reward stage: how much the LoRA has changed since the stage began, as a log line and as
        reward_change ([[step, likeness points, picture change %], ...] with the face and body points as well)
        for the Monitor. Never raises: a probe's readout must not end the stage."""
        from . import reward as RW

        rec = getattr(self, "last_probe_rec", None)
        if base is None or rec is None or getattr(self, "last_probe_step", None) != step:
            return
        try:
            now = RW.probe_snapshot(rec)
            change = RW.likeness_change(base, now)
            pct = RW.image_change_pct(base["images"], now["images"])
        except Exception as e:  # noqa: BLE001
            log.warning("Reward stage: could not work out the change since the stage began (%s: %s)",
                        type(e).__name__, e)
            return
        log.info("%s", RW.describe_change(step, change, pct))
        rnd = lambda v: None if v is None else round(v, 2)  # noqa: E731
        history.append([step, rnd(change["combined"]), rnd(pct), rnd(change["face"]), rnd(change["body"])])
        self.status.update(reward_change=history[-2000:])

    def _reward_final_probe(self, model, step: int, opt, sched, injected) -> None:
        """Probe the reward stage's final LoRA when its last step wasn't probed (probe_every not dividing reward_steps,
        or larger than it), so the stage's result has its likeness score, on the run's scale, next to the first
        stage's."""
        if self.controller is None:
            log.info("Reward stage: no likeness probes (probe_every 0 or no references), so no closing likeness check")
            return
        log.info("Reward stage: probing the final LoRA's likeness (step %d)", step)
        self.status.update(stage="reward fine-tuning: closing likeness probe")
        self.run_probe(model, step, opt, sched, injected)

    @staticmethod
    @torch.no_grad()
    def _swap_weights(params: list, other: list) -> None:
        """Exchange the adapter weights with another set in place (twice restores them)."""
        for i, p in enumerate(params):
            p.data, other[i] = other[i], p.data

    def _reward_of(self, path, prompt: str, scale) -> float:
        """A reward picture's likeness: on the probes' scale but not curved (0 = a stranger, 1 = the references;
        below 0 and above 1 still count, so a weak LoRA's pictures still differ, each part within reward.PART_MIN ..
        PART_MAX), combined with face_weight / body_weight. A missing face counts -1 (every reward prompt shows one),
        a missing body only in a full-body prompt."""
        from . import reward as RW
        from .likeness import combine

        cfg = self.cfg

        def linear(kind, value):
            if scale is None or not getattr(scale, "normalize", False):
                return value / 100.0
            lo, hi = scale.scale(kind)
            return (value - lo) / (hi - lo)

        face = body = None
        if self.face_scorer is not None and cfg.face_weight > 0:
            sc = self.face_scorer.score(path, 0, 0)
            face = -1.0 if sc.percent is None else RW.clip_part(linear("face", sc.percent))[0]
        if self.body_scorer is not None and cfg.body_weight > 0:
            pct, _ = self.body_scorer.score(path)
            if pct is not None:
                body, low = RW.clip_part(linear("body", pct))
                self._reward_body_seen = getattr(self, "_reward_body_seen", 0) + 1
                self._reward_body_low = getattr(self, "_reward_body_low", 0) + int(low)
                if (self._reward_body_seen == int(cfg.reward_group) * max(1, len(cfg.reward_prompts))
                        and self._reward_body_low * 2 >= self._reward_body_seen):
                    log.warning("Reward stage: %d of the first %d pictures' body scores sit far below a stranger's: "
                                "the reward prompts and the body references probably differ in clothing or "
                                "framing. Those body scores are capped, so the face decides; reward prompts like "
                                "the body references (or Body weight 0) make the body count again",
                                self._reward_body_low, self._reward_body_seen)
            elif RW.is_full_body(prompt):
                body = -1.0
        comb = combine(face, body, cfg.face_weight, cfg.body_weight)
        return -1.0 if comb is None else float(comb)

    # ------------------------------------------------------------ likeness-filtered self-training (see selftrain.py)
    def _selftrain_setup(self, step: int) -> None:
        """The rounds' steps; a resumed run trains on with the last round's pictures."""
        from . import selftrain as ST

        cfg = self.cfg
        if self.face_scorer is None and self.body_scorer is None:
            log.warning("Self-training off: no face or body scorer (references and the scoring packages)")
            return
        self.selftrain_steps = ST.round_steps(cfg.steps, cfg.selftrain_at)
        log.info("Self-training: round(s) at step %s, %d pictures each over %d prompts; kept above %g and the probes' "
                 "smoothed score, at most %d per round (%g%% of the real images), trained at x%g",
                 ", ".join(map(str, self.selftrain_steps)) or "(none: too few steps)", cfg.selftrain_images,
                 len(cfg.selftrain_prompts), cfg.selftrain_min_likeness,
                 ST.cap_count(self.all_items, cfg.selftrain_share), cfg.selftrain_share * 100, cfg.selftrain_weight)
        if step > 0:
            last = ST.last_kept(self.job_dir / "selftrain" / "selftrain.json", step)
            if last and last[1]:
                self._selftrain_add(last[1], step)
                log.info("Self-training: round %d's %d picture(s) train on from the resumed step %d", last[0],
                         len(last[1]), step)

    def _selftrain_rounds(self, cfg) -> list[int]:
        """The steps cfg's self-training rounds run at (none when it is off or nothing can score the pictures)."""
        if not cfg.selftrain or (self.face_scorer is None and self.body_scorer is None):
            return []
        from .selftrain import round_steps

        return round_steps(cfg.steps, cfg.selftrain_at)

    def _self_train_round(self, model, step: int, rnd: int) -> None:
        """Render selftrain_images pictures with the LoRA (its weight average, as the probes), score them like the
        probes, keep the best that pass the quality filter and the bar, and train on them in place of the last
        round's."""
        from . import selftrain as ST
        from .likeness import probe_body_size
        from .reward import is_full_body

        cfg = self.cfg
        t0 = time.time()
        out_dir = self.job_dir / "selftrain"
        out_dir.mkdir(exist_ok=True)
        cap = ST.cap_count(self.all_items, cfg.selftrain_share)
        if cap < 1:
            log.warning("Self-training round %d skipped: %g of the real images is less than one picture", rnd,
                        cfg.selftrain_share)
            return
        side = max(cfg.training_sides()) // 16 * 16  # the largest resolution: no item is trained upscaled
        jobs = []
        prompts = ST.plan(cfg.selftrain_prompts, cfg.selftrain_images)
        for i, prompt in enumerate(prompts):
            w, h = probe_body_size(side) if is_full_body(prompt) else (side, side)
            jobs.append(RenderJob(prompt, w, h, cfg.sample_steps, cfg.sample_cfg, ST.seed(cfg.seed, rnd, i),
                                  out_dir / f"{self._image_prefix()}round{rnd}_{i:02d}.png",
                                  f"self-training picture {i + 1}/{len(prompts)}", "selftrain"))
        log.info("Self-training round %d at step %d: rendering %d pictures", rnd, step, len(jobs))
        paths = self._selftrain_render(model, step, rnd, jobs)
        self.status.update(stage=f"self-training round {rnd}: scoring {len(paths)} pictures")
        scale = self._likeness_scale()
        cands = [self._selftrain_candidate(p, job.prompt, scale, side) for job, p in zip(jobs, paths)]
        # the candidates are scored with ArcFace: the bar is the probes' ArcFace combined score, gold face or not
        probe = getattr(self.controller, "arc_combined_ema", None) if self.controller is not None else None
        bar = max(cfg.selftrain_min_likeness, probe) if probe is not None else cfg.selftrain_min_likeness
        need_face = self.face_scorer is not None and cfg.face_weight > 0
        copy_max = self._selftrain_copy_limit()
        kept, reasons = ST.select(cands, need_face=need_face, bar=bar, cap=cap, copy_max=copy_max)
        ST.record(out_dir / f"{self._image_prefix()}selftrain.json", rnd, step, bar, cands, copy_max)
        self.status.update(stage=f"self-training round {rnd}: adding {len(kept)} pictures")
        n_items = self._selftrain_add([(c.path, c.prompt) for c in kept], step)
        scores = sorted((c.likeness for c in cands if c.likeness is not None), reverse=True)
        copies = sorted((c.copy for c in cands if c.copy is not None), reverse=True)
        log.info("Self-training round %d at step %d: kept %d of %d (bar %.1f: the floor %g%s; best %s%s); left out: "
                 "%s; %d training item(s) at x%g in place of the last round's (%.0fs)", rnd, step, len(kept),
                 len(cands), bar, cfg.selftrain_min_likeness,
                 f", the probes' smoothed {probe:.1f}" if probe is not None else "",
                 " / ".join(f"{s:.0f}" for s in scores[:5]) or "n/a",
                 f"; copy limit {copy_max:.2f}, closest {copies[0]:.2f}" if copy_max is not None and copies else "",
                 ST.describe(reasons), n_items, cfg.selftrain_weight, time.time() - t0)
        self.status.update(stage="training", selftrain={
            "round": rnd, "step": step, "rendered": len(cands), "kept": [c.path for c in kept], "bar": round(bar, 2),
            "left_out": dict(reasons), "copy_limit": None if copy_max is None else round(copy_max, 3)})
        free_cuda()

    def _selftrain_copy_limit(self) -> float | None:
        """The copy score above which a self-training picture copies a photo (copycheck.copy_limit), None when this
        configuration's copy check is off."""
        checker = getattr(self, "copy_checker", None)
        if checker is None or not self.cfg.copy_check_on():
            return None
        from .copycheck import copy_limit

        return copy_limit(self.cfg.copy_max, checker.baseline)

    @torch.no_grad()
    def _selftrain_render(self, model, step: int, rnd: int, jobs: list) -> list[str]:
        """Render a round's pictures with the weight average, as the probes do (on every sampling GPU)."""
        self._free_for_rendering()
        with self._averaged(replicas=True), lora_mod.frozen_adapters(), self._sampling_slots(model, step) as slots:
            for sl in slots:
                sl.model.eval()
                lora_mod.set_extras_enabled(sl.model, True)
            try:
                neg_e, neg_m = self.arch.pad_embeds([load_text_embeds(self.cfg, self.negative_prompt())])
                title = f"self-training round {rnd} on {len(slots)} GPUs" if len(slots) > 1 else ""
                return self._render_round(slots, jobs, neg_e, neg_m, _Board(self.status, title))
            finally:
                for sl in slots:
                    lora_mod.set_extras_enabled(sl.model, False)

    def _selftrain_candidate(self, path: str, prompt: str, scale, side: int = 512):
        """A rendered picture's faces, likeness on the probes' scale (None when the face, or a full-body prompt's
        body, is missing), sharpness, thumbnail and copy score (copy_check)."""
        from . import selftrain as ST
        from .facesim import cut_off, image_size
        from .likeness import combine
        from .reward import is_full_body

        cfg = self.cfg
        c = ST.Candidate(str(path), prompt, None)
        face = body = None
        missing = False
        box = None
        if self.face_scorer is not None:
            fs = self.face_scorer.faces(path)
            c.faces = len(fs)
            if fs:
                c.det = float(fs[0].det_score)
                c.cut_off = cut_off(fs[0].bbox, image_size(path))
                box = fs[0].bbox
            if cfg.face_weight > 0:
                face = self.face_scorer.score(path).percent
                missing = face is None
        if self.body_scorer is not None and cfg.body_weight > 0:
            body, _ = self.body_scorer.score(path)
            missing = missing or (body is None and is_full_body(prompt))
        if scale is not None and getattr(scale, "normalize", False):
            face, body = scale.norm("face", face), scale.norm("body", body)
        if not missing:
            c.likeness = combine(face, body, cfg.face_weight, cfg.body_weight)
        c.face_sharp = ST.big_face(box, image_size(path), side)  # large enough at the training resolution
        c.sharp, c.thumb = ST.sharpness(path, box if c.face_sharp else None, side), ST.thumb(path)
        if self._selftrain_copy_limit() is not None:
            c.copy, c.copy_of = self.copy_checker.score(path)
        return c

    def _selftrain_trigger(self, prompt: str) -> str | None:
        """The word a self-training picture's dropped caption trains on: the one its prompt names, of LoRA Isolation's
        joined words, else of the run's and the datasets'. None (its prompt names none of them, or the word alone is
        not cached): the run's."""
        cfg = self.cfg
        words = [s.fused for s in getattr(self, "isolation", None) or []] or [cfg.trigger_word, *dataset_triggers(cfg)]
        word = next((w for w in words if contains_word(prompt, w)), None)
        return word if word is not None and dropout_text_path(cfg, word).exists() else None

    def _selftrain_add(self, kept: list[tuple[str, str]], step: int) -> int:
        """Train on these (image, prompt) pairs in place of the last round's: one item per training resolution the
        picture is not upscaled to, at selftrain_weight; latents and region maps in <job>/selftrain/cache. Returns
        the items added."""
        from . import regions as R
        from .dataset import Item, _hash, bucket_size
        from .facesim import image_size

        cfg = self.cfg
        cache = self.job_dir / "selftrain" / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        tag = self.arch.latent_tag
        new = []
        for image, prompt in kept:
            p = Path(image)
            w, h = image_size(p)
            for side in cfg.training_sides():
                if side * side > w * h * 1.05:  # an upscaled picture teaches blur
                    continue
                bw, bh = bucket_size(w, h, cfg, side)
                stem = f"{p.stem}_{_hash(R._file_key(p))}_{bw}x{bh}"  # (a job run again renders the same names)
                new.append(Item(image=p, caption=prompt, width=bw, height=bh,
                                latent_path=cache / f"{stem}{tag}.safetensors",
                                latent_flip_path=(cache / f"{stem}_flip{tag}.safetensors") if cfg.flip_augment
                                else None,
                                text_path=text_cache_path(cfg, prompt),
                                region_path=(cache / f"{stem}_regions.safetensors") if cfg.wants_regions() else None,
                                category="selftrain", side=side, repeats=1, dataset="selftrain",
                                loss_scale=cfg.selftrain_weight, trigger=self._selftrain_trigger(prompt)))
        if new:
            try:
                stamp = getattr(self.arch, "latent_fingerprint", None)
                stamp = stamp(cfg, getattr(self, "model_dir", None)) if stamp is not None else None
                if stamp is not None:  # (a job run again with another checkpoint: prepare_cache's check)
                    drop_other_latents(new, tag, stamp)
                cache_latents(new, cfg, self._home_vae())
            finally:
                self._park_vae()
            if cfg.wants_regions():  # face cells and landmarks; the person-mask models were unloaded after the photos
                analysis = R.analyze_faces(new, self._ensure_face_detector(), cache / "faces.json")
                self.face_analysis.update(analysis)
                R.cache_region_maps(new, cfg, analysis)
            if self.trigger_pos:  # attention localization reads the trigger in their captions too
                self.trigger_pos.update(self._trigger_positions(new, [cfg]))
        self.all_items = [it for it in self.all_items if it.category != "selftrain"] + new
        self._enter_stage(self.res_stage, step, initial=True)
        if self._race_running():  # the configuration keeps its own items and image queue when it is parked
            self.race.active.state.update(items=self.all_items, batcher=self.batcher, batch_iter=self.batch_iter)
        return len(new)

    # ------------------------------------------------------------ seed soup (see soup.py)
    def _soup_stage(self, model) -> None:
        """A greedy soup of soup_files, scored by the likeness probes: each file alone (the best also at every soup
        strength, so a soup is never credited for a strength change), then best-first, each next file joins the soup
        when the soup's score at its best strength does not drop. Saves <job>_soup.safetensors and soup.json."""
        import json

        from . import soup as S
        from .config import soup_strength_list
        from .likeness import combine, probe_seed_count

        cfg = self.cfg
        if self.controller is None:
            raise ValueError("The soup is picked by the likeness probes, which could not be set up (references, "
                             "probe prompts and their scoring packages)")
        t0 = time.time()
        out_dir = self.job_dir / "soup"
        out_dir.mkdir(exist_ok=True)
        strengths = soup_strength_list(cfg.soup_strengths)
        names = [Path(p).name for p in cfg.soup_files]
        self.status.update(stage="seed soup: reading the LoRAs")
        ings = [S.read_ingredient(p) for p in cfg.soup_files]
        fmt = self.arch.lora_format
        log.info("Seed soup: %d LoRAs (%s), rank %s, strengths %s, %d probe seed(s) each", len(ings),
                 ", ".join(names), cfg.soup_rank or "exact", ", ".join(f"{s:g}" for s in strengths), cfg.probe_seeds)
        self._free_for_rendering()
        with lora_mod.frozen_adapters(), self._sampling_slots(model, 0) as slots:  # the base model: the scale's zero
            face, body, _, _ = self._probe_with(slots, 0, tag="soup_base")
        if self.controller.normalize:
            self.controller._set_floors(face, body)
            log.info("Likeness scale: %s (%d seeds)", self.controller.describe_scale(), probe_seed_count(cfg, 0))
        trials: list[dict] = []

        def score(members: list[int], strength: float, label: str) -> float | None:
            stubs, rep = S.cook([ings[i] for i in members], rank=cfg.soup_rank, strength=strength,
                                device=self.devices[0])
            path = S.save(stubs, out_dir / "candidate.safetensors", [cfg.soup_files[i] for i in members], rep, fmt)
            self.status.update(stage=f"seed soup: probing {label}")
            f, b, _ = self._soup_probe(model, path, f"soup{len(trials) + 1:02d}")
            comb = combine(self.controller.norm("face", f), self.controller.norm("body", b), cfg.face_weight,
                           cfg.body_weight)
            if rep["energy"] < 0.5 and not trials:
                log.warning("Seed soup: rank %d keeps only %.0f%% of the change (LoKr and high-rank files change "
                            "nearly every direction): a higher soup_rank, or 0 for LoRA files, keeps more",
                            cfg.soup_rank, rep["energy"] * 100)
            trials.append({"files": [names[i] for i in members], "strength": strength, "score": comb, "face": f,
                           "body": b, "agreement": rep["agreement"], "norm_ratio": rep["norm_ratio"],
                           "energy": rep["energy"]})
            fmt_s = "n/a" if comb is None else f"{comb:.1f}%"
            log.info("Seed soup: %s at strength %g -> %s%s", label, strength, fmt_s,
                     f" ({S.describe(rep)})" if len(members) > 1 else "")
            return comb

        def val(x):
            return float("-inf") if x is None else x

        alone = [score([i], 1.0, names[i]) for i in range(len(ings))]
        order = sorted(range(len(ings)), key=lambda i: -val(alone[i]))
        soup, best, best_s = [order[0]], alone[order[0]], 1.0
        for s in strengths:  # the best file alone at the other strengths: what a stronger soup must beat
            if s != 1.0:
                v = score([order[0]], s, names[order[0]])
                if val(v) > val(best):
                    best, best_s = v, s
        for j in order[1:]:
            cand = soup + [j]
            got = [(score(cand, s, " + ".join(names[i] for i in cand)), s) for s in strengths]
            v, s = max(got, key=lambda g: val(g[0]))
            if val(v) >= val(best):
                soup, best, best_s = cand, v, s
                log.info("Seed soup: %s joins (%.1f%% at strength %g)", names[j], val(v), s)
            else:
                log.info("Seed soup: %s left out (the soup with it scores %s, without %s)", names[j],
                         "n/a" if v is None else f"{v:.1f}%", "n/a" if best is None else f"{best:.1f}%")
        uniform = score(list(range(len(ings))), 1.0, "every file (plain average)") if len(soup) < len(ings) else None
        stubs, rep = S.cook([ings[i] for i in soup], rank=cfg.soup_rank, strength=best_s, device=self.devices[0])
        final = S.save(stubs, self.job_dir / f"{cfg.job_name}_soup.safetensors", [cfg.soup_files[i] for i in soup],
                       rep, fmt)
        (out_dir / "candidate.safetensors").unlink(missing_ok=True)
        (out_dir / "soup.json").write_text(json.dumps({
            "files": names, "alone": dict(zip(names, alone)), "soup": [names[i] for i in soup], "strength": best_s,
            "score": best, "uniform": uniform, "report": rep, "trials": trials}, indent=1), encoding="utf-8")
        what = ("only " + names[soup[0]] + ": no soup beat it" if len(soup) == 1
                else " + ".join(names[i] for i in soup))
        log.info("Seed soup done: %s at strength %g scores %s (the best single file %s%s) -> %s (%.0fs)", what, best_s,
                 "n/a" if best is None else f"{best:.1f}%", f"{val(alone[order[0]]):.1f}%",
                 "" if uniform is None else f", every file averaged {val(uniform):.1f}%", final.name, time.time() - t0)
        self.status.data["saved"].append(str(final))
        self.status.update(stage="finished", done=True, soup={"files": [names[i] for i in soup], "strength": best_s,
                                                              "score": best, "trials": trials})

    # ------------------------------------------------------------ noise check (see likeness_stats.py)
    def _noise_stage(self, model) -> None:
        """How far the probes move with their seeds: the base model (the normalized scale's zero), then every
        noise_files LoRA at noise_seeds seeds, all on the same seeds. Writes noise/noise.json
        (likeness_stats.noise_report) and logs the seeds a probe needs to tell gaps apart and a likeness_noise_band."""
        import json

        from . import likeness_stats as LS
        from .likeness import combine_seeds, mean_of, probe_seed_count

        cfg = self.cfg
        if self.controller is None:
            raise ValueError("The noise check measures the likeness probes, which could not be set up (references, "
                             "probe prompts and their scoring packages)")
        t0 = time.time()
        out_dir = self.job_dir / "noise"
        out_dir.mkdir(exist_ok=True)
        log.info("Noise check: %d LoRA(s), %d probe seeds each (seeds %d-%d)", len(cfg.noise_files), cfg.noise_seeds,
                 cfg.probe_seed, cfg.probe_seed + cfg.noise_seeds - 1)
        self._free_for_rendering()
        self.status.update(stage="noise check: probing the base model")
        with lora_mod.frozen_adapters(), self._sampling_slots(model, 0) as slots:  # the base model: the scale's zero
            face, body, _, seeds0 = self._probe_with(slots, 0, tag="noise_base")
        self.controller.has_gold = "gold" in seeds0
        if self.controller.normalize:
            self.controller._set_floors(face, body, mean_of(seeds0.get("gold")))
            log.info("Likeness scale: %s (%d seeds)", self.controller.describe_scale(), probe_seed_count(cfg, 0))
        files, raw = {}, {}
        for i, p in enumerate(cfg.noise_files):
            name = Path(p).name
            if name in files:
                name = f"{i + 1}:{name}"
            self.status.update(stage=f"noise check: probing {name} ({i + 1}/{len(cfg.noise_files)})")
            _, _, seeds = self._soup_probe(model, p, f"noise{i + 1:02d}", n_seeds=cfg.noise_seeds)
            per = self.controller.seed_scores(seeds)
            files[name] = {"face": per["face_norm_seeds"], "body": per["body_norm_seeds"],
                           "combined": combine_seeds(per["face_norm_seeds"], per["body_norm_seeds"], cfg.face_weight,
                                                     cfg.body_weight)}
            raw[name] = {"face": per["face_seeds"], "body": per["body_seeds"]}
            if "gold_norm_seeds" in per:  # the held-out FaceNet face, alone and combined with the body
                files[name]["gold"] = per["gold_norm_seeds"]
                files[name]["combined_gold"] = combine_seeds(per["gold_norm_seeds"], per["body_norm_seeds"],
                                                             cfg.face_weight, cfg.body_weight)
                raw[name]["gold"] = per["gold_seeds"]
            m, sd = LS.mean_sd(files[name]["combined"])
            log.info("Noise check: %s scores %s (seeds spread %s)", name, "n/a" if m is None else f"{m:.1f}%",
                     "n/a" if sd is None else f"{sd:.1f} points")
        rep = LS.noise_report(files, cfg.probe_seeds, cfg.probe_ema)
        rep.update(seeds=list(range(cfg.probe_seed, cfg.probe_seed + cfg.noise_seeds)), per_seed=files, raw=raw,
                   scale=self.controller.scale_record() if self.controller.normalize else {})
        (out_dir / "noise.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        for line in LS.describe(rep):
            log.info("Noise check: %s", line)
        log.info("Noise check done in %.0fs -> %s", time.time() - t0, out_dir / "noise.json")
        comb = rep["kinds"]["combined"]
        noise = {"sigma": comb.get("sigma"), "sd_diff": comb.get("sd_diff"), "rho": comb.get("rho"),
                 "seeds_needed": comb.get("seeds_needed"), "suggested_noise_band": rep.get("suggested_noise_band")}
        for kind in ("face", "gold"):
            if kind in rep["kinds"]:
                noise[f"{kind}_sd_diff"] = rep["kinds"][kind].get("sd_diff")
        self.status.update(stage="finished", done=True, noise=noise)

    @torch.no_grad()
    def _soup_probe(self, model, path, tag: str, n_seeds: int | None = None):
        """Probe the model with a LoRA file attached as an extra (the training adapter is untouched and still
        zero), then take it off again. Returns the raw (face, body, per-seed scores); n_seeds overrides probe_seeds."""
        self.arch.check_lora_file(path, model=model)
        with self._probe_lora(model, path):
            self._free_for_rendering()
            with lora_mod.frozen_adapters(), self._sampling_slots(model, 0) as slots:
                face, body, _, seeds = self._probe_with(slots, 0, tag=tag, n_seeds=n_seeds)
        return face, body, seeds

    @contextlib.contextmanager
    def _probe_lora(self, model, path):
        """A finished LoRA on the model (and its copies) as an extra inside the block, off again after it. ValueError
        when none of its layers is in this model: the base model would be scored under the file's name."""
        from .lora import LoRALinear

        models = [m for m, _, _ in self.replicas] or [model]
        sizes = {id(mod): (len(mod.extras), len(mod.extra_biases)) for m in models for mod in m.modules()
                 if isinstance(mod, LoRALinear)}
        lists = ("_rz_param_diffs", "_rz_conv_extras")  # the file's norm offsets and Conv2d layers too
        kept = {(id(m), k): len(m.__dict__.get(k, [])) for m in models for k in lists}
        try:
            for m in models:
                n = lora_mod.attach_extra_lora(m, str(path), 1.0, rename=getattr(self.arch, "lora_module_name", None),
                                               convert=getattr(self.arch, "extra_lora_converter", None))
                if not n:
                    raise ValueError(f"{Path(path).name} matches no layer of this {self.arch.label} model, so it "
                                     f"cannot be scored: pick LoRAs made for it (soup_files / noise_files)")
            yield
        finally:
            for m in models:
                for mod in m.modules():
                    if isinstance(mod, LoRALinear):
                        n_e, n_b = sizes.get(id(mod), (0, 0))
                        del mod.extras[n_e:]
                        del mod.extra_biases[n_b:]
                for k in lists:  # (_probe_with switched the extras off: the weights are back)
                    if k in m.__dict__:
                        del m.__dict__[k][kept[id(m), k]:]

    def _likeness_scale(self):
        """The scale the samples' scores are normalized on: the probe controller's (its floors from the step-0
        probe), else one with the references' ceilings and default floors; None with likeness_normalize off."""
        if not self.cfg.likeness_normalize:
            return None
        if self.controller is not None:
            return self.controller
        if getattr(self, "_fallback_scale", None) is None:
            from .likeness import LikenessController

            self._fallback_scale = LikenessController(self.cfg, **self._controller_ceilings())
        return self._fallback_scale

    def _controller_ceilings(self) -> dict:
        """The references' own self-similarity per scorer (raw percent), the 100 of the normalized scale."""
        out = {}
        for key, scorer in (("face_ceiling", self.face_scorer), ("body_ceiling", self.body_scorer)):
            sim = getattr(scorer, "ref_self_similarity", None) if scorer is not None else None
            if sim is not None:
                out[key] = float(sim) * 100.0
        sim = getattr(self.face_scorer, "gold_self_similarity", None) if self.face_scorer is not None else None
        if sim is not None:
            out["gold_ceiling"] = float(sim) * 100.0
        return out

    @torch.no_grad()
    def _probe_with(self, slots, step, tag: str = "", n_seeds: int | None = None, check: bool | None = None):
        """Render and score one probe: (face, body, images, seeds), face / body the mean raw score over the seeds that
        were scored, seeds each seed's own ({"face": [...], "body": [...]}, seed order, None = no face / body found;
        "gold" too with the held-out recognizer). n_seeds overrides probe_seeds (the noise check). check: also read
        the renders' frames for the prompt check (by default only a plain probe does; the block audit asks for it on
        its likeness-only renders)."""
        try:  # the sampling extras go off again whatever fails: left on, training would go on against them
            for sl in slots:
                sl.model.eval()
                lora_mod.set_extras_enabled(sl.model, True)
            neg_e, neg_m = self.arch.pad_embeds([load_text_embeds(self.cfg, render_negative(self, "probe"))])
            jobs = self._probe_jobs(step, tag, n_seeds, len(slots))
            title = f"probes at step {step} on {len(slots)} GPUs" if len(slots) > 1 and len(jobs) > 1 else ""
            board = _Board(self.status, title)
            t0 = time.time()
            images = self._render_round(slots, jobs, neg_e, neg_m, board)
            if not tag and n_seeds is None:
                self._remote_note("probe", time.time() - t0, len(jobs))
        finally:
            for sl in slots:
                lora_mod.set_extras_enabled(sl.model, False)
        if check is None:
            check = not tag and n_seeds is None
        # (clarity only for a plain probe: a tagged or counted one - the noise check, the soup's base, the block audit -
        # discards what it would measure)
        face, body, seeds = self._score_probe(jobs, images, step, check=check, clarity=not tag and n_seeds is None)
        return face, body, images, seeds

    def _probe_jobs(self, step: int, tag: str = "", n_seeds: int | None = None, n_slots: int = 1) -> list:
        """The probe's RenderJobs: each enabled kind (face / body) with a scorer, one per seed; then the extra prompts
        of the prompt check (probe_checks), which are rendered and looked at but never scored. A probe with a tag or
        its own seed count (the soup's base, the noise check) renders the likeness prompts alone."""
        from . import promptcheck
        from .likeness import probe_body_size, probe_seed_count

        cfg = self.cfg
        out_dir = self.job_dir / "probes"
        out_dir.mkdir(exist_ok=True)
        if getattr(self, "person_likeness", None) is not None and not tag and not n_seeds:
            return self._person_probe_jobs(step, out_dir, n_slots)
        jobs = []
        for kind, prompt in (("face", cfg.probe_face_prompt), ("body", cfg.probe_body_prompt)):
            if not prompt:
                continue
            if kind == "face" and self.face_scorer is None:
                continue
            if kind == "body" and self.body_scorer is None:
                continue
            w, h = (cfg.probe_size, cfg.probe_size) if kind == "face" else probe_body_size(cfg.probe_size)
            n = n_seeds or probe_seed_count(cfg, step)  # more at step 0: the normalized scale's zero
            if kind == "body" and step == 0 and getattr(self.body_scorer, "needs_strangers", False):
                from .bodyanchor import STRANGER_SEEDS

                n = max(n, STRANGER_SEEDS)  # the anchored body score's zero: the base model's renders
            for k in range(n):
                jobs.append(RenderJob(render_prompt(self, prompt, "probe"), w, h, cfg.probe_steps, cfg.probe_cfg,
                                      cfg.probe_seed + k,
                                      out_dir / f"{self._image_prefix()}{tag or f'step{step:06d}'}_{kind}_{k}.png",
                                      f"probe {kind} seed {k + 1}/{n} at step {step}" if n_slots == 1
                                      else f"probe {kind} seed {k + 1}/{n}", kind, frames=render_frames(self, "probe"),
                                      shown=prompt))
        if tag or n_seeds or (self.face_scorer is None and self.body_scorer is None):
            return jobs
        n = max(1, int(cfg.probe_check_seeds))
        for c in promptcheck.extra_checks(cfg):
            w, h = (cfg.probe_size, cfg.probe_size) if c.kind == "face" else probe_body_size(cfg.probe_size)
            for k in range(n):
                jobs.append(RenderJob(render_prompt(self, c.prompt, "probe"), w, h, cfg.probe_steps, cfg.probe_cfg,
                                      cfg.probe_seed + k,
                                      out_dir / f"{self._image_prefix()}step{step:06d}_check-{c.name}_{k}.png",
                                      f"prompt check {c.name} seed {k + 1}/{n} at step {step}" if n_slots == 1
                                      else f"prompt check {c.name} seed {k + 1}/{n}", f"check:{c.name}",
                                      frames=render_frames(self, "probe"), shown=c.prompt))
        return jobs

    def _probe_frame(self, path, expect: str, scorers: tuple | None = None) -> dict | None:
        """One probe render's frame for the prompt check (promptcheck.read_frame). None when nothing can be told; never
        raises (a probe must not fail on the check). scorers: (face, body) to read with instead of the run's (a
        person's)."""
        from . import promptcheck

        face_scorer, body_scorer = scorers if scorers is not None else (self.face_scorer, self.body_scorer)
        try:
            return promptcheck.read_frame(path, expect, face_scorer, body_scorer)
        except Exception as e:  # noqa: BLE001
            if not getattr(self, "_frame_warned", False):
                self._frame_warned = True
                log.warning("Prompt check: could not read a probe render's framing (%s: %s); such renders count as "
                            "unclear. This warning shows once", type(e).__name__, e)
            return None

    def _measure_clarity(self, into: dict, kind: str, path) -> None:
        """Clarity of one face or body probe picture, appended to into[kind] (clarity.measure; None when it cannot be
        read). Logged only; never raises into a probe."""
        got = None
        try:
            from . import clarity

            got = clarity.measure(path)
        except Exception as e:  # noqa: BLE001  (a None keeps the pictures in step with the seeds)
            log.debug("Clarity: %s", e)
        into.setdefault(kind, []).append(got)

    def _score_probe(self, jobs: list, images: list[str], step: int, check: bool = True, clarity: bool = True):
        """Score a probe's rendered images: (face, body, seeds) as _probe_with returns them. check: also read each
        checked prompt's renders for the prompt check, into seeds["frames"] ({prompt name: [frame per seed]}).
        clarity: also measure each face and body picture's sharpness (clarity.py), into seeds["clarity"] ({kind:
        [measure per picture]}), whether or not its likeness score was skipped."""
        from . import promptcheck

        if getattr(self, "person_likeness", None) is not None:
            return self._score_person_probe(jobs, images, step, check, clarity)
        specs = {c.name: c for c in promptcheck.checks(self.cfg)} if check else {}
        frames: dict[str, list] = {}
        seeds: dict[str, list] = {"face": [], "body": []}
        sharp: dict[str, list] = {}
        gold = self.face_scorer is not None and getattr(self.face_scorer, "gold", None) is not None
        if gold:
            seeds["gold"] = []
        if step == 0 and getattr(self.body_scorer, "needs_strangers", False):  # the first base-model probe
            self._set_body_strangers([p for job, p in zip(jobs, images) if job.kind == "body"])
        self.status.update(stage=f"scoring probes (step {step})")
        for job, p in zip(jobs, images):  # scoring stays in this thread: the scorers are not shared across threads
            if clarity and job.kind in ("face", "body"):
                self._measure_clarity(sharp, job.kind, p)
            if job.kind == "face":
                sc = self.face_scorer.score(p, step, 0, gold=gold, qc=True)
                if sc.skipped:
                    log.info("Probe step %d: %s face left unscored (%s)", step, Path(p).name, sc.skipped)
                seeds["face"].append(sc.percent)
                if gold:
                    seeds["gold"].append(sc.gold_percent)
            elif job.kind == "body":
                seeds["body"].append(self.body_scorer.score(p)[0])
            spec = specs.get(job.kind[6:] if job.kind.startswith("check:") else job.kind)
            if spec is not None and spec.expect:
                frames.setdefault(spec.name, []).append(self._probe_frame(p, spec.expect))
        if any(f is not None for group in frames.values() for f in group):
            seeds["frames"] = frames
        if sharp:
            seeds["clarity"] = sharp
        face_scores = [v for v in seeds["face"] if v is not None]
        body_scores = [v for v in seeds["body"] if v is not None]
        face = sum(face_scores) / len(face_scores) if face_scores else None
        body = sum(body_scores) / len(body_scores) if body_scores else None
        return face, body, seeds

    # ------------------------------------------------------------ per-person likeness (personlikeness.py)
    def _person_probe_jobs(self, step: int, out_dir: Path, n_slots: int = 1) -> list:
        """Per-person likeness: each person's face and body probes (with that person's scorer and prompt), the same
        seeds for everyone, then each person's prompt-check prompts; every job tagged with its person. Images:
        probes/step<NNNNNN>_<person>_<kind>_<K>.png and step<NNNNNN>_<person>_check-<name>_<K>.png."""
        from . import promptcheck
        from .likeness import probe_body_size, probe_seed_count

        cfg, pl = self.cfg, self.person_likeness
        jobs = []
        n_check = max(1, int(cfg.probe_check_seeds))
        for key in pl.order:
            pcfg = pl.controllers[key].cfg
            face_sc, body_sc = self.person_scorers.get(key, (None, None))
            for kind, prompt, scorer in (("face", pcfg.probe_face_prompt, face_sc),
                                         ("body", pcfg.probe_body_prompt, body_sc)):
                if not prompt or scorer is None:
                    continue
                w, h = (cfg.probe_size, cfg.probe_size) if kind == "face" else probe_body_size(cfg.probe_size)
                n = probe_seed_count(cfg, step)  # more at step 0: each person's own scale's zero
                for k in range(n):
                    jobs.append(RenderJob(render_prompt(self, prompt, "probe"), w, h, cfg.probe_steps, cfg.probe_cfg,
                                          cfg.probe_seed + k,
                                          out_dir / f"{self._image_prefix()}step{step:06d}_{key}_{kind}_{k}.png",
                                          f"probe {key} {kind} seed {k + 1}/{n} at step {step}" if n_slots == 1
                                          else f"probe {key} {kind} seed {k + 1}/{n}", kind,
                                          frames=render_frames(self, "probe"), shown=prompt, person=key))
            if face_sc is None and body_sc is None:
                continue
            for c in promptcheck.extra_checks(pcfg):
                w, h = (cfg.probe_size, cfg.probe_size) if c.kind == "face" else probe_body_size(cfg.probe_size)
                for k in range(n_check):
                    jobs.append(RenderJob(render_prompt(self, c.prompt, "probe"), w, h, cfg.probe_steps, cfg.probe_cfg,
                                          cfg.probe_seed + k,
                                          out_dir / f"{self._image_prefix()}step{step:06d}_{key}_check-{c.name}_{k}.png",
                                          f"prompt check {key} {c.name} seed {k + 1}/{n_check} at step {step}"
                                          if n_slots == 1 else f"prompt check {key} {c.name} seed {k + 1}/{n_check}",
                                          f"check:{c.name}", frames=render_frames(self, "probe"), shown=c.prompt,
                                          person=key))
        return jobs

    def _score_person_probe(self, jobs: list, images: list[str], step: int, check: bool = True, clarity: bool = True):
        """Per-person likeness: score each render with its own person's scorers (and its framing for that person's
        prompt check), and each face render with every other person's face scorer (bleed, logged only). Returns (None,
        None, {"people": {person: (face, body, images, seeds)}, "bleed": {"A>B": mean raw percent}})."""
        from . import promptcheck

        pl = self.person_likeness
        self.status.update(stage=f"scoring probes (step {step})")
        out, bleed = {}, {}
        for key in pl.order:
            face_sc, body_sc = self.person_scorers.get(key, (None, None))
            mine = [(job, p) for job, p in zip(jobs, images) if job.person == key]
            if not mine:
                continue
            specs = {c.name: c for c in promptcheck.checks(pl.controllers[key].cfg)} if check else {}
            frames: dict[str, list] = {}
            seeds: dict[str, list] = {"face": [], "body": []}
            sharp: dict[str, list] = {}
            # gold only with this person's own gold references (the shared model alone scores nothing)
            gold = (face_sc is not None and getattr(face_sc, "gold", None) is not None
                    and getattr(face_sc, "gold_refs", None) is not None)
            if gold:
                seeds["gold"] = []
            framing = (face_sc or self.face_scorer, body_sc or self.body_scorer)  # (the run's detect, never score)
            for job, p in mine:  # scoring stays in this thread: the scorers are not shared across threads
                if clarity and job.kind in ("face", "body"):
                    self._measure_clarity(sharp, job.kind, p)
                if job.kind == "face" and face_sc is not None:
                    sc = face_sc.score(p, step, 0, gold=gold, qc=True)
                    if sc.skipped:
                        log.info("Probe step %d: %s face left unscored (%s)", step, Path(p).name, sc.skipped)
                    seeds["face"].append(sc.percent)
                    if gold:
                        seeds["gold"].append(sc.gold_percent)
                    for other in pl.order:  # bleed: this person's render against the others' faces
                        other_sc = self.person_scorers.get(other, (None, None))[0]
                        if other != key and other_sc is not None:
                            bleed.setdefault(f"{key}>{other}", []).append(other_sc.score(p, step, 0, qc=True).percent)
                elif job.kind == "body" and body_sc is not None:
                    seeds["body"].append(body_sc.score(p)[0])
                spec = specs.get(job.kind[6:] if job.kind.startswith("check:") else job.kind)
                if spec is not None and spec.expect:
                    frames.setdefault(spec.name, []).append(self._probe_frame(p, spec.expect, framing))
            if any(f is not None for group in frames.values() for f in group):
                seeds["frames"] = frames
            if sharp:
                seeds["clarity"] = sharp
            face_scores = [v for v in seeds["face"] if v is not None]
            body_scores = [v for v in seeds["body"] if v is not None]
            out[key] = (sum(face_scores) / len(face_scores) if face_scores else None,
                        sum(body_scores) / len(body_scores) if body_scores else None, [p for _, p in mine], seeds)
        from .likeness import mean_of

        return None, None, {"people": out, "bleed": {pair: mean_of(v) for pair, v in bleed.items()}}

    def run_probe(self, model, step, optimizer, scheduler, injected, ema=None, sync_replicas: bool = True) -> bool:
        """Render + score probes, update the controller, apply its actions. Returns True to stop training.

        With a weight average the probes score it, so a best checkpoint is exactly the weights that were scored; `ema`
        is that average when it is not the trainer's own (the parallel race's configurations). A Keel optimizer's
        probe-gated lookahead then hears the decision, with the raw weights back in place; the data-parallel copies
        follow a pull when sync_replicas. With probe_async it renders here too (training waits for it anyway, and
        the training GPU is idle) while the probe GPU finishes the probe it has, which is acted on first."""
        if self.probe_worker is not None:
            t0 = time.time()
            self._free_for_rendering()
            with self._averaged(replicas=True), lora_mod.frozen_adapters(), \
                    self._sampling_slots(model, step) as slots:
                scored = lora_mod.lora_state(injected) if hasattr(optimizer, "on_probe") else None  # before a pull
                face, body, images, seeds = self._probe_with(slots, step)
            took = f"{time.time() - t0:.1f}s"
            stop = self.probe_worker is not None and self._probe_async_take(step, optimizer, scheduler, wait=True)
            with self._averaged(replicas=True):
                stop = self._probe_finish(step, face, body, images, seeds, took, optimizer, scheduler,
                                          injected) or stop
            self._keel_probe(optimizer, ema, sync_replicas, scored)
            return stop
        self._free_for_rendering()
        with self._averaged(replicas=True):
            stop = self._run_probe(model, step, optimizer, scheduler, injected)
            # report only: after the probe was scored and acted on, on the same weights (a stopping probe's too: they
            # are the run's last)
            self._block_audit_after_probe(model, step)
        self._keel_probe(optimizer, ema, sync_replicas)
        return stop

    def _hull_arm(self, optimizer, taps, regions):
        """Hull's region gains for this batch (lora.HullArm), or None: another optimizer, gains off, no parts, or every
        gain 1 (Hull is then H0 exactly, with autograd's own backward)."""
        from .regions import token_gains

        cfg = self.cfg
        sink = getattr(optimizer, "add_excess", None)
        if sink is None or not cfg.wants_parts() or taps is None or regions is None:
            return None
        extra, face = [], []
        for rm in regions.meta:
            if rm.parts is None:
                extra.append(None)
                face.append(None)
                continue
            gains, mask = token_gains(rm.parts, rm.face_cells, cfg.hull_gain_body, cfg.hull_gain_background)
            extra.append((gains - 1.0).flatten())
            face.append(mask.flatten() if cfg.hull_face_safe and bool(mask.any()) else None)
        if all(e is None for e in extra) and id(cfg) not in self.hull_unarmed:
            self.hull_unarmed.add(id(cfg))
            log.warning("Hull regions: a batch reached training without a parts map, so it trains as plain Hull; "
                        "this warning shows once per configuration")
        if all(e is None or not bool(e.any()) for e in extra):
            return None
        return lora_mod.HullArm(extra, face, lambda: taps.layout, sink)

    def _keel_probe(self, optimizer, ema=None, sync_replicas: bool = True, scored: dict | None = None) -> None:
        """Keel's probe-gated lookahead (keel_lookahead): the controller's smoothed decision score and its noise band
        to the optimizer, which anchors the weights that scored or pulls the weights back toward the anchor. The
        weights that scored are the average's shadow (`ema`, the trainer's own when None) or the raw weights, or
        `scored`: a lora_state of them (an async probe's, sent to the probe GPU up to probe_every steps earlier; the
        step it scored at is la_scored_step, set by _probe_act). With keel_lookahead_holdout the held-out sweeps decide
        instead (_la_tick) and the probes do nothing here."""
        on_probe = getattr(optimizer, "on_probe", None)
        if on_probe is None or self.controller is None or getattr(self, "la_source", "probes") != "probes":
            return
        if getattr(self, "person_likeness", None) is not None and getattr(self, "likeness_stale", False):
            log.info("Keel lookahead: no decision at this probe (a person has no usable likeness score), so the "
                     "weights are neither anchored nor pulled back")
            return
        Trainer._la_decide(self, optimizer, self.controller.combined_ema, self.cfg.likeness_noise_band, 0.0, ema,
                           sync_replicas, scored, getattr(self, "la_scored_step", None), "probe")

    # ------------------------------------------------------------ Keel's lookahead: held-out score, timestep switches
    def _la_switches(self) -> list[tuple[str, float]]:
        """The timestep switches at the lookahead's pulls, [(sampling, pull lr)] (config.lookahead_switches); none in
        a race (which refuses them)."""
        cfg = getattr(self, "cfg", None)
        return [] if cfg is None or getattr(self, "race", None) is not None else cfg.lookahead_switches()

    def _la_alive(self) -> bool:
        """Whether what the lookahead follows can still speak: the held-out sweeps (a sweep that has not failed, with
        held-out pictures) or the probes' controller."""
        if self.la_source == "holdout":
            return self.sweep is not None and not self.sweep.failed and any(p["held"] for p in self.sweep.probes)
        return self.la_source == "probes" and self._la_probes()

    def _la_probes(self) -> bool:
        """Likeness probes run during the steps (a reward stage's own probes come after them, with probe_every 0)."""
        return self.controller is not None and self.cfg.probe_every > 0

    def _la_pending(self) -> bool:
        """A timestep switch is still to come."""
        return len(self._la_switches()) > self.ts_stage

    def _la_hold_refresh(self) -> None:
        """The early stops (likeness_patience, step_up_stop_patience, holdout_patience) cannot end the run while a
        switch is pending and the source is alive, or the type now running has a maximum number of steps (which
        switches without a source): they wait for the last timestep type."""
        hold = self._la_pending() and (self._la_alive() or self._la_limit_of(self.ts_stage)[1] > 0)
        after = self.la_last_switch if self._la_switches() else -1  # a late result from before it is no count
        if self.controller is not None:
            self.controller.hold_stops, self.controller.count_after = hold, after
        if self.sweep is not None:
            self.sweep.hold_stop, self.sweep.count_after = hold, after

    def _la_limits(self) -> list[tuple[int, int]]:
        """The step limits of the timestep types that have a switch to come, [(min, max)] (config.lookahead_limits);
        none in a race (which refuses the switches)."""
        cfg = getattr(self, "cfg", None)
        return [] if cfg is None or getattr(self, "race", None) is not None else cfg.lookahead_limits()

    def _la_limit_of(self, stage: int) -> tuple[int, int]:
        """(minimum, maximum) steps of the timestep type `stage` (0 = the starting type); (0, 0) for the last type,
        which has no limits, and for a limit that is not set."""
        limits = self._la_limits()
        return limits[stage] if 0 <= stage < len(limits) else (0, 0)

    def _la_ran(self) -> int:
        """The steps the current timestep type has run: from the step it began (ts_starts, which a resume keeps) to
        the step the loop is at."""
        stage = self.ts_stage
        return max(0, self.la_now - (self.ts_starts[stage] if stage < len(self.ts_starts) else 0))

    def _ts_whys_list(self) -> list:
        """Why each stage began (ts_whys), the trainer's own list, as long as ts_starts."""
        whys = self.__dict__.setdefault("ts_whys", [""])
        while len(whys) < len(self.ts_starts):
            whys.append("")
        return whys

    def _ts_stage_cfg(self, stage: int):
        """The config sigmas are drawn with at `stage`: cfg itself at 0, else a copy at the switch's sampling (made
        once). cfg.timestep_sampling is never changed: cfg goes into states, LoRA metadata and reports."""
        if stage <= 0:
            return None
        c = self.ts_cfgs.get(stage)
        if c is None:
            c = copy.copy(self.cfg)
            c.timestep_sampling = self._la_switches()[stage - 1][0]
            self.ts_cfgs[stage] = c
        return c

    def _ts_enter(self, stage: int) -> None:
        """Draw at `stage` from now on: its config, and the bucket deck made for its sampling."""
        n = len(self._la_switches())
        self.ts_stage = max(0, min(int(stage), n))
        self.ts_draw_cfg = self._ts_stage_cfg(self.ts_stage)
        self.ts_strata = make_strata(self.ts_draw_cfg or self.cfg)

    def _ts_name(self, stage: int | None = None) -> str:
        stage = self.ts_stage if stage is None else stage
        sw = self._la_switches()
        return sw[stage - 1][0] if 0 < stage <= len(sw) else self.cfg.timestep_sampling

    def _ts_status(self) -> dict | None:
        """status.json's timestep_stage: the stage (1-based), how many there are, its sampling, the step it began at and
        what the lookahead follows; None when neither the switches nor the held-out source are on."""
        n = len(self._la_switches()) + 1
        if self.race is not None or not self.cfg.lookahead_acts() or (n == 1 and not self.cfg.lookahead_holdout_on()):
            return None
        return {"stage": self.ts_stage + 1, "count": n, "sampling": self._ts_name(),
                "since": self.ts_starts[self.ts_stage] if self.ts_stage < len(self.ts_starts) else 0,
                "starts": list(self.ts_starts), "whys": list(self._ts_whys_list()),
                "source": {"holdout": "held-out", "probes": "probes"}.get(self.la_source, "none")}

    def _la_setup(self, cfg, optimizer, step: int) -> None:
        """At the start of the loop: what the lookahead follows (the held-out sweeps when asked for and they can run,
        else the probes), the stop holds, the status line, and the warnings for a source that is not there."""
        self.la_queue = []
        self.la_now = step
        if self.race is not None or not cfg.lookahead_acts() or getattr(optimizer, "on_probe", None) is None:
            self.la_source = "probes"
            self._la_step_up_refresh(False)
            return
        asked = cfg.lookahead_holdout_on()
        self.la_source = "holdout" if asked else "probes"
        staged = asked or bool(cfg.lookahead_switches())
        if asked and not self._la_alive():
            self._la_fallback(optimizer, "no held-out sweep is running: it could not start or has no held-out "
                                         "pictures")
        elif self.la_source == "probes" and not self._la_probes() and staged:
            log.warning("Keel lookahead: there are no likeness probes to follow (probe_every, probe prompts, the "
                        "references), so pulling back is OFF in this run%s", self._la_off_note())
            self.la_source = "none"  # (nor does the one probe at the end of the steps pull)
        sw = self._la_switches()
        if sw:
            log.info("Keel lookahead timestep switches: %s", self._ts_chain())
            if any(lo or hi for lo, hi in self._la_limits()):
                log.info("Keel lookahead step limits per timestep type: %s", self._ts_limit_text())
        if asked and self.la_source == "holdout":
            log.info("Keel lookahead follows the held-out photos' subject score (a sweep's mean over %d noise levels, "
                     "%s); scores are not comparable with runs on three levels",
                     len(self.sweep.sigmas), ", ".join(f"{x:g}" for x in self.sweep.sigmas))
        self._la_step_up_refresh()
        self._la_hold_refresh()
        status = self._ts_status()
        if status is not None:
            self.status.update(timestep_stage=status)

    def _la_off_note(self) -> str:
        """What the "pulling back is OFF" warnings add about the timestep switches: they are off too, except where a
        type has a maximum number of steps (keel_lookahead_stage1_max / stage2_max): that switch still happens."""
        if not self._la_switches():
            return ""
        if any(hi > 0 for _, hi in self._la_limits()):
            return (", and a timestep switch happens only where its type has a maximum number of steps "
                    "(keel_lookahead_stage1_max / stage2_max)")
        return ", and so are the timestep switches"

    def _ts_limit_text(self) -> str:
        """The step limits as text: "style: min 500, max 3000 steps; logit_normal: no limits; identity: no limits"."""
        limits = self._la_limits()
        parts = []
        for stage in range(len(self._la_switches()) + 1):
            lo, hi = limits[stage] if stage < len(limits) else (0, 0)
            bits = ([f"min {lo}"] if lo else []) + ([f"max {hi}"] if hi else [])
            parts.append(f"{self._ts_name(stage)}: " + (", ".join(bits) + " steps" if bits else "no limits"))
        return "; ".join(parts)

    def _ts_chain(self) -> str:
        """The noise-level chain as text: "style -> logit_normal (lr 1e-05 at the pull) -> identity"."""
        parts = [self.cfg.timestep_sampling]
        for name, lr in self._la_switches():
            parts.append(f"{name}" + (f" (pull lr {lr:g})" if lr > 0 else ""))
        return " -> ".join(parts)

    def _la_fallback(self, optimizer, why: str) -> None:
        """The held-out sweeps cannot speak (any more): the probes take over when there are some (the anchor starts
        over, its score was another scale), else the lookahead has nothing to follow."""
        self.la_queue = []
        if self._la_probes():
            log.warning("Keel lookahead: the held-out photos' score is not available (%s), so it follows the probes' "
                        "likeness from here (the anchor starts over)", why)
            self.la_source = "probes"
            if hasattr(optimizer, "drop_anchor"):
                optimizer.drop_anchor()
        else:
            log.warning("Keel lookahead: the held-out photos' score is not available (%s) and there are no likeness "
                        "probes: pulling back is OFF for the rest of this run%s", why, self._la_off_note())
            self.la_source = "none"
        self._la_step_up_refresh()
        self._la_hold_refresh()
        status = self._ts_status()
        if status is not None:
            self.status.update(timestep_stage=status)

    def _la_tick(self, step: int, optimizer) -> None:
        """Once a step, after the sweep section: a held-out source that died hands over to the probes, and the held-out
        sweeps that are in are acted on, with the live weights in place. Nothing at or after the last step, nor once
        the run is stopping."""
        if self.la_source != "holdout":
            return
        if not self._la_alive():
            self._la_fallback(optimizer, "the sweeps failed")
            return
        queue, self.la_queue = self.la_queue, []
        if not queue or step >= self.cfg.steps or self.holdout_stop or getattr(optimizer, "on_probe", None) is None:
            return
        from .regionwatch import SUBJECT

        for sstep, row, state in queue:
            if row.get("first"):  # a scale starts here (the first sweep, or one taken after a resume): the anchor was
                optimizer.drop_anchor()  # set on another one
                log.info("Keel lookahead: a new held-out scale starts at step %d; the anchor starts over", sstep)
                continue
            score = (row.get("held") or {}).get(SUBJECT)
            if score is None:
                continue
            band = float(self.cfg.keel_lookahead_holdout_band)  # (percent points: a gain and a rise; 0 = any rise)
            self._la_decide(optimizer, 100.0 * float(score), band, band, None, True, state, sstep, "held-out sweep")

    def _la_decide(self, optimizer, score, band: float, rise_band: float, ema, sync_replicas: bool, scored: dict | None,
                   step: int | None, what: str) -> None:
        """One decision of the lookahead, from either source: skip a result scored before the last timestep switch,
        hand the score to the optimizer (with the next switch's pull lr when one is pending), and on a pull sync the
        copies, make the switch and step up the resolution (keel_lookahead_step_up). scored: a lora_state of the
        weights that scored (None: the average's shadow or the raw weights); step: the step it scored at."""
        switches = self.cfg.lookahead_switches() if getattr(self, "race", None) is None else []
        last_switch = getattr(self, "la_last_switch", -1)
        if switches and step is not None and step <= last_switch:
            log.info("Keel lookahead: the %s scored at step %d is from before the timesteps changed (step %d): not "
                     "used", what, step, last_switch)
            return
        weights = None
        if scored is not None:
            weights = {p: d["params"][part] for name, d in scored.items()
                       for part, p in self.injected[name].adapter_params().items()}
        ema = self.ema if ema is None else ema
        stage = getattr(self, "ts_stage", 0)
        pending = len(switches) > stage
        kw = {}
        if rise_band:
            kw["rise_band"] = rise_band
        if pending and switches[stage][1] > 0:
            kw["lr_to"] = switches[stage][1]
        lo = self._la_limit_of(stage)[0] if pending else 0
        if lo > 0 and self._la_ran() < lo:  # the type has not run its minimum steps: no pull yet (the misses count on)
            kw["no_pull"] = True
        if optimizer.on_probe(score, band, ema, weights, **kw) == "pull":
            self.la_pulls = getattr(self, "la_pulls", 0) + 1
            if sync_replicas and self.dp is not None:
                self.dp.sync_weights()
            switched = None
            if pending and not getattr(self, "la_closed", False) and getattr(self, "la_now", 0) < self.cfg.steps:
                switched = self._ts_switch(optimizer, "score")
            Trainer._la_step_up(self, optimizer, switched)  # (as _keel_probe calls this: tests pass a stand-in)

    def _la_limit_tick(self, step: int, optimizer, stopping: bool = False) -> None:
        """Once a step, after the sweep and probe decisions (so a normal pull in this step has already switched, and
        only one switch happens per step) and before the step's training state is saved: when the timestep type now
        running has used its maximum steps (keel_lookahead_stage1_max / stage2_max) and its switch is still to come,
        switch now, even while the score improves: pull the weights toward the anchor as a pull does (none yet: they
        stay), set the rate, copy the weights to the replicas, change the timesteps (and step up the resolution, with
        keel_lookahead_step_up). Works whatever the lookahead
        follows, with no live source too. Nothing at the last step, once a stop is decided or the loop is over."""
        if stopping or self.la_closed or self.holdout_stop or step >= self.cfg.steps or not self._la_pending():
            return
        stage = self.ts_stage
        hi = self._la_limit_of(stage)[1]
        if hi <= 0 or self._la_ran() < hi:
            return
        lr = self._la_switches()[stage][1]
        why = f"the {self._ts_name()} timesteps ran their maximum of {hi} steps"
        pull = getattr(optimizer, "pull_back", None)
        if pull is not None and not getattr(optimizer, "state", True):  # no update has been made yet (every gradient so far was skipped):
            return  # there is no rate to set, so the switch waits for the first one
        if pull is not None:
            pull(self.ema, lr if lr > 0 else None, why)
            self.la_pulls = getattr(self, "la_pulls", 0) + 1
        if self.dp is not None:
            self.dp.sync_weights()
        self._la_step_up(optimizer, self._ts_switch(optimizer, "limit"))

    def _ts_switch(self, optimizer, why: str = "score") -> tuple[str, str]:
        """A pull happened with a switch pending (why "score": the score stalled; "limit": the type ran its maximum
        steps): the next timestep sampling from now on, with its bucket deck, a new stage for the optimizer's progress
        mark, and the early stops counted from here once it is the last one. The LoRA as pulled is saved first.
        Returns (the sampling before, the sampling now)."""
        switches = self._la_switches()
        frm = self._ts_name()
        self._ts_enter(self.ts_stage + 1)
        self.la_last_switch = self.la_now
        del self.ts_starts[self.ts_stage:]
        self.ts_starts.append(self.la_now)
        whys = self._ts_whys_list()
        del whys[self.ts_stage:]
        whys.append(why)
        to, lr = switches[self.ts_stage - 1]
        if hasattr(optimizer, "start_stage"):
            optimizer.start_stage()
        log.info("Keel lookahead: timestep sampling %s -> %s at step %d (stage %d of %d, pull lr %s), %s", frm, to,
                 self.la_now, self.ts_stage + 1, len(switches) + 1, f"{lr:g}" if lr > 0 else "as set",
                 "after its step limit" if why == "limit" else "the score stalled")
        self._la_hold_refresh()
        if not self._la_pending():  # the last type: the early stops count from here
            if self.controller is not None:
                self.controller.since_improve = 0
                self.controller.stage_since_improve = 0
            if self.sweep is not None:
                self.sweep.restart_patience()
        self.status.update(timestep_stage=self._ts_status())
        self._save_switch_lora(self.ts_stage, frm, to)
        return frm, to

    # ------------------------------------------------------------ the resolution step-up on the held-out score
    def _su_alive(self) -> bool:
        """step_up_holdout has sweeps to follow: asked for, not in a race, and the sweeps run and have held-out
        pictures to read."""
        cfg, sweep = getattr(self, "cfg", None), getattr(self, "sweep", None)
        return bool(cfg is not None and cfg.step_up_by_holdout() and getattr(self, "race", None) is None
                    and sweep is not None and not sweep.failed and getattr(sweep, "stages", False)
                    and any(p["held"] for p in sweep.probes))

    def _su_setup(self, step: int = 0) -> None:
        """Who steps the resolution up and stops the run at the highest, told to the controller (sweeps_step_up): the
        held-out sweeps with step_up_holdout, while there are some to follow; else the probes, as without it, so a
        run whose sweeps could not start is not kept at its lowest resolution."""
        cfg = self.cfg
        self.su_queue, self.su_stop = [], False
        if not cfg.step_up_by_holdout() or getattr(self, "race", None) is not None:
            return
        owns = self._su_alive()
        if owns:
            last = self.res_stage >= len(self.sides) - 1
            if self.sweep.stage_after > step:  # a resume from before the saved sweeps' stage began: this stage's
                self.sweep.new_stage(step, last=last)  # count starts here
            self.sweep.last_stage = last  # (a resumed run: the stage it is in)
        else:
            log.warning("Resolution step-up: the held-out sweeps are not running, so the held-out score cannot step "
                        "the resolution up (step_up_holdout): the likeness probes do, after %d probe(s) without "
                        "improvement, and stop the run after %d at the highest", cfg.step_up_patience,
                        cfg.step_up_stop_patience)
        if self.controller is not None:
            self.controller.sweeps_step_up = owns

    def _su_tick(self, step: int) -> None:
        """Once a step, after the sweep section (step_up_holdout): the held-out sweeps that are in step the resolution
        up when their subject score has gone step_up_patience sweeps of this stage without a rise, or stop the run
        after step_up_stop_patience such sweeps at the highest resolution. A sweep read before the stage began counts
        nothing for it (the sweep leaves it out, and so does this). Sweeps that failed hand both decisions back to
        the probes. Nothing at or after the last step, nor once the run is stopping."""
        cfg = self.cfg
        if not cfg.step_up_by_holdout() or getattr(self, "race", None) is not None:
            return
        ctl = getattr(self, "controller", None)
        if not self._su_alive():
            self.su_queue = []
            if ctl is not None and ctl.sweeps_step_up:
                log.warning("Resolution step-up: the held-out sweeps failed, so from here the likeness probes step "
                            "the resolution up (after %d probe(s) without improvement) and stop the run (after %d "
                            "at the highest)", cfg.step_up_patience, cfg.step_up_stop_patience)
                ctl.sweeps_step_up = False
                ctl.enter_stage(ctl.stage)  # (the next probe is this stage's baseline: no old count acts at once)
            return
        queue, self.su_queue = self.su_queue, []
        if not queue or step >= cfg.steps or self.holdout_stop:
            return
        sweep, last = self.sweep, len(self.sides) - 1
        for sstep, row in queue:
            if sstep <= sweep.stage_after:  # read before this stage began (a step-up earlier in this loop)
                continue
            since, mark = int(row.get("stage_since") or 0), row.get("stage_mark")
            if self.res_stage < last:
                if since < cfg.step_up_patience:
                    continue
                new = self.res_stage + 1
                log.info("Resolution step-up: the held-out subject score stalled for %d sweep(s) at stage %d (stage "
                         "best %s)", since, self.res_stage + 1, "-" if mark is None else f"{100 * float(mark):.1f}%")
                if ctl is not None:
                    ctl.enter_stage(new)
                if getattr(self, "person_likeness", None) is not None:
                    self.person_likeness.enter_stage(new)  # every person enters the stage the run does
                sweep.new_stage(step, last=new >= last)
                self._enter_stage(new, step)
            elif since >= cfg.step_up_stop_patience and not sweep.hold_stop and sstep > sweep.count_after:
                self.holdout_stop = self.su_stop = True
                return

    # ------------------------------------------------------------ Keel's lookahead: the resolution step-up at a pull
    def _la_steps_up(self) -> bool:
        """Every pull steps up the resolution (keel_lookahead_step_up, config.lookahead_steps_up); never in a race
        (which refuses resolution_step_up)."""
        cfg = getattr(self, "cfg", None)
        return cfg is not None and getattr(self, "race", None) is None and cfg.lookahead_steps_up()

    def _la_step_up_refresh(self, acting: bool = True) -> bool:
        """Who steps the resolution up, told to the controller (pulls_step_up): the pulls, while the lookahead has a
        source to follow (the probes or the held-out sweeps); else the probe stall (step_up_patience), as without
        keel_lookahead_step_up, so a run whose lookahead cannot pull is not kept at its lowest resolution. Returns
        whether the pulls do."""
        asked = acting and self._la_steps_up()
        owns = asked and self.la_source in ("probes", "holdout")
        if asked and not owns:
            log.warning("Keel lookahead: nothing to follow, so no pull will step up the resolution "
                        "(keel_lookahead_step_up): the resolution steps up after %d probe(s) without improvement "
                        "instead (step_up_patience)", self.cfg.step_up_patience)
        if getattr(self, "controller", None) is not None:  # (per-person likeness: the aggregate, the run's)
            self.controller.pulls_step_up = owns
        return owns

    def _la_step_up(self, optimizer, switched: tuple[str, str] | None = None) -> None:
        """After a pull (keel_lookahead_step_up): step up to the next resolution stage, if one is left, from the step
        the loop is at, and say so in one line with the timestep switch the same pull made (`switched`: (from, to)).
        The controllers enter the stage as a stall's step-up has them do, and the stage is in the training state the
        same way (res_stage, the controller's stage). A step-up without a switch starts a stage for the optimizer's
        progress mark as a switch does (start_stage: the next score at the new resolution is its mark, not a miss
        against the anchor scored at the old one). Nothing at or after the last step, nor once the loop is over."""
        if not Trainer._la_steps_up(self) or getattr(self, "la_closed", False):
            return
        now, sides = getattr(self, "la_now", 0), list(getattr(self, "sides", None) or [])
        if now >= self.cfg.steps or not sides:
            return
        old = getattr(self, "res_stage", 0)
        if old >= len(sides) - 1:
            log.info("Lookahead pull %d: %sresolution stays at %s (the highest)", self.la_pulls,
                     f"timestep sampling {switched[0]} -> {switched[1]}, " if switched else "",
                     f"{side_to_mp(sides[old]):g} MP")
            return
        new = old + 1
        log.info("Lookahead pull %d: %sresolution %s -> %s MP (stage %d of %d)", self.la_pulls,
                 f"timestep sampling {switched[0]} -> {switched[1]}, " if switched else "",
                 f"{side_to_mp(sides[old]):g}", f"{side_to_mp(sides[new]):g}", new + 1, len(sides))
        if self.controller is not None:
            self.controller.enter_stage(new)
        if getattr(self, "person_likeness", None) is not None:
            self.person_likeness.enter_stage(new)  # every person enters the stage the run does
        if switched is None and hasattr(optimizer, "start_stage"):  # (a switch has started one already)
            optimizer.start_stage()
        self._enter_stage(new, now)

    def _save_switch_lora(self, n: int, frm: str, to: str) -> None:
        """The LoRA at timestep switch `n` (1 or 2), as pulled: <job>_switch<n>_<the type that finished>_<step, 6
        digits>.safetensors in the job folder, saved as the other special files are (the weight average when there is
        one, the save dtype) and listed as saved. The files are never pruned (ckptnames kind "switch"). A save that
        fails is a warning: training goes on, and its weights are untouched either way."""
        job_dir, injected = getattr(self, "job_dir", None), getattr(self, "injected", None)
        if job_dir is None or injected is None:
            return
        cfg, step = self.cfg, self.la_now
        try:
            from . import ckptnames

            path = Path(job_dir) / ckptnames.switch_name(cfg.job_name, n, frm, step)
            meta = {**self._save_meta(step), "rulztrainer_switch": str(n), "rulztrainer_timestep_from": str(frm),
                    "rulztrainer_timestep_to": str(to)}
            with self._averaged():
                files = self._save_adapter(injected, path, meta, cfg.lora_save_dtype)
            log.info("Keel lookahead: saved the LoRA at the %s -> %s switch (%s, %s): %s", frm, to,
                     "the weight average" if self.ema is not None else "the weights as pulled", cfg.lora_save_dtype,
                     self._shown_files(files))
            self._note_saved(files)
        except Exception as e:  # noqa: BLE001  (a file that cannot be written must not end the run)
            log.warning("Keel lookahead: the LoRA at the timestep switch could not be saved (%s: %s); training goes "
                        "on without it", type(e).__name__, e)

    def _la_finish_note(self) -> None:
        """A run that ended before the last timestep type says in which one it finished."""
        n = len(self._la_switches()) + 1
        if n > 1 and self.ts_stage < n - 1:
            log.info("Keel lookahead: finished in stage %d of %d (%s): the timestep switches did not all happen",
                     self.ts_stage + 1, n, self._ts_name())

    def _la_state(self, optimizer) -> dict | None:
        """The lookahead's stage for a training state (None when the lookahead is not acting)."""
        if getattr(self, "race", None) is not None or not self.cfg.lookahead_acts():
            return None
        out = {"stage": self.ts_stage, "starts": list(self.ts_starts), "whys": list(self._ts_whys_list()),
               "last_switch": self.la_last_switch, "source": self.la_source, "mark": getattr(optimizer, "mark", None),
               "mark_pending": bool(getattr(optimizer, "mark_pending", False)), "pulls": getattr(self, "la_pulls", 0)}
        if self._la_limit_of(self.ts_stage)[0] > 0 and hasattr(optimizer, "stall"):
            out["stall"] = optimizer.stall  # (a pull held back by the minimum steps is still due after a resume)
        return out

    def _la_resume(self, saved: dict | None, optimizer) -> None:
        """A resumed state's stage (called in load_state, the optimizer loaded, before the bucket deck's state): the
        stage is clamped to the configured switches and its draws and deck rebuilt; the anchor is dropped when the
        saved scores came from another source than this run's; else the progress mark comes back."""
        cfg = self.cfg
        saved = saved or {}
        want = "holdout" if cfg.lookahead_holdout_on() else "probes"
        n = len(self._la_switches())
        stage = min(int(saved.get("stage", 0) or 0), n)
        if stage > 0:  # (stage 0 is what the run was made with)
            self._ts_enter(stage)
        self.ts_starts = [int(x) for x in (saved.get("starts") or [0])][:n + 1] or [0]
        while len(self.ts_starts) < self.ts_stage + 1:
            self.ts_starts.append(0)
        self.ts_whys = [str(x) for x in (saved.get("whys") or [])][:len(self.ts_starts)]  # (an old state has none)
        self._ts_whys_list()
        self.la_last_switch = int(saved.get("last_switch", -1)) if n else -1
        self.la_pulls = int(saved.get("pulls", 0) or 0)  # (a state saved before the count: from 0)
        if getattr(optimizer, "on_probe", None) is None or not cfg.lookahead_acts():
            return
        if str(saved.get("source") or "probes") != want:
            if hasattr(optimizer, "drop_anchor"):
                optimizer.drop_anchor()
            log.info("Keel lookahead: the saved state followed %s, this run follows %s: the anchor starts over",
                     "the held-out photos" if saved.get("source") == "holdout" else "the probes",
                     "the held-out photos" if want == "holdout" else "the probes")
        else:
            optimizer.mark = saved.get("mark")
            optimizer.mark_pending = bool(saved.get("mark_pending", False))
            if saved.get("stall") and self._la_limit_of(self.ts_stage)[0] > 0:
                optimizer.stall = saved["stall"]
        if n and self.ts_stage > 0:
            log.info("Keel lookahead: resumed in stage %d of %d (timestep sampling %s, since step %d)",
                     self.ts_stage + 1, n + 1, self._ts_name(), self.ts_starts[self.ts_stage])

    def _run_probe(self, model, step, optimizer, scheduler, injected) -> bool:
        t0 = time.time()
        with lora_mod.frozen_adapters(), self._sampling_slots(model, step) as slots:
            face, body, images, seeds = self._probe_with(slots, step)
        return self._probe_finish(step, face, body, images, seeds, f"{time.time() - t0:.1f}s", optimizer, scheduler,
                                  injected)

    def _probe_finish(self, step, face, body, images, seeds, took: str, optimizer, scheduler, injected,
                      now: int | None = None) -> bool:
        """Act on a scored probe: the controller's update, its record and log line, best saves (from `injected`, the
        weights that were scored) and actions. now: the training step it is acted on at (an async probe lands
        later than the step it scored). Returns True to stop training."""
        from .likeness import append_record, apply_lr_ratio

        if getattr(self, "person_likeness", None) is not None:
            return self._probe_finish_people(step, images, seeds, took, optimizer, scheduler, injected, now)
        cfg = self.cfg
        now = step if now is None else now
        self.last_probe = (face, body, images, seeds)
        self._side_job_worked("probe")
        rec, actions = self.controller.update(step, face, body, images, seeds)
        self.last_probe_rec, self.last_probe_step = rec, step  # (the reward stage's baseline may reuse them)
        if self.remote is not None:  # where these pictures were rendered (a line in the log when that changes)
            rec.rendered_on = self.probe_rendered_on
            self.remote.switch(rec.rendered_on)
        # the copy check reads the likeness renders alone, so its number does not depend on the extra prompts
        copy_note = self._copy_probe(rec, [p for p in images if "_check-" not in Path(p).name])
        if rec.gold is not None or rec.gold_norm_ema is not None:
            rec.gold_name = self._gold_backend_name()
        if self.face_scorer is not None:
            rec.face_model = getattr(self.face_scorer, "model_name", "buffalo_l")
        if self.body_scorer is not None:
            rec.body_score = cfg.body_score
        append_record(self.job_dir, rec)
        fmt = lambda v: "n/a" if v is None else f"{v:.1f}%"  # noqa: E731
        who = f"[{self.race.active.name}] " if self._race_running() else ""
        if self.controller.normalize and self.controller.n_probes == 1:
            log.info("Likeness scale: %s", self.controller.describe_scale())
        if self.controller.normalize:
            log.info("%sProbe step %d: face %s body %s (normalized %s / %s, combined %s) | ema face %s body %s "
                     "(normalized %s / %s, combined %s) | best %s @%s | lr x%.2f | face bias %+.2f (%s)", who, step,
                     fmt(face), fmt(rec.body), fmt(rec.face_norm), fmt(rec.body_norm), fmt(rec.combined),
                     fmt(rec.face_ema), fmt(rec.body_ema), fmt(rec.face_norm_ema), fmt(rec.body_norm_ema),
                     fmt(rec.combined_ema), fmt(rec.best), rec.best_step, rec.lr_factor, rec.face_bias, took)
        else:
            log.info("%sProbe step %d: face %s body %s combined %s | ema face %s body %s combined %s | best %s @%s "
                     "| lr x%.2f | face bias %+.2f (%s)", who, step, fmt(face), fmt(rec.body), fmt(rec.combined),
                     fmt(rec.face_ema), fmt(rec.body_ema), fmt(rec.combined_ema), fmt(rec.best), rec.best_step,
                     rec.lr_factor, rec.face_bias, took)
        if rec.body_missing:  # the framing: a body was asked for and the render shows none to measure
            counted = ""  # likeness_framing: the lost renders are in the body score
            if getattr(self.controller, "framing", False):
                counted = "; renders lost since the first probe count as zero in the body score"
                if rec.body_measured is not None:
                    counted += f" ({fmt(rec.body_measured)} on the renders that still show one)"
            log.info("%sBody probe framing step %d: %d of %d renders show no measurable body (a closer framing than "
                     "the prompt asks for)%s", who, step, rec.body_missing, rec.body_probes, counted)
        if rec.prompt_check:  # the prompt check: which renders still show the frame their prompt asks for
            from . import promptcheck

            log.info("%sPrompt check step %d: %s", who, step, promptcheck.describe(rec.prompt_check))
        if rec.best_held:
            log.info("%sBest checkpoint held back at step %d: %.0f%% of the probe's renders keep their prompt's "
                     "frame, under likeness_best_min_kept %.0f%%", who, step, 100 * (self.controller.last_kept or 0.0),
                     100 * cfg.likeness_best_min_kept)
        if self.controller.has_gold:
            arc, gold = rec.face_norm_ema if self.controller.normalize else rec.face_ema, rec.gold_norm_ema
            log.info("%sGold face (%s) step %d: %s (normalized %s) | ema %s vs ArcFace %s%s%s", who,
                     self._gold_label(), step, fmt(rec.gold), fmt(rec.gold_norm), fmt(gold), fmt(arc),
                     f" (ArcFace {arc - gold:+.1f})" if arc is not None and gold is not None else "",
                     " | the decisions follow the gold face" if rec.gold_select else "")
            self._check_gold_gap(step)
        if copy_note:
            log.info("%sCopy check step %d: %s", who, step, copy_note)
        if "step_up" in actions and step < cfg.steps:  # not at the end, nor in the reward stage
            log.info("Resolution step-up: stage %d stalled for %d probe(s) (stage best %s)", rec.stage + 1,
                     rec.stage_since_improve, fmt(rec.stage_best))
            self._enter_stage(actions["step_up"], now)
        if actions.get("save_best") and not self._race_keeps_best("", rec.best):
            actions["save_best"] = False  # a relay racer's best of its own, below the one already saved this round
        for kind in ("face", "body"):
            if actions.get(f"save_best_{kind}") and not self._race_keeps_best(kind,
                                                                              self.controller.part_best[kind][0]):
                actions[f"save_best_{kind}"] = False
        if actions.get("save_best") and getattr(self, "ft", None) is not None:
            path = self._finetune_save(step, True, label="_best")
        elif actions.get("save_best"):
            path = self.job_dir / f"{cfg.job_name}{self._best_tag()}_best.safetensors"
            path = self._save_adapter(injected, path, {**self._save_meta(step), "likeness_best": f"{rec.best:.2f}"},
                                      cfg.lora_save_dtype)
        if actions.get("save_best"):
            log.info("New best likeness %.1f%% at step %d -> %s", rec.best, step, self._shown_files(path))
            self._note_saved(path)
        for kind in ("face", "body"):
            if actions.get(f"save_best_{kind}"):
                score = self.controller.part_best[kind][0]
                if getattr(self, "ft", None) is not None:
                    path = self._finetune_save(step, True, label=f"_best_{kind}")
                else:
                    path = self.job_dir / f"{cfg.job_name}{self._best_tag()}_best_{kind}.safetensors"
                    path = self._save_adapter(injected, path, {**self._save_meta(step),
                                                               f"likeness_best_{kind}": f"{score:.2f}"},
                                              cfg.lora_save_dtype)
                log.info("New best %s likeness %.1f%% at step %d -> %s", kind, score, step, self._shown_files(path))
                self._note_saved(path)
        if actions.get("id_loss_veto") and self.id_loss is not None:
            self.id_loss = None
            if self._race_running():
                self.race.active.state["id_vetoed"] = True
            log.warning("Identity loss vetoed at step %d: the smoothed %sface score %s fell more than %.1f points "
                        "below its best %s for two probes in a row; the identity loss is off for the rest of the run",
                        step, "gold " if rec.gold_select else "",
                        fmt(rec.gold_norm_ema if rec.gold_select else rec.face_norm_ema
                            if self.controller.normalize else rec.face_ema),
                        2 * cfg.likeness_noise_band, fmt(self.controller.face_best))
            self.status.update(id_loss_vetoed=step)
        if "lr_ratio" in actions:
            apply_lr_ratio(optimizer, scheduler, actions["lr_ratio"])
            log.info("Likeness lr control: factor now x%.2f (lr %.2e)", rec.lr_factor, current_lr(optimizer, scheduler))
        if "face_bias" in actions and self.batcher is not None:
            self._apply_face_bias(actions["face_bias"])
        probes = self.status.data.get("probes", [])
        from dataclasses import asdict

        probes.append(asdict(rec))
        self.status.update(probes=probes[-500:], likeness=self.controller.state(), stage="training")
        self._save_history()
        return bool(actions.get("stop"))

    def _save_likeness_best(self, injected, step: int, name: str, meta: dict) -> str:
        """A best checkpoint of the per-person likeness (the run's, or a person's) into the job folder, through
        _save_adapter (an expert pair writes one file per trained expert). Returns the files written, for the log."""
        files = self._save_adapter(injected, self.job_dir / name, {**self._save_meta(step), **meta},
                                   self.cfg.lora_save_dtype)
        self._note_saved(files)
        return self._shown_files(files)

    def _probe_finish_people(self, step, images, seeds, took: str, optimizer, scheduler, injected,
                             now: int | None = None) -> bool:
        """_probe_finish for per-person likeness: every person's controller, then the aggregate on the weakest
        person's scores; one likeness.jsonl row (the weakest's measured fields, the run's decisions, every person's
        record, the bleed); each person's best saves; the run's actions from the aggregate. Returns True to stop."""
        from . import personlikeness as PL
        from .likeness import apply_lr_ratio

        cfg, pl = self.cfg, self.person_likeness
        now = step if now is None else now
        seeds = seeds or {}
        self.last_probe = (None, None, images, seeds)
        self._side_job_worked("probe")
        res = pl.update(step, seeds.get("people") or {}, images, seeds.get("bleed"))
        flat, actions = res.flat, res.actions
        self.likeness_stale = bool(res.missing)  # the aggregate sat this round out: nothing may read it as fresh
        self.last_probe_rec, self.last_probe_step = flat, step
        face_model = getattr(self.face_scorer, "model_name", "buffalo_l") if self.face_scorer is not None else ""
        for rec in [flat, *res.records.values()]:
            if self.remote is not None:  # (probes render here in this mode: the instance)
                rec.rendered_on = self.probe_rendered_on
            if rec.gold is not None or rec.gold_norm_ema is not None:
                rec.gold_name = self._gold_backend_name()
            rec.face_model = face_model
            if self.body_scorer is not None:
                rec.body_score = cfg.body_score
        copy_note = self._copy_probe(flat, [p for p in images if "_check-" not in Path(p).name])
        row = PL.merged_row(flat, res.records, res.weakest, res.bleed)
        PL.append_row(self.job_dir, row)
        fmt = lambda v: "n/a" if v is None else f"{v:.1f}%"  # noqa: E731
        if not getattr(self, "_people_banner_done", False):
            self._people_banner_done = True
            log.info("Per-person likeness: %d people (%s), each on its own scale with its own best checkpoint; the run's "
                     "best, early stop, lr control, curriculum and step-up follow the weakest person's smoothed "
                     "combined score", len(pl.order), ", ".join(pl.order))
            for key in pl.order:
                if pl.controllers[key].normalize:
                    log.info("Likeness scale of %s: %s", key, pl.controllers[key].describe_scale())
        for key, rec in res.records.items():
            c = pl.controllers[key]
            log.info("Probe step %d [%s]: face %s body %s (normalized %s / %s, combined %s) | ema normalized %s / %s, "
                     "combined %s | best %s @%s", step, key, fmt(rec.face), fmt(rec.body), fmt(rec.face_norm),
                     fmt(rec.body_norm), fmt(rec.combined), fmt(rec.face_norm_ema), fmt(rec.body_norm_ema),
                     fmt(rec.combined_ema), fmt(rec.best), rec.best_step)
            if rec.body_missing:
                log.info("Body probe framing step %d [%s]: %d of %d renders show no measurable body", step, key,
                         rec.body_missing, rec.body_probes)
            if rec.prompt_check:
                from . import promptcheck

                log.info("Prompt check step %d [%s]: %s", step, key, promptcheck.describe(rec.prompt_check))
            if rec.best_held:
                log.info("Best checkpoint of %s held back at step %d: %.0f%% of its renders keep their prompt's frame, "
                         "under likeness_best_min_kept %.0f%%", key, step, 100 * (c.last_kept or 0.0),
                         100 * cfg.likeness_best_min_kept)
            if c.has_gold:
                log.info("Gold face (%s) step %d [%s]: %s (normalized %s) | ema %s vs ArcFace %s%s", self._gold_label(),
                         step, key, fmt(rec.gold), fmt(rec.gold_norm), fmt(rec.gold_norm_ema), fmt(rec.face_norm_ema),
                         " | its decisions follow the gold face" if rec.gold_select else "")
        log.info("Probe step %d: the run follows the weakest person, %s%s | combined %s | best %s @%s | lr x%.2f | "
                 "face bias %+.2f (%s)", step, res.weakest,
                 f" (decisions wait: no usable score for {', '.join(res.missing)})" if res.missing else "",
                 fmt(flat.combined_ema), fmt(flat.best), flat.best_step, flat.lr_factor, flat.face_bias, took)
        if res.bleed:
            log.info("Bleed step %d (logged only: a person's face renders against another's face references, raw): %s",
                     step, ", ".join(f"{pair} {fmt(v['raw'])} (step 0 {fmt(v['step0'])})"
                                     for pair, v in res.bleed.items()))
        if flat.best_held:
            log.info("Run's best checkpoint held back at step %d: a person's prompt check is under "
                     "likeness_best_min_kept %.0f%%", step, 100 * cfg.likeness_best_min_kept)
        if copy_note:
            log.info("Copy check step %d: %s", step, copy_note)
        if "step_up" in actions:
            pl.enter_stage(actions["step_up"])  # every person enters the stage the run does
            if step < cfg.steps:
                log.info("Resolution step-up: stage %d stalled for %d probe(s) (stage best %s, the weakest person's)",
                         flat.stage + 1, flat.stage_since_improve, fmt(flat.stage_best))
                self._enter_stage(actions["step_up"], now)
        best_tag = self._best_tag()
        if actions.get("save_best"):
            path = self._save_likeness_best(injected, step, f"{cfg.job_name}{best_tag}_best.safetensors",
                                            {"likeness_best": f"{flat.best:.2f}", "likeness_weakest": res.weakest})
            log.info("New best likeness %.1f%% (the weakest person, %s) at step %d -> %s", flat.best, res.weakest, step,
                     path)
        for key, act in res.person_actions.items():
            rec, c = res.records[key], pl.controllers[key]
            if act.get("save_best"):
                path = self._save_likeness_best(injected, step, f"{cfg.job_name}{best_tag}_best_{key}.safetensors",
                                                {"likeness_best": f"{rec.best:.2f}", "likeness_person": key})
                log.info("New best likeness of %s %.1f%% at step %d -> %s", key, rec.best, step, path)
            for kind in ("face", "body"):
                if act.get(f"save_best_{kind}"):
                    score = c.part_best[kind][0]
                    path = self._save_likeness_best(
                        injected, step, f"{cfg.job_name}{best_tag}_best_{kind}_{key}.safetensors",
                        {f"likeness_best_{kind}": f"{score:.2f}", "likeness_person": key})
                    log.info("New best %s likeness of %s %.1f%% at step %d -> %s", kind, key, score, step, path)
        if "lr_ratio" in actions:
            apply_lr_ratio(optimizer, scheduler, actions["lr_ratio"])
            log.info("Likeness lr control (the weakest person): factor now x%.2f (lr %.2e)", flat.lr_factor,
                     current_lr(optimizer, scheduler))
        if "face_bias" in actions and self.batcher is not None:
            self._apply_face_bias(actions["face_bias"])
        probes = self.status.data.get("probes", [])
        probes.append(row)
        self.status.update(probes=probes[-500:], likeness=pl.state(), stage="training")
        self._save_history()
        return bool(actions.get("stop"))

    def _apply_face_bias(self, bias: float) -> None:
        """The curriculum's face bias: which images come up more often, and the timestep shift."""
        from .likeness import curriculum_weights, timestep_logit_shift

        if self.item_face_frac:
            self.curriculum_w = curriculum_weights(self.batcher.items, self.item_face_frac, bias)
            self._refresh_batcher_weights()
        self.ts_logit_shift = timestep_logit_shift(bias)
        log.info("Curriculum: face bias %+.2f -> %s images favoured, timestep logit shift %+.2f", bias,
                 "face-heavy" if bias > 0 else "body/other", self.ts_logit_shift)

    # ------------------------------------------------------------ probes on a second GPU (probe_async; probeworker.py)
    def _worker_wants(self) -> tuple[bool, bool, bool, bool]:
        """(probes, samples, maps, sweeps): what the second GPU's process would do here, each on its own switch
        (probe_async, sample_async, maps_async, sweep_async) and only when there is something to do: probes due, sample
        prompts, the training maps, the region sweep."""
        cfg = self.cfg
        probes = bool(cfg.probe_async and self.controller is not None and cfg.probe_every > 0)
        samples = bool(cfg.sample_async and cfg.sample_prompts and cfg.sample_every > 0)
        maps = bool(cfg.maps_async and getattr(self, "maps", None) is not None)
        sweeps = bool(cfg.sweep_async and getattr(self, "sweep", None) is not None)
        return probes, samples, maps, sweeps

    def _probe_async_device(self) -> str:
        """The GPU of the second process (probes and/or the sweeps and maps) while training goes on, or "" (the reason
        logged) when it cannot run here."""
        cfg = self.cfg
        wants = self._worker_wants()
        if not any(wants):
            return ""
        from .probeworker import pick_device

        why = ("a race switches configurations at each probe" if self.race_rows is not None else
               "a fine-tune has no LoRA to copy" if self.ft is not None else
               f"multi_gpu {cfg.multi_gpu} uses both GPUs already" if cfg.multi_gpu != "off" else "")
        dev = ""
        if not why:
            dev, why = pick_device(cfg.probe_device, cfg.devices, self.device,
                                   torch.cuda.device_count() if torch.cuda.is_available() else 0)
        if why:
            names = [n for n, on in zip(("probe_async", "sample_async", "maps_async", "sweep_async"), wants) if on]
            log.info("Probes, samples, maps and sweeps stay on the training GPU between steps (%s not used: %s)",
                     ", ".join(names), why)
        return dev

    def _setup_probe_worker(self) -> None:
        """probe_async / sample_async / maps_async / sweep_async: start the second GPU's process. For probes it loads a copy of the sampling
        model (sample_model_path, else the training base) with the same LoRA slots and the sampling LoRAs; for sweeps
        and maps the model the run trains (see probeworker.Renderer), with the pictures they read."""
        from .probeworker import ProbeProcess, ProbeProcessError

        dev = self._probe_async_device()
        if not dev:
            return
        probes, samples, maps, sweeps = self._worker_wants()
        render, analysis = probes or samples, maps or sweeps
        what = "sampling and training models" if render and analysis else "sampling model" if render else "training model"
        self.status.update(stage=f"loading the {what} on {dev}")
        t0 = time.time()
        try:
            w = ProbeProcess(self.cfg.to_dict(), self.model_dir, dev, self.job_dir / "probe_worker.log", probes=render,
                             analysis=self._analysis_data(maps, sweeps) if analysis else None)
        except ProbeProcessError as e:
            log.warning("The second GPU's process on %s failed to start, so everything runs on the training GPU "
                        "between steps: %s", dev, str(e).strip().splitlines()[-1])
            self.status.update(second_gpu={"device": dev, "state": "failed", "since": time.time(),
                                           "note": "failed to start; everything runs on the training GPU"})
            return
        self.probe_worker = w if probes else None
        self.sample_worker = w if samples else None
        self.analysis_worker = w if analysis else None
        self.status.update(**self._second_gpu_status())  # "loading" on the Monitor until its models are in
        if samples:
            log.info("Samples render on %s in a separate process while training goes on (sample_async): each round "
                     "is queued with the LoRA as it stands (the weight average) and its pictures are written under "
                     "that step's name when it is done; one round is out at a time; the samples before training and "
                     "the final ones render here", dev)
        if probes:
            log.info("Probes render on %s in a separate process while training goes on (probe_async; started in "
                     "%.0fs, its model loads while training starts): each probe is acted on once it is scored, up to "
                     "probe_every steps later; the final one renders here", dev, time.time() - t0)
        if analysis:
            log.info("Region sweeps and training maps run on %s in %s while training goes on (maps_async / sweep_async%s): "
                     "each is queued with the LoRA as it stands (the weight average) and recorded when it comes back, "
                     "up to one interval later, with a held-out best saved from exactly the weights it read; the "
                     "final one runs there too, and training ends once it is in. Never run on real GPUs yet",
                     dev, "the same process" if probes else "a separate process",
                     "" if not self.cfg.sample_model_path else
                     ", with a second model beside the sampling one: if it does not fit they run here")

    def _second_gpu_status(self) -> dict:
        """status.json's second_gpu (the Monitor's tile) while the second GPU's process runs: what it is working on and
        for which step (probeworker.ProbeProcess.snapshot); nothing to add without one, so how it ended stays."""
        w = next((x for x in (self.probe_worker, self.sample_worker, self.analysis_worker) if x is not None), None)
        if w is None or not hasattr(w, "snapshot"):
            return {}
        w.refresh()
        return {"second_gpu": w.snapshot()}

    @staticmethod
    def _cpu(t):
        return None if t is None else t.detach().to("cpu").clone()

    def _analysis_data(self, maps_on: bool = True, sweeps_on: bool = True) -> dict:
        """What the second GPU's process needs to read the sweeps and the maps, as plain data (sent once, with its
        setup): the sweep's pictures (paths and parts maps; it loads the latents and texts itself) and the maps' probe
        tensors."""
        sweep = maps = None
        if self.sweep is not None and sweeps_on:
            sweep = [{"key": p["key"], "held": p["held"], "latent_path": p["latent_path"],
                      "text_path": p["text_path"], "parts": self._cpu(p["parts"])} for p in self.sweep.probes]
        if self.maps is not None and maps_on:
            def off(o):  # the trigger-off caption's texts
                return None if o is None else {"embeds": self._cpu(o["embeds"]), "mask": self._cpu(o["mask"])}

            maps = {"probes": [{"id": pr["id"], "latents": self._cpu(pr["latents"]), "embeds": self._cpu(pr["embeds"]),
                                "mask": self._cpu(pr["mask"]), "trigger": dict(pr.get("trigger") or {}),
                                "off": off(pr.get("off"))} for pr in self.maps.probes],
                    "sigmas": list(self.maps.sigmas), "seed": self.maps.seed}
        data = {"sweep": sweep, "maps": maps}
        levels = tuple(getattr(self.sweep, "sigmas", None) or regionsweep.SIGMAS)
        if sweep is not None and levels != tuple(regionsweep.SIGMAS):  # (only when they are not the usual three)
            data["sweep_sigmas"] = list(levels)
        return data

    @torch.no_grad()
    def _probe_async_start(self, step: int, injected) -> bool:
        """Send the LoRA (the weight average with lora_ema) to the probe process and queue its probe there. True when
        queued; False when the process is gone (closed, the samples, maps and sweeps it had out redone): the caller
        renders this probe on the training GPU."""
        from .probeworker import ProbeProcessError

        w = self.probe_worker
        with self._averaged():
            state = lora_mod.lora_state(injected)
        try:
            w.submit(step, self._probe_jobs(step), state)
        except ProbeProcessError as e:
            log.warning("probe_async: sending the probe of step %d to %s failed, so everything runs on the training "
                        "GPU from here: %s", step, w.device, str(e).strip().splitlines()[-1])
            self._close_probe_worker(redo=True)
            return False
        self.status.update(stage=f"training; probe of step {step} rendering on {w.device}")
        return True

    def _probe_async_take(self, now: int, optimizer, scheduler, wait: bool = False) -> bool:
        """Score and act on the probe the probe process has rendered, if any (wait: until it is in). True to stop.
        Best saves write the weights that were scored (swapped in for the moment), not training's newer ones."""
        from .probeworker import ProbeProcessError

        w = self.probe_worker
        lost = w.pending.step if w.pending is not None else None
        try:
            if wait and w.pending is not None and not w.ready():
                self.status.update(stage=f"waiting for the probe of step {w.pending.step} on {w.device}")
            got = w.take(wait)
        except ProbeProcessError as e:
            log.warning("probe_async: the probe process on %s failed (the probe of step %s is lost), so probes render "
                        "on the training GPU from here: %s", w.device, lost, str(e).strip().splitlines()[-1])
            self._close_probe_worker(redo=True)
            return False
        if got is None:
            return False
        p, images = got
        took = f"{time.time() - p.queued:.1f}s on {w.device}" + (f", in at step {now}" if now != p.step else "")
        return self._probe_act(p.step, p.jobs, images, p.state, took, now, optimizer, scheduler)

    def _probe_act(self, step: int, jobs: list, images: list, state: dict, took: str, now: int, optimizer,
                   scheduler) -> bool:
        """Score a probe that was rendered away from training (probe_async, remote render) and act on it. `state` is
        the LoRA it is a picture of: best saves write it (swapped in for the moment), not training's newer weights,
        and the Keel lookahead anchors it. True to stop."""
        face, body, seeds = self._score_probe(jobs, images, step)
        live = lora_mod.lora_state(self.injected)
        lora_mod.mirror_lora(lora_mod.lora_snapshots(state), self.injected)
        try:
            stop = self._probe_finish(step, face, body, images, seeds, took, optimizer, scheduler, self.injected,
                                      now=now)
        finally:
            lora_mod.mirror_lora(lora_mod.lora_snapshots(live), self.injected)
        self.la_scored_step = step  # (the step the lookahead's decision is about: a late probe may be from before a switch)
        try:
            self._keel_probe(optimizer, scored=state)  # the lookahead anchors the weights that scored, pulls the live ones
        finally:
            self.la_scored_step = None
        return stop

    def _close_probe_worker(self, redo: bool = False) -> None:
        """Stop the second GPU's process (also after an error), freeing the GPU. redo (the process failed): the sweeps
        and maps it had not finished are taken as they are when answered, else read again here from the LoRA state they
        were queued with."""
        w = next((x for x in (self.probe_worker, self.sample_worker, self.analysis_worker) if x is not None), None)
        self.probe_worker = self.sample_worker = self.analysis_worker = None
        if w is None:
            return
        if hasattr(w, "snapshot"):  # the Monitor's second-GPU tile: how it ended, with what it did
            last = w.snapshot()
            self.status.update(second_gpu={
                "device": last["device"], "state": "failed" if redo else "stopped", "since": time.time(),
                "done": last["done"], "memory": last["memory"],
                "note": "failed; everything runs on the training GPU" if redo else "finished its work"})
        lost = list(w.outstanding()) if redo and hasattr(w, "outstanding") else []
        for p in getattr(w, "queue", []):
            if p.kind == "probe":
                log.warning("probe_async: the probe of step %s was still out on %s and is lost", p.step, w.device)
        if w.count:
            log.info("probe_async: %d probes rendered on %s in %.0fs; training waited %.0fs for them", w.count,
                     w.device, w.rendered, w.waited)
        if getattr(w, "analysis_count", 0):
            log.info("%d sweeps / maps read on %s in %.0fs", w.analysis_count, w.device, w.analysed)
        w.close()
        for p in lost:
            self._side_job(f"The {p.kind} of step {p.step}", lambda p=p: self._analysis_finish_lost(p))

    # ------------------------------------------------------------ sweeps and maps on a second GPU (maps_async / sweep_async)
    def _analysis_label(self, kind: str) -> str:
        return "region sweep" if kind == "sweep" else "training maps"

    def _analysis_start(self, kind: str, step: int, injected, model=None) -> bool:
        """maps_async / sweep_async: queue the sweep / maps of `step` on the second GPU with the LoRA as it stands (the weight
        average), and move the schedule on so it is not due again while it is out. True when queued; False to run it
        here (not using the second GPU, it failed, or the analysis model did not load). One job of each kind is out at
        a time: when the next is due before the last is in, training waits for it. With sweep_split a sweep's pictures
        are divided between the second GPU and this one (`model`: the training model, for the part read here)."""
        from .probeworker import ProbeProcessError

        w = self.analysis_worker
        if w is None or not getattr(self.cfg, "sweep_async" if kind == "sweep" else "maps_async"):
            return False
        try:
            if w.memory is None:  # the models load while training starts; the first job waits for them
                self.status.update(stage=f"waiting for the analysis model on {w.device}")
                w.wait_ready()
            if not w.analysis_ok:
                self._analysis_unavailable(w)
                return False
        except ProbeProcessError as e:
            log.warning("maps_async / sweep_async: the process on %s failed to start its models, so everything runs on the "
                        "training GPU from here: %s", w.device, str(e).strip().splitlines()[-1])
            self._close_probe_worker(redo=True)
            return False
        split = kind == "sweep" and bool(getattr(self.cfg, "sweep_split", False))
        waited = 0.0
        if w.pending_of(kind) is not None:
            t_wait = time.time()
            self._analysis_take(kind, step, wait=True)
            waited = time.time() - t_wait
            if self.analysis_worker is None:  # it failed while this one waited
                return False
            w = self.analysis_worker
            if (self.sweep if kind == "sweep" else self.maps).failed:
                return True  # that result turned this analysis off: nothing to run, here or there
        if split:
            seconds = self._step_seconds()
            self._sweep_sizer().note_wait(waited, self.sweep.every * seconds if seconds else None)
        with self._averaged():
            state = lora_mod.lora_state(injected)
        epoch = step / self._maps_epoch_steps()[0]
        target = self.sweep if kind == "sweep" else self.maps
        schedule = (target.last_step, target.next_step, getattr(target, "cursor", None))
        try:
            if split:
                return self._sweep_split_start(w, step, state, epoch, injected, model)
            if kind == "sweep":
                w.submit_analysis("sweep", step, state, keys=[p["key"] for p in self.sweep.begin(step)],
                                  extra={"epoch": epoch})
            else:
                w.submit_analysis("maps", step, state, extra={"epoch": epoch, "effect": self.maps.begin(step)})
        except ProbeProcessError as e:  # the schedule goes back (begin ran), so the local run is the same job
            target.last_step, target.next_step = schedule[0], schedule[1]
            if schedule[2] is not None:
                target.cursor = schedule[2]
            log.warning("maps_async / sweep_async: sending the %s of step %d to %s failed, so everything runs on the training "
                        "GPU from here: %s", self._analysis_label(kind), step, w.device,
                        str(e).strip().splitlines()[-1])
            self._close_probe_worker(redo=True)
            return False
        self.status.update(stage=f"training; {self._analysis_label(kind)} of step {step} on {w.device}")
        return True

    def _sweep_sizer(self):
        """sweep_split's sizing (regionsweep.SplitSizer): what it has learned of each side's speed in this run."""
        if getattr(self, "split_sizer", None) is None:
            self.split_sizer = regionsweep.SplitSizer()
        return self.split_sizer

    def _step_seconds(self) -> float | None:
        """Seconds per training step lately (the median of the last 20; side jobs are not in them), or None before
        there are a few."""
        times = sorted(list(getattr(self, "recent_step_times", None) or [])[-20:])
        return times[len(times) // 2] if len(times) >= 3 else None

    def _sweep_split_start(self, w, step: int, state: dict, epoch: float, injected, model) -> bool:
        """sweep_split: this sweep's pictures are divided between the second GPU and this one. The second GPU's part
        is queued first; this one's is read here at once with the same weight average that was sent, and the two are
        merged into one sweep when the second GPU's readings are in. True once it is queued or recorded; False when the
        queueing failed (the schedule goes back and the sweep runs here as a whole)."""
        from .probeworker import ProbeProcessError

        sizer = self._sweep_sizer()
        schedule = (self.sweep.last_step, self.sweep.next_step, getattr(self.sweep, "cursor", None))
        chosen = self.sweep.begin(step)
        keys = [pr["key"] for pr in chosen]
        busy = float(getattr(w, "rendered", 0.0) or 0.0) + float(getattr(w, "analysed", 0.0) or 0.0)
        count = sizer.remote_count(len(chosen), sum(1 for pr in chosen if pr["held"]), self.sweep.every,
                                   self._step_seconds(), sizer.other_work(busy), last=step >= self.cfg.steps)
        remote, local = chosen[:count], chosen[count:]  # (the held-out pictures come first: they always go remote)
        split = {"remote": len(remote), "local": len(local), "device": w.device,
                 "held": sum(1 for pr in remote if pr["held"])}
        pending = None
        if remote:
            try:
                w.submit_analysis("sweep", step, state, keys=[pr["key"] for pr in remote],
                                  extra={"epoch": epoch, "all_keys": keys, "local": {}, "local_seconds": 0.0,
                                         "split": split})
            except ProbeProcessError as e:  # the schedule goes back (begin ran), so the local run is the same job
                self.sweep.last_step, self.sweep.next_step = schedule[0], schedule[1]
                if schedule[2] is not None:
                    self.sweep.cursor = schedule[2]
                log.warning("maps_async / sweep_async: sending the region sweep of step %d to %s failed, so everything "
                            "runs on the training GPU from here: %s", step, w.device, str(e).strip().splitlines()[-1])
                self._close_probe_worker(redo=True)
                return False
            pending = w.pending_of("sweep")
        readings, took = {}, 0.0
        if local:
            if hasattr(w, "refresh"):
                w.refresh()  # (the replies that are in are drained before this one pauses training)
            model = model if model is not None else self.replicas[0][0]
            t0 = time.time()
            self.status.update(stage=f"region sweep (step {step}, {len(local)} of {len(chosen)} pictures here)")
            self._free_for_rendering()
            try:
                readings = self.sweep._forward(model, norm_device(self.replicas[0][2]), local,
                                               averaged=self._averaged)
            except Exception as e:  # noqa: BLE001
                self.sweep.fail(step, e)  # as a sweep read here failing: the sweeps are off, training goes on
                if pending is not None:  # its answer is taken and thrown away (record would miss the local keys)
                    pending.extra["abandoned"] = True
                return True
            finally:
                free_cuda()
                self.status.update(stage="training")
            took = time.time() - t0
            sizer.note_local(took, len(local))
        split["local_seconds"] = round(took, 2)
        if pending is not None:
            pending.extra["local"], pending.extra["local_seconds"] = readings, took
            self.status.update(stage=f"training; region sweep of step {step}: {len(remote)} pictures on {w.device}, "
                                     f"{len(local)} read here in {took:.1f}s")
            return True
        row = self.sweep.record(step, epoch, keys, readings, took)  # nothing went to the second GPU
        self._sweep_after(row, injected, step, where=f" (all {len(local)} pictures here: none fit on {w.device} "
                                                     f"before the next sweep)", split=split)
        self.status.update(stage="training")
        return True

    def _analysis_unavailable(self, w) -> None:
        """The second GPU's analysis model did not load: one log line, and the sweeps and maps run on the training GPU
        from here (the probes, if the process renders them, go on there)."""
        log.warning("The model the run trains did not load on %s (%s), so the region sweeps and training maps run on "
                    "the training GPU between steps%s", w.device,
                    str(w.analysis_error or "").strip().splitlines()[-1] if w.analysis_error else "unknown error",
                    "; probes and samples keep rendering there" if self.probe_worker or self.sample_worker else "")
        self.analysis_worker = None
        if self.probe_worker is None and self.sample_worker is None:  # nothing else for it to do
            w.close()
            self.status.update(second_gpu={"device": w.device, "state": "failed", "since": time.time(),
                                           "note": "the trained model did not load; sweeps and maps run on the "
                                                   "training GPU"})

    def _analysis_take_all(self, now: int, wait: bool = False) -> None:
        """Record every sweep and maps capture the second GPU has finished (with wait: all of them, blocking)."""
        for kind in ("sweep", "maps"):
            if self.analysis_worker is not None:
                self._analysis_take(kind, now, wait)

    def _analysis_take(self, kind: str, now: int, wait: bool = False) -> None:
        """Record and act on the sweep / maps of the second GPU if it is in (with wait: until it is). A process that
        failed is closed, with everything it had out redone here and the sweeps and maps from then on run here."""
        from .probeworker import ProbeProcessError

        w = self.analysis_worker
        p = w.pending_of(kind)
        if p is None:
            return
        try:
            if wait and not w.ready_analysis(kind):
                self.status.update(stage=f"waiting for the {self._analysis_label(kind)} of step {p.step} on "
                                         f"{w.device}")
            got = w.take_analysis(kind, wait)
        except ProbeProcessError as e:
            log.warning("maps_async / sweep_async: the process on %s failed (the %s of step %s is read again here), so "
                        "everything runs on the training GPU from here: %s", w.device, self._analysis_label(kind),
                        p.step, str(e).strip().splitlines()[-1])
            self._close_probe_worker(redo=True)
            return
        if got is None:
            return
        p, result, why = got
        if p.extra.get("abandoned"):  # a split sweep whose local part failed: the sweeps are off, this is dropped
            self.status.update(stage="training")
            return
        if why:  # its computation failed, as the same code would here: that analysis is off for the run
            (self.sweep if kind == "sweep" else self.maps).fail(p.step, RuntimeError(why))
            self.status.update(stage="training")
            return
        late = f", in at step {now}" if now != p.step else ""
        self._analysis_act(p, result, p.reply[2], f" (read on {w.device}{late})", late=late)
        self._side_job_worked("The sweep and maps results")

    def _analysis_act(self, p, result, seconds: float, where: str, late: str = "") -> None:
        """Record a sweep / maps capture that was read away from training and follow it up. A sweep's best checkpoint
        saves its own LoRA state (p.state), the stop and the region watch act now. A split sweep (sweep_split) is
        merged here: `result` is the second GPU's part, the part read here was kept on the job."""
        if p.kind == "sweep":
            split = p.extra.get("split")
            keys, merged, total = p.jobs, result, seconds
            if p.extra.get("all_keys"):
                local_s = float(p.extra.get("local_seconds") or 0.0)
                keys, merged, total = p.extra["all_keys"], {**p.extra.get("local", {}), **result}, seconds + local_s
                if where.startswith(" (read on"):  # (not one the second GPU lost: that is its own line)
                    self._sweep_sizer().note_remote(seconds, len(p.jobs))
                    where = (f" ({split['remote']} on {split['device']} in {seconds:.1f}s, {split['local']} here in "
                             f"{local_s:.1f}s{late})")
            row = self.sweep.record(p.step, p.extra["epoch"], keys, merged, total)
            self._sweep_after(row, self.injected, p.step, state=p.state, where=where, split=split)
        else:
            self.maps.record(p.step, p.extra["epoch"], result, seconds)
            log.info("Training maps of step %d%s", p.step, where)
            self.status.update(training_maps=p.step, training_maps_bleed=self.maps.last_bleed)
        self.status.update(stage="training")

    @torch.no_grad()
    def _analysis_finish_lost(self, p) -> None:
        """A sweep / maps the second GPU did not finish: its answer if it came, else read here from the LoRA state it was
        queued with (swapped in for the moment). The readings of the run's later sweeps then come from another GPU."""
        if p.kind == "sample":  # the pictures, if they came; else rendered here from the state it was queued with
            paths = p.reply[1] if p.reply is not None and p.reply[0] == "done" else self._render_from_state(
                self.replicas[0][0], p.step, p.state, p.jobs, "sample")
            if p.reply is not None and p.reply[0] == "done":
                self._samples_missing(p.jobs, paths, "the second GPU's log has the error")
            self._sample_finish(paths, p.step)
            return
        if p.extra.get("abandoned"):  # a split sweep whose local part failed: the sweeps are off
            return
        if p.reply is not None and p.reply[0] == f"{p.kind}_done":
            self._analysis_act(p, p.reply[1], p.reply[2], " (read on the second GPU)")
            return
        model, injected = self.replicas[0][0], self.injected
        dev = norm_device(self.replicas[0][2])
        live = lora_mod.lora_state(injected)
        lora_mod.mirror_lora(lora_mod.lora_snapshots(p.state), injected)
        t0 = time.time()
        self.status.update(stage=f"{self._analysis_label(p.kind)} of step {p.step} (read again here)")
        self._free_for_rendering()
        try:
            if p.kind == "sweep":
                by = {pr["key"]: pr for pr in self.sweep.probes}
                result = self.sweep._forward(model, dev, [by[k] for k in p.jobs], None)
            else:
                result = self.maps._run(model, injected, dev, None, bool(p.extra.get("effect")))
        except Exception as e:  # noqa: BLE001
            (self.sweep if p.kind == "sweep" else self.maps).fail(p.step, e)
            return
        finally:
            lora_mod.mirror_lora(lora_mod.lora_snapshots(live), injected)
            free_cuda()
            self.status.update(stage="training")
        self._analysis_act(p, result, time.time() - t0, " (read again here after the second GPU failed: this one's "
                                                        "readings come from the training GPU)")

    # ------------------------------------------------------------ remote render (remoterender.py; a helper on the user's PC)
    def _remote_note(self, kind: str, seconds: float, jobs: int) -> None:
        """The instance rendered `jobs` pictures of `kind` in `seconds`: what a round's deadline is a multiple of."""
        if self.remote is not None:
            self.remote.note_own(kind, seconds, jobs)

    def _setup_remote_render(self) -> None:
        """remote_render auto: publish this run (clearing remote_render/, writing run.json and prepare/ with the text
        embeds of every sample / probe prompt) so a helper can find it. Nothing is sent anywhere until a helper's
        heartbeat is fresh and its ready file matches; every render stays on the instance until then."""
        from . import promptcheck
        from . import remoterender as RR

        cfg = self.cfg
        if cfg.remote_render != "auto" or not RR.supported_host():
            self._clear_remote_folder()  # (a resumed job must not leave a helper an old run to prepare for)
            return
        samples = bool(cfg.sample_prompts) and cfg.sample_every > 0
        if samples and getattr(self, "keyframe_starts", None):
            samples = False  # the first / last frame pictures are files on this machine, not the helper's
            log.info("Remote render: MiniMax H3 sample clips on their first / last frame (sample_start_images) "
                     "render here, never on a helper")
        if samples and getattr(self, "reference_jobs", None):
            samples = False  # (the reference pictures and their cached features are on this machine)
            log.info("Remote render: MiniMax H3 sample clips on reference pictures (sample_reference_images) render "
                     "here, never on a helper")
        if samples and getattr(self, "edit_pairs", None):
            samples = False  # (the control pictures' cached features and latents are on this machine)
            log.info("Remote render: samples of an edit run (control_dir) render here, never on a helper")
        probes = self.controller is not None and cfg.probe_every > 0
        if probes and getattr(self, "person_likeness", None) is not None:
            probes = False
            log.info("Remote render: per-person likeness probes render here, never on a helper (v1)%s",
                     "; samples may still go to one" if samples else "")
        why = ("a race switches configurations at each probe" if self.race_rows is not None else
               "merge_loras: a helper has no copy of the LoRAs merged into this model" if lora_merge.rows(cfg) else
               "an image-to-video model renders from start pictures, which are files on this machine"
               if getattr(self.arch, "i2v", False) else
               "a fine-tune has no LoRA to copy" if self.ft is not None else
               f"multi_gpu {cfg.multi_gpu} uses both GPUs already" if cfg.multi_gpu != "off" else
               "no samples or probes are due while training" if not (samples or probes) else "")
        if why:
            log.info("Remote render not used: %s", why)
            self._clear_remote_folder()
            return
        try:
            texts, negatives = [], {}
            if samples:
                texts += [render_prompt(self, p, "sample") for p in SP.texts(cfg.sample_prompts)]
                negatives["sample"] = render_negative(self, "sample")
            if probes:
                texts += [render_prompt(self, p, "probe") for p in (cfg.probe_face_prompt, cfg.probe_body_prompt) if p]
                texts += [render_prompt(self, c.prompt, "probe") for c in promptcheck.extra_checks(cfg)]
                negatives["probe"] = render_negative(self, "probe")
            embeds = {}
            render_cfg = get_arch(cfg).sampling_text_cfg(cfg)  # (the cache of the model that renders: Anima Turbo's own)
            for t in dict.fromkeys(texts + list(negatives.values())):
                path = text_cache_path(render_cfg, t)
                if not path.is_file():
                    raise FileNotFoundError(f"no cached text embeds for {t[:40]!r}")
                embeds[t] = path
            plan = {f: (repo, file) for f, repo, file in self.remote_plan}
            files = {}
            for field in RR.FILE_FIELDS:
                v = getattr(cfg, field, "")
                if v and v != "auto" and Path(v).is_file():
                    repo, file = plan.get(field, (None, None))
                    files[field] = {"path": str(v), "name": Path(v).name, "size": Path(v).stat().st_size,
                                    "repo": repo, "file": file}
            rr = RR.RemoteRenderer(self.job_dir, self.arch.name)
            rr.start_run(cfg.job_name, cfg.to_dict(), files, negatives, embeds)
        except Exception as e:  # noqa: BLE001
            log.warning("Remote render is off for this run: it could not be prepared (%s: %s)", type(e).__name__, e)
            self._clear_remote_folder()
            return
        self.remote, self.remote_samples = rr, []
        log.info("Remote render: this run is open to a render helper on your PC (run %s); samples and probes render "
                 "here until a helper is ready, then there, and here again whenever it is slow or gone", rr.run_token[:8])

    def _clear_remote_folder(self) -> None:
        """Remove the job's remote_render/ (an earlier run's run.json and prepare/ in a reused folder)."""
        import shutil

        shutil.rmtree(self.job_dir / "remote_render", ignore_errors=True)

    def _close_remote(self) -> None:
        rr, self.remote = self.remote, None
        if rr is None:
            return
        self.remote_probe = self.remote_shadow = None
        self.remote_samples = []
        if rr.stats["rounds"] or rr.stats["taken_back"]:
            log.info("Remote render: %s", rr.summary())

    @torch.no_grad()
    def _render_from_state(self, model, step: int, state: dict, jobs: list, negative_kind: str) -> list[str]:
        """Render a round on the instance from `state`, the LoRA that was handed to the helper (a round that did not
        come back in time), then put the live weights back. Its own path, not run_probe / sample_images: those average
        (EMA) again, which would swap the average over the state mirrored here."""
        live = lora_mod.lora_state(self.injected)
        self._free_for_rendering()
        lora_mod.mirror_lora(lora_mod.lora_snapshots(state), self.injected)
        try:
            with lora_mod.frozen_adapters(), self._sampling_slots(model, step) as slots:
                try:
                    for sl in slots:
                        sl.model.eval()
                        lora_mod.set_extras_enabled(sl.model, True)
                    self.status.update(stage=f"rendering the {negative_kind}s of step {step} here")
                    neg_e, neg_m = self.arch.pad_embeds([load_text_embeds(self.cfg,
                                                                          render_negative(self, negative_kind))])
                    render = self._render_samples if negative_kind == "sample" else self._render_round
                    return render(slots, jobs, neg_e, neg_m, _Board(self.status, ""))
                finally:
                    for sl in slots:
                        lora_mod.set_extras_enabled(sl.model, False)
        finally:
            lora_mod.mirror_lora(lora_mod.lora_snapshots(live), self.injected)
            self.status.update(stage="training")

    def _remote_poll(self, model, step: int, optimizer, scheduler, wait: bool = False) -> bool:
        """Once per step (a stat or two when nothing is out): the helper's heartbeat, a shadow probe that came in, the
        probe round and the sample rounds that came in, and those that are late (taken back and rendered here from
        their own weights). wait: the probe still out is waited for (a self-training round's bar is the latest score).
        True to stop training (the controller said so on a probe that came in)."""
        self.remote.poll()
        stop = False
        if self.remote_shadow is not None:
            self._side_job("The remote shadow probe", lambda: self._remote_shadow_settle(step))
        if self.remote_probe is not None:
            stop = bool(self._side_job(f"The remote probe of step {self.remote_probe.step}",
                                       lambda: self._remote_probe_take(model, step, step, optimizer, scheduler,
                                                                       wait=wait, capped=wait), False))
        for r in list(self.remote_samples):
            self._side_job(f"The remote samples of step {r.step}", lambda r=r: self._remote_sample_take(model, r, False))
        return stop

    def _remote_probe_round(self, model, step: int, optimizer, scheduler, injected, last: bool, in_round: bool,
                            safely) -> bool:
        """A probe is due and a remote renderer is on: act on the probe still out (it was acted on in step order), then
        render this one on the helper while training goes on, or here (the final probe, a self-training round's, and
        whenever no helper is ready). The first probe a helper gets is a shadow round: rendered on both, the
        instance's scores drive the decisions, the helper's are compared (_remote_shadow_settle). True to stop.
        The probe still out is not waited for: if it is in it is acted on, else it is taken back at once and rendered
        here from the same weights (a miss; two in a row end delegation). It had until about this moment."""
        rr = self.remote
        rr.poll()
        rr.note_probe_step()  # (the wall time between probe steps is what a delegated probe's deadline is made from)
        stop = safely(lambda: self._remote_probe_take(model, step, step, optimizer, scheduler, wait=False,
                                                      give_up="it did not come in before the next probe"))
        safely(lambda: self._remote_shadow_settle(step, force=True))
        if stop and not last:
            return True
        delegate = (not last and not in_round and self.probe_worker is None and self.remote_probe is None
                    and rr.can_delegate("probe"))
        shadow = delegate and not rr.shadow_done
        if delegate and not shadow:
            safely(lambda: self._remote_probe_submit(step, injected, False))
            if self.remote_probe is not None:
                return stop
            log.warning("Remote render: the probe of step %d could not be handed to the helper; it renders here", step)
            shadow = False  # (nothing was handed over: the instance renders it below)
        if shadow:
            safely(lambda: self._remote_probe_submit(step, injected, True))
        before = self.last_probe
        stop = safely(lambda: self.run_probe(model, step, optimizer, scheduler, injected)) or stop
        if self.remote_shadow is not None:
            if self.last_probe is not before:  # the instance's own scores, to compare the helper's with
                self.remote_shadow.update(face=self.last_probe[0], body=self.last_probe[1], set=True)
            else:
                self._remote_shadow_drop("the instance's own probe failed")
        return stop

    @torch.no_grad()
    def _remote_probe_submit(self, step: int, injected, shadow: bool) -> None:
        """Hand the helper this probe: the LoRA as probes score it (the weight average with lora_ema, taken the way
        _probe_async_start takes it), with the probe's jobs. A shadow round's pictures go to remote_render/shadow so
        they do not land on the instance's own. Its deadline is until the next probe is due (RemoteRenderer.
        probe_deadline: at least the old rule, else 1.5 x the wall time between the last two probe steps)."""
        rr = self.remote
        with self._averaged():
            state = lora_mod.lora_state(injected)
        jobs = self._probe_jobs(step)
        if shadow:
            folder = rr.root / "shadow"
            folder.mkdir(exist_ok=True)
            jobs = [dataclasses.replace(j, out_path=folder / j.out_path.name) for j in jobs]
        seconds, why = rr.probe_deadline(len(jobs))
        r = rr.submit("probe", step, jobs, state, "probe", shadow=shadow, deadline_s=seconds)
        log.info("Remote render: the probe round of step %d gets %.0fs (%s)", step, seconds, why)
        if shadow:
            self.remote_shadow = {"round": r, "face": None, "body": None, "set": False}
            log.info("Remote render: the probe of step %d renders on the helper %s and here (a shadow round: the "
                     "decisions follow the instance's scores, the two are compared)", step, rr.label)
        else:
            self.remote_probe = r
            log.info("Remote render: the probe of step %d went to %s (training goes on; it is acted on once it is in, "
                     "up to probe_every steps later, and rendered here if the helper is late)", step, rr.label)
            self.status.update(stage=f"training; probe of step {step} rendering on {rr.label}")

    def _remote_probe_take(self, model, step: int, now: int, optimizer, scheduler, wait: bool, give_up: str = "",
                           capped: bool = False) -> bool:
        """Act on the probe round the helper has, if any: score its pictures and act (best saves write the weights that
        were scored). Late, failed or unreadable (or the helper gone): render it here from the same weights. wait:
        until it is in or lost (bounded by the round's deadline and the helper's heartbeat). give_up: a round still open
        is taken back at once instead (the reason given), and rendered here. capped (end of training): the wait lasts at
        most the old rule's seconds from now, whatever deadline the round was given. True to stop."""
        rr = self.remote
        r = self.remote_probe
        if r is None:
            return False
        if wait and rr.check(r) == "open":
            self.status.update(stage=f"waiting for the probe of step {r.step} on {rr.label}")
        cap = None  # capped: no longer than the old rule gave, counted from when the round was handed over
        if capped:
            cap = max(0.0, r.submitted + rr.deadline_for("probe", len(r.jobs)) - rr.clock())
        got, why = rr.collect(r, wait, give_up, cap)
        if why == "open":
            return False
        self.remote_probe = None
        late = f", in at step {now}" if now != r.step else ""
        if got is not None:
            images, label = got.images, got.label
            took = f"{time.time() - r.submitted:.1f}s on {label}, rendered in {got.seconds:.0f}s{late}"
        else:
            log.warning("Remote render: the probe of step %d did not come back (%s); rendering it here from the same "
                        "weights", r.step, why)
            t0 = time.time()
            images, label = self._render_from_state(model, r.step, r.state, r.jobs, "probe"), "instance"
            took = f"{time.time() - t0:.1f}s on the instance after the helper's miss{late}"
        self.probe_rendered_on = label
        try:
            return self._probe_act(r.step, r.jobs, images, r.state, took, now, optimizer, scheduler)
        finally:
            self.probe_rendered_on = "instance"

    def _remote_shadow_drop(self, why: str) -> None:
        import shutil

        sh, self.remote_shadow = self.remote_shadow, None
        if sh is not None:
            name = sh["round"].name
            self.remote.reclaim(sh["round"])
            self.remote.rounds.pop(name, None)  # (its LoRA state goes with it)
            for state in ("abandoned", "done", "failed"):  # done/failed: the helper finished just as it was dropped
                shutil.rmtree(self.remote.root / state / name, ignore_errors=True)
            log.info("Remote render: the shadow probe of step %d is dropped (%s); the next probe is a shadow round "
                     "again", sh["round"].step, why)

    def _remote_shadow_settle(self, step: int, force: bool = False) -> None:
        """Compare the shadow round's pictures with the instance's own once both are in (scores: the face's, else the
        body's, as means over the seeds); more than likeness_noise_band apart (2 points when that is 0) ends remote
        probes for the run (samples go on). force: a shadow round still out is dropped instead of waited for."""
        sh = self.remote_shadow
        if sh is None:
            return
        if not sh["set"]:  # (the instance's own probe is still to come: nothing to compare with yet)
            if force:
                self._remote_shadow_drop("the instance's own probe did not finish")
            return
        rr, r = self.remote, sh["round"]
        got, why = rr.collect(r, False)
        if why == "open":
            if force:
                self._remote_shadow_drop("it did not come in before the next probe")
            return
        self.remote_shadow = None
        if got is None:
            log.warning("Remote render: the shadow probe of step %d did not come back (%s); the next probe is a "
                        "shadow round again", r.step, why)
            return
        face, body, _ = self._score_probe(r.jobs, got.images, r.step, check=False, clarity=False)
        self.status.update(stage="training")
        kind, mine, theirs = next(((k, a, b) for k, a, b in (("face", sh["face"], face), ("body", sh["body"], body))
                                   if a is not None and b is not None), (None, None, None))
        fmt = lambda v: "n/a" if v is None else f"{v:.1f}%"  # noqa: E731
        log.info("Remote render: shadow probe of step %d on %s: face %s body %s; on the instance: face %s body %s",
                 r.step, got.label, fmt(face), fmt(body), fmt(sh["face"]), fmt(sh["body"]))
        rr.shadow_done = True
        band = self.cfg.likeness_noise_band if self.cfg.likeness_noise_band > 0 else 2.0
        if kind is not None and abs(mine - theirs) > band:
            rr.stop_probes(f"the helper's {kind} score differs by {abs(mine - theirs):.1f} points")
            log.warning("Remote render: the helper's %s score is %.1f points from the instance's (%s vs %s; the noise "
                        "band is %.1f): probes render on the instance for the rest of the run, samples still go to "
                        "the helper", kind, abs(mine - theirs), fmt(theirs), fmt(mine), band)

    def _sample_round(self, model, step: int) -> None:
        """The in-loop samples: to the helper when one is ready and fewer than two sample rounds are out (training goes
        on; they are finished when they come in), else here as before."""
        from . import remoterender as RR

        self.sampled_moment = self._sample_moment(step)  # (also of a round that renders elsewhere and comes in later)
        started = self._sample_start(step)
        if started:  # sample_async: on the second GPU (it takes precedence over a remote helper)
            return
        if started is None:  # the second GPU's process failed: render here, as the log line says (no remote helper)
            return self.sample_images(model, step)
        rr = self.remote
        if (rr is None or getattr(self, "keyframe_starts", None) or getattr(self, "reference_jobs", None)
                or getattr(self, "edit_pairs", None)):
            # (H3 keyframe and reference clips, edit samples: never on a helper)
            return self.sample_images(model, step)
        rr.poll()
        if not (rr.can_delegate("sample") and len(self.remote_samples) < RR.MAX_SAMPLE_ROUNDS):
            return self.sample_images(model, step)
        with self._averaged():
            state = lora_mod.lora_state(self.injected)
        try:
            r = rr.submit("sample", step, self._sample_jobs(step), state, "sample")
        except Exception as e:  # noqa: BLE001
            log.warning("Remote render: the samples of step %d could not be handed to the helper (%s: %s); they "
                        "render here", step, type(e).__name__, e)
            return self.sample_images(model, step)
        self.remote_samples.append(r)
        log.info("Remote render: the samples of step %d went to %s (training goes on; %d out)", step, rr.label,
                 len(self.remote_samples))

    def _sample_start(self, step: int) -> bool | None:
        """sample_async: queue the samples of `step` on the second GPU with the LoRA as it stands (the weight average).
        One round is out at a time: if the last is not in, training waits for it. True when queued; False when the
        second GPU is not used for samples (the usual routes apply); None when its process failed (sending, or the
        last round while it was waited on): the caller renders on the training GPU, not through a remote helper."""
        from .probeworker import ProbeProcessError

        w = self.sample_worker
        if w is None:
            return False
        if w.pending_of("sample") is not None:
            self._sample_take(step, wait=True)
            w = self.sample_worker
            if w is None:  # it failed while this one waited
                return None
        with self._averaged():
            state = lora_mod.lora_state(self.injected)
        try:
            w.submit(step, self._sample_jobs(step), state, kind="sample")
        except ProbeProcessError as e:
            log.warning("sample_async: sending the samples of step %d to %s failed, so everything runs on the "
                        "training GPU from here: %s", step, w.device, str(e).strip().splitlines()[-1])
            self._close_probe_worker(redo=True)
            return None
        self.status.update(stage=f"training; samples of step {step} rendering on {w.device}")
        return True

    def _sample_take(self, now: int, wait: bool = False) -> None:
        """Finish the sample round the second GPU has rendered, if it is in (with wait: until it is): the log lines and
        _sample_finish, as for a remote round. A process that failed is closed; the round it had out is rendered again
        here from its own weights."""
        from .probeworker import ProbeProcessError

        w = self.sample_worker
        p = w.pending_of("sample")
        if p is None:
            return
        try:
            if wait and not w.ready_analysis("sample"):
                self.status.update(stage=f"waiting for the samples of step {p.step} on {w.device}")
            got = w.take_sample(wait)
        except ProbeProcessError as e:
            log.warning("sample_async: the process on %s failed (the samples of step %s are rendered again here), so "
                        "everything runs on the training GPU from here: %s", w.device, p.step,
                        str(e).strip().splitlines()[-1])
            self._close_probe_worker(redo=True)
            return
        if got is None:
            return
        p, paths = got
        for path in paths:
            log.info("Sample saved %s", path)
        log.info("The samples of step %d rendered on %s%s", p.step, w.device,
                 f" (in at step {now})" if now != p.step else "")
        self._samples_missing(p.jobs, paths, f"see {getattr(w, 'log_path', None) or 'the log'} of the process")
        self._sample_finish(paths, p.step)

    def _remote_sample_take(self, model, r, wait: bool) -> None:
        """Finish a sample round that is in (or lost: render it here from its own weights, wait: until it is one):
        the same work _sample_with does after rendering, on the trainer thread."""
        got, why = self.remote.collect(r, wait)
        if why == "open":
            return
        if r in self.remote_samples:
            self.remote_samples.remove(r)
        if got is not None:
            self._side_job_worked("samples")
            paths = got.images
            for p in paths:
                log.info("Sample saved %s", p)
            log.info("Remote render: the samples of step %d rendered on %s in %.0fs", r.step, got.label, got.seconds)
        else:
            log.warning("Remote render: the samples of step %d did not come back (%s); rendering them here from the "
                        "same weights", r.step, why)
            paths = self._render_from_state(model, r.step, r.state, r.jobs, "sample")
        self._sample_finish(paths, r.step)

    def _remote_finish(self, model) -> None:
        """Training is over: the sample rounds still out are in (or rendered here) before the final samples, and a
        shadow probe still out is dropped."""
        for r in list(self.remote_samples):
            self._side_job(f"The remote samples of step {r.step}", lambda r=r: self._remote_sample_take(model, r, True))
        self.remote_samples = []
        self._side_job("The remote shadow probe", lambda: self._remote_shadow_settle(0, force=True))

    def _copy_probe(self, rec, images) -> str:
        """The probe's highest SSCD match among the training photos (copy_check), into its record; the log line
        ("" without the copy check)."""
        checker = getattr(self, "copy_checker", None)
        if checker is None or not images:
            return ""
        from .copycheck import copy_limit

        score, photo, render = checker.closest(images)
        if score is None:
            return ""
        rec.copy, rec.copy_of, rec.copy_baseline = round(score, 4), photo, checker.baseline
        limit, base = copy_limit(self.cfg.copy_max, checker.baseline), checker.baseline
        return (f"closest training photo {score:.2f} ({Path(render).name} to {Path(photo).name}) | the photos among "
                f"themselves {'n/a' if base is None else f'{base:.2f}'} | "
                + (f"above the copy limit {limit:.2f}: it may copy that photo" if score > limit
                   else f"copy limit {limit:.2f}"))

    def _copy_device(self) -> str:
        """The copy check's device: the face scorer's."""
        from . import facesim

        index = facesim.cuda_index(self.cfg.face_provider)
        return f"cuda:{index}" if index is not None and torch.cuda.is_available() else "cpu"

    @staticmethod
    def _photo_folders(items) -> dict[str, str]:
        """{training photo: its dataset folder}, where the photo descriptors are kept (copycheck.set_photos)."""
        return {str(it.image): getattr(it, "dataset", "") for it in items if it.category == "image"}

    def _check_near_duplicates(self, items) -> None:
        """Name the training photos that already match each other above the copy limit (copycheck.py). Runs unless
        copy_check is off, with its own short-lived checker when the run keeps none; it warns and never stops a run."""
        cfg = self.cfg
        cfgs = [cfg] + [c for _, c, _ in (getattr(self, "race_rows", None) or [])]
        photos = list(dict.fromkeys(str(it.image) for it in items if it.category == "image"))
        if (len(photos) < 2 or cfg.noise_files or cfg.soup_files
                or all(str(c.copy_check).lower() == "off" for c in cfgs)):
            return
        from . import copycheck

        checker = getattr(self, "copy_checker", None)
        try:
            if checker is None:
                self.status.update(stage="checking the photos for near-duplicates (SSCD)")
                checker = copycheck.CopyChecker(cfg.models_dir, self._copy_device(),
                                                progress=self._stage_progress)
                checker.set_photos(photos, self._photo_folders(items))
            limit = copycheck.copy_limit(cfg.copy_max, checker.baseline)
            pairs = checker.near_duplicates(limit)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not check the photos for near-duplicates (%s); skipped", e)
            return
        finally:
            if checker is not None and checker is not getattr(self, "copy_checker", None):
                checker.model = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if not pairs:
            log.info("Near-duplicate check: no two of the %d training photos match above %.2f", len(photos), limit)
            return
        log.warning("Near-duplicate check: %d pair(s) of training photos match above the copy limit %.2f. A pair is "
                    "trained about twice as often as one photo and is the likeliest to be memorised; consider "
                    "removing one photo of each", len(pairs), limit)
        for a, b, score in pairs[:NEAR_DUPLICATES_SHOWN]:
            log.warning("  %.2f: %s and %s", score, Path(a).name, Path(b).name)
        if len(pairs) > NEAR_DUPLICATES_SHOWN:
            log.warning("  and %d more", len(pairs) - NEAR_DUPLICATES_SHOWN)
        self.status.update(near_duplicates={
            "limit": limit, "count": len(pairs),
            "pairs": [[Path(a).name, Path(b).name, round(score, 3)] for a, b, score in pairs[:NEAR_DUPLICATES_SHOWN]]})

    def _make_copy_checker(self, items):
        """The SSCD copy check (copycheck.py) when the run, or any race configuration, wants it and something renders
        pictures to check (probes or self-training): the training photos described once, on the face scorer's
        device."""
        cfg = self.cfg
        cfgs = [cfg] + [c for _, c, _ in (getattr(self, "race_rows", None) or [])]
        if not any(c.copy_check_on() for c in cfgs) or cfg.noise_files or cfg.soup_files:
            return None
        if self.controller is None and not any(c.selftrain for c in cfgs):
            return None
        if self.face_scorer is None and self.body_scorer is None:
            return None
        photos = [str(it.image) for it in items if it.category == "image"]
        if not photos:
            return None
        from . import copycheck

        dev = self._copy_device()
        self.status.update(stage="loading the copy check (SSCD)")
        t0 = time.time()
        try:
            checker = copycheck.CopyChecker(cfg.models_dir, dev, progress=self._stage_progress)
            checker.set_photos(photos, self._photo_folders(items))
            checker._load()  # the probes need the model, also when every photo's descriptor was kept
        except Exception as e:  # noqa: BLE001
            log.warning("Could not load the copy check (%s); off", e)
            self._setting_off(["copy_check"], e, effect=(
                "Self-training goes on, and can keep pictures that are near copies of training photos"
                if any(c.selftrain and c.copy_check_on() for c in cfgs) else
                "The probes do not name their closest photo"))
            return None
        base = checker.baseline
        gate = any(c.selftrain and c.copy_check_on() for c in cfgs)
        log.info("Copy check on: SSCD described the %d training photos in %.0fs (their typical best match among "
                 "themselves %s); %sthe probes log their closest photo", len(checker.photos), time.time() - t0,
                 "n/a" if base is None else f"{base:.2f}",
                 f"self-training leaves out pictures above {copycheck.copy_limit(cfg.copy_max, base):.2f}; "
                 if gate else "")
        self.status.update(copy_baseline=base)
        return checker

    def _gold_gap(self) -> float | None:
        """ArcFace's smoothed normalized face minus the gold face's (None without both)."""
        st = self.controller.state() if self.controller is not None else {}
        arc, gold = st.get("face_norm_ema"), st.get("gold_norm_ema")
        return None if arc is None or gold is None else arc - gold

    def _check_gold_gap(self, step: int) -> None:
        """In the reward stage (it trains against ArcFace): warn once when ArcFace's smoothed face has run ahead of the
        gold face by more than max(10, 3 noise bands) points beyond the gap the stage started with, the sign that
        the reward games ArcFace rather than improving the likeness."""
        if getattr(self, "stage_tag", "") != "_reward" or getattr(self, "_gold_gap_warned", False):
            return
        gap, base = self._gold_gap(), getattr(self, "_gold_gap0", None)
        if gap is None or base is None:
            return
        limit = max(10.0, 3 * self.cfg.likeness_noise_band)
        if gap - base > limit:
            self._gold_gap_warned = True
            log.warning("Reward stage, step %d: ArcFace's face score has run %.1f points further ahead of the gold "
                        "(%s) face than when the stage started (%+.1f -> %+.1f): the reward may be gaming "
                        "ArcFace rather than improving the likeness. %s", step, gap - base, self._gold_label(), base, gap,
                        "The best checkpoint follows the gold face" if self.controller.gold_select else
                        "Compare the probes by eye; face_gold_select makes the best checkpoint follow the gold face")
            self.status.update(gold_gap_warning=step)

    def _save_history(self, state: str = "running") -> None:
        """Keep this run's likeness scores in the history folder (never fails a run)."""
        try:
            history.save_run(self.cfg, self.run_id, self.run_started, self.status.data, state)
        except Exception as e:  # noqa: BLE001
            log.debug("Run history not saved: %s", e)

    @torch.no_grad()
    def _sample_with(self, slots, step):
        cfg = self.cfg
        n_prompts = len(cfg.sample_prompts)
        t0 = time.time()
        try:  # as in _probe_with: the sampling extras go off again whatever fails
            for sl in slots:
                sl.model.eval()
                lora_mod.set_extras_enabled(sl.model, True)
            self.status.update(stage=f"sampling (step {step})")
            neg_e, neg_m = self.arch.pad_embeds([load_text_embeds(cfg, render_negative(self, "sample"))])
            jobs = self._sample_jobs(step, len(slots))
            title = f"sampling at step {step} on {len(slots)} GPUs" if len(slots) > 1 and n_prompts > 1 else ""
            board = _Board(self.status, title)
            t0 = time.time()
            paths = self._render_samples(slots, jobs, neg_e, neg_m, board,
                                         on_done=lambda i, job, p: log.info("Sample saved %s", p))
            self._remote_note("sample", time.time() - t0, len(paths))
        finally:
            for sl in slots:
                lora_mod.set_extras_enabled(sl.model, False)
        log.info("Sampling took %.1fs for %d image(s) on %s", time.time() - t0, len(paths),
                 ", ".join(sorted({sl.device for sl in slots})))
        self._sample_finish(paths, step)

    def _sample_prompts_seeds(self) -> list[tuple[str, int]]:
        """Each sample prompt's text (without its --seed flags) and the seed it renders on: its own, else the run's
        sample seed (+ its number with Walk seed on), as before."""
        cfg = self.cfg
        return [(text, SP.seed_for(i, own, cfg.sample_seed, cfg.sample_walk_seed))
                for i, (text, own) in enumerate(SP.split_line(x) for x in cfg.sample_prompts)]

    def _sample_jobs(self, step: int, n_slots: int = 1) -> list:
        """The sample round's RenderJobs, one per sample prompt."""
        cfg = self.cfg
        n_prompts = len(cfg.sample_prompts)
        out_dir = self.job_dir / "samples"
        out_dir.mkdir(exist_ok=True)
        frames = render_frames(self, "sample")
        boost = self._speed_boost_samples()
        sigmas = cfg.sample_levels()  # (sample_sigmas; () = the family's own schedule at sample_steps)
        steps = len(sigmas) - 1 if sigmas else cfg.sample_steps
        starts = list(getattr(self, "start_images", None) or [])  # an I2V family: each prompt's start picture
        ends = []
        if frames > 1 and getattr(self, "keyframe_starts", None):  # MiniMax H3: each clip's first / last frame
            starts, ends = list(self.keyframe_starts), list(self.keyframe_ends)
        jobs = [RenderJob(render_prompt(self, prompt, "sample"), cfg.sample_width, cfg.sample_height,
                          steps, cfg.sample_cfg, seed,
                          out_dir / f"{self._image_prefix()}step{step:06d}_{i}.png",
                          f"sampling {i + 1}/{n_prompts} at step {step}" if n_slots == 1
                          else f"sample {i + 1}/{n_prompts}", frames=frames, shown=prompt,
                          audio=frames > 1 and getattr(self.arch, "trains_audio", False),
                          start_image=starts[i % len(starts)] if starts else "",
                          end_image=ends[i % len(ends)] if ends else "", boost=boost, sigmas=sigmas,
                          **self._reference_job_fields(cfg, i, prompt, frames))
                for i, (prompt, seed) in enumerate(self._sample_prompts_seeds())]
        pairs = getattr(self, "edit_pairs", None) or []
        for k, it in enumerate(pairs):  # an edit run: its first pairs, each edited from its own control picture
            i = n_prompts + k  # (numbered after the prompts: the Monitor reads step<NNNNNN>_<i>.png)
            jobs.append(RenderJob(it.caption, it.width, it.height, steps, cfg.sample_cfg, cfg.sample_seed,
                                  out_dir / edit_sample_name(self._image_prefix(), step, i, it.image),
                                  f"edit sample {k + 1}/{len(pairs)} at step {step}", shown=f"edit: {it.caption}",
                                  text_path=it.text_path, context_path=it.ref_latent_path, boost=boost,
                                  sigmas=sigmas))
        return jobs

    def _speed_boost_samples(self) -> bool:
        """sample_speed_boost for this run's training samples: on only for MiniMax-H3-Image (any other family logs once
        that it does not apply and renders as always). Probes, self-training pictures and LoRA tests never ask."""
        cfg = self.cfg
        if not getattr(cfg, "sample_speed_boost", False):
            return False
        if cfg.arch_name() != "minimax_h3_image":
            if not getattr(self, "_speed_boost_noted", False):
                self._speed_boost_noted = True
                log.info("sample_speed_boost applies to MiniMax-H3-Image only (this run is %s); samples render at full size",
                         cfg.arch_name())
            return False
        return True

    def _sample_finish(self, paths: list, step: int) -> None:
        """What follows a sample round's pictures, wherever they were rendered (on the trainer thread: the scorers are
        not shared across threads): the status list, the similarity scores, the run history."""
        cfg = self.cfg
        # (a picture rendered again, at the end of a run that stopped at a step that sampled, is listed and scored once)
        self.status.data["samples"] = paths + [p for p in self.status.data["samples"] if p not in paths]
        if (self.face_scorer is not None or self.body_scorer is not None) and paths:
            self.status.update(stage=f"similarity scoring (step {step})")
            try:
                from .facesim import score_samples
                from dataclasses import asdict

                if getattr(self, "person_likeness", None) is not None:
                    self._add_face_scores(self._score_samples_people(paths, step))
                    self._save_history()
                    self.status.update(stage="training")
                    free_cuda()
                    return
                scores = score_samples(self.face_scorer, paths, step, self.job_dir, self.body_scorer,
                                       cfg.face_weight, cfg.body_weight, scale=self._likeness_scale())
                self._add_face_scores([asdict(s) for s in scores])
                self._save_history()
            except Exception as e:  # noqa: BLE001
                log.warning("Similarity scoring failed: %s", e)
        self.status.update(stage="training")
        free_cuda()

    def _add_face_scores(self, rows: list[dict]) -> None:
        """A sample round's scores into the status, in place of earlier ones of the same pictures."""
        new = {r.get("image") for r in rows}
        self.status.data["face_scores"] = [r for r in self.status.data.get("face_scores", [])
                                           if r.get("image") not in new] + rows

    def _score_samples_people(self, paths: list, step: int) -> list[dict]:
        """Per-person likeness: each sample scored against the person its prompt names (else unscored)."""
        from . import personlikeness as PL

        pl, cfg = self.person_likeness, self.cfg
        return PL.score_samples(paths, step, SP.texts(cfg.sample_prompts), list(pl.people.values()), self.person_scorers,
                                pl.controllers, cfg.face_weight, cfg.body_weight, self.job_dir)

    def _make_face_scorer(self):
        cfg = self.cfg
        if not cfg.face_refs:
            return None
        from . import facesim

        ok, msg = facesim.available()
        if not ok:
            log.warning("%s; face scoring disabled", msg)
            self._scoring_off("face", f"the face libraries are not available ({self._notice_why(msg)[0]})", libs=True)
            return None
        try:
            if cfg.face_model == "buffalo_l":  # shared with the dataset's face analysis
                scorer = self.face_detector or facesim.FaceScorer(cfg.face_provider, cfg.face_det_size,
                                                                   progress=self._stage_progress)
                self.face_detector = scorer
            else:  # its own pack: the analysis cache and identity alignment keep buffalo_l's embeddings
                scorer = facesim.FaceScorer(cfg.face_provider, cfg.face_det_size, model_name=cfg.face_model,
                                            progress=self._stage_progress)
            scorer.set_references(readable_refs(cfg.face_refs, cfg))
        except Exception as e:  # noqa: BLE001
            log.warning("Could not initialise face scoring (%s); disabled", e)
            why, download = self._notice_why(e)
            if download and getattr(self, "_detector_download_failed", False):  # the same download: its notice says the rest
                self._likeness_notice("No face scores in this run: the face model could not be downloaded.", first=True)
            else:
                self._scoring_off("face", f"the face model could not be loaded ({why})", download)
            return None
        if not scorer.refs:
            log.warning("No faces found in any face reference image; face scoring disabled")
            self._likeness_notice("No face scores in this run: no face was found in the face reference pictures. "
                                  "Training goes on. To get likeness scores, pick other reference pictures (a clear, "
                                  "front-facing face) and start the run again.")
            return None
        self.status.update(face_ref_similarity=scorer.ref_self_similarity, face_refs=len(scorer.refs))
        self._setup_gold(scorer)
        return scorer

    def _gold_backend_name(self) -> str:
        """The gold recognizer the run loaded (status face_gold: adaface / facenet), "" before it loads."""
        data = getattr(getattr(self, "status", None), "data", None)
        return str(data.get("face_gold") or "") if isinstance(data, dict) else ""

    def _gold_label(self) -> str:
        from .idloss import gold_label

        return gold_label(self._gold_backend_name())

    def _setup_gold(self, scorer) -> None:
        """The held-out gold face recognizer (face_gold, likeness.py): AdaFace (or FaceNet, face_gold facenet) on the
        face scorer when the run, or any race configuration, trains against ArcFace (or face_gold names one, or the
        noise check runs), on the face scorer's device. One recognizer serves a whole race: the main configuration's,
        else the first row's that has one. Never FaceNet when a configuration trains on FaceNet itself."""
        cfgs = [self.cfg] + [c for _, c, _ in (getattr(self, "race_rows", None) or [])]

        def off(why, fix: str = "") -> None:
            self._setting_off(["face_gold", *(["face_gold_select"] if self.cfg.face_gold_select else [])], why, fix,
                              effect="ArcFace alone scores the faces" + (
                                  " and picks the best checkpoint" if self.cfg.face_gold_select else ""))

        backend = next((c.gold_backend() for c in cfgs if c.gold_backend()), "")
        if not backend:
            scorer.gold = None
            return
        from . import facesim, idloss

        label = idloss.gold_label(backend)
        if backend == "facenet" and any(c.trains_on_facenet() for c in cfgs):
            log.warning("Gold face scorer off: a configuration trains on FaceNet (id_loss_backend facenet), so it is "
                        "no held-out judge; use face_gold adaface. The probes judge with ArcFace alone")
            off("the run trains on FaceNet, so FaceNet cannot judge it", "set face_gold to adaface")
            scorer.gold = None
            return
        cfg = self.cfg
        self.status.update(stage=f"loading the gold face scorer ({label})")
        index = facesim.cuda_index(cfg.face_provider)
        dev = f"cuda:{index}" if index is not None and torch.cuda.is_available() else "cpu"
        try:
            emb = idloss.gold_embedder(backend, cfg.models_dir, progress=self._stage_progress)
            scorer.set_gold(emb.to(dev))
        except Exception as e:  # noqa: BLE001
            log.warning("Could not load the gold face scorer (%s); the probes judge with ArcFace alone", e)
            off(e)
            scorer.gold = scorer.gold_refs = None
            return
        if scorer.gold_refs is None:
            log.warning("Gold face scorer: no reference face with landmarks; the probes judge with ArcFace alone")
            off("no face with landmarks was found in the face reference pictures",
                "pick other reference pictures (a clear, front-facing face) and start the run again")
            scorer.gold = None
            return
        why = ("the run trains against ArcFace" if any(c.trains_on_arcface() for c in cfgs)
               else "the noise check measures it" if cfg.noise_files else f"face_gold {backend}")
        log.info("Gold face scorer on (%s): %s, which nothing trains on, scores every probe face "
                 "too; %s", why, {"adaface": "AdaFace (ViT-Base, WebFace4M)", "facenet": "FaceNet (VGGFace2)"}[backend],
                 "the best checkpoint, early stop and race ranking follow it, the lr control and "
                 "curriculum keep ArcFace" if cfg.face_gold_select else "logged next to ArcFace (face_gold_select off)")
        self.status.update(face_gold=backend, face_gold_similarity=scorer.gold_self_similarity)
        if isinstance(getattr(self.status, "data", None), dict):
            self.status.data.setdefault("face_gold", backend)

    def _make_id_loss(self):
        """The direct identity loss (experimental), or None when it is off or cannot run."""
        cfg = self.cfg
        if cfg.id_loss_weight <= 0:
            return None
        refuse_without_velocity(getattr(self, "arch", None), "id_loss_weight")
        if self.face_scorer is None:
            log.warning("Identity loss needs face_refs (and insightface) for the reference identity; disabled")
            self._setting_off(["id_loss_weight"], *(
                ("face scoring, which it reads the reference face with, could not start",
                 "see the notice on likeness scores") if cfg.face_refs else
                ("it needs face reference pictures, and none are set", "set face_refs and start the run again")))
            return None
        from . import idloss

        dev = self.devices[0]
        sampling_vae = self._vae_on(dev)
        vae = self.arch.grad_vae(sampling_vae)
        own = vae is not sampling_vae
        self.status.update(stage=f"loading the identity loss ({cfg.id_loss_backend})")
        try:
            other_pack = getattr(self.face_scorer, "model_name", "buffalo_l") != "buffalo_l"  # face_model antelopev2
            loss = idloss.build(cfg, self.face_scorer, lambda z: self.arch.decode_latents_grad(vae, z), dev,
                                progress=self._stage_progress,
                                detector=self._buffalo_detector() if other_pack else None)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not initialise the identity loss (%s); disabled", e)
            self._setting_off(["id_loss_weight"], e)
            return None
        self.id_vae_own = own  # (_park_vae)
        self.id_ref = loss.pick_ref()
        log.info("Identity loss on: backend %s, weight %g (applied %g), sigma <= %g, every %d eligible sample(s), "
                 "faces >= %d cells, margin %d cells, %d reference(s)%s", cfg.id_loss_backend, cfg.id_loss_weight,
                 idloss.effective_weight(cfg.id_loss_weight), cfg.id_loss_sigma_max, cfg.id_loss_every,
                 cfg.id_loss_min_face_cells, cfg.id_loss_margin_cells, len(loss.refs),
                 ", random reference per step" if cfg.id_loss_random_ref else ", mean reference")
        if cfg.id_loss_backend == "arcface" and self.controller is not None:
            log.info("Identity loss uses the probe's own face network (arcface): the face probe score is now the "
                     "training target; check the samples by eye")
        return loss

    def _make_body_scorer(self):
        cfg = self.cfg
        if not cfg.body_refs:
            return None
        from . import bodysim

        ok, msg = bodysim.available()
        if not ok:
            log.warning("%s; body scoring disabled", msg)
            self._scoring_off("body", f"the body libraries are not available ({self._notice_why(msg)[0]})", libs=True)
            return None
        try:
            if cfg.body_score == "appearance":
                scorer = bodysim.AppearanceScorer(cfg.models_dir, cfg.body_device,
                                                  progress=self._stage_progress)
            elif cfg.body_score == "anchored":
                from .bodyanchor import AnchoredScorer

                scorer = AnchoredScorer(cfg.models_dir, cfg.body_device,
                                        progress=self._stage_progress)
            elif cfg.body_score == "skeleton3d":
                from .bodyshape import Skeleton3DScorer

                scorer = Skeleton3DScorer(cfg.models_dir, progress=self._stage_progress)
            elif cfg.body_score in ("smplx", "smplx_ratio"):
                from .bodyshape import SMPLXScorer

                scorer = SMPLXScorer(cfg.nlf_model, cfg.models_dir, cfg.body_device,
                                     progress=self._stage_progress,
                                     measure="ratio" if cfg.body_score == "smplx_ratio" else "tpose")
            else:
                sil = None
                if cfg.body_backend == "mediapipe+sam3":
                    try:
                        sil = bodysim.SilhouetteScorer(cfg.sam3_model, cfg.body_device,
                                                       progress=self._stage_progress)
                    except Exception as e:  # noqa: BLE001
                        log.warning("SAM 3 unavailable (%s); body scoring uses MediaPipe only. For facebook/sam3 "
                                    "accept the license on huggingface.co and run 'hf auth login'.", e)
                scorer = bodysim.BodyScorer(cfg.models_dir, silhouette=sil,
                                            progress=self._stage_progress)
            if hasattr(scorer, "hold"):  # SMPL-X: keep NLF on the GPU for the whole reference batch
                with scorer.hold():
                    scorer.set_references(readable_refs(cfg.body_refs, cfg))
            else:
                scorer.set_references(readable_refs(cfg.body_refs, cfg))
        except Exception as e:  # noqa: BLE001
            log.warning("Could not initialise body scoring (%s); disabled", e)
            why, download = self._notice_why(e)
            self._scoring_off("body", f"the body model could not be loaded ({why})", download)
            return None
        if not scorer.ready:
            found = {"appearance": "person", "anchored": "person", "smplx": "body down to the knees",
                     "smplx_ratio": "body down to the knees"}.get(cfg.body_score, "pose")
            log.warning("No usable %s in any body reference image; body scoring disabled", found)
            self._likeness_notice(f"No body scores in this run: no usable {found} was found in the body reference "
                                  f"pictures. Training goes on. To get likeness scores, pick other reference pictures "
                                  f"(the whole body in view) and start the run again.")
            return None
        if getattr(scorer, "needs_strangers", False) and (cfg.probe_every <= 0 or not cfg.probe_body_prompt):
            log.warning("The anchored body score takes its zero from the step-0 body probe (the base model's renders "
                        "of the body probe prompt): with %s there is none, so nothing gets a body score this run",
                        "probes off (probe_every 0)" if cfg.probe_every <= 0 else "no body probe prompt")
        self.status.update(body_ref_similarity=scorer.ref_self_similarity, body_refs=scorer.ref_count)
        # these two keep their models on body_device (SAM 3 and NLF move by themselves): on a GPU that trains they wait
        # in RAM between scoring rounds. Not in a fine-tune, which plans its windows from the memory that is free
        if (cfg.body_score in ("appearance", "anchored") and getattr(self, "ft", None) is None
                and str(scorer.device).startswith("cuda")
                and norm_device(scorer.device) in {norm_device(d) for d in self.devices}):
            models = [scorer.model] if cfg.body_score == "appearance" else list(scorer.models.values())
            self.body_parking = ParkedModels(models, scorer.device)
        return scorer

    def _body_strangers_file(self) -> Path:
        from .bodyanchor import STRANGERS_FILE

        return self.job_dir / "probes" / STRANGERS_FILE

    def _set_body_strangers(self, paths: list[str]) -> None:
        """The anchored body score's zero: the first base-model probe's body renders (bodyanchor.py), kept in the job
        folder for a resumed run."""
        self.status.update(stage="body score: setting its zero from the base model's renders")
        if self.body_scorer.set_strangers(paths) and self.body_scorer.anchored:
            self.body_scorer.save_strangers(self._body_strangers_file())
            self.status.update(body_ref_similarity=self.body_scorer.ref_self_similarity)

    def _resume_body_strangers(self, step: int) -> None:
        """A resumed run has no step-0 probe: the anchored body score reads the strangers the run saved at its start."""
        if step <= 0 or not getattr(self.body_scorer, "needs_strangers", False):
            return
        path = self._body_strangers_file()
        if self.body_scorer.load_strangers(path):
            log.info("Body score (anchored): its zero from the run's step-0 probe (%s)", path)
            self.status.update(body_ref_similarity=self.body_scorer.ref_self_similarity)
        else:
            log.warning("Body score (anchored): %s is missing, and its zero is the step-0 probe, which a resumed run "
                        "does not render; nothing gets a body score this run", path)

    def _probe_at_start(self) -> bool:
        """The step-0 probe runs: probe_at_start, or always for the anchored body score, whose zero it sets."""
        if self.cfg.probe_at_start:
            return True
        if getattr(self.body_scorer, "needs_strangers", False) and self.cfg.probe_body_prompt:
            log.info("Probing at step 0 although probe_at_start is off: it sets the anchored body score's zero")
            return True
        return False
