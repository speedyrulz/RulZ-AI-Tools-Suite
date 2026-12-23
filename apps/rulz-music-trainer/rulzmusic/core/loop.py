"""The training loop: one loop for flow-matching and next-token stages.

The loop owns noise, x_t, the target, the masked loss, timesteps, the optimizer, accumulation, clipping,
the LR schedule and checkpoints. The stage owns everything model-shaped.
"""
from __future__ import annotations

import inspect
import json
import logging
import math
import traceback
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ..common.lora import frozen_adapters
from .cache import atomic_write_bytes
from .config import FinetuneConfig, LoopConfig, no_resume
from .ema import EMA_FILE, EMA_META, ParamEMA
from .losses import masked_ce, masked_mse
from .stage import Stage
from .timesteps import sample_timesteps
from .window import pick_window

log = logging.getLogger(__name__)

OptimizerFactory = Callable[[list[torch.nn.Parameter], float], torch.optim.Optimizer]
StepCallback = Callable[[int, float, float], None]
SkipCallback = Callable[[int, int], None]

CHECKPOINT_FORMAT = 1
DELTA_FILE = "finetune-delta.safetensors"  # fine-tune mode: the deltas, replaced at each save (as RulZ AI Trainer's)
BAD_STEP_LIMIT = 25  # non-finite steps in a row that end a run (as RulZ AI Trainer's)


@dataclass
class TrainResult:
    step: int  # steps completed, counting those restored from a checkpoint
    losses: list[float] = field(default_factory=list)  # one per step run in this call, steps left out excluded
    checkpoints: list[Path] = field(default_factory=list)
    stopped: bool = False  # True when `should_stop` ended the run (also when it was asked after the last step)
    finetune_saves: list["FineTuneSave"] = field(default_factory=list)  # fine-tune mode: every save point, in order
    skipped_steps: int = 0  # steps of this call left out for a non-finite loss or non-finite gradients


def step_grad_norm(params: list[torch.nn.Parameter], max_norm: float) -> float | None:
    """The step's gradient norm before clipping (the gradients clipped to max_norm when it is above 0; otherwise they
    are only read); None when it is not finite or no parameter has a gradient (as RulZ AI Trainer's)."""
    if max_norm > 0:
        total = torch.nn.utils.clip_grad_norm_(params, max_norm)
    else:
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return None
        total = torch.nn.utils.get_total_norm(grads)
    value = float(total)
    return value if math.isfinite(value) else None


def bad_step(params: list[torch.nn.Parameter], loss: float, norm: float | None) -> bool:
    """True when the step must be left out: its loss is not finite, or its gradients hold a NaN or an infinity
    (step_grad_norm's None while some parameter has a gradient). A clip spreads one such value to every parameter and
    the optimizer's moments keep it for good."""
    return not math.isfinite(loss) or (norm is None and any(p.grad is not None for p in params))


def _diverging(streak: int, note: str = "") -> RuntimeError:
    return RuntimeError(f"The gradients were not finite for {streak} steps in a row: the run is diverging. Try a lower "
                        f"learning rate{note}.")


@dataclass
class FineTuneSave:
    """One fine-tune save point, handed to FineTuneRun.on_save (with the nets in eval mode under no_grad and the
    random number generators restored afterwards, as for a render). The controller is at a coherent step boundary:
    the caller may extract (controller.extract(ranks)) and export, or save the delta elsewhere."""
    step: int  # optimizer steps done
    final: bool  # the run's last save (the end, a stop request, or stop_after)
    stopped: bool  # should_stop ended the run here
    requested_step: int | None  # the save_every / save_steps step this save answers (deferred to a cycle's end)
    partial: bool  # the slots have not all trained the same number of steps (an incomplete cycle)
    progress: dict  # controller.progress() at this point
    delta_path: Path | None  # the delta file the loop wrote (output_dir set and save_delta), else None


@dataclass
class FineTuneRun:
    """Fine-tune mode for `train`: the controller (common.finetune.FineTuneController, built on the same modules as
    `nets`, windows planned, none active, any `finetune.resume` delta already loaded) and how the loop drives it.

    `window_steps`: optimizer steps per window before the next comes up (only with two or more windows; one window
    never rotates). `optimizer`: FinetuneConfig.optimizer_settings(). `on_save(FineTuneSave)`: the save point (see
    there). `on_window(step, window_index, optimizer)`: a window came up (step 0 for the first), for status.
    `delta_metadata`: extra string metadata for every delta file the loop writes (keys other than the format's)."""
    controller: Any
    window_steps: int = 100
    optimizer: dict = field(default_factory=lambda: FinetuneConfig().optimizer_settings())
    save_delta: bool = True
    on_save: Callable[[FineTuneSave], None] | None = None
    on_window: Callable[[int, int, torch.optim.Optimizer], None] | None = None
    delta_metadata: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, controller: Any, ft: FinetuneConfig, **kwargs: Any) -> "FineTuneRun":
        if not ft.enabled:
            raise ValueError("finetune.enabled is off")
        if float(getattr(controller, "anchor", -1.0)) != ft.anchor:
            raise ValueError(f"the controller's anchor {getattr(controller, 'anchor', None)} is not finetune.anchor "
                             f"{ft.anchor}: build it with anchor=ft.anchor")
        return cls(controller, window_steps=ft.window_steps, optimizer=ft.optimizer_settings(),
                   save_delta=ft.save_delta, **kwargs)


@contextmanager
def eval_mode(nets: dict[str, torch.nn.Module]):
    """The nets in eval mode under no_grad, for a sample render in the middle of training. Each net returns to the
    mode it had, and the global (and CUDA) random number generators to their state, so a render never changes how
    the training continues (a checkpoint holds that state)."""
    modes = {k: net.training for k, net in nets.items()}
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    for net in nets.values():
        net.eval()
    try:
        with torch.no_grad(), frozen_adapters():  # DoRA's norms once per render, not once per denoising step
            yield
    finally:
        for k, net in nets.items():
            net.train(modes[k])
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def default_optimizer(params: list[torch.nn.Parameter], lr: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(params, lr=lr)


def finetune_optimizer(params: list[torch.nn.Parameter], lr: float, settings: dict) -> torch.optim.Optimizer:
    """The fine-tune's optimizer from FinetuneConfig.optimizer_settings(): transformers' Adafactor with a fixed
    external lr, or AdamW; weight decay must be 0 (and is passed as 0: AdamW's own default is 0.01)."""
    kwargs = dict(settings)
    name = kwargs.pop("name", None)
    if float(kwargs.get("weight_decay", 0.0)) != 0.0:
        raise ValueError("a fine-tune's optimizer must not have weight decay (finetune.anchor pulls toward the base)")
    kwargs["weight_decay"] = 0.0
    if name == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(params, lr=lr, **kwargs)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, **kwargs)
    raise ValueError(f"unknown fine-tune optimizer {name!r}")


def lr_at(cfg: LoopConfig, step: int) -> float:
    """Learning rate for 0-based `step`: linear warm-up, then the chosen decay to zero."""
    if cfg.warmup_steps and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if cfg.lr_scheduler == "constant":
        return cfg.lr
    span = max(1, cfg.steps - cfg.warmup_steps)
    progress = min(1.0, (step - cfg.warmup_steps) / span)
    if cfg.lr_scheduler == "linear":
        return cfg.lr * (1.0 - progress)
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def trainable_parameters(nets: dict[str, torch.nn.Module]) -> dict[str, torch.nn.Parameter]:
    """Every parameter with requires_grad, keyed "<root>.<name>" in a stable order. Empty placeholder parameters
    (numel 0, such as the unused kinds' tensors of a LoRA wrapper) are left out."""
    return {f"{root}.{name}": p for root, net in nets.items() for name, p in net.named_parameters()
            if p.requires_grad and p.numel() > 0}


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def _pack(obj: Any, tensors: dict[str, torch.Tensor]) -> Any:
    """JSON-able copy of `obj` with each tensor moved into `tensors` and replaced by a reference."""
    if isinstance(obj, torch.Tensor):
        key = f"t{len(tensors)}"
        tensors[key] = obj.detach().cpu().contiguous().clone()
        return {"__tensor__": key}
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj):
            return {k: _pack(v, tensors) for k, v in obj.items()}
        return {"__pairs__": [[k, _pack(v, tensors)] for k, v in obj.items()]}
    if isinstance(obj, (list, tuple)):
        return [_pack(v, tensors) for v in obj]
    return obj


def _unpack(obj: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(obj, dict):
        if set(obj) == {"__tensor__"}:
            return tensors[obj["__tensor__"]]
        if set(obj) == {"__pairs__"}:
            return {k: _unpack(v, tensors) for k, v in obj["__pairs__"]}
        return {k: _unpack(v, tensors) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unpack(v, tensors) for v in obj]
    return obj


def save_checkpoint(path: Path, step: int, params: dict[str, torch.nn.Parameter],
                    optimizer: torch.optim.Optimizer, gen: torch.Generator,
                    data_rng: np.random.Generator, ema: ParamEMA | None = None) -> Path:
    """Write trainable parameters, optimizer state, step and RNG states into folder `path`. The RNG states are the
    loop's own generators plus torch's global one (and every CUDA device's), which dropout draws from. With `ema` the
    weight average goes in too (ema.safetensors)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    # a folder an earlier run wrote: incomplete until state.json is written again, and without the files that this run
    # may not write (its weight average and probe state would be taken for this run's)
    for name in ("state.json", EMA_FILE, EMA_META, "probes_state.json"):
        (path / name).unlink(missing_ok=True)
    opt_tensors: dict[str, torch.Tensor] = {}
    opt_state = _pack(optimizer.state_dict(), opt_tensors)
    meta = {"format": CHECKPOINT_FORMAT, "step": step, "optimizer": opt_state,
            "data_rng": data_rng.bit_generator.state, "param_names": list(params)}
    rng = {"torch_generator": gen.get_state(), "torch_global": torch.get_rng_state()}
    if torch.cuda.is_available():
        for i, state in enumerate(torch.cuda.get_rng_state_all()):
            rng[f"cuda_{i}"] = state
    files = {
        "trainable.safetensors": {k: v.detach().cpu().contiguous().clone() for k, v in params.items()},
        "optimizer.safetensors": opt_tensors,
        "rng.safetensors": rng,
    }
    for name, tensors in files.items():
        tmp = path / (name + ".tmp")
        save_file(tensors, str(tmp))
        tmp.replace(path / name)
    if ema is not None:
        ema.save(path)
    # state.json goes last: a checkpoint folder without it is incomplete and ignored.
    atomic_write_bytes(path / "state.json", json.dumps(meta).encode("utf-8"))
    return path


def _readable(file: Path, read: Callable[[], Any]) -> Any:
    """read(), with the checkpoint file named when it is damaged or missing."""
    try:
        return read()
    except Exception as e:
        raise ValueError(f"{file} cannot be read ({e}): resume from another checkpoint") from e


def load_checkpoint(path: Path, params: dict[str, torch.nn.Parameter], optimizer: torch.optim.Optimizer,
                    gen: torch.Generator, data_rng: np.random.Generator) -> int:
    """Restore a checkpoint written by save_checkpoint; returns the step it was taken at."""
    path = Path(path)
    state = path / "state.json"
    meta = _readable(state, lambda: json.loads(state.read_text(encoding="utf-8")))
    if meta.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format {meta.get('format')!r}")
    saved, opt_tensors, rng = (_readable(path / f, lambda f=f: load_file(str(path / f)))
                               for f in ("trainable.safetensors", "optimizer.safetensors", "rng.safetensors"))
    if set(saved) != set(params):
        missing, extra = sorted(set(params) - set(saved)), sorted(set(saved) - set(params))
        raise ValueError(f"checkpoint parameters differ from the model (missing {missing[:3]}, unexpected {extra[:3]})")
    for name, p in params.items():  # copy_ would spread a rank-1 weight over a larger one without a word
        if saved[name].shape != p.shape:
            raise ValueError(f"the checkpoint's {name} has shape {tuple(saved[name].shape)}, this run's "
                             f"{tuple(p.shape)}: it was trained with another rank or adapter (use the same settings)")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(saved[name].to(p.device, p.dtype))
    optimizer.load_state_dict(_unpack(meta["optimizer"], opt_tensors))
    gen.set_state(rng["torch_generator"])
    if "torch_global" in rng:  # absent from checkpoints written before the global state was kept
        torch.set_rng_state(rng["torch_global"])
    if torch.cuda.is_available():
        cuda = [rng[f"cuda_{i}"] for i in range(torch.cuda.device_count()) if f"cuda_{i}" in rng]
        if len(cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda)
    data_rng.bit_generator.state = meta["data_rng"]
    return int(meta["step"])


def _micro_batch_fn(stage: Stage, items: Sequence[Any], cfg: LoopConfig, nets: dict[str, torch.nn.Module],
                    device: torch.device, gen: torch.Generator,
                    data_rng: np.random.Generator) -> Callable[[], torch.Tensor]:
    """The loss of one micro-batch, drawn from `items` with the loop's generators (both training paths use it)."""
    policy = stage.window_policy()

    def micro_batch() -> torch.Tensor:
        examples = []
        for _ in range(cfg.batch_size):
            cached = items[int(data_rng.integers(0, len(items)))]
            window = pick_window(data_rng, stage.song_length(cached), stage.max_frames, stage.crop_multiple, policy)
            drop_cond = bool(data_rng.random() < cfg.caption_dropout)
            examples.append(stage.make_example(cached, window, data_rng, drop_cond))
        batch = _to_device(stage.collate(examples), device)
        if stage.objective == "flow":
            x0 = batch["latents"].float()
            noise = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(device)
            reference = stage.reference_timesteps
            if "batch" in inspect.signature(reference).parameters:
                reference = lambda n, g: stage.reference_timesteps(n, g, batch=batch)
            t = sample_timesteps(x0.shape[0], gen, cfg.timestep_mode, mean=cfg.timestep_mean,
                                 std=cfg.timestep_std, shift=cfg.timestep_shift,
                                 reference=reference).to(device)
            s = t.view(-1, *([1] * (x0.ndim - 1)))
            x_t = (1 - s) * x0 + s * noise
            pred = stage.predict(nets, batch, x_t, t)
            flow_loss = getattr(stage, "flow_loss", None)
            if callable(flow_loss):  # a stage whose official loss also weighs the context frames
                return flow_loss(pred, noise - x0, batch)
            return masked_mse(pred, noise - x0, batch["frame_mask"])
        logits, targets, mask = stage.logits_and_targets(nets, batch)
        return masked_ce(logits, targets, mask)

    return micro_batch


def train(stage: Stage, items: Sequence[Any], cfg: LoopConfig, *, nets: dict[str, torch.nn.Module] | None = None,
          optimizer_factory: OptimizerFactory | None = None, on_step: StepCallback | None = None,
          resume_from: str | Path | None = None, stop_after: int | None = None,
          should_stop: Callable[[], bool] | None = None,
          every_steps: Sequence[tuple[int, Callable[[int], None]]] = (),
          save_steps: Iterable[int] = (),
          on_checkpoint: Callable[[Path], None] | None = None,
          on_resume: Callable[[int], None] | None = None,
          finetune: FineTuneRun | None = None, on_skip: SkipCallback | None = None) -> TrainResult:
    """Train the stage's trainable roots on cached `items` for `cfg.steps` optimizer steps.

    `nets` defaults to `stage.load_trainable(cfg)`. `on_step(step, loss, lr)` is called after each step
    (step is 1-based). `stop_after` ends the run early at that step; the LR schedule still spans
    `cfg.steps`, and a checkpoint is written there when `output_dir` is set. With `resume_from` the run continues from that checkpoint folder up to `cfg.steps`.

    `should_stop()` is asked after each optimizer step, the last one too (after the callbacks below); when it returns
    True the run ends there (`result.stopped` is True even on the last step), a final checkpoint is saved (when `output_dir` is set and none was just written) and
    `result.stopped` is True. `every_steps` is a list of `(n, fn)`: `fn(step)` runs after every n-th step
    (including the last one), with the nets in eval mode under no_grad (see `eval_mode`); training then goes on in
    train mode. `on_checkpoint(path)` is called after each checkpoint is written. `on_resume(step)` is called once
    with the restored step when `resume_from` is given, before the first new step.

    A step whose loss or gradient norm is not finite is left out (the gradient norm as RulZ AI Trainer's
    step_grad_norm: clipped when max_grad_norm > 0, else only measured): no optimizer step, its gradients dropped. It
    still counts (step number, lr schedule, saves, callbacks); on_step gets its non-finite loss, result.losses does not,
    and `on_skip(step, skipped_so_far)` is called. BAD_STEP_LIMIT of them in a row end the run with a RuntimeError,
    after a checkpoint of the still-clean weights (when `output_dir` is set and none was just written).

    `finetune` (a FineTuneRun) switches to the full fine-tune path (see _train_finetune); without it the loop is
    exactly the LoRA loop (tests/test_loop_identity.py).
    """
    save_steps = set(save_steps)
    if stage.objective not in ("flow", "tokens"):
        raise ValueError(f"unknown objective {stage.objective!r}")
    if not items:
        raise ValueError("no items to train on")
    if finetune is not None:
        return _train_finetune(stage, items, cfg, finetune, nets=nets, optimizer_factory=optimizer_factory,
                               on_step=on_step, resume_from=resume_from, stop_after=stop_after,
                               should_stop=should_stop, every_steps=every_steps, save_steps=save_steps,
                               on_skip=on_skip)
    if nets is None:
        torch.manual_seed(cfg.seed)  # seeds the adapter initialisation the stage draws while loading
        nets = stage.load_trainable(cfg)
    for net in nets.values():
        net.train()
    params = trainable_parameters(nets)
    if not params:
        raise ValueError("no trainable parameters (nothing has requires_grad)")
    make_optimizer = optimizer_factory or getattr(stage, "make_optimizer", None) or default_optimizer
    optimizer = make_optimizer(list(params.values()), cfg.lr)
    device = next(iter(params.values())).device

    gen = torch.Generator().manual_seed(cfg.seed)  # noise and timesteps
    data_rng = np.random.default_rng(cfg.seed)  # item choice, windows, caption dropout
    start = 0
    if resume_from is not None:
        start = load_checkpoint(Path(resume_from), params, optimizer, gen, data_rng)
        if on_resume is not None:
            on_resume(start)
        if start >= cfg.steps:
            log.warning("The checkpoint is already at step %d and train.steps is %d: nothing is left to train, and "
                        "its weights are exported again. To train on, set steps to the total you want, above %d",
                        start, cfg.steps, start)

    ema = None
    if cfg.ema_decay > 0:
        ema = ParamEMA(params, cfg.ema_decay, total_examples=cfg.steps * cfg.batch_size * cfg.grad_accum)
        if resume_from is not None and not ema.load(Path(resume_from)):
            log.warning("The checkpoint has no weight average: it starts over from the restored weights")
        log.info("Weight average (EMA) on: decay %g per example; samples, probes, checkpoints' exports and the final "
                 "export use the average", cfg.ema_decay)

    def save(done: int) -> Path:
        return save_checkpoint(out_dir / f"checkpoint-{done:06d}", done, params, optimizer, gen, data_rng, ema)

    def averaged():
        return ema.applied() if ema is not None else nullcontext()

    out_dir = Path(cfg.output_dir) if cfg.output_dir else None
    result = TrainResult(step=start)
    micro_batch = _micro_batch_fn(stage, items, cfg, nets, device, gen, data_rng)

    end = cfg.steps if stop_after is None else min(cfg.steps, stop_after)
    streak = 0  # non-finite steps in a row
    for step in range(start, end):
        lr = lr_at(cfg, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(cfg.grad_accum):
            loss = micro_batch()
            (loss / cfg.grad_accum).backward()
            total += float(loss.detach()) / cfg.grad_accum
        plist = list(params.values())
        bad = bad_step(plist, total, step_grad_norm(plist, cfg.max_grad_norm))
        done = step + 1
        if bad:  # the step counts (schedule, saves, callbacks), but nothing of it reaches the weights
            optimizer.zero_grad(set_to_none=True)
            streak += 1
            result.skipped_steps += 1
            log.warning("Step %d left out: its gradients are not finite; the LoRA is unchanged (%d in a row)", done,
                        streak)
            if on_skip is not None:
                on_skip(done, result.skipped_steps)
        else:
            streak = 0
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)  # not kept through the callbacks, saves and renders below
            if ema is not None:
                ema.update(cfg.batch_size * cfg.grad_accum)
        del plist
        result.step = done
        if not bad:
            result.losses.append(total)
        if on_step is not None:
            on_step(done, total, lr)
        saved = False
        if out_dir is not None and ((cfg.save_every and done % cfg.save_every == 0) or done in save_steps or done == end):
            result.checkpoints.append(save(done))
            saved = True
            if on_checkpoint is not None:
                on_checkpoint(result.checkpoints[-1])
        if streak >= BAD_STEP_LIMIT:  # the weights are still those of the last finite step: keep them, then end
            if out_dir is not None and not saved:
                result.checkpoints.append(save(done))
                if on_checkpoint is not None:
                    on_checkpoint(result.checkpoints[-1])
            note = f" (the LoRA before it diverged is saved in {result.checkpoints[-1]})" if out_dir is not None else ""
            raise _diverging(streak, note)
        for every, fn in every_steps:
            if every > 0 and done % every == 0:
                with eval_mode(nets), averaged():
                    fn(done)
        if should_stop is not None and should_stop():
            if out_dir is not None and not saved:
                result.checkpoints.append(save(done))
                if on_checkpoint is not None:
                    on_checkpoint(result.checkpoints[-1])
            result.stopped = True
            break
    if ema is not None:  # the run's own export (and a final sample set) is the average
        ema.copy_to_params()
    return result


# ---------------------------------------------------------------- full fine-tune (M10)
def _finetune_params(nets: dict[str, torch.nn.Module], controller: Any) -> dict[str, torch.nn.Parameter]:
    """The trainable map of the active window, checked: exactly the controller's live weights require grad."""
    params = trainable_parameters(nets)
    live = [s.live.weight for s in controller.slots.values() if s.live is not None]
    have = {id(p) for p in params.values()}
    want = {id(p) for p in live}
    if have != want:
        extra = [k for k, p in params.items() if id(p) not in want]
        if extra:
            raise ValueError(f"fine-tune: parameters outside the fine-tune require grad ({extra[:3]}); a fine-tune "
                             "trains no adapter and nothing else")
        raise ValueError("fine-tune: the active window's layers are not inside `nets` (build the controller on the "
                         "same modules)")
    return params


def _train_finetune(stage: Stage, items: Sequence[Any], cfg: LoopConfig, run: FineTuneRun, *,
                    nets: dict[str, torch.nn.Module] | None, optimizer_factory: OptimizerFactory | None,
                    on_step: StepCallback | None, resume_from: str | Path | None, stop_after: int | None,
                    should_stop: Callable[[], bool] | None,
                    every_steps: Sequence[tuple[int, Callable[[int], None]]], save_steps: set[int],
                    on_skip: SkipCallback | None = None) -> TrainResult:
    """The fine-tune path of `train`: the controller's windows train one at a time.

    A step is one optimizer update over every grad_accum micro-batch, exactly as the LoRA loop's. After
    optimizer.step(): the anchor (controller.pull_to_base(lr x anchor) with that step's lr) and the step count. Then
    on_step, a save if one is due, the every_steps callbacks, should_stop. A window that has trained
    `run.window_steps` steps rotates at the end of the step (never inside an accumulation, never after the last
    step): the window written back, the next one up, a fresh optimizer; the global lr schedule (lr_at) goes on.
    With one window nothing rotates. A step left out for non-finite values (see `train`) does no optimizer step, no
    anchor pull and no record_step (a slot's step count is the steps it really trained), but counts toward the
    window's steps, so rotation stays on schedule; BAD_STEP_LIMIT of them in a row raise (the error path below
    saves the delta).

    Order after each step: on_step, the every_steps callbacks, should_stop, then at most one save. Saves: save_every
    / save_steps requests are kept until a cycle ends (the last window's last step) when there are two or more
    windows, so every layer has trained alike; at the end, a stop or stop_after everything is saved (the active
    window's live weights included), labelled partial when the layers' step counts differ. The loop writes the delta
    (output_dir/DELTA_FILE, replaced at each save with its step in the metadata, when run.save_delta) and calls
    run.on_save.
    No checkpoint folder is written (they would not resume a fine-tune) and on_checkpoint is not called. At the end
    the active window is written back, so the nets hold original + delta in their own layers.

    On an error (or an interrupt) the window's optimizer, grads and the failed step's frames are let go of first,
    then the live window is written back with its delta formed on the CPU (if that fails its live layers stay in
    place and their update stays in the controller), then, when output_dir is set, run.save_delta is on and a step
    was done, the delta is written (metadata stopped, partial and `error`) before the error is raised again. Saving
    it again afterwards is harmless (same contents)."""
    if cfg.ema_decay > 0:
        raise ValueError("ema_decay (the weight average) is for LoRA runs; a full fine-tune has none: set it to 0")
    if not no_resume(resume_from):
        raise ValueError("resume_from cannot continue a fine-tune; load a saved delta (finetune.resume) into the "
                         "controller instead (a fresh optimizer and schedule, not an exact resume)")
    if optimizer_factory is not None:
        raise ValueError("a fine-tune builds its own optimizer (FineTuneRun.optimizer); optimizer_factory is not used")
    if nets is None:
        raise ValueError("a fine-tune needs `nets`: the modules its controller was built on")
    ctl = run.controller
    if not ctl.windows:
        raise ValueError("fine-tune: plan the controller's windows before training")
    if ctl.active is not None:
        raise ValueError("fine-tune: no window may be active when training starts")
    if int(run.window_steps) < 1:
        raise ValueError("fine-tune: window_steps must be >= 1")
    from ..common.finetune import RESERVED_META

    clash = sorted(set(run.delta_metadata) & set(RESERVED_META))
    if clash:
        raise ValueError(f"fine-tune: delta_metadata keys {clash} are reserved for the delta format")
    for net in nets.values():
        net.train()

    out_dir = Path(cfg.output_dir) if cfg.output_dir else None
    result = TrainResult(step=0)
    multi = len(ctl.windows) > 1
    optimizer = params = None
    try:
        ctl.activate(0)
        params = _finetune_params(nets, ctl)
        optimizer = finetune_optimizer(list(params.values()), cfg.lr, run.optimizer)
        device = next(iter(params.values())).device
        gen = torch.Generator().manual_seed(cfg.seed)  # noise and timesteps
        data_rng = np.random.default_rng(cfg.seed)  # item choice, windows, caption dropout
        micro_batch = _micro_batch_fn(stage, items, cfg, nets, device, gen, data_rng)
        if run.on_window is not None:
            run.on_window(0, ctl.active, optimizer)

        def save(done: int, final: bool, stopped: bool, requested: int | None) -> None:
            progress = ctl.progress()
            partial = not progress["complete"]
            path = None
            with eval_mode(nets):  # no_grad, and the RNG states restored (a randomized SVD draws from them)
                if out_dir is not None and run.save_delta:
                    meta = {**run.delta_metadata, "step": done, "final": final, "stopped": stopped,
                            "partial": partial}
                    path = ctl.save_delta(out_dir / DELTA_FILE, metadata=meta)  # one file, replaced atomically
                info = FineTuneSave(done, final, stopped, requested, partial, progress, path)
                if run.on_save is not None:
                    run.on_save(info)
            result.finetune_saves.append(info)

        end = cfg.steps if stop_after is None else min(cfg.steps, stop_after)
        in_window = 0  # steps the active window has trained since it came up
        pending: int | None = None  # a requested save waiting for the cycle's end
        streak = 0  # non-finite steps in a row
        for step in range(0, end):
            lr = lr_at(cfg, step)
            total, stepped = _finetune_step(cfg, optimizer, params, micro_batch, lr)  # no step local outlives it
            done = step + 1
            if stepped:
                streak = 0
                ctl.pull_to_base(lr * ctl.anchor)  # bounded drift toward the original weights, at this step's lr
            ctl.record_step()  # a left-out step still uses its window's turn, so coverage stays even (not "partial")
            if not stepped:
                streak += 1
                result.skipped_steps += 1
                log.warning("Step %d left out: its gradients are not finite; the weights are unchanged (%d in a row)",
                            done, streak)
                if on_skip is not None:
                    on_skip(done, result.skipped_steps)
            in_window += 1
            result.step = done
            if stepped:
                result.losses.append(total)
            if on_step is not None:
                on_step(done, total, lr)
            if streak >= BAD_STEP_LIMIT:
                raise _diverging(streak)
            last = done == end
            rotate_due = multi and in_window >= run.window_steps
            if (cfg.save_every and done % cfg.save_every == 0) or done in save_steps:
                pending = done if pending is None else pending
            for every, fn in every_steps:
                if every > 0 and done % every == 0:
                    with eval_mode(nets):
                        fn(done)
            stopped = should_stop is not None and should_stop()
            if last or stopped:  # one save at the end, also when a periodic one was due here
                save(done, True, stopped, pending)
                result.stopped = stopped
                break
            cycle_end = not multi or (rotate_due and ctl.active == len(ctl.windows) - 1)
            if pending is not None and cycle_end:
                save(done, False, False, pending)
                pending = None
            if rotate_due:
                optimizer.zero_grad(set_to_none=True)
                # nothing here may keep the old window alive into rotate(): its optimizer, params, grads (the step
                # helper's loss and param groups died with it), so its GPU memory is free for the next window
                optimizer = params = None
                ctl.rotate()
                params = _finetune_params(nets, ctl)
                optimizer = finetune_optimizer(list(params.values()), cfg.lr, run.optimizer)
                in_window = 0
                if run.on_window is not None:
                    run.on_window(done, ctl.active, optimizer)
    except BaseException as exc:
        if params:
            for p in params.values():
                p.grad = None
        optimizer = params = None  # the window's optimizer state and grads go first
        traceback.clear_frames(exc.__traceback__)  # the failed step's frames (activations) too; the text stays
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _finetune_error_cleanup(ctl, run, out_dir, result.step, exc)
        raise
    ctl.deactivate()
    return result


def _finetune_step(cfg: LoopConfig, optimizer: torch.optim.Optimizer, params: dict[str, torch.nn.Parameter],
                   micro_batch: Callable[[], torch.Tensor], lr: float) -> tuple[float, bool]:
    """One fine-tune optimizer step (the LoRA loop's step, in its own frame so that its loss, autograd graph and
    param-group references are gone when it returns): the mean loss, and False when the step was left out (a
    non-finite loss or gradient norm: no optimizer step, its gradients dropped)."""
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for _ in range(cfg.grad_accum):
        loss = micro_batch()
        (loss / cfg.grad_accum).backward()
        total += float(loss.detach()) / cfg.grad_accum
    plist = list(params.values())
    if bad_step(plist, total, step_grad_norm(plist, cfg.max_grad_norm)):
        optimizer.zero_grad(set_to_none=True)
        return total, False
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)  # the window's fp32 gradients must not sit beside a save or a sample render
    return total, True


def _finetune_error_cleanup(ctl: Any, run: FineTuneRun, out_dir: Path | None, step: int,
                            exc: BaseException) -> None:
    """After an error in the fine-tune loop: write the live window back (deltas formed on the CPU), then best-effort
    save the delta labelled stopped / partial / error. Never raises: the original error is what the caller sees."""
    what = f"{type(exc).__name__}: {exc}"
    if ctl.active is not None:
        try:
            ctl.deactivate(on_device=False)
        except Exception:  # noqa: BLE001 - the live layers stay in the model; their update stays in the controller
            log.exception("Fine-tune: the active window could not be written back after %s; its update is kept "
                          "(the delta file below holds it)", type(exc).__name__)
    if out_dir is None or not run.save_delta or step <= 0:
        return
    try:
        meta = {**run.delta_metadata, "step": step, "final": True, "stopped": True, "partial": True,
                "error": what[:2000]}
        path = ctl.save_delta(out_dir / DELTA_FILE, metadata=meta)
        log.warning("Fine-tune ended by %s after step %d: the delta so far is saved in %s (labelled partial)",
                    type(exc).__name__, step, path)
    except Exception:  # noqa: BLE001 - the original error matters more; say clearly that nothing was saved
        log.exception("Fine-tune: the delta could NOT be saved after %s at step %d; the update of this run is only "
                      "in memory", type(exc).__name__, step)
