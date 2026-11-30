"""The training loop: one loop for flow-matching and next-token stages.

The loop owns noise, x_t, the target, the masked loss, timesteps, the optimizer, accumulation, clipping,
the LR schedule and checkpoints. The stage owns everything model-shaped.
"""
from __future__ import annotations

import inspect
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .cache import atomic_write_bytes
from .config import LoopConfig
from .losses import masked_ce, masked_mse
from .stage import Stage
from .timesteps import sample_timesteps
from .window import pick_window

OptimizerFactory = Callable[[list[torch.nn.Parameter], float], torch.optim.Optimizer]
StepCallback = Callable[[int, float, float], None]

CHECKPOINT_FORMAT = 1


@dataclass
class TrainResult:
    step: int  # steps completed, counting those restored from a checkpoint
    losses: list[float] = field(default_factory=list)  # one per step run in this call
    checkpoints: list[Path] = field(default_factory=list)
    stopped: bool = False  # True when `should_stop` ended the run (also when it was asked after the last step)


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
        with torch.no_grad():
            yield
    finally:
        for k, net in nets.items():
            net.train(modes[k])
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def default_optimizer(params: list[torch.nn.Parameter], lr: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(params, lr=lr)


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
                    data_rng: np.random.Generator) -> Path:
    """Write trainable parameters, optimizer state, step and RNG states into folder `path`. The RNG states are the
    loop's own generators plus torch's global one (and every CUDA device's), which dropout draws from."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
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
    # state.json goes last: a checkpoint folder without it is incomplete and ignored.
    atomic_write_bytes(path / "state.json", json.dumps(meta).encode("utf-8"))
    return path


def load_checkpoint(path: Path, params: dict[str, torch.nn.Parameter], optimizer: torch.optim.Optimizer,
                    gen: torch.Generator, data_rng: np.random.Generator) -> int:
    """Restore a checkpoint written by save_checkpoint; returns the step it was taken at."""
    path = Path(path)
    meta = json.loads((path / "state.json").read_text(encoding="utf-8"))
    if meta.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format {meta.get('format')!r}")
    saved = load_file(str(path / "trainable.safetensors"))
    if set(saved) != set(params):
        missing, extra = sorted(set(params) - set(saved)), sorted(set(saved) - set(params))
        raise ValueError(f"checkpoint parameters differ from the model (missing {missing[:3]}, unexpected {extra[:3]})")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(saved[name].to(p.device, p.dtype))
    optimizer.load_state_dict(_unpack(meta["optimizer"], load_file(str(path / "optimizer.safetensors"))))
    rng = load_file(str(path / "rng.safetensors"))
    gen.set_state(rng["torch_generator"])
    if "torch_global" in rng:  # absent from checkpoints written before the global state was kept
        torch.set_rng_state(rng["torch_global"])
    if torch.cuda.is_available():
        cuda = [rng[f"cuda_{i}"] for i in range(torch.cuda.device_count()) if f"cuda_{i}" in rng]
        if len(cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda)
    data_rng.bit_generator.state = meta["data_rng"]
    return int(meta["step"])


def train(stage: Stage, items: Sequence[Any], cfg: LoopConfig, *, nets: dict[str, torch.nn.Module] | None = None,
          optimizer_factory: OptimizerFactory | None = None, on_step: StepCallback | None = None,
          resume_from: str | Path | None = None, stop_after: int | None = None,
          should_stop: Callable[[], bool] | None = None,
          every_steps: Sequence[tuple[int, Callable[[int], None]]] = (),
          save_steps: Iterable[int] = (),
          on_checkpoint: Callable[[Path], None] | None = None,
          on_resume: Callable[[int], None] | None = None) -> TrainResult:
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
    """
    save_steps = set(save_steps)
    if stage.objective not in ("flow", "tokens"):
        raise ValueError(f"unknown objective {stage.objective!r}")
    if not items:
        raise ValueError("no items to train on")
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

    out_dir = Path(cfg.output_dir) if cfg.output_dir else None
    result = TrainResult(step=start)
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

    end = cfg.steps if stop_after is None else min(cfg.steps, stop_after)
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
        if cfg.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(list(params.values()), cfg.max_grad_norm)
        optimizer.step()
        done = step + 1
        result.step = done
        result.losses.append(total)
        if on_step is not None:
            on_step(done, total, lr)
        saved = False
        if out_dir is not None and ((cfg.save_every and done % cfg.save_every == 0) or done in save_steps or done == end):
            result.checkpoints.append(save_checkpoint(out_dir / f"checkpoint-{done:06d}", done, params,
                                                      optimizer, gen, data_rng))
            saved = True
            if on_checkpoint is not None:
                on_checkpoint(result.checkpoints[-1])
        for every, fn in every_steps:
            if every > 0 and done % every == 0:
                with eval_mode(nets):
                    fn(done)
        if should_stop is not None and should_stop():
            if out_dir is not None and not saved:
                result.checkpoints.append(save_checkpoint(out_dir / f"checkpoint-{done:06d}", done, params,
                                                          optimizer, gen, data_rng))
                if on_checkpoint is not None:
                    on_checkpoint(result.checkpoints[-1])
            result.stopped = True
            break
    return result
