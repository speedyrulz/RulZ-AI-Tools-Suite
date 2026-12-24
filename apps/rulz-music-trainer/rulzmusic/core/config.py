"""Settings of the training loop."""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODES = ("reference", "logit_normal", "uniform")

SCHEDULERS = ("constant", "cosine", "linear")
# LoopConfig's numeric settings
FLOAT_SETTINGS = ("lr", "max_grad_norm", "timestep_mean", "timestep_std", "timestep_shift", "caption_dropout",
                  "ema_decay")
WHOLE_SETTINGS = ("steps", "warmup_steps", "batch_size", "grad_accum", "seed", "save_every")


def setting(cfg: Any, name: str, default: Any = None) -> Any:
    """One value of a config section given as a mapping or an object; None counts as not set."""
    value = cfg.get(name) if isinstance(cfg, dict) else getattr(cfg, name, None)
    return default if value is None else value


def _number(name: str, value: Any) -> float:
    """`value` (a number, or text holding one) as a finite float; a ValueError names the setting."""
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a number, not {value!r}")
    return number


def _whole(name: str, value: Any) -> int:
    """`value` as a whole number; a ValueError names the setting."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    number = _number(name, value)
    if number != int(number):
        raise ValueError(f"{name} must be a whole number, not {value!r}")
    return int(number)


@dataclass
class LoopConfig:
    steps: int = 1000
    lr: float = 1e-4
    lr_scheduler: str = "constant"
    warmup_steps: int = 0
    batch_size: int = 1  # items per micro-batch
    grad_accum: int = 1
    max_grad_norm: float = 1.0  # 0 turns clipping off
    timestep_mode: str = "logit_normal"
    timestep_mean: float = 0.0
    timestep_std: float = 1.0
    timestep_shift: float = 1.0
    caption_dropout: float = 0.0
    seed: int = 0
    save_every: int = 0  # 0: only the final checkpoint (when output_dir is set)
    output_dir: str | None = None
    ema_decay: float = 0.0  # weight average of the adapter (core.ema): 0 off, else the per-example decay (e.g. 0.98)

    def __post_init__(self) -> None:
        # YAML reads 1e-4 (no dot) as text: numbers given as text are converted, anything else is refused here
        for k in FLOAT_SETTINGS:
            setattr(self, k, _number(k, getattr(self, k)))
        for k in WHOLE_SETTINGS:
            setattr(self, k, _whole(k, getattr(self, k)))
        if self.timestep_mode not in MODES:
            raise ValueError(f"timestep_mode must be one of {MODES}, not {self.timestep_mode!r}")
        if self.lr_scheduler not in SCHEDULERS:
            raise ValueError(f"lr_scheduler must be one of {SCHEDULERS}, not {self.lr_scheduler!r}")
        if self.steps < 0 or self.batch_size < 1 or self.grad_accum < 1:
            raise ValueError("steps must be >= 0; batch_size and grad_accum must be >= 1")
        if self.seed < 0:
            raise ValueError("seed must be 0 or above (there is no -1 for random)")
        if self.lr < 0:
            raise ValueError("lr must not be negative")
        if self.timestep_shift <= 0:
            raise ValueError("timestep_shift must be above 0")
        if not 0.0 <= self.caption_dropout <= 1.0:
            raise ValueError("caption_dropout must be within [0, 1]")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must be from 0 (off) to below 1, e.g. 0.98")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopConfig":
        """The settings of a config's `train` section. A number left blank (`save_every:`) means its default."""
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown loop settings: {', '.join(unknown)}")
        blank = {k for k in FLOAT_SETTINGS + WHOLE_SETTINGS
                 if k in data and (data[k] is None or (isinstance(data[k], str) and not data[k].strip()))}
        return cls(**{k: v for k, v in data.items() if k not in blank})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LoopConfig":
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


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


# ---------------------------------------------------------------- full fine-tune (M10, common/finetune.py)
FINETUNE_OPTIMIZERS = ("adafactor", "adamw")
DELTA_FILE = "finetune-delta.safetensors"  # fine-tune mode: the deltas, replaced at each save (as RulZ AI Trainer's)
FINETUNE_DEFAULT_LR = 1e-5  # RulZ AI Trainer's measured fine-tune rate on Krea 2; unmeasured for music
FINETUNE_MIN_WINDOW_STEPS = 25
# loop settings a fine-tune run starts from (merged under the user's own, instead of the LoRA defaults)
FINETUNE_LOOP_DEFAULTS: dict[str, Any] = {"lr": FINETUNE_DEFAULT_LR}


def no_resume(resume_from: Any) -> bool:
    """True when a fine-tune's `resume_from` names no checkpoint: None or a blank text. FinetuneConfig.check_run and
    the loop's fine-tune path read it the same way."""
    return resume_from is None or (isinstance(resume_from, str) and not resume_from.strip())


@dataclass
class FinetuneConfig:
    """The run's `finetune` section: a full fine-tune of the selected Linear weights by rotating windows.

    window_gb 0 sizes the window automatically (the GPU memory free after loading, less reserve_gb or the family's
    measured reserve); window_steps is how many optimizer steps a window trains before the next one comes up (only
    with two or more windows); extract_ranks are the LoRA ranks extracted at each save; resume is a delta file to
    continue from (not an exact resume: fresh optimizer and schedule); anchor pulls the weights toward the original
    model after each step (w -= lr x anchor x (w - original)). The optimizer is Adafactor (or AdamW) with zero weight
    decay: see optimizer_settings."""
    enabled: bool = False
    window_gb: float = 0.0  # 0: automatic
    reserve_gb: float = 0.0  # 0: the family's measured reserve
    window_steps: int = 100
    extract_ranks: list[int] = dataclasses.field(default_factory=lambda: [64])
    save_delta: bool = True
    resume: str = ""
    anchor: float = 0.01
    optimizer: str = "adafactor"

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool) or not isinstance(self.save_delta, bool):
            raise ValueError("finetune.enabled and finetune.save_delta must be true or false")
        for k in ("window_gb", "reserve_gb", "anchor"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"finetune.{k} must be a finite number >= 0, not {v!r}")
            setattr(self, k, float(v))
        if isinstance(self.window_steps, bool) or not isinstance(self.window_steps, int) \
                or self.window_steps < FINETUNE_MIN_WINDOW_STEPS:
            raise ValueError(f"finetune.window_steps must be a whole number >= {FINETUNE_MIN_WINDOW_STEPS}, "
                             f"not {self.window_steps!r}")
        ranks = self.extract_ranks
        if isinstance(ranks, int) and not isinstance(ranks, bool):
            ranks = [ranks]
        if (not isinstance(ranks, (list, tuple)) or not ranks
                or any(isinstance(r, bool) or not isinstance(r, int) or r < 1 for r in ranks)
                or len(set(ranks)) != len(ranks)):
            raise ValueError(f"finetune.extract_ranks must be distinct whole numbers >= 1, not {self.extract_ranks!r}")
        self.extract_ranks = [int(r) for r in ranks]
        if not isinstance(self.resume, str):
            raise ValueError("finetune.resume must be a path (text)")
        self.resume = self.resume.strip()
        if self.optimizer not in FINETUNE_OPTIMIZERS:
            raise ValueError(f"finetune.optimizer must be one of {FINETUNE_OPTIMIZERS}, not {self.optimizer!r}")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "FinetuneConfig":
        data = dict(data or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown finetune settings: {', '.join(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def optimizer_settings(self) -> dict[str, Any]:
        """What the fine-tune's optimizer must be: the name and its keyword arguments besides params and lr. Weight
        decay is always 0 (it would pull the model's own weights toward zero; `anchor` pulls toward the original).
        Adafactor is transformers' with a fixed external learning rate (no relative step, no parameter scaling), as
        RulZ AI Trainer's; not torch.optim.Adafactor, which scales each step by the weight's RMS."""
        if self.optimizer == "adafactor":
            return {"name": "adafactor", "weight_decay": 0.0, "scale_parameter": False, "relative_step": False,
                    "warmup_init": False}
        return {"name": "adamw", "weight_decay": 0.0}

    def check_run(self, *, resume_from: Any = None) -> None:
        """Refuses what a fine-tune cannot do with these settings: an ordinary resume_from checkpoint (None or a
        blank text is none, as for the loop: see no_resume)."""
        if self.enabled and not no_resume(resume_from):
            raise ValueError("resume_from cannot continue a fine-tune (its checkpoints hold adapter weights); use "
                             "finetune.resume with a saved delta file instead")
