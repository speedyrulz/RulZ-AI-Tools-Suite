"""Settings of the training loop."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEDULERS = ("constant", "cosine", "linear")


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

    def __post_init__(self) -> None:
        if self.lr_scheduler not in SCHEDULERS:
            raise ValueError(f"lr_scheduler must be one of {SCHEDULERS}, not {self.lr_scheduler!r}")
        if self.steps < 0 or self.batch_size < 1 or self.grad_accum < 1:
            raise ValueError("steps must be >= 0; batch_size and grad_accum must be >= 1")
        if not 0.0 <= self.caption_dropout <= 1.0:
            raise ValueError("caption_dropout must be within [0, 1]")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown loop settings: {', '.join(unknown)}")
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LoopConfig":
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
