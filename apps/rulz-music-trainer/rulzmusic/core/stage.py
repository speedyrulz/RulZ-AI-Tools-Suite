"""Family and Stage: the interface a model family implements; the loop owns everything else."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .window import Window


@dataclass(frozen=True)
class CacheField:
    """One cached value: its name, whether it is cut with the time window, and the fingerprint of
    the weights that produced it (a changed producer invalidates the cache)."""

    name: str
    time_aligned: bool
    producer: str


class Stage(ABC):
    """One trainable part of a family. `objective` is "flow" or "tokens"."""

    objective: str = "flow"
    frame_rate: float = 1.0
    crop_multiple: int = 1
    max_seconds: float = 30.0
    adapter_roots: dict[str, Any] = {}  # root name -> export prefix, target groups, defaults, ...

    @property
    def max_frames(self) -> int:
        return max(1, int(self.max_seconds * self.frame_rate))

    @abstractmethod
    def cache_fields(self) -> list[CacheField]: ...

    @abstractmethod
    def build_cache(self, item: Any) -> Any: ...

    @abstractmethod
    def load_trainable(self, cfg: Any) -> dict[str, torch.nn.Module]:
        """Root modules with adapters applied; the loop trains every parameter with requires_grad."""

    @abstractmethod
    def make_example(self, cached: Any, window: Window, rng: np.random.Generator, drop_cond: bool) -> Any:
        """Crop one cached item to `window`; with drop_cond use the stage's null conditioning."""

    @abstractmethod
    def collate(self, examples: list[Any]) -> dict[str, Any]:
        """Batch dict. Flow needs "latents" [B, T, C] and "frame_mask" [B, T] (bool)."""

    def song_length(self, cached: Any) -> int:
        """Length of a cached item in frames (default: its "song_length" entry)."""
        return int(cached["song_length"])

    def window_policy(self) -> str:
        return "random"

    # flow stages
    def predict(self, nets: dict[str, torch.nn.Module], batch: dict[str, Any], x_t: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("predict is for flow stages")

    def reference_timesteps(self, n: int, gen: torch.Generator) -> torch.Tensor:
        raise NotImplementedError("this stage has no reference timestep distribution")

    # token stages
    def logits_and_targets(self, nets: dict[str, torch.nn.Module], batch: dict[str, Any]
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(logits, targets, mask); the mask [B, T] marks the positions that count."""
        raise NotImplementedError("logits_and_targets is for token stages")

    def probe(self, nets: dict[str, torch.nn.Module], spec: Any) -> Any:
        raise NotImplementedError

    def export(self, adapters: dict[str, torch.Tensor], fmt: str) -> Any:
        raise NotImplementedError

    # full fine-tune (M10): a family that supports it overrides all four; the defaults say it does not
    def _no_finetune(self):
        from ..common.finetune import FineTuneError

        name = getattr(self, "family_name", None) or type(self).__name__
        return FineTuneError(f"{name} has no full fine-tune")

    def finetune_supported(self) -> bool:
        """Whether this stage can be fully fine-tuned (finetune_targets, finetune_reserve_bytes, finetune_export)."""
        return False

    def finetune_targets(self, nets: dict[str, torch.nn.Module]):
        """(roots, ordered root-qualified slots, DeltaIdentity) of the bare target Linear layers of the loaded, frozen
        model (load_trainable ran in fine-tune mode: no adapters)."""
        raise self._no_finetune()

    def finetune_reserve_bytes(self, cfg: Any) -> int:
        """VRAM a fine-tune needs besides the trained window and the resident trunk (activations of the longest clip,
        renders during training, a safety margin); always > 0."""
        raise self._no_finetune()

    def finetune_export(self, factors: dict, out_dir: Any, name: str, *, step: int, final: bool, partial: bool,
                        meta: dict) -> list:
        """Write one LoRA per rank through the family's own export path; returns the paths written. Works from a delta
        file alone (no model loaded)."""
        raise self._no_finetune()


class Family(ABC):
    """One model family (ACE-Step 1.5, Stable Audio 3, ...)."""

    name: str = ""
    label: str = ""
    license_note: str = ""
    gated: bool = False
    variants: tuple[str, ...] = ()
    codec: Any = None  # encode(wave) / decode(latents or tokens), sample_rate, channels
    stages: dict[str, Stage] = {}

    @abstractmethod
    def resolve(self, cfg: Any) -> Any:
        """Model files for the chosen variant."""
