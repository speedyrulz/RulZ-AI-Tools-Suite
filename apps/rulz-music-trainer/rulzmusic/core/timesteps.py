"""Timestep sampling for flow stages. Every draw comes from the caller's torch.Generator."""
from __future__ import annotations

from typing import Callable

import torch

MODES = ("reference", "logit_normal", "uniform")
EPS = 1e-4  # keeps t strictly inside (0, 1) so x_t is never pure data or pure noise


def apply_shift(s: torch.Tensor, shift: float) -> torch.Tensor:
    """s' = shift * s / (1 + (shift - 1) * s); shift 1 is the identity, larger moves t toward noise."""
    return shift * s / (1 + (shift - 1) * s)


def sample_timesteps(n: int, gen: torch.Generator, mode: str = "logit_normal", *, mean: float = 0.0,
                     std: float = 1.0, shift: float = 1.0,
                     reference: Callable[[int, torch.Generator], torch.Tensor] | None = None) -> torch.Tensor:
    """Draw `n` timesteps in (0, 1) as float32 [n].

    "reference" calls `reference(n, gen)` (a stage's `reference_timesteps`); "logit_normal" is
    sigmoid(mean + std * N(0, 1)); "uniform" is U(0, 1). `shift` is applied after the draw.
    """
    if mode == "reference":
        if reference is None:
            raise ValueError("mode 'reference' needs the stage's reference_timesteps")
        t = reference(n, gen).float()
    elif mode == "logit_normal":
        t = torch.sigmoid(mean + std * torch.randn(n, generator=gen, dtype=torch.float32))
    elif mode == "uniform":
        t = torch.rand(n, generator=gen, dtype=torch.float32)
    else:
        raise ValueError(f"unknown timestep mode {mode!r}; use one of {MODES}")
    t = t.clamp(EPS, 1 - EPS)
    if shift != 1.0:
        t = apply_shift(t, shift).clamp(EPS, 1 - EPS)
    return t
