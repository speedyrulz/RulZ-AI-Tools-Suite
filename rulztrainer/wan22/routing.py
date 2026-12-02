"""Wan 2.2 A14B's expert routing, the one rule every caller uses (the pair's forward, the sampler's CFG choice, the
trainer's sigma ranges): a noise level goes to the high-noise expert when sigma >= boundary (diffusers:
t >= boundary_ratio * 1000), with a float tolerance of 1e-6 for a sigma that went through float32 (float32 0.9 is
0.89999998) and no rounding, so a continuous sampling sigma just under the boundary (0.89958 at 0.9) is low."""
from __future__ import annotations

import math

import torch

EPS = 1e-6
GRID = 1000  # the training grid: sigma = k / 1000


def expert_of_sigma(sigma, boundary: float) -> str:
    """"high" / "low" for a noise level in [0, 1]."""
    return "high" if float(sigma) >= float(boundary) - EPS else "low"


def expert_of_timestep(timestep, boundary: float) -> str:
    """The expert of a model call's timestep (sigma * 1000, a number or a tensor whose elements all route alike;
    a mixed batch raises ValueError)."""
    t = torch.as_tensor(timestep).detach().reshape(-1).to("cpu", torch.float64) / GRID
    high = t >= float(boundary) - EPS
    if bool(high.all()):
        return "high"
    if not bool(high.any()):
        return "low"
    raise ValueError(f"a batch's noise levels fall on both sides of the expert boundary ({float(boundary):g}): "
                     "every sample of a batch must go to one expert")


def boundary_step(boundary: float) -> int:
    """The first training grid step k (sigma k / 1000) that routes high: 875 at 0.875, 900 at 0.9."""
    k = max(0, math.floor((float(boundary) - EPS) * GRID) - 1)
    while expert_of_sigma(k / GRID, boundary) != "high":
        k += 1
    return k
