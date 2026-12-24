"""Conditional Embedding Perturbation (cep_gamma): a little uniform noise on the text features of every training batch.

The idea is from "Slight Corruption in Pre-training Data Makes Better Diffusion Models" (NeurIPS 2024): a model that
never sees exactly the same caption features twice memorises its picture / caption pairs less. The strength follows
OneTrainer's version (Nerogar/OneTrainer PR 1235): the noise's standard deviation is gamma percent of each token's own
RMS, so one value means the same for every text encoder. It is off by default (cep_gamma 0).

Only the training forward reads the noisy features. The cache on disk, samples, probes, region sweeps and LoRA
Isolation's trigger-free pass keep the clean ones. The noise has a generator of its own, so the run's timesteps and
latent noise are the same at any gamma, and a resumed or retried step draws the same noise.
"""
from __future__ import annotations

import math

import torch

GAMMA_MAX = 15.0


def draw_seed(seed: int, step: int, batch: int) -> int:
    """The generator seed of one batch: the same for a resume, another for every step and batch."""
    return (int(seed) * 1_000_003 + int(step) * 8_191 + int(batch) * 131 + 0xCE9) % (2 ** 63)


def perturb(embeds: torch.Tensor, gamma: float, gen: torch.Generator, parts=None) -> torch.Tensor:
    """`embeds` [..., S, D] with uniform noise of standard deviation gamma % of each token's RMS, as a new tensor of
    the same dtype. Exact zeros stay zero and do not count in the RMS: they are padding (a shorter caption's rows, the
    tail of SDXL's pooled row), not features. `parts`: widths the last dimension splits into, each with an RMS of its
    own (LTX: the video's and the audio's features)."""
    x = embeds.float()
    out = []
    for part in x.split(list(parts), dim=-1) if parts and sum(parts) == x.shape[-1] else (x,):
        real = part != 0
        rms = (part.square().sum(-1, keepdim=True) / real.sum(-1, keepdim=True).clamp_min(1)).sqrt()
        noise = torch.rand(part.shape, generator=gen, device=part.device) * 2.0 - 1.0  # (std 1 / sqrt(3))
        out.append(part + noise * real * rms * (math.sqrt(3.0) * float(gamma) / 100.0))
    return torch.cat(out, dim=-1).to(embeds.dtype)
