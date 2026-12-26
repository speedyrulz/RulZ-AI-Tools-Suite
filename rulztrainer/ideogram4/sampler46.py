"""Ideogram 4.6's sampler, as Ideogram's own pipeline runs it (pipeline_ideogram4_6.py, scheduler.py, Apache-2.0):
CFG-free Euler steps over a logit-normal schedule with a resolution-aware mean, one transformer pass per step.

Schedule: model time (0 noise, 1 clean) at u = linspace(0, 1, N + 1) is t(u) = 1 - expit(mean + std * ndtri(u)) clamped
to the logSNR range [-15, 18], mean = mu + alpha * ln(H * W / 512^2), in float64 and then float32 (LogitNormalSchedule),
with Ideogram's V4_6_TURBO_12 numbers for every step count: mu 1.25, std 2.25, alpha 0.25 (Ideogram 4 used 0.5 and the
resolution factor 0.5). The loop runs from u = 1 (model time 0.00012) down to u = 0 (0.99945) and every step is
z += (t_next - t) * v with the model's v = clean - noise. In this trainer's convention sigma = 1 - t and the model's
output is noise - clean, so the update is z += (sigma_next - sigma) * pred, with the same numbers. The last step does
NOT go to sigma 0: Ideogram's scheduler stops at sigma 0.00055 (Ideogram 4's sampler here, diffusers' and ComfyUI's force
0; the difference is far below one 8-bit level).

Guidance: the released model samples without it (the trainer's cfg 1). A LoRA trained with caption dropout may use
cfg above 1 (Ideogram suggests 3 with 48 steps): the second pass is the empty prompt (the neg embeds the trainer
passes, encoded through the chat template like any prompt) with no reference pictures, v = uncond + cfg * (cond -
uncond). No polish steps, no turbo schedule.
"""
from __future__ import annotations

import math

import torch

from .sampler import BASE_PIXELS, LOGSNR_MAX, LOGSNR_MIN

STEPS, MU, STD, ALPHA = 12, 1.25, 2.25, 0.25  # V4_6_TURBO_12 (ideogram4.sampler_configs), the pipeline's defaults


TRAIN_MU, TRAIN_STD, TRAIN_ALPHA = 1.0, 1.0, 0.5  # the noise levels of training (not sampling's): see train_mean


def train_mean(height: int, width: int) -> float:
    """The logit mean of training's noise levels: sigma = sigmoid(N(mean, TRAIN_STD)), mean = 1.0 + 0.5 ln(H * W / 512^2),
    diffusers' official 4.6 trainer (train.py _resolution_aware_mu, alpha 0.5) with Ideogram's recipe values (mean 1,
    std 1; the script's own argparse defaults are 0 and 1.5)."""
    return TRAIN_MU + TRAIN_ALPHA * math.log((height * width) / BASE_PIXELS)


def resolution_mean(height: int, width: int, mu: float = MU, alpha: float = ALPHA) -> float:
    """The schedule's logit mean for an image: mu + alpha * ln(pixels / 512^2) (get_schedule_for_resolution)."""
    return mu + alpha * math.log((height * width) / BASE_PIXELS)


def model_times(steps: int, height: int, width: int, mu: float = MU, std: float = STD,
                alpha: float = ALPHA) -> torch.Tensor:
    """Model time at every step edge u = k / steps, k = 0..steps, float32, exactly as Ideogram's LogitNormalSchedule
    on make_step_intervals (the edges are float32 there, so they are here)."""
    u = torch.linspace(0.0, 1.0, max(1, int(steps)) + 1, dtype=torch.float32).to(torch.float64)
    t = 1.0 - torch.special.expit(resolution_mean(height, width, mu, alpha) + std * torch.special.ndtri(u))
    t_min = 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MAX))
    t_max = 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MIN))
    return t.clamp(t_min, t_max).to(torch.float32)


def sigmas_f64(steps: int, height: int, width: int, mu: float = MU, std: float = STD, alpha: float = ALPHA) -> torch.Tensor:
    """sigma = 1 - model time in the order the loop runs (descending from 0.99988 to 0.00055, steps + 1 values), float64
    of the float32 times, so that sigma_next - sigma is exactly the pipeline's -(s - t)."""
    return (1.0 - model_times(steps, height, width, mu, std, alpha).to(torch.float64)).flip(0)


def ideogram46_sigmas(steps: int, height: int, width: int, mu: float = MU, std: float = STD,
                      alpha: float = ALPHA) -> torch.Tensor:
    """The schedule as the trainer's other samplers have it (float32, descending); unlike Ideogram 4's it ends at
    sigma 0.00055, not 0."""
    return sigmas_f64(steps, height, width, mu, std, alpha).to(torch.float32)


def sample_sigmas(model, steps: int, height: int, width: int) -> torch.Tensor:
    return ideogram46_sigmas(steps, height, width)


@torch.no_grad()
def sample(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, steps=STEPS, cfg=1.0, shift=None,
           seed=0, skip_layer=-1, device="cuda", progress=None, noise=None, sigmas=None) -> torch.Tensor:
    """Returns normalized latents [1, 128, H/16, W/16] (fp32), the trainer's layout. `shift` and `skip_layer` are accepted
    for the shared sampler signature and ignored. noise: the starting noise [1, C, H/16, W/16] (default: drawn from
    seed on the CPU, as the other samplers do). sigmas: a whole schedule instead of sigmas_f64(steps); it goes to the
    0 it ends in, which Ideogram's own does not."""
    h, w = height // 16, width // 16
    if noise is None:
        gen = torch.Generator("cpu").manual_seed(seed)
        latents = torch.randn((1, model.latent_channels, h, w), generator=gen).to(device)
    else:
        latents = noise.to(device, torch.float32).clone()
    sigmas = (sigmas_f64(steps, h * 16, w * 16) if sigmas is None
              else torch.as_tensor(sigmas, dtype=torch.float64))
    pos_embeds, pos_mask = pos_embeds.to(device), pos_mask.to(device)
    guided = float(cfg) > 1.0 and neg_embeds is not None
    if guided:
        neg_embeds, neg_mask = neg_embeds.to(device), neg_mask.to(device)
    n = len(sigmas) - 1
    for i in range(n):
        sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
        t = torch.full((1,), sigma, dtype=torch.float32, device=device) * 1000.0
        pred = model(latents, t, pos_embeds, pos_mask).float()
        if guided:
            uncond = model(latents, t, neg_embeds, neg_mask).float()
            pred = uncond + float(cfg) * (pred - uncond)
        latents = latents + (sigma_next - sigma) * pred
        if progress:
            progress(i + 1, n)
    return latents
