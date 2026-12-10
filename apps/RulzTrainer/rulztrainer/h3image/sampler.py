"""Euler flow-matching sampler for MiniMax-H3-Image, matching diffusers' MiniMaxH3ImageDenoiseStep: the checkpoint's
own 6 sigmas (1, 0.968, 0.888, 0.75, 0.533, 0.232, 0), each step through the output head distilled for it, no
guidance. The update is the released scheduler's velocity form, x_next = x + (sigma_next - sigma) * v, on the
noise-ward velocity the port returns.

Other step counts read the grid piecewise-linearly in its index, as ComfyUI's MiniMaxH3ImageModelSampling does (its
stock schedulers land on the grid at 6 steps), and each step takes the step-size-weighted mean of the heads it spans
(the port's `sigma_next`, ComfyUI's _pdd_head). The model is distilled for the 6.

A CFG above 1 applies the trainer's convention uncond + cfg * (cond - uncond), for experiments only: the checkpoint is
guidance-distilled and the released pipeline has no negative prompt.

sampler="lcm" (sample_sampler, an option; a community report that it renders "less crusty", not measured here) swaps the
Euler update for an LCM-style one: each step takes the clean estimate x0 = x - sigma * v and, unless it is the last,
puts it back at the next level with fresh noise, x_next = (1 - sigma_next) * x0 + sigma_next * s * eps, where s (the
noise strength) goes in a straight line from lcm_noise on the first noisy step to lcm_noise_end on the last one."""
from __future__ import annotations

import torch

from .. import int8_attention
from ..h3.model import H3_IMAGE_PDD_SIGMAS
from ..h3.speed_boost import boost_steps, grow, half_size, shrink


def h3image_sigmas(steps: int, grid=None) -> torch.Tensor:
    """`steps` + 1 sigmas ending in 0: the heads' grid itself at its own step count, else the grid interpolated at
    evenly spaced index positions."""
    grid = torch.tensor([float(s) for s in (grid or H3_IMAGE_PDD_SIGMAS)], dtype=torch.float32)
    n, steps = grid.numel() - 1, max(1, int(steps))
    if steps == n:
        return grid
    pos = torch.linspace(0.0, float(n), steps + 1, dtype=torch.float32)
    i = pos.floor().long().clamp(max=n - 1)
    return torch.lerp(grid[i], grid[i + 1], pos - i)


def uses_distilled_schedule(model) -> bool:
    return True


def lcm_strengths(n_noisy: int, first: float, last: float) -> list[float]:
    """The noise strength of each noisy step (a step whose next sigma is above 0): `first` on the first, `last` on the
    last, a straight line between; one noisy step takes `first`."""
    if n_noisy <= 1:
        return [float(first)] * max(0, n_noisy)
    return [float(first) + (float(last) - float(first)) * k / (n_noisy - 1) for k in range(n_noisy)]


@torch.no_grad()
def sample(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, steps=6, cfg=1.0, shift=None,
           seed=0, skip_layer=-1, device="cuda", progress=None, sigmas=None, boost=False, sampler="euler",
           lcm_noise=0.95, lcm_noise_end=0.90) -> torch.Tensor:
    """Returns normalized latents [1, 24, H/16, W/16] (fp32), the trainer's layout. `shift` (the trainer's
    sample_shift) and `skip_layer` are accepted for the shared signature and ignored. Width and height are rounded
    down to whole 32 px (each token covers 2 x 2 latent cells).

    boost (sample_speed_boost, h3/speed_boost.py): the first boost_steps(n) steps run on a half-width, half-height
    latent (the start noise shrunk), which is then grown to full size at that step's own noise level; off, nothing
    below changes.

    sampler / lcm_noise / lcm_noise_end (sample_sampler, sample_lcm_noise, sample_lcm_noise_end): see the module text;
    the fresh noise of the "lcm" step comes from a CPU generator seeded from `seed` (its own offset), made inside
    `denoise`, so a re-run (the int8 fallback) repeats it. "euler" (the default) is the update below, unchanged."""
    if sampler not in ("euler", "lcm"):
        raise ValueError(f"sampler must be euler or lcm, got {sampler!r}")
    lcm = sampler == "lcm"
    gen = torch.Generator("cpu").manual_seed(seed)
    h, w = max(2, height // 32 * 2), max(2, width // 32 * 2)
    latents = torch.randn((1, model.latent_channels, h, w), generator=gen).to(device)
    if sigmas is None:
        sigmas = h3image_sigmas(steps, getattr(model, "pdd_sigmas", None))
    sigmas = torch.as_tensor(sigmas, dtype=torch.float32)
    heads = getattr(model, "pdd_steps", 1) > 1
    pos_embeds, pos_mask = pos_embeds.to(device), pos_mask.to(device)
    if neg_embeds is not None:
        neg_embeds, neg_mask = neg_embeds.to(device), neg_mask.to(device)
    n = len(sigmas) - 1
    small = boost_steps(n) if boost else 0
    strengths = lcm_strengths(sum(1 for x in sigmas[1:].tolist() if x > 0.0), lcm_noise, lcm_noise_end) if lcm else []
    if small:
        small_hw = half_size(h, w)

    def denoise(latents):
        if small:  # the grow's noise comes from a generator made here, so a re-run (int8 fallback) repeats it
            grow_gen = torch.Generator("cpu").manual_seed(int(seed) + 7)
            latents = shrink(latents, *small_hw)
        if lcm:  # (the LCM step's fresh noise: its own generator, so Euler and the grow noise are untouched)
            lcm_gen, noisy = torch.Generator("cpu").manual_seed(int(seed) + 13), 0
        for i in range(n):
            sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
            if i == small and small:  # to full size: the grown latent sits at the raised level k * sigma
                latents, sigma = grow(latents, h, w, sigma, grow_gen)
            step = {"sigma_next": sigma_next} if heads else {}
            t = sigma * 1000.0
            x = latents.to(torch.bfloat16)
            pred = model(x, t, pos_embeds, pos_mask, **step)
            if cfg != 1.0 and neg_embeds is not None:
                un = model(x, t, neg_embeds, neg_mask, **step)
                pred = un + cfg * (pred - un)
            if lcm:
                x0 = latents - sigma * pred.float()
                if sigma_next > 0.0:
                    eps = torch.randn(tuple(x0.shape), generator=lcm_gen).to(x0.device)
                    latents = (1.0 - sigma_next) * x0 + sigma_next * strengths[noisy] * eps
                    noisy += 1
                else:
                    latents = x0
            else:
                latents = latents + (sigma_next - sigma) * pred.float()
            if progress:
                progress(i + 1, n)
        return latents

    try:
        with int8_attention.sample_scope(model, device):  # sample_int8_attention (off: nothing changes)
            return denoise(latents)
    except Exception as e:  # noqa: BLE001
        if not int8_attention.drop_after_failure(e):  # a kernel failing inside a compiled block lands here
            raise
        return denoise(latents)  # the same start noise, normal attention
