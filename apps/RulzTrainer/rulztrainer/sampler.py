"""Flow-matching Euler sampler matching the MOSS-Image reference scheduler (shifted, grid-snapped).

Under the preview recipe (model.preview_recipe "fizgig", set by the trainer) it samples as Fizgig's MOSS-Image previews
do: ComfyUI's "simple" schedule in place of the snapped grid; without a turbo LoRA the second-order res_multistep step,
and the negative branch skips its layer only while sigma is at least that of the schedule's middle (ComfyUI's
SkipLayerGuidanceDiTSimple, end_percent 0.5); with one, plain Euler and no skip layer."""
from __future__ import annotations

import math

import torch

SLG_END = 0.5  # the share of the schedule the recipe's skip layer acts in


def simple_sigmas(steps: int, shift: float, total: int = 1000) -> torch.Tensor:
    """ComfyUI's "simple" scheduler on a shifted flow model: every (total / steps)-th of its `total` shifted sigmas
    from the top, then 0 (steps + 1 values, fp32)."""
    stride = total / steps
    times = ((total - int(i * stride)) / total for i in range(steps))
    return torch.tensor([shift * t / (1 + (shift - 1) * t) for t in times] + [0.0], dtype=torch.float32)


def multistep_coeffs(sigma: float, sigma_next: float, sigma_prev: float) -> tuple[float, float, float]:
    """(a, b1, b2) of the second-order step x_next = a x + b1 x0 + b2 x0_prev: the exponential integrator in
    lambda = -ln sigma, with x0 taken as the straight line through this step's estimate and the previous one
    (arXiv:2308.02157; ComfyUI's res_multistep without noise gives the same numbers)."""
    h, h_prev = math.log(sigma / sigma_next), math.log(sigma_prev / sigma)
    slope = (h + math.expm1(-h)) / h_prev
    return math.exp(-h), -math.expm1(-h) + slope, -slope


def moss_sigmas(steps: int, shift: float = 5.0, training_shift: float = 1.0, total: int = 1000) -> torch.Tensor:
    def grid(count, s):
        lower = s / (total + s - 1)
        values = torch.linspace(1, lower, count)
        return s * values / (1 + (s - 1) * values)

    sigmas = grid(steps, shift)
    training = grid(total, training_shift).flip(0)
    upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)
    sigmas = torch.unique_consecutive(training[nearest])
    return torch.cat([sigmas, torch.zeros(1)])


@torch.no_grad()
def sample(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, steps=20, cfg=3.0,
           shift=5.0, seed=0, skip_layer=22, device="cuda", progress=None, sigmas=None) -> torch.Tensor:
    """Returns normalized latents [1,128,H/16,W/16] (fp32). sigmas: a whole schedule (ending in 0) instead of
    moss_sigmas(steps, shift), or the recipe's simple_sigmas."""
    gen = torch.Generator("cpu").manual_seed(seed)
    latents = torch.randn((1, model.latent_channels, height // 16, width // 16), generator=gen).to(device)
    recipe = getattr(model, "preview_recipe", "") == "fizgig"
    turbo = recipe and getattr(model, "turbo_lora_attached", False)
    multistep = recipe and not turbo
    schedule = simple_sigmas if recipe else moss_sigmas
    sigmas = (schedule(steps, shift) if sigmas is None else torch.as_tensor(sigmas, dtype=torch.float32)).to(device)
    skip_down_to = shift * (1 - SLG_END) / (1 + (shift - 1) * (1 - SLG_END)) if multistep else 0.0
    pos_embeds, pos_mask = pos_embeds.to(device), pos_mask.to(device)
    if neg_embeds is not None:
        neg_embeds, neg_mask = neg_embeds.to(device), neg_mask.to(device)
    skip = [skip_layer] if skip_layer is not None and skip_layer >= 0 and not turbo else None
    n = len(sigmas) - 1
    previous = None  # res_multistep's last estimate of the clean latents
    for i in range(n):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        t = sigma * 1000.0
        x = latents.to(torch.bfloat16)
        pred = model(x, t, pos_embeds, pos_mask).float()
        if cfg != 1.0 and neg_embeds is not None:
            skipped = skip if float(sigma) >= skip_down_to else None
            uncond = model(x, t, neg_embeds, neg_mask, skip_layers=skipped).float()
            pred = uncond + cfg * (pred - uncond)
        denoised = latents - sigma * pred
        if multistep and previous is not None and float(sigma_next) > 0:
            a, b1, b2 = multistep_coeffs(float(sigma), float(sigma_next), float(sigmas[i - 1]))
            latents = a * latents + b1 * denoised + b2 * previous
        else:  # Euler (every step of this trainer's own; res_multistep's first and last)
            latents = latents + (sigma_next - sigma) * pred
        previous = denoised
        if progress:
            progress(i + 1, n)
    return latents
