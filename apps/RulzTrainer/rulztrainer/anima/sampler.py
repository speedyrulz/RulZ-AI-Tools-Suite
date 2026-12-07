"""Flow-matching Euler sampler for Anima, as ComfyUI and sd-scripts (anima_train_utils.do_sample) run it: shift 3
(ModelSamplingAuraFlow), s = linspace(1, 0, steps + 1), sigma = shift * s / (1 + (shift - 1) * s), the model reading
sigma and predicting the velocity (noise - x0), so one Euler step is latents + (sigma_next - sigma) * velocity.

Anima Base samples 30 steps at CFG 4.5 against a negative prompt (the model card: 30-50 steps, CFG 4-5); the distilled
Turbo checkpoint 10 steps without guidance. Guidance follows the trainer's convention for every family, uncond + cfg *
(cond - uncond), cfg 1 = off; a distilled model samples without it whatever `cfg` says.

The noise is drawn on the CPU from the seed as [1, 16, 1, H/8, W/8] (Fizgig's initial_noise: the same seed gives the
same start) and patchified into the trainer's layout, where the whole loop runs."""
from __future__ import annotations

import torch

from .model import patchify

SHIFT = 3.0


def anima_sigmas(steps: int, shift: float = SHIFT) -> torch.Tensor:
    """The static-shift schedule, ending in 0 (steps + 1 values)."""
    t = torch.linspace(1.0, 0.0, max(1, int(steps)) + 1, dtype=torch.float64)
    return (shift * t / (1.0 + (shift - 1.0) * t)).float()


def model_shift(model) -> float:
    return float(getattr(model, "anima_shift", SHIFT))


def initial_noise(seed: int, width: int, height: int) -> torch.Tensor:
    """The seed's starting noise in the trainer's layout [1, 64, H/16, W/16] (fp32)."""
    gen = torch.Generator("cpu").manual_seed(int(seed))
    noise = torch.randn((1, 16, 1, height // 8, width // 8), generator=gen, dtype=torch.float32)
    return patchify(noise[:, :, 0])


def _empty_context(model, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The context of a dropped caption (no Qwen signal, T5 </s> only: Fizgig's fallback), made with the model's own
    adapter, for a guided sample whose negative was not given."""
    dtype = next(model.llm_adapter.parameters()).dtype
    src = torch.zeros(1, 1, model.config["adapter_source_dim"], device=device, dtype=dtype)
    ctx = model.adapter_context(src, None, torch.ones(1, 1, dtype=torch.long, device=device))
    return ctx, torch.ones(1, ctx.shape[1], dtype=torch.bool, device=device)


@torch.no_grad()
def sample(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, steps=30, cfg=4.5, shift=None,
           seed=0, skip_layer=-1, device="cuda", progress=None, sigmas=None, **kw) -> torch.Tensor:
    """Returns normalized, patchified latents [1, 64, H/16, W/16] (fp32), the trainer's layout. `shift` and `skip_layer`
    are accepted for the shared sampler signature and ignored (the trainer's sample_shift is another family's default;
    the shift is the model's, model.anima_shift, 3). `sigmas`: a full schedule (steps + 1 values ending in 0, or `steps`
    values with the 0 appended) in place of the static-shift one. Other keyword arguments (clip and edit options of
    other families) are ignored."""
    latents = initial_noise(seed, width, height).to(device)
    if sigmas is not None:
        sig = torch.as_tensor([float(s) for s in sigmas], dtype=torch.float32)
        if sig.numel() == int(steps):
            sig = torch.cat([sig, torch.zeros(1)])
        sig = sig.to(device)
    else:
        sig = anima_sigmas(steps, model_shift(model)).to(device)
    guided = cfg != 1.0 and not getattr(model, "is_distilled", False)
    pos_embeds, pos_mask = pos_embeds.to(device), pos_mask.to(device)
    if guided:
        if neg_embeds is None:
            neg_embeds, neg_mask = _empty_context(model, device)
        else:
            neg_embeds, neg_mask = neg_embeds.to(device), neg_mask.to(device)
    n = len(sig) - 1
    for i in range(n):
        sigma, sigma_next = sig[i], sig[i + 1]
        t = sigma * 1000.0
        x = latents.to(torch.bfloat16)
        pred = model(x, t, pos_embeds, pos_mask).float()
        if guided:
            uncond = model(x, t, neg_embeds, neg_mask).float()
            pred = uncond + cfg * (pred - uncond)
        latents = latents + (sigma_next - sigma) * pred
        if progress:
            progress(i + 1, n)
    return latents
