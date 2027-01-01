"""Euler and LCM samplers for SDXL on the flow facade (model.SdxlUNet).

The schedule is diffusers' "trailing" timestep spacing (999 down, `steps` of them, as the SDXL pipelines' default
Euler / DDIM configurations space them for SDXL, and DMD2's own 4-step 999/749/499/249), mapped to the flow noise
levels s(t) = b / (a + b), ending in 0. Euler in flow space over these levels is DDIM (eta 0): each step lands exactly
on (1-s') x0 + s' eps for the model's x0 / eps prediction. LCM (what DMD2's LoRA is distilled for) jumps to the
predicted x0 each step and re-noises it to the next level with fresh noise, (1-s') x0 + s' noise (the last step keeps
x0). `sampler` picks one: None = "lcm" while a turbo LoRA is attached to the model (model.turbo_lora_attached, set by
the trainer), "euler" otherwise (under the Fizgig preview recipe DPM++ 2M SDE Karras takes euler's place, except on a
zero-terminal-SNR model: default_sampler). The start is the VP pure noise in flow units, noise * init_noise_scale(s_max).
Guidance follows the trainer's convention, uncond + cfg * (cond - uncond), applied to the velocity (equal to guiding
epsilon: the two weights sum to 1); cfg 1 or no negative = off."""
from __future__ import annotations

import torch

from .model import (BETA_END, BETA_START, NUM_TRAIN_TIMESTEPS, alphas_cumprod, init_noise_scale, patchify,
                    sigma_of_timestep, unpatchify)

DPMPP = "dpmpp_2m_sde_karras"


def trailing_timesteps(steps: int) -> torch.Tensor:
    """diffusers' timestep_spacing="trailing": round(arange(1000, 0, -1000/steps)) - 1, from 999 down."""
    ratio = NUM_TRAIN_TIMESTEPS / steps
    t = torch.arange(NUM_TRAIN_TIMESTEPS, 0, -ratio, dtype=torch.float64).round().long() - 1
    return t[:steps]


def sdxl_sigmas(steps: int, prediction_type: str = "epsilon", zero_terminal_snr: bool = False) -> torch.Tensor:
    """The noise levels of `steps` trailing-spaced timesteps with the final 0 appended (steps + 1 values, fp32)."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    s = sigma_of_timestep(trailing_timesteps(steps), zero_terminal_snr)
    return torch.cat([s.float(), torch.zeros(1)])


def _no_skip(skip_layer) -> bool:
    return skip_layer is None or skip_layer == "" or (isinstance(skip_layer, (int, float)) and skip_layer < 0) \
        or (isinstance(skip_layer, (list, tuple, set)) and not skip_layer)


def default_sampler(model) -> str:
    """The sampler of sampler=None: "lcm" with a turbo LoRA attached, else DPM++ 2M SDE Karras under the preview recipe
    (model.preview_recipe), else "euler". A zero-terminal-SNR model takes "euler" under the recipe too: _dpmpp's
    scheduler does not build that schedule, while the model is told the noise levels of it."""
    if getattr(model, "turbo_lora_attached", False):
        return "lcm"
    if getattr(model, "preview_recipe", "") == "fizgig" and not getattr(model, "zero_terminal_snr", False):
        return DPMPP
    return "euler"


def _dpmpp(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, steps, cfg, seed, device, progress):
    """DPM++ 2M SDE Karras as Fizgig renders SDXL: diffusers' own scheduler on the VP latents [1, 4, H/8, W/8], its
    noise from seed + 1. The facade takes flow latents, so each step converts: with a, b of the integer timestep t the
    scheduler names, x_flow = x / (a + b) at s = b / (a + b) is the VP input x, and the UNet's eps = (x + a v) / (a + b)
    for the flow velocity v (a v model's own output: a eps - b x0, with x0 = eps - v)."""
    from diffusers import DPMSolverMultistepScheduler

    vpred = getattr(model, "prediction_type", "epsilon") == "v_prediction"
    sch = DPMSolverMultistepScheduler(beta_start=BETA_START, beta_end=BETA_END, beta_schedule="scaled_linear",
                                      num_train_timesteps=NUM_TRAIN_TIMESTEPS, algorithm_type="sde-dpmsolver++",
                                      solver_order=2, use_karras_sigmas=True,
                                      prediction_type="v_prediction" if vpred else "epsilon")
    sch.set_timesteps(int(steps), device=device)
    zsnr = getattr(model, "zero_terminal_snr", False)
    table = alphas_cumprod(zsnr)
    gen = torch.Generator("cpu").manual_seed(int(seed) + 1)  # the SDE sampler's noise
    start = torch.Generator("cpu").manual_seed(seed)
    x = torch.randn((1, model.latent_channels // 4, height // 16 * 2, width // 16 * 2), generator=start).to(device)
    x = x * sch.init_noise_sigma
    for i, step in enumerate(sch.timesteps):
        alpha = float(table[int(step)])
        a, b = alpha**0.5, (1.0 - alpha) ** 0.5
        t1000 = sigma_of_timestep(int(step), zsnr).to(device) * 1000.0
        x_flow = patchify(x / (a + b))
        v = model(x_flow, t1000, pos_embeds, pos_mask).float()
        if cfg != 1.0 and neg_embeds is not None:
            uncond = model(x_flow, t1000, neg_embeds, neg_mask).float()
            v = uncond + cfg * (v - uncond)
        v = unpatchify(v)
        eps = (x + a * v) / (a + b)
        out = a * eps - b * (eps - v) if vpred else eps
        x = sch.step(out, step, x, generator=gen, return_dict=False)[0]
        if progress:
            progress(i + 1, len(sch.timesteps))
    return patchify(x)


@torch.no_grad()
def sample(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, steps=30, cfg=6.0, shift=None,
           seed=0, skip_layer=-1, device="cuda", progress=None, sampler=None) -> torch.Tensor:
    """Returns normalized, patchified latents [1, 16, H/16, W/16] (fp32), the trainer's layout. `shift` is accepted
    for the shared sampler signature and ignored; a skip_layer request raises (SDXL has no skip-layer guidance).
    sampler: "euler", "lcm", "dpmpp_2m_sde_karras", or None (default_sampler: lcm with a turbo LoRA attached; without
    one, euler, or DPM++ 2M SDE Karras under the preview recipe on a model without zero terminal SNR)."""
    if not _no_skip(skip_layer):
        raise ValueError("SDXL does not support skip-layer guidance: set the skip layer to -1")
    if sampler is None or sampler == "":
        sampler = default_sampler(model)
    if sampler not in ("euler", "lcm", DPMPP):
        raise ValueError(f"SDXL sampler must be euler or lcm (or {DPMPP}), got {sampler!r}")
    if sampler == DPMPP:
        return _dpmpp(model, pos_embeds.to(device), None if pos_mask is None else pos_mask.to(device),
                      None if neg_embeds is None else neg_embeds.to(device),
                      None if neg_mask is None else neg_mask.to(device), width=width, height=height, steps=steps,
                      cfg=cfg, seed=seed, device=device, progress=progress)
    gen = torch.Generator("cpu").manual_seed(seed)
    h, w = height // 16, width // 16
    noise = torch.randn((1, model.latent_channels, h, w), generator=gen).to(device)
    sigmas = sdxl_sigmas(steps, getattr(model, "prediction_type", "epsilon"),
                         getattr(model, "zero_terminal_snr", False)).to(device)
    latents = noise * init_noise_scale(float(sigmas[0]))
    pos_embeds, pos_mask = pos_embeds.to(device), pos_mask.to(device) if pos_mask is not None else None
    if neg_embeds is not None:
        neg_embeds = neg_embeds.to(device)
        neg_mask = neg_mask.to(device) if neg_mask is not None else None
    n = len(sigmas) - 1
    for i in range(n):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        t = sigma * 1000.0
        x = latents.to(torch.bfloat16)
        pred = model(x, t, pos_embeds, pos_mask).float()
        if cfg != 1.0 and neg_embeds is not None:
            uncond = model(x, t, neg_embeds, neg_mask).float()
            pred = uncond + cfg * (pred - uncond)
        if sampler == "lcm":
            x0 = latents - sigma * pred  # latents = (1-s) x0 + s eps, pred = eps - x0
            if float(sigma_next) > 0:
                fresh = torch.randn(noise.shape, generator=gen).to(device)
                latents = (1 - sigma_next) * x0 + sigma_next * fresh
            else:
                latents = x0
        else:
            latents = latents + (sigma_next - sigma) * pred
        if progress:
            progress(i + 1, n)
    return latents
