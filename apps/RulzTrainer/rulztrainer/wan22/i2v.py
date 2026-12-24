"""Wan 2.2 I2V-A14B conditioning: the first-frame latent and mask the image-to-video model reads next to its noisy
latents, built exactly as diffusers' WanImageToVideoPipeline.prepare_latents builds them (the parity reference).

The model input is cat([noisy latents (16), condition (20)], dim=1) = 36 channels, where the condition is
cat([mask (4), first-frame latent (16)], dim=1): the mask is 1 for the first pixel frame and 0 after it (the first frame
repeated 4x along time, then folded into 4 channels over the latent frames), the latent is the Wan 2.1 VAE's
posterior mode of the clip [first frame, zeros for frames 1..F-1], normalized with latents_mean / latents_std.
A picture trains as a one-frame clip with itself as the start picture (ai-toolkit), frames = 1."""
from __future__ import annotations

import contextlib

import torch

from ..familycommon import still_vae_cache_disabled

CONDITION_CHANNELS = 20  # 4 mask channels + 16 latent channels


@torch.no_grad()
def condition_latent(vae, first_frame: torch.Tensor, frames: int, height: int, width: int) -> torch.Tensor:
    """first_frame [B, 3, H, W] in [-1, 1] (H = height, W = width, multiples of 16), frames = the clip's pixel frames
    (4k + 1; 1 for a picture) -> [B, 20, T, h, w] float32 on the VAE's device, T = (frames - 1) / 4 + 1, h = H / 8:
    the mask and the normalized first-frame latent, bit for bit what the diffusers pipeline builds."""
    frames = int(frames)
    if frames < 1 or (frames - 1) % 4:
        raise ValueError(f"frames must be 4k + 1 (1, 5, 9, ...), got {frames}")
    if first_frame.ndim != 4 or first_frame.shape[1] != 3:
        raise ValueError(f"first_frame must be [B, 3, H, W], got {tuple(first_frame.shape)}")
    if tuple(first_frame.shape[-2:]) != (int(height), int(width)):
        raise ValueError(f"first_frame is {tuple(first_frame.shape[-2:])} but height x width is {height} x {width}")
    batch = first_frame.shape[0]
    param = next(vae.parameters())
    image = first_frame.unsqueeze(2)  # [B, 3, 1, H, W]
    video = torch.cat([image, image.new_zeros(batch, image.shape[1], frames - 1, height, width)], dim=2)
    video = video.to(device=param.device, dtype=param.dtype)

    z_dim = vae.config.z_dim
    latents_mean = torch.tensor(vae.config.latents_mean).view(1, z_dim, 1, 1, 1).to(param.device, torch.float32)
    latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, z_dim, 1, 1, 1).to(param.device, torch.float32)
    # (a picture alone: no later chunk reads the causal features; a clip's chunks do)
    with still_vae_cache_disabled(vae, "encoder") if frames == 1 else contextlib.nullcontext():
        latent = vae.encode(video).latent_dist.mode()  # diffusers' retrieve_latents(sample_mode="argmax")
    latent = (latent.to(torch.float32) - latents_mean) * latents_std

    temporal = int(getattr(vae.config, "scale_factor_temporal", None) or 4)
    latent_height, latent_width = latent.shape[-2:]
    mask = torch.ones(batch, 1, frames, latent_height, latent_width)
    mask[:, :, list(range(1, frames))] = 0
    first = torch.repeat_interleave(mask[:, :, 0:1], dim=2, repeats=temporal)
    mask = torch.concat([first, mask[:, :, 1:, :]], dim=2)
    mask = mask.view(batch, -1, temporal, latent_height, latent_width).transpose(1, 2).to(latent.device)
    return torch.concat([mask, latent], dim=1)
