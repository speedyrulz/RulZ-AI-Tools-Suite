"""Flow matching Euler sampler for Wan 2.2."""
import torch

from .model import SHIFT


def latent_frames(frames):
    return (max(1, int(frames)) - 1) // 4 + 1


def snap_frames(frames):
    return (latent_frames(frames) - 1) * 4 + 1


def sample_sigmas(steps, shift=SHIFT):
    s = torch.linspace(1, 0, max(1, int(steps)) + 1)
    return shift * s / (1 + (shift - 1) * s)


@torch.no_grad()
def sample(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, frames=1, steps=40, cfg=5.0,
           seed=0, generator=None, shift=None, skip_layer=-1, device='cuda', progress=None, callback=None, sigmas=None):
    """`shift` (the trainer's sample_shift, made for MOSS-Image) and `skip_layer` are accepted for the shared signature
    and ignored, as PAN 2's sampler does: Wan 2.2 TI2V-5B samples on its own shift of 5 (Wan22Arch.sample_sigmas)."""
    gen = generator if generator is not None else torch.Generator('cpu').manual_seed(seed)
    h, w = max(2, height // 32 * 2), max(2, width // 32 * 2)
    shape = (1, model.latent_channels, h, w) if frames <= 1 else (1, model.latent_channels, latent_frames(frames), h, w)
    x = torch.randn(shape, generator=gen, device=gen.device).to(device)
    schedule = sample_sigmas(steps, SHIFT) if sigmas is None else torch.as_tensor(sigmas)
    schedule = schedule.to(device)
    pos_embeds = pos_embeds.to(device)
    pos_mask = pos_mask.to(device) if pos_mask is not None else None
    if neg_embeds is not None:
        neg_embeds = neg_embeds.to(device)
        neg_mask = neg_mask.to(device) if neg_mask is not None else None
    for i in range(len(schedule) - 1):
        t = schedule[i] * 1000
        pred = model(x.to(torch.bfloat16), t, pos_embeds, pos_mask).float()
        if cfg != 1 and neg_embeds is not None:
            uncond = model(x.to(torch.bfloat16), t, neg_embeds, neg_mask).float()
            pred = uncond + cfg * (pred - uncond)
        x = x + (schedule[i + 1] - schedule[i]) * pred
        if progress:
            progress(i + 1, len(schedule) - 1)
        if callback:
            callback(i + 1, len(schedule) - 1)
    return x
