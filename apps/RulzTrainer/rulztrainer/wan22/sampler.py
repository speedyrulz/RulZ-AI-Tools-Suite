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
           seed=0, generator=None, shift=None, skip_layer=-1, device='cuda', progress=None, callback=None, sigmas=None,
           cfg_high=None, cfg_low=None, boundary=None, condition=None, spatial=None):
    """Wan 2.2 TI2V-5B: `shift` (the trainer's sample_shift, made for MOSS-Image) and `skip_layer` are accepted for the
    shared signature and ignored, as PAN 2's sampler does: it samples on its own shift of 5 (Wan22Arch.sample_sigmas).

    Wan 2.2 A14B (any of cfg_high / cfg_low / boundary / condition given, or a model with expert_for, such as
    WanExpertPair): `shift` is the schedule's (None: 5), the CFG of a step follows its expert, sigma >= boundary being
    the high-noise one (cfg_high, then cfg_low; each None: `cfg`), and `condition` ([1, 20, T, h, w] or [1, 20, h, w],
    I2V's first-frame mask and latent) goes to every model call and sets the latent grid. `boundary` None: the
    model's own (WanExpertPair.boundary); none at all: every step is a high-noise step. A pair routes each call
    by the timestep itself; a plain transformer simply runs. `spatial`: the VAE's spatial factor (8 for A14B's Wan 2.1
    VAE, 16 for the 5B's; the latent grid is height / spatial x width / spatial, a whole number of 2 x 2 tokens)."""
    a14b = (boundary is not None or cfg_high is not None or cfg_low is not None or condition is not None
            or hasattr(model, 'expert_for'))
    gen = generator if generator is not None else torch.Generator('cpu').manual_seed(seed)
    if condition is not None:
        grid = tuple(condition.shape[-2:])
    else:
        unit = 2 * int(spatial or (8 if a14b else 16))
        grid = (max(2, height // unit * 2), max(2, width // unit * 2))
    if condition is not None and condition.ndim == 5:
        shape = (1, model.latent_channels, condition.shape[2], *grid)
    elif condition is not None:
        shape = (1, model.latent_channels, *grid)
    else:
        shape = (1, model.latent_channels, *grid) if frames <= 1 else \
            (1, model.latent_channels, latent_frames(frames), *grid)
    x = torch.randn(shape, generator=gen, device=gen.device).to(device)
    schedule = sample_sigmas(steps, shift if a14b and shift else SHIFT) if sigmas is None else torch.as_tensor(sigmas)
    schedule = schedule.to(device)
    pos_embeds = pos_embeds.to(device)
    pos_mask = pos_mask.to(device) if pos_mask is not None else None
    if neg_embeds is not None:
        neg_embeds = neg_embeds.to(device)
        neg_mask = neg_mask.to(device) if neg_mask is not None else None
    extra = {} if condition is None else {'condition': condition.to(device=device, dtype=torch.bfloat16)}
    if boundary is None:
        boundary = getattr(model, 'boundary', None)
    cfg_hi = cfg if cfg_high is None else cfg_high
    cfg_lo = cfg if cfg_low is None else cfg_low
    for i in range(len(schedule) - 1):
        t = schedule[i] * 1000
        if a14b:
            # the model call's own timestep, through the one routing rule (wan22.routing): the CFG of a step is the
            # expert the pair runs for it
            from .routing import expert_of_timestep
            expert = 'high' if boundary is None else expert_of_timestep(t, boundary)
            step_cfg = cfg_hi if expert == 'high' else cfg_lo
        else:
            step_cfg = cfg
        pred = model(x.to(torch.bfloat16), t, pos_embeds, pos_mask, **extra).float()
        if step_cfg != 1 and neg_embeds is not None:
            uncond = model(x.to(torch.bfloat16), t, neg_embeds, neg_mask, **extra).float()
            pred = uncond + step_cfg * (pred - uncond)
        x = x + (schedule[i + 1] - schedule[i]) * pred
        if progress:
            progress(i + 1, len(schedule) - 1)
        if callback:
            callback(i + 1, len(schedule) - 1)
    return x
