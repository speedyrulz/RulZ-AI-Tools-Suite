"""LTX-2.3 frame counts and flow-matching schedules (maths only: no model loading, no sampling loop yet)."""
import math

import torch

# the distilled model's (and distilled LoRA's) 8-step schedule (ltx_pipelines utils/constants.py)
DISTILLED_SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
TEMPORAL_SCALE = 8  # video VAE: 8k + 1 frames -> k + 1 latent frames (the first frame alone)
AUDIO_LATENTS_PER_SECOND = 16000 / 160 / 4  # 16 kHz, mel hop 160, audio VAE time downsampling 4: 25 per second


def latent_frames(n):
    """Latent frames of an n-frame clip: (n - 1) // 8 + 1."""
    return (max(1, int(n)) - 1) // TEMPORAL_SCALE + 1


def snap_frames(n):
    """The largest 8k + 1 frame count not above n (at least 1)."""
    return (latent_frames(n) - 1) * TEMPORAL_SCALE + 1


def audio_latent_frames(seconds):
    """Audio latent frames for a duration, as diffusers' LTX2Pipeline counts them (pipeline_ltx2.py 1296-1300,
    and AudioLatentShape.from_duration): round(seconds * 25)."""
    return round(seconds * AUDIO_LATENTS_PER_SECOND)


def audio_latent_frames_for_video(frames, fps):
    """The audio latents that go with a clip of `frames` pixel frames at `fps` (duration frames / fps)."""
    return audio_latent_frames(frames / fps)


def shift_for_tokens(video_tokens, min_tokens=1024, max_tokens=4096, min_shift=0.95, max_shift=2.05):
    """The sequence-length shift mu, a straight line through (1024, 0.95) and (4096, 2.05), not clamped
    (ltx-trainer timestep_samplers.py 122-134, diffusers calculate_shift, ltx-core LTX2Scheduler)."""
    m = (max_shift - min_shift) / (max_tokens - min_tokens)
    b = min_shift - m * min_tokens
    return m * video_tokens + b


def dev_sigmas(steps, video_tokens, terminal=0.1):
    """The dev model's schedule, steps + 1 values from 1 to 0: linspace(1, 0) shifted by exp(mu) for the video token
    count (exp(mu) s / (1 + (exp(mu) - 1) s)), then the non-zero part stretched so its last value is `terminal`
    (ltx-core schedulers.py LTX2Scheduler, stretch=True, terminal=0.1; diffusers' FlowMatchEulerDiscreteScheduler
    with use_dynamic_shifting, exponential time shift and shift_terminal does the same). terminal=None: no stretch."""
    if steps < 1:
        raise ValueError('steps must be positive')
    sigmas = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    shift = math.exp(shift_for_tokens(video_tokens))
    live = sigmas != 0
    sigmas[live] = shift / (shift + (1 / sigmas[live] - 1))
    if terminal is not None:
        one_minus = 1.0 - sigmas[live]
        sigmas[live] = 1.0 - one_minus / (one_minus[-1] / (1.0 - terminal))
    return sigmas.float()


def training_sigmas(n, gen, video_tokens, std=1.0, eps=1e-3, uniform_prob=0.1):
    """Lightricks' training sigmas, `shifted_logit_normal` (ltx-trainer timestep_samplers.py 50-104): sigmoid of
    N(mu, std) with mu from the video token count, stretched so the 0.5th..99.9th percentiles span 0..1, values
    under eps reflected around it, clamped to 0..1; a share uniform_prob drawn uniformly from eps..1 instead.
    `gen` is a CPU torch.Generator (draw order: normals, uniforms, the choice)."""
    mu = shift_for_tokens(video_tokens)
    samples = torch.sigmoid(torch.randn(n, generator=gen) * std + mu)
    lower = torch.sigmoid(torch.tensor(mu - 2.5758 * std))
    upper = torch.sigmoid(torch.tensor(mu + 3.0902 * std))
    raw = (samples - lower) / (upper - lower)
    stretched = torch.where(raw >= eps, raw, 2 * eps - raw).clamp(0, 1)
    uniform = (1 - eps) * torch.rand(n, generator=gen) + eps
    choice = torch.rand(n, generator=gen)
    return torch.where(choice > uniform_prob, stretched, uniform)


def euler_step(x, v, sigma, sigma_next):
    """One flow-matching Euler step: the model predicts v = noise - clean, x_sigma = (1 - sigma) clean + sigma noise,
    so x_next = x + (sigma_next - sigma) v (diffusers FlowMatchEulerDiscreteScheduler.step: x + (s_next - s) v)."""
    return x - (sigma - sigma_next) * v


AUDIO_CFG = 7.0  # the dev model's audio guidance (Lightricks' pipelines: video 3, audio 7)
DEV_STEPS, DEV_CFG = 30, 3.0


def sample_sigmas(model, steps, height, width, frames=1):
    """The schedule a render uses: the distilled LoRA's 8 sigmas when it is attached for sampling
    (model.turbo_lora_attached), else the dev schedule for the render's video tokens."""
    if getattr(model, "turbo_lora_attached", False):
        return torch.tensor(DISTILLED_SIGMAS, dtype=torch.float32)
    tokens = latent_frames(frames) * max(1, height // 32) * max(1, width // 32)
    return dev_sigmas(max(1, int(steps)), tokens)


@torch.no_grad()
def sample(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, steps=DEV_STEPS, cfg=DEV_CFG,
           shift=None, seed=0, skip_layer=-1, device="cuda", progress=None, sigmas=None, frames=1, fps=24.0,
           with_audio=False, audio_cfg=None):
    """Joint Euler flow matching over the video and (for a clip) the sound. Returns the video latents [1, C, h, w]
    for a still or [1, C, T, h, w] for a clip (fp32, the trainer's layout); with_audio (a clip): the tuple (video,
    audio latents [1, t, 128]).

    The schedule: `sigmas`, else the distilled LoRA's 8 sigmas when it is attached for sampling, else the dev
    schedule (dev_sigmas) for the render's video tokens. Guidance: uncond + cfg (cond - uncond) on the video and
    audio_cfg (None: 7 when cfg is above 1, else 1) on the sound; no STG or modality guidance. `shift` and
    `skip_layer` are accepted for the shared signature and ignored. A still renders without the audio stream, as the
    model does with no sound; a clip always steps its sound (audio_latent_frames of its duration at `fps`)."""
    gen = torch.Generator("cpu").manual_seed(seed)
    h, w = max(1, height // 32), max(1, width // 32)
    channels = getattr(model, "latent_channels", 128)
    shape = (1, channels, h, w) if frames <= 1 else (1, channels, latent_frames(frames), h, w)
    latents = torch.randn(shape, generator=gen).to(device)
    audio = None
    if frames > 1:
        n_audio = max(1, audio_latent_frames(snap_frames(frames) / float(fps)))
        audio = torch.randn((1, n_audio, getattr(model, "audio_channels", 128)), generator=gen).to(device)
    sched = sample_sigmas(model, steps, height, width, frames) if sigmas is None else \
        torch.as_tensor(sigmas, dtype=torch.float32)
    sched = sched.to(device)
    a_cfg = (AUDIO_CFG if cfg != 1.0 else 1.0) if audio_cfg is None else float(audio_cfg)
    pos_embeds = pos_embeds.to(device)
    pos_mask = pos_mask.to(device) if pos_mask is not None else None
    guided = neg_embeds is not None and (cfg != 1.0 or (audio is not None and a_cfg != 1.0))
    if guided:
        neg_embeds = neg_embeds.to(device)
        neg_mask = neg_mask.to(device) if neg_mask is not None else None
    n = len(sched) - 1
    for i in range(n):
        sigma, sigma_next = sched[i], sched[i + 1]
        ts = (sigma * 1000.0).reshape(1)
        x = latents.to(torch.bfloat16)
        if audio is None:
            pred = model(x, ts, pos_embeds, pos_mask, fps=fps).float()
            if guided:
                un = model(x, ts, neg_embeds, neg_mask, fps=fps).float()
                pred = un + cfg * (pred - un)
            latents = euler_step(latents, pred, sigma, sigma_next)
        else:
            a = audio.to(torch.bfloat16)
            pred, pred_a = model(x, ts, pos_embeds, pos_mask, audio=a, fps=fps)
            pred, pred_a = pred.float(), pred_a.float()
            if guided:
                un, un_a = model(x, ts, neg_embeds, neg_mask, audio=a, fps=fps)
                pred = un.float() + cfg * (pred - un.float())
                pred_a = un_a.float() + a_cfg * (pred_a - un_a.float())
            latents = euler_step(latents, pred, sigma, sigma_next)
            audio = euler_step(audio, pred_a, sigma, sigma_next)
        if progress:
            progress(i + 1, n)
    if with_audio and audio is not None:
        return latents, audio
    return latents
