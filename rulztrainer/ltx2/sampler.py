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
