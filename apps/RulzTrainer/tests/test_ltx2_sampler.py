import math

import numpy as np
import pytest
import torch

from rulztrainer.ltx2.sampler import (DISTILLED_SIGMAS, audio_latent_frames, audio_latent_frames_for_video,
                                      dev_sigmas, euler_step, latent_frames, shift_for_tokens, snap_frames,
                                      training_sigmas)


def test_frames():
    assert [snap_frames(n) for n in (0, 1, 8, 9, 16, 17, 120, 121)] == [1, 1, 1, 9, 9, 17, 113, 121]
    assert [latent_frames(n) for n in (1, 9, 17, 121)] == [1, 2, 3, 16]
    assert audio_latent_frames(1) == 25 and audio_latent_frames(0.5) == 12  # round half to even, like diffusers
    assert audio_latent_frames_for_video(121, 24.0) == round(121 / 24 * 25)


def test_distilled_sigmas():
    assert DISTILLED_SIGMAS == [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]


@pytest.mark.parametrize('steps,tokens', [(10, 1024), (40, 4096), (25, 6000)])
def test_dev_sigmas(steps, tokens):
    from diffusers import FlowMatchEulerDiscreteScheduler
    sigmas = dev_sigmas(steps, tokens)
    assert len(sigmas) == steps + 1 and sigmas[0] == 1 and sigmas[-1] == 0
    assert torch.all(sigmas[:-1] > sigmas[1:]) and abs(float(sigmas[-2]) - 0.1) < 1e-6
    # diffusers' scheduler with the dynamic exponential shift and the 0.1 terminal stretch
    sched = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, time_shift_type='exponential',
                                            shift_terminal=0.1, base_shift=0.95, max_shift=2.05)
    sched.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=shift_for_tokens(tokens))
    torch.testing.assert_close(sigmas, sched.sigmas.float(), atol=1e-6, rtol=0)
    plain = dev_sigmas(steps, tokens, terminal=None)
    e = math.exp(shift_for_tokens(tokens))
    s = 1 - 1 / steps
    assert abs(float(plain[1]) - e * s / (1 + (e - 1) * s)) < 1e-6


def numpy_mean(tokens):
    """The mean of Lightricks' shifted_logit_normal, re-derived in numpy by integration."""
    mu = 0.95 + (2.05 - 0.95) / (4096 - 1024) * (tokens - 1024)
    z = np.linspace(-12, 12, 400001)
    density = np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi)
    sig = lambda v: 1 / (1 + np.exp(-v))
    lo, hi = sig(mu - 2.5758), sig(mu + 3.0902)
    raw = (sig(z + mu) - lo) / (hi - lo)
    stretched = np.clip(np.where(raw >= 1e-3, raw, 2e-3 - raw), 0, 1)
    logit_mean = np.trapezoid(stretched * density, z) if hasattr(np, 'trapezoid') else np.trapz(stretched * density, z)
    return 0.9 * logit_mean + 0.1 * (1 + 1e-3) / 2


@pytest.mark.parametrize('tokens', [1024, 4096])
def test_training_sigmas(tokens):
    n = 200000
    gen = torch.Generator().manual_seed(11)
    sigmas = training_sigmas(n, gen, tokens)
    assert torch.all((sigmas >= 0) & (sigmas <= 1))
    assert abs(float(sigmas.mean()) - numpy_mean(tokens)) < 3e-3
    # replay the draws: the 10% uniform share
    gen = torch.Generator().manual_seed(11)
    torch.randn(n, generator=gen)
    uniform = (1 - 1e-3) * torch.rand(n, generator=gen) + 1e-3
    choice = torch.rand(n, generator=gen)
    assert abs(float((choice <= 0.1).float().mean()) - 0.1) < 3e-3
    assert torch.equal(sigmas[choice <= 0.1], uniform[choice <= 0.1])
    assert training_sigmas(5, torch.Generator().manual_seed(1), tokens).tolist() == \
        training_sigmas(5, torch.Generator().manual_seed(1), tokens).tolist()


def test_euler_sign():
    from diffusers import FlowMatchEulerDiscreteScheduler
    clean, noise = torch.randn(4), torch.randn(4)
    v = noise - clean
    x = 0.7 * clean + 0.3 * noise  # sigma 0.3
    torch.testing.assert_close(euler_step(x, v, 0.3, 0.0), clean)
    torch.testing.assert_close(euler_step(x, v, 0.3, 1.0), noise)
    sched = FlowMatchEulerDiscreteScheduler()
    sched.set_timesteps(sigmas=[0.3, 0.1], device='cpu')
    sched.sigmas = torch.tensor([0.3, 0.1, 0.0])
    want = sched.step(v, sched.timesteps[0], x).prev_sample
    torch.testing.assert_close(euler_step(x, v, 0.3, 0.1), want)
