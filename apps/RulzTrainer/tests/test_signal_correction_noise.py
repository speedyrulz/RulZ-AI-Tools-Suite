"""signal_correction_noise (after AI-Toolkit's do_signal_correction_noise): off is a no-op, on it is AI-Toolkit's formula,
it fades to nothing at pure noise, and never turns the picture's share of the input negative."""
import pytest
import torch

from rulztrainer import capabilities
from rulztrainer.config import TrainConfig
from rulztrainer.losses import signal_correction
from rulztrainer.race import RACE_KEYS

SHAPES = [(3, 16, 6, 4), (3, 16, 5, 6, 4)]  # stills, clips


def draw(shape):
    g = torch.Generator().manual_seed(3)
    return torch.randn(shape, generator=g) * 1.3, torch.randn(shape, generator=g)


def test_off_returns_the_noise_itself():
    latents, noise = draw(SHAPES[0])
    assert signal_correction(noise, latents, torch.tensor([0.1, 0.5, 1.0]), 0.0) is noise


@pytest.mark.parametrize("shape", SHAPES)
def test_it_is_ai_toolkits_formula(shape):
    latents, noise = draw(shape)
    before = noise.clone()
    sigma, scale = torch.tensor([0.05, 0.5, 0.95]), 0.1
    got = signal_correction(noise, latents, sigma, scale)
    # BaseSDTrainProcess.py at f83c070, with its timesteps = sigma * 1000
    t = (sigma * 1000.0 / 1000.0).view(-1, *([1] * (noise.dim() - 1)))
    strength = scale * (1.0 - t) / (1.0 - t + scale * t)
    assert torch.allclose(got, noise - latents * strength, atol=1e-6)
    assert torch.equal(noise, before)  # an out-of-memory retry uses the drawn noise again


def test_nothing_at_pure_noise_and_the_full_scale_on_a_clean_picture():
    latents, noise = draw((2, 4, 3, 3))
    got = signal_correction(noise, latents, torch.tensor([1.0, 0.0]), 0.1)
    assert torch.equal(got[0], noise[0])
    assert torch.allclose(got[1], noise[1] - 0.1 * latents[1], atol=1e-6)


@pytest.mark.parametrize("scale", [0.05, 0.1, 1.0])
def test_the_picture_never_turns_negative_in_the_input(scale):
    sigma = torch.linspace(0, 1, 101)
    one = torch.ones(101, 1, 1, 1)
    noise = signal_correction(torch.zeros_like(one), one, sigma, scale)  # no noise: only the picture's share is left
    share = (1 - sigma) + sigma * noise.flatten()
    assert (share >= -1e-6).all() and (share <= 1 - sigma + 1e-6).all()


def test_the_config_takes_0_to_1_and_a_race_can_vary_it():
    assert TrainConfig().signal_correction_noise == 0.0
    TrainConfig(signal_correction_noise=0.1).validate()
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="signal_correction_noise"):
            TrainConfig(signal_correction_noise=bad).validate()
    assert "signal_correction_noise" in RACE_KEYS["Timesteps & loss"]


def test_refused_for_ostris_mgit_only():
    cfg = TrainConfig(signal_correction_noise=0.1)
    assert "signal_correction_noise" in capabilities.violations("ostris_mgit", cfg)
    assert "signal_correction_noise" not in capabilities.violations("sdxl", cfg)


def _parallel_step(scale):
    """(the model's input, the loss) of one parallel-race step on a stand-in model."""
    from types import SimpleNamespace

    from rulztrainer import race_parallel

    seen = {}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(()))

        def forward(self, x, t, embeds, mask, **kw):
            seen["x"] = x.detach().float()
            return x.float() * self.w

    latents, noise = draw((2, 4, 3, 3))
    sigma = torch.tensor([0.3, 0.7])
    cfg = TrainConfig(signal_correction_noise=scale)
    batch = [SimpleNamespace(key=str(i), ref=None, loss_mask=None, audio_only=False, kind="image") for i in range(2)]
    ctx = SimpleNamespace(cfg=cfg, loss_watch=None, look=None)
    job = ((Model(), {}, "cpu"), batch, latents, torch.zeros(2, 1, 4), torch.ones(2, 1), sigma, noise, None, 1, 1, ctx)
    loss = race_parallel._forward_backward(job)[0]
    want = signal_correction(noise, latents, sigma, scale)
    s = sigma.view(-1, 1, 1, 1)
    return seen["x"], loss, ((1 - s) * latents + s * want).to(torch.bfloat16).float(), (want - latents).pow(2).mean()


@pytest.mark.parametrize("scale", [0.0, 0.1])
def test_a_parallel_race_uses_it_for_the_input_and_the_target(scale):
    x, loss, want_x, want_loss = _parallel_step(scale)
    assert torch.equal(x, want_x)
    assert loss == pytest.approx(float(want_loss), rel=1e-4)
