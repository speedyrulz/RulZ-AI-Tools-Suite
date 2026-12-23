"""The training step's own maths went behind hooks on Arch (draw_noise, noised, corrupt, loss_map, calibration_loss) so
that Ostris MGIT, which has no noise and no velocity, can train in the same loop. Every other family must train exactly
as it did: the formulas the trainer had inline are written out here again and compared bit for bit, with the random
streams."""
import pytest
import torch

from rulztrainer import archs
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from rulztrainer.losses import elementwise_loss

VELOCITY = [n for n in archs.ARCH_NAMES if n != "ostris_mgit"]
SHAPES = {"still": (3, 16, 6, 4), "clip": (2, 16, 5, 6, 4)}


def same(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def batch(shape, seed=3):
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(shape, generator=g) * 1.3
    sigma = torch.rand(shape[0], generator=g)
    return latents, sigma


@pytest.mark.parametrize("name", VELOCITY)
def test_a_velocity_family_uses_the_hooks_as_they_are_written_on_arch(name):
    cls = type(archs.arch_by_name(name))
    for hook in ("draw_noise", "noised", "corrupt", "loss_map", "loss_tools", "calibration_loss", "calibration_sigma",
                 "wants_features", "latent_fingerprint", "sample_options", "lora_file_view"):
        assert getattr(cls, hook) is getattr(archs.Arch, hook), hook
    arch = archs.arch_by_name(name)
    cfg = TrainConfig()
    assert arch.velocity_target and not arch.wants_features(cfg) and arch.sample_options(cfg) == {}
    assert arch.latent_fingerprint(cfg, None) is None and arch.loss_tools(cfg, None, "cpu") is None
    injected = {"blocks.0.q": object()}
    assert arch.lora_file_view(injected) is injected
    archs.refuse_without_velocity(arch, "anything")  # (says nothing)


@pytest.mark.parametrize("name", VELOCITY)
@pytest.mark.parametrize("kind", SHAPES)
def test_the_noise_and_its_place_in_the_random_stream_are_the_old_ones(name, kind):
    latents, _ = batch(SHAPES[kind])
    old, new = torch.Generator("cpu").manual_seed(11), torch.Generator("cpu").manual_seed(11)
    arch = archs.arch_by_name(name)
    for _ in range(3):
        assert same(arch.draw_noise(latents, new), torch.randn(latents.shape, generator=old))
    assert torch.equal(old.get_state(), new.get_state())


@pytest.mark.parametrize("name", VELOCITY)
@pytest.mark.parametrize("kind", SHAPES)
def test_the_model_input_the_target_and_the_loss_are_the_old_ones(name, kind):
    latents, sigma = batch(SHAPES[kind])
    noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(4))
    # work_batch as it was
    s = sigma.view(-1, *([1] * (latents.ndim - 1)))
    noisy = (1 - s) * latents + s * noise
    target = noise - latents
    noisy_in = noisy.to(torch.bfloat16)
    arch = archs.arch_by_name(name)
    got_in, got_target = arch.corrupt(latents, noise, sigma)
    assert same(got_in, noisy_in) and same(got_target, target)
    assert same(arch.noised(latents, noise, sigma), noisy)  # (what the identity loss reads: the fp32 mix)
    pred = torch.randn(latents.shape, generator=torch.Generator().manual_seed(5))
    for loss_type in ("mse", "band"):
        if loss_type == "band" and latents.ndim == 5:
            continue  # (stills only)
        cfg = TrainConfig(loss_type=loss_type)
        got, extra = arch.loss_map(cfg, None, pred, got_target, got_in, latents, noise, sigma)
        assert extra is None
        assert same(got, elementwise_loss(loss_type, pred, target, latents, noise, sigma))


@pytest.mark.parametrize("kind", SHAPES)
def test_the_memory_calibrations_step_is_the_old_one(kind):
    latents, _ = batch(SHAPES[kind])
    noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(4))
    arch, cfg = archs.arch_by_name("krea2"), TrainConfig()
    sigma = torch.full((latents.shape[0],), arch.calibration_sigma(cfg))
    assert same(sigma, torch.full((latents.shape[0],), 0.5))
    noisy, _ = arch.corrupt(latents, noise, sigma)
    assert same(noisy, ((1 - 0.5) * latents + 0.5 * noise).to("cpu", torch.bfloat16))
    pred = torch.randn(latents.shape)
    assert same(arch.calibration_loss(cfg, None, pred, noisy, latents), pred.pow(2).mean())


def test_a_family_without_a_velocity_is_stopped_where_one_is_needed():
    mgit = archs.arch_by_name("ostris_mgit")
    assert not mgit.velocity_target
    with pytest.raises(ValueError, match="region_watch is not available for Ostris MGIT"):
        archs.refuse_without_velocity(mgit, "region_watch")
    archs.refuse_without_velocity(None, "x")  # (the trainer shells and stand-in archs of the tests)
    archs.refuse_without_velocity(object(), "x")
    with pytest.raises(ValueError, match="Ostris MGIT"):
        mgit.noised(torch.zeros(1, 8, 2, 2), torch.zeros(1, 8, 2, 2), torch.zeros(1))


def test_the_trainer_asks_the_hooks_and_keeps_no_formula_of_its_own():
    """The step, the calibration and the batch draw go through the hooks; what still mixes noise by hand in trainer.py
    is the trigger-free pass, the EVA pass and the sound, all refused or absent for a family without a velocity."""
    from pathlib import Path

    text = Path(T.__file__).read_text(encoding="utf-8")
    assert text.count("self.arch.corrupt(latents, noise, sigma)") == 2
    assert text.count("self.arch.draw_noise(latents, gen)") == 2
    assert text.count("torch.randn(latents.shape, generator=gen)") == 1  # _eva_batches
    assert text.count("(1 - s) * lat") == 2  # _eva_batches, _dop_pass
