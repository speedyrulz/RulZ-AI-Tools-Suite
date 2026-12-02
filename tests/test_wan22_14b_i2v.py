"""CPU tests for Wan 2.2 I2V-A14B's conditioning: wan22.i2v.condition_latent against diffusers'
WanImageToVideoPipeline.prepare_latents (the reference), with a tiny 16-channel AutoencoderKLWan. No weights, no GPU."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rulztrainer import archs as A
from rulztrainer.wan22.i2v import CONDITION_CHANNELS, condition_latent

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def vae():
    from diffusers import AutoencoderKLWan

    torch.manual_seed(3)
    # the Wan 2.1 VAE's real normalization and a small body: 16 latent channels, 8x spatial, 4x temporal
    return AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1).eval().requires_grad_(False)


def diffusers_condition(vae, image, num_frames, height, width, batch=1):
    from diffusers import WanImageToVideoPipeline

    fake = SimpleNamespace(vae=vae, vae_scale_factor_temporal=4, vae_scale_factor_spatial=8,
                           config=SimpleNamespace(expand_timesteps=False))
    _, condition = WanImageToVideoPipeline.prepare_latents(
        fake, image, batch, 16, height, width, num_frames, torch.float32, torch.device("cpu"),
        generator=torch.Generator().manual_seed(0))
    return condition


@pytest.mark.parametrize("frames,height,width", ((5, 32, 48), (9, 16, 32), (1, 32, 32)))
def test_condition_latent_is_diffusers_prepare_latents_bit_for_bit(vae, frames, height, width):
    image = torch.rand(1, 3, height, width, generator=torch.Generator().manual_seed(frames)) * 2 - 1
    want = diffusers_condition(vae, image, frames, height, width)
    got = condition_latent(vae, image, frames, height, width)
    t = (frames - 1) // 4 + 1
    assert got.shape == want.shape == (1, CONDITION_CHANNELS, t, height // 8, width // 8) and got.dtype == torch.float32
    assert float((got - want).abs().max()) <= 1e-6
    assert torch.equal(got, want)  # (identical operations: bit-exact)


def test_the_mask_marks_the_first_frame_only_and_the_latent_is_normalized(vae):
    frames, height, width = 9, 16, 16
    image = torch.rand(1, 3, height, width) * 2 - 1
    got = condition_latent(vae, image, frames, height, width)
    mask, latent = got[:, :4], got[:, 4:]
    # latent frame 0 holds pixel frame 0 only: its 4 mask channels are 1 (the first frame repeated 4x), every later
    # latent frame (4 pixel frames each) is 0
    assert torch.equal(mask[:, :, 0], torch.ones_like(mask[:, :, 0])) and not mask[:, :, 1:].any()
    video = torch.cat([image.unsqueeze(2), torch.zeros(1, 3, frames - 1, height, width)], 2)
    raw = vae.encode(video).latent_dist.mode()
    mean = torch.tensor(vae.config.latents_mean).view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, 16, 1, 1, 1)
    assert torch.allclose(latent, (raw - mean) / std, atol=1e-5)
    assert latent.shape[1] == 16 and mask.shape[1] == 4


def test_a_batch_conditions_each_picture_and_a_picture_is_a_one_frame_clip(vae):
    height = width = 16
    images = torch.rand(2, 3, height, width, generator=torch.Generator().manual_seed(5)) * 2 - 1
    both = condition_latent(vae, images, 5, height, width)
    assert both.shape == (2, 20, 2, 2, 2)
    for i in range(2):
        assert torch.allclose(both[i:i + 1], condition_latent(vae, images[i:i + 1], 5, height, width), atol=1e-5)
    still = condition_latent(vae, images, 1, height, width)
    assert still.shape == (2, 20, 1, 2, 2) and torch.equal(still[:, :4], torch.ones(2, 4, 1, 2, 2))


def test_bad_arguments_are_named(vae):
    image = torch.zeros(1, 3, 16, 16)
    with pytest.raises(ValueError, match="4k"):
        condition_latent(vae, image, 6, 16, 16)
    with pytest.raises(ValueError, match="4k"):
        condition_latent(vae, image, 0, 16, 16)
    with pytest.raises(ValueError, match=r"\[B, 3, H, W\]"):
        condition_latent(vae, torch.zeros(3, 16, 16), 5, 16, 16)
    with pytest.raises(ValueError, match="height x width"):
        condition_latent(vae, image, 5, 32, 16)


def test_the_condition_feeds_the_i2v_experts_36_channels(vae):
    """The arch's condition, the model's input channels and the diffusers model agree end to end."""
    from diffusers import WanTransformer3DModel

    from rulztrainer.wan22 import single_file as wsf
    from rulztrainer.wan22.model import Wan22Transformer

    arch = A.arch_by_name("wan22_14b_i2v")
    assert arch.condition_channels == CONDITION_CHANNELS == 20
    cfg = dict(patch_size=(1, 2, 2), in_channels=36, out_channels=16, num_attention_heads=2, attention_head_dim=16,
               num_layers=2, ffn_dim=64, freq_dim=32, text_dim=32)
    torch.manual_seed(9)
    ref = WanTransformer3DModel(**cfg).eval()
    model = Wan22Transformer(**cfg).eval()
    model.load_state_dict(wsf.diffusers_to_comfy(ref.state_dict()), strict=True)
    height = width = 32
    frames = 5
    image = torch.rand(1, 3, height, width) * 2 - 1
    condition = arch.condition_latent(vae, image, frames, height, width)  # [1, 20, 2, 4, 4]
    noisy = torch.randn(1, 16, 2, 4, 4)
    text, t = torch.randn(1, 6, 32), torch.tensor([900.0])
    with torch.no_grad():
        want = ref(torch.cat([noisy, condition], 1), t, text).sample
        got = model(noisy, t, text, **arch.model_kwargs(None, condition=condition))
    assert float((got - want).abs().max()) < 1e-5 and got.shape == noisy.shape
    # without the condition the 36-channel patch embedding gets 16 channels: a clear error, not a silent run
    with pytest.raises(RuntimeError):
        model(noisy, t, text)
