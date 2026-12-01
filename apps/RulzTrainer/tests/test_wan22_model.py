import copy

import pytest
import torch

from rulztrainer.wan22.model import Wan22Transformer
from rulztrainer.wan22.single_file import (comfy_to_diffusers, diffusers_to_comfy, is_wan22_5b,
                                           wan_family_problem)
from rulztrainer.wan22.sampler import latent_frames, sample, sample_sigmas, snap_frames

torch.set_num_threads(1)


@pytest.fixture
def models():
    from diffusers import WanTransformer3DModel
    cfg = dict(patch_size=(1, 2, 2), in_channels=4, out_channels=4, num_attention_heads=2,
               attention_head_dim=16, num_layers=2, ffn_dim=64, freq_dim=32, text_dim=32,
               cross_attn_norm=True, eps=1e-6)
    torch.manual_seed(42)
    ref = WanTransformer3DModel(**cfg).eval()
    model = Wan22Transformer(**cfg).eval()
    model.load_state_dict(diffusers_to_comfy(ref.state_dict()), strict=True)
    return ref, model


@pytest.mark.parametrize('frames,height,width', [(1, 4, 4), (3, 4, 6)])
def test_reference(models, frames, height, width):
    ref, model = models
    x = torch.randn(2, 4, frames, height, width)
    text = torch.randn(2, 8, 32)
    text[0, 3:] = 0
    text[1, 6:] = 0
    mask = torch.arange(8)[None] < torch.tensor([3, 6])[:, None]
    t = torch.tensor([100., 700.])
    got = model(x.squeeze(2) if frames == 1 else x, t, text, mask)
    if frames == 1:
        got = got.unsqueeze(2)
    n = frames * (height // 2) * (width // 2)
    with torch.no_grad():
        a = ref(x, t, text).sample
        b = ref(x, t[:, None].expand(-1, n), text).sample
    torch.testing.assert_close(got, a, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got, b, atol=1e-5, rtol=1e-5)


def test_conversion(models):
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
    ref, _ = models
    state = ref.state_dict()
    comfy = diffusers_to_comfy(state)
    for result in (comfy_to_diffusers(comfy), convert_wan_transformer_to_diffusers(dict(comfy))):
        assert result.keys() == state.keys()
        for key in state:
            assert torch.equal(result[key], state[key])


def test_variants():
    def state(channels, n, image=False):
        result = {'patch_embedding.weight': (3072, channels, 1, 2, 2)}  # TI2V-5B is 3072 wide
        result.update({f'blocks.{i}.modulation': (1, 6, 3072) for i in range(n)})
        if image:
            result['img_emb.proj.0.weight'] = (3072,)
        return result
    assert is_wan22_5b(state(48, 30))
    # Wan 2.1 1.3B (Fun) also has 48-channel files with 30 blocks, but 1536 wide; VACE adds vace_* keys
    narrow = {k: (1536,) + v[1:] for k, v in state(48, 30).items()}
    assert not is_wan22_5b(narrow) and "unsupported" in wan_family_problem(narrow)
    assert not is_wan22_5b({**state(48, 30), 'vace_blocks.0.after_proj.weight': (3072, 3072)})
    for item, name in [(state(16, 30), '2.1'), (state(48, 40), 'A14B'), (state(48, 30, True), 'image')]:
        assert not is_wan22_5b(item)
        assert name in wan_family_problem(item)


def test_sampler():
    sigmas = sample_sigmas(40)
    assert sigmas[0] == 1 and sigmas[-1] == 0 and torch.all(sigmas[:-1] > sigmas[1:])
    assert snap_frames(8) == 5 and latent_frames(8) == 2 and snap_frames(0) == 1
    class Zero:
        latent_channels = 4
        def __call__(self, x, *args):
            return torch.zeros_like(x)
    embedding = torch.zeros(1, 2, 32)
    result = sample(Zero(), embedding, None, None, None, width=64, height=32, frames=5, device='cpu', seed=5)
    expected = torch.randn((1, 4, 2, 2, 4), generator=torch.Generator().manual_seed(5))
    assert torch.equal(result, expected)


def test_sampler_ignores_sample_shift():
    """sample_shift is ignored for wan22_5b (capabilities, WebUI): the sampler runs on the shift of 5, as
    Wan22Arch.sample_sigmas does, whatever the trainer passes."""
    from rulztrainer.archs import arch_by_name

    class Record:
        latent_channels = 4

        def __init__(self):
            self.t = []

        def __call__(self, x, t, *args):
            self.t.append(float(t))
            return torch.zeros_like(x)
    embedding = torch.zeros(1, 2, 32)
    seen = {}
    for shift in (None, 1.0, 5.0, 9.0):
        model = Record()
        sample(model, embedding, None, None, None, width=64, height=64, steps=6, device='cpu', shift=shift)
        seen[shift] = model.t
    want = [float(s) * 1000 for s in sample_sigmas(6, 5.0)[:-1]]
    assert all(t == pytest.approx(want) for t in seen.values())
    assert [float(s) for s in arch_by_name("wan22_5b").sample_sigmas(None, 6, 64, 64, 1.0)] == \
        pytest.approx([float(s) for s in sample_sigmas(6, 5.0)])


def test_checkpoint(models):
    _, model = models
    other = copy.deepcopy(model)
    model.train()
    other.train()
    other.gradient_checkpointing = True
    x = torch.randn(1, 4, 2, 4, 4)
    text = torch.randn(1, 4, 32)
    a = model(x, torch.tensor([500.]), text)
    b = other(x, torch.tensor([500.]), text)
    a.sum().backward()
    b.sum().backward()
    torch.testing.assert_close(a, b)
    for p, q in zip(model.parameters(), other.parameters()):
        torch.testing.assert_close(p.grad, q.grad)
