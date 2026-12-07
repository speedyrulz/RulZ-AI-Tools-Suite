"""Background kept on FIBO 2.0: `FiboTransformer.forward(..., token_keep=)` runs only the kept image tokens (noise
refiner and main blocks), each with its own (plane, h, w) RoPE id, and returns the kept cells' prediction as
[1, 128, 1, K]."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.fibo import model as fibo_model  # noqa: E402
from rulztrainer.fibo.model import FiboTransformer  # noqa: E402

H, W, C, S = 5, 6, 128, 9  # 30 image tokens; 6 gist tokens (joint stream 36); caption 9 tokens (cross-attention keys)


def tiny(seed: int = 0):
    """(model, args, kwargs): `model(*args, **kwargs)` is the ordinary full forward on a small NON-SQUARE grid."""
    torch.manual_seed(seed)
    m = FiboTransformer(dim=64, n_layers=4, n_refiner_layers=1, n_heads=2, cap_feat_dim=48, injection_layer_ids=(1, 3),
                        perceiver_num_layers=1, min_num_gist_tokens=4, max_num_gist_tokens=8, gist_step=2,
                        gist_min_text_len=4, gist_max_text_len=16, axes_dims=(8, 12, 12), axes_lens=(64, 32, 32))
    with torch.no_grad():  # the zero-initialised cross-attention gate and tables would hide bugs
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.1)
    m.eval()
    x, enc = torch.randn(1, C, H, W), torch.randn(1, 3, S, 48)
    mask = torch.ones(1, S, dtype=torch.bool)
    mask[0, 5:] = False
    return m, (x, torch.tensor([450.0]), enc, mask), {}


KEEP = torch.tensor([1, 4, 5, 9, 13, 14, 20, 22, 27, 29])  # scattered, not a prefix, leaves out token 0, has the last


@pytest.mark.parametrize("padded", [False, True])
def test_keeping_every_token_is_the_full_forward(padded):
    m, (x, t, enc, mask), _ = tiny()
    if not padded:
        mask = torch.ones_like(mask)
    with torch.no_grad():
        full = m(x, t, enc, mask)
        kept = m(x, t, enc, mask, token_keep=torch.arange(H * W))
    assert kept.shape == (1, C, 1, H * W)
    assert torch.allclose(kept.reshape(1, C, H, W), full, atol=1e-5)


def test_a_scattered_subset_has_the_right_shape_and_is_finite():
    m, (x, t, enc, mask), _ = tiny(3)
    with torch.no_grad():
        out = m(x, t, enc, mask, token_keep=KEEP)
    assert out.shape == (1, C, 1, KEEP.numel())
    assert torch.isfinite(out).all()


def test_positions_travel_with_the_tokens():
    m, (_, t, enc, mask), _ = tiny(2)
    x = torch.randn(1, C, H, W)
    x[:, :, 0, 0] = x[:, :, H - 1, W - 1]  # the same content at the first and the last cell
    with torch.no_grad():
        out = m(x, t, enc, mask, token_keep=torch.tensor([0, H * W - 1]))
    assert not torch.allclose(out[0, :, 0, 0], out[0, :, 0, 1], atol=1e-4)


def test_batches_context_images_and_armed_taps_are_refused():
    m, (x, t, enc, mask), _ = tiny()
    with pytest.raises(ValueError, match="batch size 1"):
        m(x.repeat(2, 1, 1, 1), t, enc.repeat(2, 1, 1, 1), mask.repeat(2, 1), token_keep=torch.tensor([0, 3]))
    with pytest.raises(ValueError, match="context"):
        m(x, t, enc, mask, context_latents=[torch.randn(1, C, 2, 3)], token_keep=torch.tensor([0, 3]))
    m._rz_taps = SimpleNamespace(armed=True)
    with pytest.raises(RuntimeError, match="background_kept"):
        m(x, t, enc, mask, token_keep=torch.tensor([0, 3]))


@pytest.mark.parametrize("padded", [False, True])
def test_thinned_forward_equals_a_full_forward_with_the_dropped_tokens_hidden(monkeypatch, padded):
    m, (x, t, enc, mask), _ = tiny(1)
    if not padded:
        mask = torch.ones_like(mask)
    n_img = H * W
    num_gist = 6  # compute_gist_count for 9 (or 5 valid) caption tokens in the tiny config
    joint = num_gist + n_img
    assert len({n_img, joint, S, num_gist}) == 4  # every key length of the model tells its call apart
    real = fibo_model.sdpa
    state = {"vis": None}

    def hide(q, k, v, attn_mask=None, is_causal=False):
        vis = state["vis"]
        if vis is not None and k.shape[2] in (n_img, joint):
            if k.shape[2] == joint:  # the main blocks: [gist, image], the gist stays visible
                vis = torch.cat([torch.ones(num_gist, dtype=torch.bool), vis])
            extra = vis[None, None, None, :]  # (the noise refiner, image tokens alone, is the n_img call)
            attn_mask = extra if attn_mask is None else attn_mask & extra
        return real(q, k, v, attn_mask=attn_mask, is_causal=is_causal)

    monkeypatch.setattr(fibo_model, "sdpa", hide)
    vis = torch.zeros(n_img, dtype=torch.bool)
    vis[KEEP] = True
    with torch.no_grad():
        thin = m(x, t, enc, mask, token_keep=KEEP)
        plain = m(x, t, enc, mask)
        state["vis"] = torch.ones(n_img, dtype=torch.bool)
        nothing_hidden = m(x, t, enc, mask)
        state["vis"] = vis
        masked = m(x, t, enc, mask)
    want = masked.flatten(2)[:, :, KEEP]
    assert thin.shape == (1, C, 1, KEEP.numel())
    assert torch.allclose(thin[:, :, 0], want, atol=1e-5)
    # not vacuous: hiding the other tokens changes the kept tokens' prediction
    assert not torch.allclose(plain.flatten(2)[:, :, KEEP], want, atol=1e-3)
    # and the wrapper with nothing hidden is the model's own forward
    assert torch.allclose(nothing_hidden, plain, atol=1e-6)
