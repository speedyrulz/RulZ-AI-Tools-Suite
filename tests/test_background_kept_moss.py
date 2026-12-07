"""Background kept on MOSS-Image: `MOSSImageTransformer.forward(..., token_keep=)` runs only the kept image tokens, each
with its own RoPE row, and returns the kept cells' prediction as [1, C, 1, K]."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.moss import model as moss_model  # noqa: E402
from rulztrainer.moss.model import MOSSImageTransformer  # noqa: E402

H, W, TEXT, VALID, C = 5, 6, 7, 5, 128  # 30 image tokens; 5 valid text rows (joint 35); text-only calls see 5 or 7


def tiny(seed: int = 0):
    """(model, args, kwargs): `model(*args, **kwargs)` is the ordinary full forward on a small NON-SQUARE grid."""
    torch.manual_seed(seed)
    m = MOSSImageTransformer(dim=64, ffn_dim=128, num_heads=2, num_layers=3, text_dim=32, freq_dim=16,
                             latent_channels=C)
    with torch.no_grad():  # zero-initialised tables would hide position and modulation bugs
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.1)
    m.eval()
    x, enc = torch.randn(1, C, H, W), torch.randn(1, TEXT, 32)
    mask = torch.ones(1, TEXT, dtype=torch.bool)
    mask[0, VALID:] = False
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


def test_batches_and_armed_taps_are_refused():
    m, (x, t, enc, mask), _ = tiny()
    with pytest.raises(ValueError, match="batch size 1"):
        m(x.repeat(2, 1, 1, 1), t, enc.repeat(2, 1, 1), mask.repeat(2, 1), token_keep=torch.tensor([0, 3]))
    m._rz_taps = SimpleNamespace(armed=True)
    with pytest.raises(RuntimeError, match="background_kept"):
        m(x, t, enc, mask, token_keep=torch.tensor([0, 3]))


@pytest.mark.parametrize("padded", [False, True])
def test_thinned_forward_equals_a_full_forward_with_the_dropped_tokens_hidden(monkeypatch, padded):
    m, (x, t, enc, mask), _ = tiny(1)
    if not padded:
        mask = torch.ones_like(mask)
    n_text = int(mask.sum())
    n_img = H * W
    joint = n_img + n_text
    assert len({n_img, n_text, joint}) == 3  # every key length of the model tells its call apart
    real = moss_model.sdpa
    state = {"vis": None}

    def hide(q, k, v, attn_mask=None, is_causal=False):
        vis = state["vis"]
        if vis is not None and k.shape[2] == joint:  # the blocks' joint attention (text rows stay visible)
            extra = torch.cat([vis, torch.ones(n_text, dtype=torch.bool)])[None, None, None, :]
            attn_mask = extra if attn_mask is None else attn_mask & extra
        return real(q, k, v, attn_mask=attn_mask, is_causal=is_causal)

    monkeypatch.setattr(moss_model, "sdpa", hide)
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
