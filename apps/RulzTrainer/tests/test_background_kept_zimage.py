"""background_kept (thinning.py) on Z-Image: the forward's `token_keep` runs only the kept image tokens, each at its own
(cap_len + 1, y, x) position, re-padded to a multiple of 32 with x_pad_token (the model's own rule), and returns the
kept cells' negated velocity as a [1, 64, 1, K] "image". The proof: it equals a full forward whose attention hides the
dropped image tokens as keys (rulztrainer.zimage.model.sdpa wrapped), at the kept cells. CPU only."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.zimage import model as M  # noqa: E402
from rulztrainer.zimage.model import ZImageTransformer  # noqa: E402

TINY = dict(dim=64, n_layers=2, n_refiner_layers=1, n_heads=4, n_kv_heads=4, cap_feat_dim=32,
            axes_dims=(4, 6, 6), axes_lens=(128, 64, 64))


def _model(seed=0):
    torch.manual_seed(seed)
    m = ZImageTransformer(**TINY)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():  # every parameter, the zero-initialised pad tokens included (zeros would hide pad bugs)
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.1 + (1.0 if p.ndim == 1 else 0.0))
    return m.eval()


def _inputs(h, w, seq=7, padded=False, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 64, h, w, generator=g)
    enc = torch.randn(1, seq, 32, generator=g)
    mask = torch.ones(1, seq, dtype=torch.bool)
    if padded:
        mask[0, seq - 2:] = False
    return x, enc, mask


def tiny(seed: int = 0):
    """(model, args, kwargs): `model(*args, **kwargs)` is the ordinary full forward on a small NON-SQUARE grid."""
    m = _model(seed)
    x, enc, mask = _inputs(5, 7, seed=seed + 3)
    return m, (x, torch.tensor([400.0]), enc, mask), {}


def _hide(monkeypatch, masks: dict):
    """Wrap the module's sdpa: a call whose key length is in `masks` gets that bool [L] key visibility ANDed onto its
    mask. Returns the per-length hit counts (so the test can check every wrapped stage was reached)."""
    hits = {n: 0 for n in masks}
    orig = M.sdpa

    def wrapped(q, k, v, attn_mask=None, is_causal=False):
        extra = masks.get(k.shape[-2])
        if extra is not None:
            hits[k.shape[-2]] += 1
            vis = extra.to(q.device)[None, None, None, :]
            attn_mask = vis if attn_mask is None else (attn_mask.to(torch.bool) & vis)
        return orig(q, k, v, attn_mask=attn_mask, is_causal=is_causal)

    monkeypatch.setattr(M, "sdpa", wrapped)
    return hits


def _masked_full(monkeypatch, m, x, t, enc, mask, keep, cap_len):
    """The model's own full forward with the image tokens not in `keep` hidden as keys from the noise refiner (the
    image tokens and their pads alone) and from the main blocks ([image, pads, caption]); the caption-only context
    refiner is left alone."""
    n_img = x.shape[-2] * x.shape[-1]
    pad = (-n_img) % 32
    img_vis = torch.zeros(n_img, dtype=torch.bool)
    img_vis[keep] = True
    image_stage = torch.cat([img_vis, torch.ones(pad, dtype=torch.bool)])
    joint = torch.cat([image_stage, torch.ones(cap_len, dtype=torch.bool)])
    lengths = {n_img + pad, n_img + pad + cap_len, cap_len}
    assert len(lengths) == 3, "every attention's key length must be distinct, or the wrapper masks the wrong call"
    hits = _hide(monkeypatch, {n_img + pad: image_stage, n_img + pad + cap_len: joint})
    try:
        with torch.no_grad():
            out = m(x, t, enc, mask)
    finally:
        monkeypatch.undo()
    assert hits[n_img + pad] == len(m.noise_refiner) and hits[n_img + pad + cap_len] == len(m.layers)
    return out


@pytest.mark.parametrize("padded", [False, True])
def test_keeping_every_token_is_the_full_forward(padded):
    m = _model()
    h, w = 5, 7  # 35 tokens: the model pads them to 64 on both paths
    x, enc, mask = _inputs(h, w, padded=padded)
    with torch.no_grad():
        full = m(x, torch.tensor([400.0]), enc, mask)
        kept = m(x, torch.tensor([400.0]), enc, mask, token_keep=torch.arange(h * w))
    assert kept.shape == (1, 64, 1, h * w)
    assert torch.allclose(kept.reshape(1, 64, h, w), full, atol=1e-5)


def test_a_scattered_subset_not_a_multiple_of_32():
    m = _model(1)
    h, w = 5, 7
    x, enc, mask = _inputs(h, w)
    keep = torch.tensor([2, 3, 7, 11, 12, 18, 21, 25, 29, 30, 31, 33, 34])  # 13: re-padded to 32 inside the model
    with torch.no_grad():
        out = m(x, torch.tensor([300.0]), enc, mask, token_keep=keep)
    assert out.shape == (1, 64, 1, keep.numel())
    assert torch.isfinite(out).all()


def test_positions_travel_with_the_tokens():
    m = _model(2)
    x, enc, mask = _inputs(4, 4)
    x[:, :, 0, 0] = x[:, :, 3, 3]  # the same content at the first and the last cell
    keep = torch.tensor([0, 15])
    with torch.no_grad():
        out = m(x, torch.tensor([500.0]), enc, mask, token_keep=keep)
    assert not torch.allclose(out[0, :, 0, 0], out[0, :, 0, 1], atol=1e-4)


def test_armed_taps_and_batches_are_refused():
    m = _model()
    x, enc, mask = _inputs(4, 4)
    m._rz_taps = SimpleNamespace(armed=True)
    with pytest.raises(RuntimeError, match="background_kept"):
        m(x, torch.tensor([500.0]), enc, mask, token_keep=torch.tensor([1, 2]))
    m._rz_taps = None
    with pytest.raises(ValueError, match="batch size 1"):
        m(torch.randn(2, 64, 4, 4), torch.tensor([500.0]), enc.expand(2, -1, -1), mask.expand(2, -1),
          token_keep=torch.tensor([1, 2]))


@pytest.mark.parametrize("padded", [False, True])
def test_thinned_forward_equals_a_masked_full_forward_at_scattered_tokens(monkeypatch, padded):
    """64 image tokens (4 x 16) and 32 kept: neither path adds image pad tokens, so the thinned sequence is exactly the
    full one minus the hidden tokens. Key lengths: caption 32, image 64, joint 96 (all distinct)."""
    m = _model(3)
    h, w = 4, 16
    x, enc, mask = _inputs(h, w, padded=padded)
    t = torch.tensor([650.0])
    keep = torch.tensor([1, 3, 4, 6, 9, 10, 13, 17, 18, 20, 22, 25, 27, 30, 31, 33, 34, 37, 39, 41, 42, 45, 47, 48,
                         50, 53, 54, 56, 58, 60, 61, 63])  # scattered, not a prefix, first left out, last in
    assert keep.numel() == 32
    with torch.no_grad():
        thin = m(x, t, enc, mask, token_keep=keep)
        plain = m(x, t, enc, mask)
    masked = _masked_full(monkeypatch, m, x, t, enc, mask, keep, cap_len=32)
    want = masked.flatten(2)[:, :, keep]
    assert thin.shape == (1, 64, 1, keep.numel())
    assert torch.allclose(thin[:, :, 0], want, atol=1e-5)
    # not vacuous: hiding the other tokens changes the kept tokens' prediction
    assert not torch.allclose(plain.flatten(2)[:, :, keep], want, atol=1e-3)
    # and the wrapper with nothing hidden is the model's own forward
    with torch.no_grad():
        assert torch.allclose(_masked_full(monkeypatch, m, x, t, enc, mask, torch.arange(h * w), cap_len=32), plain,
                              atol=1e-5)


def test_thinned_forward_with_image_pads_equals_a_masked_full_forward(monkeypatch):
    """K not a multiple of 32: the thinned path re-pads its 18 kept tokens with 14 x_pad_tokens at (0, 0, 0). A 5 x 10
    grid (50 tokens) gets the same 14 pads on the full path, so the two sequences hold the same pad rows at the same
    positions and the masked full forward is comparable exactly. Key lengths: caption 32, image 64, joint 96."""
    m = _model(4)
    h, w = 5, 10
    x, enc, mask = _inputs(h, w)
    t = torch.tensor([350.0])
    keep = torch.tensor([1, 2, 5, 8, 12, 15, 19, 22, 26, 27, 31, 34, 38, 40, 43, 45, 47, 49])
    assert keep.numel() == 18 and (-keep.numel()) % 32 == (-h * w) % 32 == 14
    with torch.no_grad():
        thin = m(x, t, enc, mask, token_keep=keep)
        plain = m(x, t, enc, mask)
    masked = _masked_full(monkeypatch, m, x, t, enc, mask, keep, cap_len=32)
    want = masked.flatten(2)[:, :, keep]
    assert thin.shape == (1, 64, 1, keep.numel())
    assert torch.allclose(thin[:, :, 0], want, atol=1e-5)
    assert not torch.allclose(plain.flatten(2)[:, :, keep], want, atol=1e-3)


def test_tiny_is_the_ordinary_forward():
    m, args, kwargs = tiny()
    with torch.no_grad():
        out = m(*args, **kwargs)
    assert out.shape == (1, 64, 5, 7) and torch.isfinite(out).all()
