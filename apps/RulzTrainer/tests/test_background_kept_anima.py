"""background_kept (thinning.py) on Anima: the forward's `token_keep` runs only the kept image tokens through the
self-attention, each with its own RoPE row, while the 512-row text context is cross-attended as always, and returns
the kept cells' velocity as a [1, 64, 1, K] "image". The proof: it equals a full forward whose self-attention hides the
dropped image tokens as keys (rulztrainer.anima.model.sdpa wrapped), at the kept cells. CPU only."""
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.anima import model as M  # noqa: E402
from rulztrainer.anima.model import AnimaTransformer  # noqa: E402

TINY = dict(model_channels=48, num_blocks=2, num_heads=2, crossattn_emb_channels=16, adaln_lora_dim=8, max_img_h=64,
            max_img_w=64, max_frames=8, adapter_source_dim=12, adapter_model_dim=16, adapter_heads=2, adapter_layers=1,
            adapter_vocab=40)
TEXT_ROWS = 512  # the context's key length: never equal to the tiny grids' image-token counts below


def _model(seed=0):
    m = AnimaTransformer(**TINY)
    with torch.no_grad():  # every parameter seeded with noise (no zero table hides a position or modulation bug)
        for n, p in m.named_parameters():
            g = torch.Generator().manual_seed(zlib.crc32(n.encode()) + seed)
            p.copy_(torch.randn(p.shape, generator=g) * 0.1 + (1.0 if "norm" in n else 0.0))
    return m.eval()


def _inputs(h, w, seq=6, padded=False, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 64, h, w, generator=g)
    enc = torch.randn(1, seq, 16, generator=g)
    mask = torch.ones(1, seq, dtype=torch.bool)
    if padded:
        mask[0, seq - 2:] = False
    return x, enc, mask


def tiny(seed: int = 0):
    """(model, args, kwargs): `model(*args, **kwargs)` is the ordinary full forward on a small NON-SQUARE grid."""
    m = _model(seed)
    x, enc, mask = _inputs(3, 5, seed=seed + 3)
    return m, (x, torch.tensor([400.0]), enc, mask), {}


def _masked_full(monkeypatch, m, x, t, enc, mask, keep):
    """The model's own full forward with the image tokens not in `keep` hidden as keys from every self-attention (key
    length h * w); the cross-attention to the text (key length 512) is left alone."""
    n_img = x.shape[-2] * x.shape[-1]
    assert n_img != TEXT_ROWS, "the wrapper tells the self-attention from the cross-attention by key length"
    vis = torch.zeros(n_img, dtype=torch.bool)
    vis[keep] = True
    hits = {"self": 0, "cross": 0}
    orig = M.sdpa

    def wrapped(q, k, v, attn_mask=None, is_causal=False):
        if k.shape[-2] == n_img:
            hits["self"] += 1
            v_mask = vis.to(q.device)[None, None, None, :]
            attn_mask = v_mask if attn_mask is None else (attn_mask.to(torch.bool) & v_mask)
        elif k.shape[-2] == TEXT_ROWS:
            hits["cross"] += 1
        return orig(q, k, v, attn_mask=attn_mask, is_causal=is_causal)

    monkeypatch.setattr(M, "sdpa", wrapped)
    try:
        with torch.no_grad():
            out = m(x, t, enc, mask)
    finally:
        monkeypatch.undo()
    assert hits == {"self": len(m.blocks), "cross": len(m.blocks)}
    return out


@pytest.mark.parametrize("padded", [False, True])
def test_keeping_every_token_is_the_full_forward(padded):
    m = _model()
    h, w = 3, 5
    x, enc, mask = _inputs(h, w, padded=padded)
    with torch.no_grad():
        full = m(x, torch.tensor([400.0]), enc, mask)
        kept = m(x, torch.tensor([400.0]), enc, mask, token_keep=torch.arange(h * w))
    assert kept.shape == (1, 64, 1, h * w)
    assert torch.allclose(kept.reshape(1, 64, h, w), full, atol=1e-5)


def test_a_scattered_subset():
    m = _model(1)
    h, w = 4, 6
    x, enc, mask = _inputs(h, w)
    keep = torch.tensor([2, 3, 7, 11, 12, 18, 21, 23])  # not a prefix, first left out, last in
    with torch.no_grad():
        out = m(x, torch.tensor([300.0]), enc, mask, token_keep=keep)
    assert out.shape == (1, 64, 1, keep.numel())
    assert torch.isfinite(out).all()


def test_positions_travel_with_the_tokens():
    m = _model(2)
    x, enc, mask = _inputs(4, 4)
    x[:, :, 0, 0] = x[:, :, 3, 3]  # the same content at the first and the last cell
    # a third, different token: the self-attention is image-only, so with the two equal tokens alone every attention
    # would average two equal values and no position could show; the third sits at different offsets from each
    keep = torch.tensor([0, 6, 15])
    with torch.no_grad():
        out = m(x, torch.tensor([500.0]), enc, mask, token_keep=keep)
    assert not torch.allclose(out[0, :, 0, 0], out[0, :, 0, 2], atol=1e-4)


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
    m = _model(3)
    h, w = 4, 6  # 24 image tokens; the context is 512 rows
    x, enc, mask = _inputs(h, w, padded=padded)
    t = torch.tensor([650.0])
    keep = torch.tensor([1, 4, 5, 9, 13, 14, 20, 23])  # scattered, not a prefix, first left out, last in
    with torch.no_grad():
        thin = m(x, t, enc, mask, token_keep=keep)
        plain = m(x, t, enc, mask)
    masked = _masked_full(monkeypatch, m, x, t, enc, mask, keep)
    want = masked.flatten(2)[:, :, keep]
    assert thin.shape == (1, 64, 1, keep.numel())
    assert torch.allclose(thin[:, :, 0], want, atol=1e-5)
    # not vacuous: hiding the other tokens changes the kept tokens' prediction
    assert not torch.allclose(plain.flatten(2)[:, :, keep], want, atol=1e-3)
    # and the wrapper with nothing hidden is the model's own forward
    assert torch.allclose(_masked_full(monkeypatch, m, x, t, enc, mask, torch.arange(h * w)), plain, atol=1e-5)


def test_tiny_is_the_ordinary_forward():
    m, args, kwargs = tiny()
    with torch.no_grad():
        out = m(*args, **kwargs)
    assert out.shape == (1, 64, 3, 5) and torch.isfinite(out).all()
