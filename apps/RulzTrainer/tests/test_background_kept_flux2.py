"""background_kept (thinning.py) on FLUX.2 Klein (9B and 4B shapes, one class): the forward on kept image tokens equals
a full forward whose attention hides the dropped tokens, keeping every token is the full forward, positions travel
with the tokens, and batches and armed attention taps are refused."""
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.flux2 import model as M  # noqa: E402
from rulztrainer.flux2.model import Flux2KleinTransformer  # noqa: E402

TINY_9B = dict(in_channels=16, context_in_dim=24, hidden_size=32, num_heads=2, depth=2, depth_single_blocks=3,
               axes_dim=(4, 4, 4, 4), timestep_channels=32)
TINY_4B = dict(in_channels=16, context_in_dim=20, hidden_size=48, num_heads=3, depth=1, depth_single_blocks=2,
               axes_dim=(4, 4, 4, 4), timestep_channels=32)
H, W, TEXT = 4, 5, 6  # 20 image tokens, 6 text rows, 26 joint: every key length is distinct
T = torch.tensor([650.0])
CONFIGS = {"9b": TINY_9B, "4b": TINY_4B}


def _model(cfg, seed=0):
    torch.manual_seed(seed)
    m = Flux2KleinTransformer(**cfg).float()
    with torch.no_grad():  # zero-initialised tables would hide position and modulation bugs
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.1)
    return m.eval()


def _build(cfg, seed):
    m = _model(cfg, seed)
    g = torch.Generator().manual_seed(seed + 100)
    x = torch.randn(1, 16, H, W, generator=g)
    enc = torch.randn(1, TEXT, cfg["context_in_dim"], generator=g)
    return m, (x, T, enc, None), {}


def tiny(seed: int = 0):
    """(model, args, kwargs): `model(*args, **kwargs)` is the ordinary full forward on a small NON-SQUARE grid (9B
    shape)."""
    return _build(TINY_9B, seed)


def tiny_4b(seed: int = 0):
    """The same for the 4B shape (other width, heads, depth and text size)."""
    return _build(TINY_4B, seed)


@contextmanager
def hiding(vis_img: torch.Tensor, text_len=TEXT):
    """Patch the module's sdpa so every joint attention cannot see the dropped image tokens as keys."""
    real = M.sdpa
    n_img = vis_img.numel()

    def wrapped(q, k, v, attn_mask=None, is_causal=False):
        assert k.shape[2] == text_len + n_img  # FLUX.2 only has joint attention
        extra = torch.cat([torch.ones(text_len, dtype=torch.bool), vis_img])[None, None, None, :]
        mask = extra if attn_mask is None else (attn_mask.to(torch.bool) & extra)
        return real(q, k, v, attn_mask=mask, is_causal=is_causal)

    M.sdpa = wrapped
    try:
        yield
    finally:
        M.sdpa = real


@pytest.mark.parametrize("size", ["9b", "4b"])
def test_keeping_every_token_is_the_full_forward(size):
    m, (x, t, enc, mask), _ = _build(CONFIGS[size], 1)
    with torch.no_grad():
        full = m(x, t, enc, mask)
        kept = m(x, t, enc, mask, token_keep=torch.arange(H * W))
    assert kept.shape == (1, 16, 1, H * W)
    assert torch.allclose(kept.reshape(1, 16, H, W), full, atol=1e-5)


@pytest.mark.parametrize("size", ["9b", "4b"])
def test_thinned_forward_equals_a_masked_full_forward_at_scattered_tokens(size):
    m, (x, t, enc, mask), _ = _build(CONFIGS[size], 2)
    keep = torch.tensor([1, 4, 5, 9, 13, 14, 17, 19])  # scattered, leaves token 0 out, last token included
    vis = torch.zeros(H * W, dtype=torch.bool)
    vis[keep] = True
    with torch.no_grad():
        thin = m(x, t, enc, mask, token_keep=keep)
        plain = m(x, t, enc, mask)
        with hiding(vis):
            masked = m(x, t, enc, mask)
        with hiding(torch.ones(H * W, dtype=torch.bool)):  # nothing hidden: the wrapper is the identity
            same = m(x, t, enc, mask)
    want = masked.flatten(2)[:, :, keep]
    assert thin.shape == (1, 16, 1, keep.numel()) and bool(torch.isfinite(thin).all())
    assert torch.allclose(thin[:, :, 0], want, atol=1e-5)
    assert torch.allclose(same, plain, atol=1e-6)
    # not vacuous: hiding the other tokens changes the kept tokens' prediction
    assert not torch.allclose(plain.flatten(2)[:, :, keep], want, atol=1e-3)


@pytest.mark.parametrize("size", ["9b", "4b"])
def test_positions_travel_with_the_tokens(size):
    m, (x, t, enc, _), _ = _build(CONFIGS[size], 3)
    x = x.clone()
    x[:, :, 0, 0] = x[:, :, H - 1, W - 1]  # the same content at the first and the last cell
    keep = torch.tensor([0, H * W - 1])
    with torch.no_grad():
        out = m(x, t, enc, None, token_keep=keep)
    assert not torch.allclose(out[0, :, 0, 0], out[0, :, 0, 1], atol=1e-4)


@pytest.mark.parametrize("size", ["9b", "4b"])
def test_armed_taps_and_batches_are_refused(size):
    m, (x, t, enc, _), _ = _build(CONFIGS[size], 0)
    m._rz_taps = SimpleNamespace(armed=True)
    with pytest.raises(RuntimeError, match="background_kept"):
        m(x, t, enc, None, token_keep=torch.tensor([0, 3]))
    m._rz_taps = None
    with pytest.raises(ValueError, match="batch size 1"):
        m(x.repeat(2, 1, 1, 1), t, enc.repeat(2, 1, 1), None, token_keep=torch.tensor([0, 3]))
