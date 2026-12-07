"""background_kept (thinning.py) on FLUX 3 Klein: the forward on kept image tokens equals a full forward whose attention
hides the dropped tokens (the image-only mode blocks included), keeping every token is the full forward, positions
travel with the tokens, and batches and armed attention taps are refused."""
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.flux3 import model as M  # noqa: E402
from rulztrainer.flux3.model import Flux3KleinTransformer  # noqa: E402

TINY = dict(in_channels=16, num_layers=2, num_single_layers=3, attention_head_dim=16, num_attention_heads=2,
            joint_attention_dim=24, timestep_channels=32, mlp_ratio=3.0, axes_dims_rope=(4, 4, 4, 4))
H, W, TEXT = 4, 5, 6  # 20 image tokens, 6 text rows, 26 joint: every key length is distinct
T = torch.tensor([650.0])


def _model(seed=0):
    torch.manual_seed(seed)
    m = Flux3KleinTransformer(**TINY).float()
    with torch.no_grad():  # zero-initialised tables would hide position and modulation bugs
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.1)
    return m.eval()


def tiny(seed: int = 0):
    """(model, args, kwargs): `model(*args, **kwargs)` is the ordinary full forward on a small NON-SQUARE grid."""
    m = _model(seed)
    g = torch.Generator().manual_seed(seed + 100)
    x = torch.randn(1, 16, H, W, generator=g)
    enc = torch.randn(1, TEXT, 24, generator=g)
    return m, (x, T, enc, None), {}


def _inputs(seed=1, padded=False):
    m, (x, t, enc, _), _ = tiny(seed)
    mask = torch.ones(1, TEXT, dtype=torch.bool)
    if padded:
        mask[0, 4:] = False
    return m, x, t, enc, mask


@contextmanager
def hiding(vis_img: torch.Tensor, text_len=TEXT):
    """Patch the module's sdpa so every attention over image tokens cannot see the dropped ones as keys."""
    real = M.sdpa
    n_img = vis_img.numel()

    def wrapped(q, k, v, attn_mask=None, is_causal=False):
        length = k.shape[2]
        if length == n_img:
            extra = vis_img
        elif length == text_len + n_img:
            extra = torch.cat([torch.ones(text_len, dtype=torch.bool), vis_img])
        else:
            assert length == text_len
            return real(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        extra = extra[None, None, None, :]
        mask = extra if attn_mask is None else (attn_mask.to(torch.bool) & extra)
        return real(q, k, v, attn_mask=mask, is_causal=is_causal)

    M.sdpa = wrapped
    try:
        yield
    finally:
        M.sdpa = real


@pytest.mark.parametrize("padded", [False, True])
def test_keeping_every_token_is_the_full_forward(padded):
    m, x, t, enc, mask = _inputs(padded=padded)
    with torch.no_grad():
        full = m(x, t, enc, mask)
        kept = m(x, t, enc, mask, token_keep=torch.arange(H * W))
    assert kept.shape == (1, 16, 1, H * W)
    assert torch.allclose(kept.reshape(1, 16, H, W), full, atol=1e-5)


@pytest.mark.parametrize("padded", [False, True])
def test_thinned_forward_equals_a_masked_full_forward_at_scattered_tokens(padded):
    m, x, t, enc, mask = _inputs(2, padded)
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


def test_positions_travel_with_the_tokens():
    m, x, t, enc, _ = _inputs(3)
    x = x.clone()
    x[:, :, 0, 0] = x[:, :, H - 1, W - 1]  # the same content at the first and the last cell
    keep = torch.tensor([0, H * W - 1])
    with torch.no_grad():
        out = m(x, t, enc, None, token_keep=keep)
    assert not torch.allclose(out[0, :, 0, 0], out[0, :, 0, 1], atol=1e-4)


def test_armed_taps_and_batches_are_refused():
    m, x, t, enc, _ = _inputs()
    m._rz_taps = SimpleNamespace(armed=True)
    with pytest.raises(RuntimeError, match="background_kept"):
        m(x, t, enc, None, token_keep=torch.tensor([0, 3]))
    m._rz_taps = None
    with pytest.raises(ValueError, match="batch size 1"):
        m(x.repeat(2, 1, 1, 1), t, enc.repeat(2, 1, 1), None, token_keep=torch.tensor([0, 3]))
