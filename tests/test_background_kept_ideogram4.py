"""background_kept on Ideogram 4 (rulztrainer/thinning.py): the forward on kept image tokens (one token per 16 px
cell, each at its own absolute position, the output negated as in the full path) is a full forward whose attention
hides the dropped tokens; keeping every token is the ordinary forward, with a caption and with none."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.ideogram4 import model as IM  # noqa: E402
from rulztrainer.ideogram4.model import Ideogram4Transformer  # noqa: E402

TINY = dict(in_channels=16, num_layers=2, attention_head_dim=64, num_attention_heads=2, intermediate_size=96,
            adaln_dim=32, llm_features_dim=40, rope_theta=5_000_000, mrope_section=(6, 5, 5), norm_eps=1e-5)
H, W, TEXT = 5, 6, 7  # non-square grid; 7 text rows, 30 image tokens, 37 joint


def _model(seed=0):
    torch.manual_seed(seed)
    m = Ideogram4Transformer(**TINY).float()
    with torch.no_grad():  # random weights under which text, positions and gates all move the output
        for n, p in m.named_parameters():
            if n.endswith(("norm1.weight", "norm2.weight", "norm_q.weight", "norm_k.weight", "llm_cond_norm.weight")):
                p.normal_(1.0, 0.2)
            elif p.abs().sum() == 0 or "bias" in n or "embed_image_indicator" in n:
                p.normal_(0, 0.1)
            else:
                p.normal_(0, 0.5 if "adaln_modulation" in n else 0.05)
    return m.eval()


def tiny(seed: int = 0):
    """(model, args, kwargs): `model(*args, **kwargs)` is the ordinary full forward on a small NON-SQUARE grid."""
    m = _model(seed)
    g = torch.Generator().manual_seed(seed + 100)
    x = torch.randn(1, 16, H, W, generator=g)
    enc = torch.randn(1, TEXT, 40, generator=g)
    return m, (x, torch.tensor([650.0]), enc, None), {}


def _padded_mask(n_real=5):
    mask = torch.ones(1, TEXT, dtype=torch.bool)
    mask[0, n_real:] = False
    return mask


@pytest.mark.parametrize("padded", [False, True])
def test_keeping_every_token_is_the_full_forward(padded):
    m, (x, t, enc, _), _ = tiny()
    mask = _padded_mask() if padded else torch.ones(1, TEXT, dtype=torch.bool)
    with torch.no_grad():
        full = m(x, t, enc, mask)
        kept = m(x, t, enc, mask, token_keep=torch.arange(H * W))
    assert kept.shape == (1, 16, 1, H * W)
    assert torch.allclose(kept.reshape(1, 16, H, W), full, atol=1e-5)


def test_empty_caption_runs_on_the_image_alone():
    m, (x, t, _, _), _ = tiny(4)
    enc = torch.zeros(1, 0, 40)
    mask = torch.ones(1, 0, dtype=torch.bool)
    keep = torch.tensor([1, 4, 5, 9, 13, 14, 20, 22, 27, 29])
    with torch.no_grad():
        full = m(x, t, enc, mask)
        kept = m(x, t, enc, mask, token_keep=torch.arange(H * W))
        thin = m(x, t, enc, None, token_keep=keep)
    assert torch.allclose(kept.reshape(1, 16, H, W), full, atol=1e-5)
    assert thin.shape == (1, 16, 1, keep.numel()) and torch.isfinite(thin).all()


def test_scattered_subset_runs():
    m, (x, t, enc, _), _ = tiny(1)
    keep = torch.tensor([1, 4, 5, 9, 13, 14, 20, 22, 27, 29])  # not a prefix, leaves out 0, includes the last
    with torch.no_grad():
        out = m(x, t, enc, None, token_keep=keep)
    assert out.shape == (1, 16, 1, keep.numel()) and torch.isfinite(out).all()


def test_positions_travel_with_the_tokens():
    m, (x, t, enc, _), _ = tiny(2)
    x = x.clone()
    x[:, :, 0, 0] = x[:, :, H - 1, W - 1]  # the same content at the first and the last cell
    with torch.no_grad():
        out = m(x, t, enc, None, token_keep=torch.tensor([0, H * W - 1]))
    assert not torch.allclose(out[0, :, 0, 0], out[0, :, 0, 1], atol=1e-4)


def test_refusals():
    m, (x, t, enc, _), _ = tiny()
    m._rz_taps = SimpleNamespace(armed=True)
    with pytest.raises(RuntimeError, match="background_kept"):
        m(x, t, enc, None, token_keep=torch.tensor([0, 3]))
    m._rz_taps = None
    with pytest.raises(ValueError, match="batch size 1"):
        m(x.repeat(2, 1, 1, 1), t, enc.repeat(2, 1, 1), None, token_keep=torch.tensor([0, 3]))


@pytest.mark.parametrize("padded", [False, True])
def test_thinned_forward_equals_the_full_forward_with_dropped_tokens_hidden(padded, monkeypatch):
    m, (x, t, enc, _), _ = tiny(3)
    mask = _padded_mask() if padded else None
    keep = torch.tensor([1, 4, 5, 9, 13, 14, 20, 22, 27, 29])  # scattered, not a prefix, last token included
    full_len = TEXT + H * W
    assert len({TEXT, keep.numel(), H * W, full_len}) == 4  # every key length is distinct
    vis = torch.ones(1, 1, 1, full_len, dtype=torch.bool)
    vis[..., TEXT:] = False
    vis[..., TEXT + keep] = True
    real_sdpa = IM.sdpa
    hide = {"on": False}

    def wrapped(q, k, v, attn_mask=None, is_causal=False):
        if hide["on"] and k.shape[2] == full_len:  # the single joint attention
            attn_mask = vis if attn_mask is None else (attn_mask & vis)
        return real_sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal)

    monkeypatch.setattr(IM, "sdpa", wrapped)
    with torch.no_grad():
        thin = m(x, t, enc, mask, token_keep=keep)
        plain = m(x, t, enc, mask)
        hide["on"] = True
        masked = m(x, t, enc, mask)
        hide["on"] = False
    want = masked.flatten(2)[:, :, keep]
    assert thin.shape == (1, 16, 1, keep.numel())
    assert torch.allclose(thin[:, :, 0], want, atol=1e-5)
    # not vacuous: hiding the other tokens changes the kept tokens' prediction
    assert not torch.allclose(plain.flatten(2)[:, :, keep], want, atol=1e-3)


def test_empty_caption_thinned_equals_masked_full(monkeypatch):
    m, (x, t, _, _), _ = tiny(5)
    enc = torch.zeros(1, 0, 40)
    keep = torch.tensor([2, 3, 8, 15, 21, 29])
    vis = torch.zeros(1, 1, 1, H * W, dtype=torch.bool)
    vis[..., keep] = True
    real_sdpa = IM.sdpa
    hide = {"on": False}

    def wrapped(q, k, v, attn_mask=None, is_causal=False):
        if hide["on"]:
            attn_mask = vis if attn_mask is None else (attn_mask & vis)
        return real_sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal)

    monkeypatch.setattr(IM, "sdpa", wrapped)
    with torch.no_grad():
        thin = m(x, t, enc, None, token_keep=keep)
        plain = m(x, t, enc, None)
        hide["on"] = True
        masked = m(x, t, enc, None)
    want = masked.flatten(2)[:, :, keep]
    assert torch.allclose(thin[:, :, 0], want, atol=1e-5)
    assert not torch.allclose(plain.flatten(2)[:, :, keep], want, atol=1e-3)  # not vacuous
