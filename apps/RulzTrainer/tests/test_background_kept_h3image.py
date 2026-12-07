"""background_kept (thinning.py) on MiniMax-H3-Image: the forward's `token_keep` runs only the kept 2x2 tokens, each at
its own (L, h, w) position, and returns their cells' negated velocity as a [1, 24, 1, 4K] "image" in
thinning.token_cells' order (token, then dy, then dx). The proof: keeping every token is the full forward read through
token_cells, and a thinned forward equals a full forward whose attention hides the dropped image tokens as keys
(rulztrainer.h3.model.sdpa wrapped), at the kept tokens' cells. The video model (MiniMax H3) shares the file and must
not change: tiny_video gives its clip forward for a comparison with main. CPU only."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import thinning  # noqa: E402
from rulztrainer.h3 import convert as C  # noqa: E402
from rulztrainer.h3 import model as M  # noqa: E402
from rulztrainer.h3.model import MiniMaxH3Transformer  # noqa: E402

TINY_D = dict(num_attention_heads=2, attention_head_dim=32, hidden_size=48, num_layers=2, num_refiner_layers=1,
              ffn_dim=64, in_channels=24, audio_in_channels=32, patch_size=(1, 2, 2), text_dim=40, freq_dim=256,
              time_embed_hidden_dim=56, time_embed_dim=24, rope_freq_dim=4, rope_theta=10000.0)
GRID = [1.0, 0.8, 0.45, 0.0]  # 3 PDD heads; sigma 0.6 trains head 1 (an offset block on top of head 0)
TINY = {**C.diffusers_config_to_port({**TINY_D, "num_pdd_heads": 3}, audio=False), "pdd_sigmas": GRID}
TINY_VIDEO = C.diffusers_config_to_port(TINY_D)  # MiniMax H3, the video + audio model
H, W = 6, 10  # cells: 3 x 5 tokens (non-square)
WT = W // 2
T = torch.tensor([600.0])


def _model(seed=0, config=TINY):
    torch.manual_seed(seed)
    m = MiniMaxH3Transformer(**config).float()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():  # every parameter (zero tables would hide position and modulation bugs)
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.1 + (1.0 if p.ndim == 1 else 0.0))
    return m.eval()


def _inputs(h=H, w=W, seq=7, padded=False, seed=3, frames=None):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 24, h, w, generator=g) if frames is None else torch.randn(1, 24, frames, h, w, generator=g)
    enc = torch.randn(1, seq, 40, generator=g)
    mask = torch.ones(1, seq, dtype=torch.bool)
    if padded:
        mask[0, seq - 2:] = False
    return x, enc, mask


def tiny(seed: int = 0):
    """(model, args, kwargs): `model(*args, **kwargs)` is the ordinary full forward on a 6 x 10 cell grid (a new model,
    no forward run on it)."""
    m = _model(seed)
    x, enc, mask = _inputs(seed=seed + 3)
    return m, (x, T.clone(), enc, mask), {}


def tiny_video(seed: int = 0):
    """(model, args, kwargs): MiniMax H3's (video + audio) full forward on a short clip (2 latent frames = 5 pixel
    frames), its placeholder audio drawn from the model's starting counter."""
    m = _model(seed, TINY_VIDEO)
    x, enc, mask = _inputs(4, 6, seed=seed + 3, frames=2)
    return m, (x, T.clone(), enc, mask), {}


def _hide(monkeypatch, masks: dict):
    """Wrap the module's sdpa: a call whose key length is in `masks` gets that bool [L] key visibility ANDed onto its
    mask. Returns the per-length hit counts."""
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


def _masked_full(monkeypatch, m, x, t, enc, mask, keep):
    """The model's own full forward with the image tokens not in `keep` hidden as keys from the blocks ([text | image]);
    the text-only token refiner is left alone."""
    n_tok = (x.shape[-2] // 2) * (x.shape[-1] // 2)
    text_len = enc.shape[1]
    vis = torch.zeros(n_tok, dtype=torch.bool)
    vis[keep] = True
    joint = torch.cat([torch.ones(text_len, dtype=torch.bool), vis])
    assert text_len != text_len + n_tok
    hits = _hide(monkeypatch, {text_len + n_tok: joint})
    try:
        with torch.no_grad():
            out = m(x, t, enc, mask)
    finally:
        monkeypatch.undo()
    assert hits[text_len + n_tok] == len(m.blocks)
    return out


@pytest.mark.parametrize("padded", [False, True])
def test_keeping_every_token_is_the_full_forward_read_through_token_cells(padded):
    m = _model()
    x, enc, mask = _inputs(padded=padded)
    n_tok = (H // 2) * WT
    with torch.no_grad():
        full = m(x, T, enc, mask)
        kept = m(x, T, enc, mask, token_keep=torch.arange(n_tok))
    assert kept.shape == (1, 24, 1, 4 * n_tok) and kept.dtype == torch.float32
    cells = thinning.token_cells(torch.arange(n_tok), WT, 2)
    assert torch.allclose(kept, thinning.take(full, cells), atol=1e-5)
    # the order matters: the plain cell order is another tensor
    assert not torch.allclose(kept, full.flatten(2).unsqueeze(2), atol=1e-3)


def test_a_scattered_subset():
    m = _model(1)
    x, enc, mask = _inputs()
    keep = torch.tensor([2, 3, 7, 9, 12, 14])  # token 0 left out, the last token in
    with torch.no_grad():
        out = m(x, T, enc, mask, token_keep=keep)
    assert out.shape == (1, 24, 1, 4 * keep.numel()) and torch.isfinite(out).all()


def test_positions_travel_with_the_tokens():
    m = _model(2)
    x, enc, mask = _inputs(4, 4)
    x[:, :, 0:2, 0:2] = x[:, :, 2:4, 2:4]  # the same 2x2 content in the first and the last token
    with torch.no_grad():
        out = m(x, T, enc, mask, token_keep=torch.tensor([0, 3]))
    assert not torch.allclose(out[0, :, 0, 0:4], out[0, :, 0, 4:8], atol=1e-4)


def test_the_refusals():
    m = _model()
    x, enc, mask = _inputs()
    keep = torch.tensor([0, 3])
    with pytest.raises(ValueError, match="batch size 1"):
        m(x.expand(2, -1, -1, -1), T, enc.expand(2, -1, -1), mask.expand(2, -1), token_keep=keep)
    with pytest.raises(ValueError, match="clip"):
        m(x[:, :, None].expand(-1, -1, 2, -1, -1), T, enc, mask, token_keep=keep)
    with pytest.raises(ValueError, match="even latent grid"):
        m(x[:, :, :5], T, enc, mask, token_keep=keep)
    with pytest.raises(ValueError, match="placeholder"):
        m(x, T, enc, mask, token_keep=keep, return_audio=True)
    with pytest.raises(ValueError, match="placeholder"):
        m(x, T, enc, mask, token_keep=keep, audio_states=torch.zeros(1, 4, 32))
    m._rz_taps = SimpleNamespace(armed=True)
    with pytest.raises(RuntimeError, match="background_kept"):
        m(x, T, enc, mask, token_keep=keep)


def test_unarmed_taps_get_no_grid_on_a_thinned_forward():
    m = _model()
    x, enc, mask = _inputs()
    m._rz_taps = SimpleNamespace(armed=False)
    with torch.no_grad():
        m(x, T, enc, mask, token_keep=torch.tensor([1, 4, 14]))
    assert all(getattr(b.attn, "rz_grid", None) is None for b in m.blocks)
    with torch.no_grad():
        m(x, T, enc, mask)  # (the full forward still sets it, as before)
    assert all(b.attn.rz_grid == (7, 3, 5) for b in m.blocks)
    with torch.no_grad():  # ... and a thinned forward clears the grid a full one left: the kept tokens are no grid
        m(x, T, enc, mask, token_keep=torch.tensor([1, 4, 14]))
    assert all(b.attn.rz_grid is None for b in m.blocks)


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("t", [900.0, 600.0, 300.0])  # PDD heads 0, 1 and 2 of GRID (head 0 full, the others offsets)
def test_thinned_forward_equals_a_masked_full_forward(monkeypatch, padded, t):
    """Key lengths: the token refiner's 7 (text), the blocks' 7 + 15 = 22."""
    m = _model(3)
    x, enc, mask = _inputs(padded=padded)
    t = torch.tensor([t])
    keep = torch.tensor([1, 2, 4, 6, 9, 10, 13, 14])  # scattered, token 0 left out, the last token in
    with torch.no_grad():
        thin = m(x, t, enc, mask, token_keep=keep)
        plain = m(x, t, enc, mask)
    masked = _masked_full(monkeypatch, m, x, t, enc, mask, keep)
    cells = thinning.token_cells(keep, WT, 2)
    want = thinning.take(masked, cells)
    assert thin.shape == (1, 24, 1, 4 * keep.numel())
    assert torch.allclose(thin, want, atol=1e-5)
    # not vacuous: hiding the other tokens changes the kept tokens' prediction
    assert not torch.allclose(thinning.take(plain, cells), want, atol=1e-3)
    # and the wrapper with nothing hidden is the model's own forward
    assert torch.allclose(_masked_full(monkeypatch, m, x, t, enc, mask, torch.arange(15)), plain, atol=1e-5)


def test_the_trainers_draw_forward_and_loss_run_together(monkeypatch):
    """What work_batch chains (trainer.py), on the real pieces: Trainer._draw_keep picks the tokens from the region
    maps at the arch's text length, Trainer._forward hands them to the model at sigma * 1000, and the loss reads the
    kept tokens' cells from the target, the weights and the prior map."""
    from rulztrainer.archs import arch_by_name
    from rulztrainer.dataset import RegionBatch
    from rulztrainer.losses import elementwise_loss
    from rulztrainer.trainer import Trainer

    arch = arch_by_name("minimax_h3_image")
    h, w = 16, 24  # cells: 8 x 12 tokens
    m = _model(6)
    latents, enc, mask = _inputs(h, w, padded=True, seed=11)
    noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(12))
    sigma = torch.tensor([0.6])
    noisy, target = (1 - sigma) * latents + sigma * noise, noise - latents
    subject = torch.zeros(h, w, dtype=torch.bool)
    subject[5:8, 9:12] = True  # (off the token borders: its tokens hold background cells too)
    weight = torch.where(subject, 3.0, 0.3)[None, None]
    regions = RegionBatch(weight / weight.mean(), (~subject)[None, None], [SimpleNamespace(has_person=True)], ["t"])
    fake = SimpleNamespace(cfg=SimpleNamespace(seed=5, has_edit_data=lambda: False), arch=arch,
                           thin_stats=thinning.Stats("quarter"))
    Trainer._draw_keep(fake, regions, arch.thin_text_len(enc, mask), 0.25, 1, 0)
    tk, keep = regions.token_keep, regions.keep
    assert tk is not None and 0 < tk.numel() < 96 and keep.numel() == 4 * tk.numel()
    with torch.no_grad():
        pred = Trainer._forward(fake, m, noisy, sigma * 1000.0, enc, mask, None, edit_batch=False, keep=tk).float()
    tgt = thinning.take(target, keep)
    assert pred.shape == tgt.shape == (1, 24, 1, keep.numel())
    # the cells the loss reads are the cells the model returned: the full forward with the other tokens hidden
    masked = thinning.take(_masked_full(monkeypatch, m, noisy, sigma * 1000.0, enc, mask, tk), keep)
    assert torch.allclose(pred, masked, atol=1e-5)
    sq = elementwise_loss("mse", pred, tgt, thinning.take(latents, keep), thinning.take(noise, keep), sigma)
    wmap = thinning.kept_weight(regions.weight, keep)
    per = (sq * wmap).mean(dim=tuple(range(1, sq.ndim)))
    assert wmap.mean().item() == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(per[0], ((masked - tgt).pow(2) * wmap).mean(), rtol=1e-4)
    prior_cells = thinning.take(regions.prior, keep)  # the prior-preservation map over the same cells
    assert prior_cells.shape == (1, 1, 1, keep.numel()) and bool(prior_cells.any()) and not bool(prior_cells.all())


def test_the_pdd_heads_differ():
    m = _model(3)
    x, enc, mask = _inputs()
    keep = torch.tensor([1, 2, 4, 6, 9, 10, 13, 14])
    with torch.no_grad():  # (so the three timesteps above really run three heads)
        outs = [m(x, torch.tensor([t]), enc, mask, token_keep=keep) for t in (900.0, 600.0, 300.0)]
    # the head blocks each sigma blends (block 0 is head 0 in full, the others are offsets from it)
    weights = [tuple(m.pdd_weights(torch.tensor([s]), None)[0].tolist()) for s in (0.9, 0.6, 0.3)]
    assert len(set(weights)) == 3 and all(len(w) == 3 for w in weights)
    assert not torch.allclose(outs[0], outs[1], atol=1e-3) and not torch.allclose(outs[1], outs[2], atol=1e-3)


def test_model_split_hands_a_thinned_forward_over():
    from rulztrainer.multigpu import split_model

    m = _model(5)
    x, enc, mask = _inputs(padded=True)
    keep = torch.tensor([0, 3, 4, 8, 11, 14])
    with torch.no_grad():
        want = m(x, T, enc, mask, token_keep=keep)
        split_model(m, ["cpu", "cpu"])  # same device twice: exercises the hand-off path
        assert torch.equal(m(x, T, enc, mask, token_keep=keep), want)


def test_gradient_checkpointing_gives_the_same_gradients_on_a_thinned_forward():
    x, enc, mask = _inputs()
    keep = torch.tensor([1, 2, 6, 9, 13])
    grads = []
    for checkpointing in (False, True):
        m = _model(6).train()
        m.gradient_checkpointing = checkpointing
        for p in m.parameters():
            p.requires_grad_(True)
        m(x, T, enc, mask, token_keep=keep).pow(2).mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.blocks.parameters())
        grads.append([p.grad.clone() for p in m.parameters() if p.grad is not None])
    assert len(grads[0]) == len(grads[1])
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-5) for a, b in zip(*grads))


def test_tiny_is_the_ordinary_forward():
    m, args, kwargs = tiny()
    with torch.no_grad():
        out = m(*args, **kwargs)
    assert out.shape == (1, 24, H, W) and torch.isfinite(out).all()


def test_tiny_video_is_the_ordinary_clip_forward():
    m, args, kwargs = tiny_video()
    assert m.has_audio and m.audio_noise_seed == 0
    with torch.no_grad():
        out = m(*args, **kwargs)
    assert out.shape == (1, 24, 2, 4, 6) and torch.isfinite(out).all() and m.audio_noise_seed == 1
