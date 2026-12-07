"""background_kept (thinning.py) on P-H3-Image: H3's transformer with its audio stream, so the sequence is
[text | 4 silent-audio rows | image]. The forward's `token_keep` runs only the kept 2x2 tokens (the audio rows stay, at
their own positions) and returns their cells' negated velocity as a [1, 24, 1, 4K] "image" in thinning.token_cells'
order. The audio rows are noise drawn from the model's own counter (audio_noise_seed, one draw per forward), so every
forward compared with another runs inside same_placeholder_noise with one seed; a thinned forward draws exactly as a
full one does (test f). The proof is the H3 Image one: all kept == the full forward through token_cells, and a thinned
forward == a full forward whose attention hides the dropped image tokens as keys (the audio rows visible). CPU only."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import thinning  # noqa: E402
from rulztrainer.h3 import convert as C  # noqa: E402
from rulztrainer.h3 import model as M  # noqa: E402
from rulztrainer.h3.model import MiniMaxH3Transformer, same_placeholder_noise  # noqa: E402
from rulztrainer.ph3 import loading as PL  # noqa: E402

TINY = C.diffusers_config_to_port(dict(num_attention_heads=2, attention_head_dim=32, hidden_size=48, num_layers=2,
                                       num_refiner_layers=1, ffn_dim=64, in_channels=24, audio_in_channels=32,
                                       patch_size=(1, 2, 2), text_dim=40, freq_dim=256, time_embed_hidden_dim=56,
                                       time_embed_dim=24, rope_freq_dim=4, rope_theta=10000.0))
H, W = 6, 10  # cells: 3 x 5 tokens (non-square)
WT = W // 2
T = torch.tensor([600.0])
N_AUDIO = 4
SEED = 1234  # the placeholder noise every compared forward draws


def _model(seed=0):
    torch.manual_seed(seed)
    m = MiniMaxH3Transformer(**TINY).float()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():  # every parameter (zero tables would hide position and modulation bugs)
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.1 + (1.0 if p.ndim == 1 else 0.0))
    return PL.configure(m.eval())


def _inputs(h=H, w=W, seq=7, padded=False, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 24, h, w, generator=g)
    enc = torch.randn(1, seq, 40, generator=g)
    mask = torch.ones(1, seq, dtype=torch.bool)
    if padded:
        mask[0, seq - 2:] = False
    return x, enc, mask


def tiny(seed: int = 0):
    """(model, args, kwargs): `model(*args, **kwargs)` is the ordinary full forward on a 6 x 10 cell grid (a new model
    configured as P-H3 runs it, no forward run on it: its placeholder counter at its start)."""
    m = _model(seed)
    x, enc, mask = _inputs(seed=seed + 3)
    return m, (x, T.clone(), enc, mask), {}


def _run(m, *args, **kwargs):
    with torch.no_grad(), same_placeholder_noise(m, SEED):
        return m(*args, **kwargs)


def _hide(monkeypatch, masks: dict):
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
    """The full forward (placeholder seed SEED) with the image tokens not in `keep` hidden as keys from the blocks
    ([text | audio | image]); the audio rows stay visible, the text-only token refiner is left alone."""
    n_tok = (x.shape[-2] // 2) * (x.shape[-1] // 2)
    text_len = enc.shape[1]
    vis = torch.zeros(n_tok, dtype=torch.bool)
    vis[keep] = True
    joint = torch.cat([torch.ones(text_len + N_AUDIO, dtype=torch.bool), vis])
    hits = _hide(monkeypatch, {text_len + N_AUDIO + n_tok: joint})
    try:
        out = _run(m, x, t, enc, mask)
    finally:
        monkeypatch.undo()
    assert hits[text_len + N_AUDIO + n_tok] == len(m.blocks)
    return out


def test_the_model_has_the_four_audio_rows():
    m = _model()
    assert m.has_audio and m.audio_frames * 2 == N_AUDIO


@pytest.mark.parametrize("padded", [False, True])
def test_keeping_every_token_is_the_full_forward_read_through_token_cells(padded):
    m = _model()
    x, enc, mask = _inputs(padded=padded)
    n_tok = (H // 2) * WT
    full = _run(m, x, T, enc, mask)
    kept = _run(m, x, T, enc, mask, token_keep=torch.arange(n_tok))
    assert kept.shape == (1, 24, 1, 4 * n_tok) and kept.dtype == torch.float32
    assert torch.allclose(kept, thinning.take(full, thinning.token_cells(torch.arange(n_tok), WT, 2)), atol=1e-5)


def test_a_scattered_subset():
    m = _model(1)
    x, enc, mask = _inputs()
    keep = torch.tensor([2, 3, 7, 9, 12, 14])  # token 0 left out, the last token in
    out = _run(m, x, T, enc, mask, token_keep=keep)
    assert out.shape == (1, 24, 1, 4 * keep.numel()) and torch.isfinite(out).all()


def test_positions_travel_with_the_tokens():
    m = _model(2)
    x, enc, mask = _inputs(4, 4)
    x[:, :, 0:2, 0:2] = x[:, :, 2:4, 2:4]  # the same 2x2 content in the first and the last token
    out = _run(m, x, T, enc, mask, token_keep=torch.tensor([0, 3]))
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
        m(x[:, :, :, :9], T, enc, mask, token_keep=keep)
    with pytest.raises(ValueError, match="placeholder"):
        m(x, T, enc, mask, token_keep=keep, return_audio=True)
    with pytest.raises(ValueError, match="placeholder"):
        m(x, T, enc, mask, token_keep=keep, audio_states=torch.zeros(1, N_AUDIO, 32))
    assert m.audio_noise_seed == 0  # (refused before the placeholder is drawn)
    m._rz_taps = SimpleNamespace(armed=True)
    with pytest.raises(RuntimeError, match="background_kept"):
        m(x, T, enc, mask, token_keep=keep)
    assert m.audio_noise_seed == 0  # (the armed taps too are refused before the draw)


def test_unarmed_taps_get_no_grid_on_a_thinned_forward():
    m = _model()
    x, enc, mask = _inputs()
    m._rz_taps = SimpleNamespace(armed=False)
    _run(m, x, T, enc, mask)
    assert all(b.attn.rz_grid == (7 + N_AUDIO, 3, 5) for b in m.blocks)
    _run(m, x, T, enc, mask, token_keep=torch.tensor([1, 4, 14]))  # clears the grid the full forward left
    assert all(b.attn.rz_grid is None for b in m.blocks)


def test_the_trainers_draw_forward_and_loss_run_together(monkeypatch):
    """What work_batch chains (trainer.py), on the real pieces: Trainer._draw_keep picks the tokens at the arch's text
    length (the 4 silent-audio rows counted), Trainer._forward hands them to the model at sigma * 1000, the LoRA-off
    pass replays the prediction's audio rows (placeholder_seed before the forward, same_placeholder_noise around the
    replay), and the loss reads the kept tokens' cells from the target, the weights and the prior map."""
    from rulztrainer.archs import arch_by_name
    from rulztrainer.dataset import RegionBatch
    from rulztrainer.h3.model import placeholder_seed
    from rulztrainer.losses import elementwise_loss
    from rulztrainer.trainer import Trainer

    arch = arch_by_name("p_h3_image")
    h, w = 16, 24  # cells: 8 x 12 tokens
    m = _model(6)
    m.audio_noise_seed = SEED  # (this step's audio rows are the ones _masked_full's forward draws)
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
    text_len = arch.thin_text_len(enc, mask)
    assert text_len == enc.shape[1] + N_AUDIO
    Trainer._draw_keep(fake, regions, text_len, 0.25, 1, 0)
    tk, keep = regions.token_keep, regions.keep
    assert tk is not None and 0 < tk.numel() < 96 and keep.numel() == 4 * tk.numel()
    args = (m, noisy, sigma * 1000.0, enc, mask, None)
    audio_seed = placeholder_seed(m)
    with torch.no_grad():
        pred = Trainer._forward(fake, *args, edit_batch=False, keep=tk).float()
        assert audio_seed == SEED and m.audio_noise_seed == SEED + 1  # one draw
        with same_placeholder_noise(m, audio_seed):  # the LoRA-off pass (no LoRA here: the same prediction)
            replay = Trainer._forward(fake, *args, edit_batch=False, keep=tk).float()
        assert m.audio_noise_seed == SEED + 1
        other = Trainer._forward(fake, *args, edit_batch=False, keep=tk).float()  # outside it: the next rows
    assert torch.equal(replay, pred) and not torch.allclose(other, pred, atol=1e-6)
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


def test_model_split_hands_a_thinned_forward_over():
    from rulztrainer.multigpu import split_model

    m = _model(5)
    x, enc, mask = _inputs(padded=True)
    keep = torch.tensor([0, 3, 4, 8, 11, 14])
    want = _run(m, x, T, enc, mask, token_keep=keep)
    split_model(m, ["cpu", "cpu"])  # same device twice: exercises the hand-off path
    assert torch.equal(_run(m, x, T, enc, mask, token_keep=keep), want)


@pytest.mark.parametrize("padded", [False, True])
def test_thinned_forward_equals_a_masked_full_forward(monkeypatch, padded):
    """Key lengths: the token refiner's 7 (text), the blocks' 7 + 4 + 15 = 26."""
    m = _model(3)
    x, enc, mask = _inputs(padded=padded)
    keep = torch.tensor([1, 2, 4, 6, 9, 10, 13, 14])  # scattered, token 0 left out, the last token in
    thin = _run(m, x, T, enc, mask, token_keep=keep)
    plain = _run(m, x, T, enc, mask)
    masked = _masked_full(monkeypatch, m, x, T, enc, mask, keep)
    cells = thinning.token_cells(keep, WT, 2)
    want = thinning.take(masked, cells)
    assert thin.shape == (1, 24, 1, 4 * keep.numel())
    assert torch.allclose(thin, want, atol=1e-5)
    assert not torch.allclose(thinning.take(plain, cells), want, atol=1e-3)  # not vacuous
    assert torch.allclose(_masked_full(monkeypatch, m, x, T, enc, mask, torch.arange(15)), plain, atol=1e-5)


def test_a_thinned_forward_draws_the_placeholder_noise_as_a_full_one():
    x, enc, mask = _inputs()
    keep = torch.tensor([1, 5, 8, 14])
    a, b = _model(4), _model(4)
    a.audio_noise_seed = b.audio_noise_seed = 77
    with torch.no_grad():
        a(x, T, enc, mask, token_keep=keep)
        b(x, T, enc, mask)
    assert a.audio_noise_seed == b.audio_noise_seed == 78  # one draw each, from the same counter
    # the LoRA-off pass of a thinned step: replayed under same_placeholder_noise, it sees the prediction's audio rows
    m = _model(4)
    m.audio_noise_seed = 500
    with torch.no_grad(), same_placeholder_noise(m, 77):
        replay = m(x, T, enc, mask, token_keep=keep)
    assert m.audio_noise_seed == 500  # (the run's own sequence carries on)
    fresh = _model(4)
    fresh.audio_noise_seed = 77
    with torch.no_grad():
        first = fresh(x, T, enc, mask, token_keep=keep)
        other = fresh(x, T, enc, mask, token_keep=keep)  # counter 78: other audio rows
    assert torch.equal(replay, first)
    assert not torch.allclose(first, other, atol=1e-6)  # (the audio rows do reach the image tokens)


def test_tiny_is_the_ordinary_forward():
    m, args, kwargs = tiny()
    assert m.audio_noise_seed == 0
    with torch.no_grad():
        out = m(*args, **kwargs)
    assert out.shape == (1, 24, H, W) and torch.isfinite(out).all() and m.audio_noise_seed == 1
