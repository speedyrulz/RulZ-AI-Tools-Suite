"""Keel5 (rulztrainer.optimizers.keel): Automagic 5 exactly with its switches off, the gauge preconditioner's
invariance to a LoRA pair's reparameterisation, the cautious mask, the noise bands (observe, the per-band scale,
the band weight through Automagic 5's update gain, paired sigma in the trainer), the accumulation hook with
gather() and the consensus gate, training and state round trips across the Automagic kinds, the config / race /
WebUI wiring, and the face-and-body version (keel5_fb): the magnitude vote, the body token mask and energy, the
two-region gain."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lora as lora_mod  # noqa: E402
from rulztrainer.config import (AUTOMAGIC, KEEL, OPTIMIZERS, TrainConfig, keel_band_edges,  # noqa: E402
                                keel_band_weights, keel_consensus_mode)
from rulztrainer.moss.model import MOSSImageTransformer  # noqa: E402
from rulztrainer.optimizers import keel as keel_mod  # noqa: E402
from rulztrainer.optimizers.automagic5 import Automagic5  # noqa: E402
from rulztrainer.optimizers.keel import Keel3, Keel5, band_of, consensus_gate, gauge_precondition  # noqa: E402
from rulztrainer.trainer import build_optimizer, build_scheduler, current_lr, draw_sigmas, pairs_sigma  # noqa: E402

TINY = dict(dim=64, ffn_dim=128, num_heads=2, num_layers=2, text_dim=32, freq_dim=16, latent_channels=128)
TARGETS = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]


def _model(seed: int = 0):
    torch.manual_seed(seed)
    model = MOSSImageTransformer(**TINY).to(torch.bfloat16)
    injected = lora_mod.inject_lora(model, 4, 4, TARGETS)
    model.train()
    return model, injected, list(lora_mod.lora_parameters(injected))


def _step(model, params, opt, seed: int, sigma: float | None = None):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 128, 4, 4, generator=g).to(torch.bfloat16)
    c = torch.randn(1, 5, 32, generator=g).to(torch.bfloat16)
    loss = model(x, torch.tensor([300.0]), c).float().pow(2).mean()
    opt.zero_grad(set_to_none=True)
    if sigma is not None:  # as the trainer does: the micro-batch's noise level before its backward
        opt.observe(torch.tensor([sigma]))
    loss.backward()
    if hasattr(opt, "gather"):  # as the trainer does: the micro-batch sums back on p.grad before the clip
        opt.gather()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    torch.manual_seed(10_000 + seed)  # Automagic 5 rounds its recent moves stochastically: the same draws for each
    opt.step()
    return loss.item()


def _history(cls) -> dict:
    """Automagic 3's sign-history window for a Keel class (Automagic 5 has none)."""
    return {"polarity_history": 4} if issubclass(cls, Keel3) else {}


def _cfg(**kw):
    return TrainConfig(**{**dict(optimizer="keel5", learning_rate=1e-4, automagic_polarity_history=4, steps=20,
                                 keel_consensus=0.0), **kw})


def test_keel_with_its_switches_off_is_automagic5_bitwise():
    ma, inja, pa = _model()
    mb, injb, pb = _model()
    mc, injc, pc = _model()
    assert all(torch.equal(a, b) for a, b in zip(pa, pb))
    oa = build_optimizer(_cfg(optimizer="automagic5"), pa)
    # (keel_cautious off too: since 4.160.0 the mask also acts on Automagic 5's final update, gauge or not)
    ob = build_optimizer(_cfg(keel_gauge=False, keel_cautious=False), pb, pairs=lora_mod.lora_pairs(injb))  # bands on, never observed
    assert len(ob._hook_handles) == len(pb)  # the accumulation hook is on every (fp32) parameter
    oc = build_optimizer(_cfg(keel_gauge=False, keel_cautious=False, keel_bands=1), pc, pairs=lora_mod.lora_pairs(injc))
    assert isinstance(ob, Keel5) and isinstance(oa, Automagic5) and not isinstance(oa, Keel5)
    for i in range(6):
        la = _step(ma, pa, oa, i)
        assert la == _step(mb, pb, ob, i) == _step(mc, pc, oc, i, sigma=0.3)  # a single band observes nothing
    assert all(torch.equal(a, b) and torch.equal(a, c) for a, b, c in zip(pa, pb, pc))
    assert current_lr(oa, None) == current_lr(ob, None) == current_lr(oc, None)
    assert ob.cautious_share() is None and ob.band_stats() is None and oc.band_stats() is None


def test_keel_gauge_and_bands_change_the_step_and_keep_the_rails():
    ma, inja, pa = _model()
    mb, injb, pb = _model()
    oa = build_optimizer(_cfg(optimizer="automagic5"), pa)
    cfg = _cfg(keel_band_weights="identity")
    ob = build_optimizer(cfg, pb, pairs=lora_mod.lora_pairs(injb))
    assert len(ob.pairs) == len(injb) and ob.bands == 8 and len(ob.band_weights) == 8
    for i in range(12):
        _step(ma, pa, oa, i)
        _step(mb, pb, ob, i, sigma=(0.3 if i % 2 else 0.9))  # the trainer's bucketed path, two bands
    assert any(not torch.equal(a, b) for a, b in zip(pa, pb))
    assert all(torch.isfinite(p).all() for p in pb)
    lr = current_lr(ob, None)
    assert cfg.automagic_min_lr <= lr <= cfg.automagic_max_lr
    share = ob.cautious_share()
    assert share is not None and 0.0 < share <= 1.0
    rel, counts = ob.band_stats()
    assert len(rel) == len(counts) == 8 and counts[band_of(0.3, 8)] == 6 and counts[band_of(0.9, 8)] == 6
    assert all(r > 0 for b, r in enumerate(rel) if counts[b]) and all(r == 0 for b, r in enumerate(rel) if not counts[b])
    assert ob.update_gain is None  # cleared after every step


def _linear_grads(G, A, B):
    """Gradients of <G, B A> for the pair: (g_down, g_up)."""
    return B.T @ G, G @ A.T


@pytest.mark.parametrize("batched", [False, True])
def test_gauge_precondition_is_invariant_to_the_pairs_reparameterisation(batched):
    torch.manual_seed(1)
    r, n_in, n_out = 4, 16, 12
    A = torch.randn(r, n_in, dtype=torch.float64)
    B = torch.randn(n_out, r, dtype=torch.float64)
    G = torch.randn(n_out, n_in, dtype=torch.float64)
    S = torch.randn(r, r, dtype=torch.float64) + 3.0 * torch.eye(r, dtype=torch.float64)  # invertible, not orthogonal
    A2, B2 = torch.linalg.solve(S, A), B @ S  # (B S)(S^-1 A) = B A
    assert torch.allclose(B2 @ A2, B @ A)

    def delta_w(a, b, eps):
        gd, gu = _linear_grads(G, a, b)
        if batched:
            down, up = torch.nn.Parameter(a.float()), torch.nn.Parameter(b.float())
            down.grad, up.grad = gd.float(), gu.float()
            keel_mod.batched_gauge_precondition([(down, up)], eps, False)
            nd, nu = down.grad, up.grad
        else:
            nd, nu = gauge_precondition(gd, gu, a, b, eps)
        return nu @ a.float() + b.float() @ nd  # the first-order change of B A for a step along the gradients

    plain = lambda a, b: (_linear_grads(G, a, b)[1] @ a + b @ _linear_grads(G, a, b)[0])  # noqa: E731
    assert not torch.allclose(plain(A, B), plain(A2, B2), rtol=1e-3)  # plain gradients are not invariant
    assert torch.allclose(delta_w(A, B, 1e-9), delta_w(A2, B2, 1e-9), rtol=1e-3, atol=1e-4)
    # a zero lora_up (the LoRA's start) gives a zero lora_down gradient and no blow-up through the floor
    nd, nu = gauge_precondition(*_linear_grads(G, A, torch.zeros_like(B)), A, torch.zeros_like(B), 0.01)
    assert torch.equal(nd, torch.zeros_like(nd)) and torch.isfinite(nu).all()


def test_cautious_mask_drops_elements_that_point_against_the_gradient():
    torch.manual_seed(2)
    down = torch.nn.Parameter(torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.02]]))  # nearly dependent rows: a solve mixes
    up = torch.nn.Parameter(torch.randn(4, 2))
    other = torch.nn.Parameter(torch.randn(3))
    raw_down, raw_up = torch.randn(2, 3), torch.randn(4, 2)
    expected = gauge_precondition(raw_down, raw_up, down, up, 1e-6)
    assert any((e * g).le(0).any() for e, g in zip(expected, (raw_down, raw_up)))  # the fixture has sign flips

    def prime():
        down.grad, up.grad, other.grad = raw_down.clone(), raw_up.clone(), torch.randn(3)

    opt = Keel5([down, up, other], pairs=[(down, up)], lr=1e-4, fused=False, gauge_eps=1e-6, cautious=True)
    before = [t.detach().clone() for t in (down, up)]  # the step below moves them; the second check needs them back
    prime()
    opt.precondition()
    for new, raw, exp in zip((down.grad, up.grad), (raw_down, raw_up), expected):
        assert (new * raw).ge(0).all()  # nothing points against the raw gradient
        agree = (exp * raw).gt(0)
        assert torch.allclose(new[agree], exp[agree], rtol=1e-4, atol=1e-4)
        assert torch.equal(new[~agree], torch.zeros_like(new[~agree]))
    share = opt.cautious_share()
    assert share is not None and 0.0 < share < 1.0
    opt.step()  # the flag clears, the state fills
    assert not opt._preconditioned and len(opt.state[down]) > 0
    with torch.no_grad():
        for t, b in zip((down, up), before):
            t.copy_(b)
    # without the mask the preconditioned gradient is used as it is
    opt2 = Keel5([down, up, other], pairs=[(down, up)], lr=1e-4, fused=False, gauge_eps=1e-6, cautious=False)
    prime()
    opt2.precondition()
    assert torch.allclose(down.grad, expected[0], rtol=1e-4, atol=1e-4)
    assert torch.allclose(up.grad, expected[1], rtol=1e-4, atol=1e-4)
    assert opt2.cautious_share() is None


@pytest.mark.parametrize("cautious", [False, True])
def test_batched_gauge_matches_individual_pairs_and_chunks(monkeypatch, cautious):
    torch.manual_seed(321)
    monkeypatch.setattr(keel_mod, "GAUGE_CHUNK_BYTES", 400)
    pairs, expected, raws = [], [], []
    for rank, n_in, n_out in [(2, 5, 4)] * 4 + [(3, 7, 6), (1, 4, 3)]:
        down = torch.nn.Parameter(torch.randn(rank, n_in))
        up = torch.nn.Parameter(torch.randn(n_out, rank))
        down.grad, up.grad = torch.randn_like(down), torch.randn_like(up)
        raws.append((down.grad.clone(), up.grad.clone()))
        expected.append(gauge_precondition(down.grad, up.grad, down, up, 0.01))
        pairs.append((down, up))
    kept, seen = keel_mod.batched_gauge_precondition(pairs, 0.01, cautious)
    reference_kept = reference_seen = 0
    for pair, raw_pair, exp_pair in zip(pairs, raws, expected):
        for p, raw, exp in zip(pair, raw_pair, exp_pair):
            mask = (exp * raw) > 0
            reference_kept += mask.sum().item()
            reference_seen += mask.numel()
            target = exp * mask if cautious else exp
            assert torch.allclose(p.grad, target, rtol=1e-4, atol=1e-5 * max(1.0, exp.abs().max().item()))
            if cautious:
                clear = (exp * raw).abs() > 1e-6
                assert torch.equal((p.grad * raw > 0)[clear], mask[clear])
    if cautious:
        assert abs((kept / seen).item() - reference_kept / reference_seen) < 1e-5
    else:
        assert kept is None and seen is None


def test_batched_gauge_skips_and_restores_accumulated_grads():
    torch.manual_seed(22)
    down = torch.nn.Parameter(torch.randn(2, 3, dtype=torch.bfloat16))
    up = torch.nn.Parameter(torch.randn(4, 2, dtype=torch.bfloat16))
    down._accum_grad = torch.randn_like(down)
    up._accum_grad = torch.randn_like(up)
    missing = torch.nn.Parameter(torch.randn(2, 3))
    present = torch.nn.Parameter(torch.randn(4, 2))
    present._accum_grad = torch.randn_like(present)
    handed_back = {id(q): q._accum_grad.clone() for q in (down, up, present)}
    empty = torch.nn.Parameter(torch.empty(0, 3))
    empty_up = torch.nn.Parameter(torch.empty(4, 0))
    empty.grad, empty_up.grad = torch.empty_like(empty), torch.empty_like(empty_up)
    old_empty, old_empty_up = empty.grad, empty_up.grad
    nan_down = torch.nn.Parameter(torch.randn(2, 3))
    nan_up = torch.nn.Parameter(torch.randn(4, 2))
    nan_down.grad = torch.full_like(nan_down, float("nan"))
    nan_up.grad = torch.randn_like(nan_up)
    keel_mod.batched_gauge_precondition([(down, up), (missing, present), (empty, empty_up),
                                        (nan_down, nan_up)], 0.01, True)
    assert down.grad.dtype == up.grad.dtype == torch.bfloat16
    assert not hasattr(down, "_accum_grad") and not hasattr(up, "_accum_grad")
    assert missing.grad is None and not hasattr(present, "_accum_grad")
    assert torch.equal(present.grad, handed_back[id(present)])  # the skipped pair gets its own value back exactly
    assert empty.grad is old_empty and empty_up.grad is old_empty_up
    assert torch.count_nonzero(nan_down.grad) == 0


def test_keel_options_are_checked():
    down = torch.nn.Parameter(torch.randn(2, 3))
    up = torch.nn.Parameter(torch.randn(4, 2))
    stranger = torch.nn.Parameter(torch.randn(4, 2))
    with pytest.raises(ValueError, match="not among"):
        Keel5([down, up], pairs=[(down, stranger)], lr=1e-4, fused=False)
    with pytest.raises(ValueError, match="down \\[r, in\\]"):
        Keel5([down, up], pairs=[(up, down)], lr=1e-4, fused=False)
    with pytest.raises(ValueError, match="gauge_eps"):
        Keel5([down, up], pairs=[(down, up)], lr=1e-4, fused=False, gauge_eps=0.0)
    with pytest.raises(ValueError, match="bands"):
        Keel5([down, up], lr=1e-4, fused=False, bands=0)
    with pytest.raises(ValueError, match="band_weights"):
        Keel5([down, up], lr=1e-4, fused=False, bands=4, band_weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="consensus"):
        Keel5([down, up], lr=1e-4, fused=False, consensus=1.5)
    with pytest.raises(ValueError, match="consensus_power"):
        Keel5([down, up], lr=1e-4, fused=False, consensus_power=0.0)
    with pytest.raises(ValueError, match="lookahead_pullback"):
        Keel5([down, up], lr=1e-4, fused=False, lookahead_pullback=1.5)
    with pytest.raises(ValueError, match="lookahead_lr_to"):
        Keel5([down, up], lr=1e-4, fused=False, lookahead_lr_to=-1e-5)
    with pytest.raises(ValueError, match="lookahead_grace"):
        Keel5([down, up], lr=1e-4, fused=False, lookahead_grace=-1)
    # no pairs (a LoKr / OFT adapter, a fine-tune): the step is Automagic 4's
    opt = Keel5([down, up], lr=1e-4, fused=False)
    down.grad, up.grad = torch.randn(2, 3), torch.randn(4, 2)
    opt.step()
    assert opt.cautious_share() is None


# ---------------------------------------------------------------- the noise bands


def test_band_grid_and_weights():
    edges = keel_band_edges(8)
    assert len(edges) == 9 and edges[0] == 0.0 and edges[-1] == 1.0 and abs(edges[4] - 0.5) < 1e-9
    assert all(a < b for a, b in zip(edges, edges[1:]))
    for b in range(8):  # band_of agrees with the edges
        mid = (edges[b] + edges[b + 1]) / 2 if 0 < b < 7 else (edges[1] / 2 if b == 0 else (edges[7] + 1) / 2)
        assert band_of(mid, 8) == b
        assert band_of(edges[b + 1] - 1e-6, 8) == b
    assert band_of(0.0, 8) == 0 and band_of(1.0, 8) == 7 and band_of(0.5, 2) == 1 and band_of(0.49, 2) == 0
    assert keel_band_weights("", 8) is None and keel_band_weights("flat", 8) is None
    assert keel_band_weights("identity", 1) is None and keel_band_weights("1,2", 1) is None
    hump = keel_band_weights("identity", 8)
    assert len(hump) == 8 and max(hump) == hump[3] > hump[2] > 1.0 > hump[4] and hump[0] < 0.6 and hump[7] == 0.5
    plateau = keel_band_weights("subject", 8)  # symmetric about sigma 0.5: the face's and the body's bands alike
    assert plateau == plateau[::-1] and plateau[3] == plateau[4] == max(plateau) > plateau[2] == plateau[5] > 1.0
    assert plateau[0] == plateau[7] == pytest.approx(0.6, abs=0.002) and plateau[5] > hump[5]  # the body's band lifted
    assert keel_band_weights("subject", 1) is None
    _cfg(keel_band_weights="subject").validate()
    assert keel_band_weights("1, 2,3,4", 4) == [1.0, 2.0, 3.0, 4.0]
    for bad in ("1,2,3", "a,b,c,d", "1,2,3,0"):
        with pytest.raises(ValueError, match="keel_band_weights"):
            keel_band_weights(bad, 4)
    with pytest.raises(ValueError, match="keel_bands"):
        _cfg(keel_bands=0).validate()
    with pytest.raises(ValueError, match="keel_band_weights"):
        _cfg(keel_band_weights="1,2").validate()
    _cfg(keel_band_weights="identity").validate()


def test_bands_equalise_two_noise_levels_of_different_scale():
    torch.manual_seed(3)
    w2 = torch.nn.Parameter(torch.randn(6, 5))
    w1 = torch.nn.Parameter(torch.randn(7))
    base = [torch.randn(6, 5), torch.randn(7)]
    opt = Keel5([w2, w1], lr=1e-4, fused=False, bands=8, band_weights=[1, 1, 1, 2.0, 1, 1, 1, 0.5], gauge=False)
    quiet, loud, faint = 0.3, 0.9, 0.05  # bands 3, 6 and 1: gradients at 1x, 5x and 0.01x
    scales = {quiet: 1.0, loud: 5.0, faint: 0.01}
    assert band_of(quiet, 8) == 3 and band_of(loud, 8) == 6 and band_of(faint, 8) == 1

    def prime(scale):
        for p, b in zip((w2, w1), base):
            p.grad = b * scale

    for i in range(3 * keel_mod.BAND_MIN_OBS):
        sigma = (quiet, loud, faint)[i % 3]
        opt.zero_grad()
        opt.observe(torch.tensor([sigma]))
        prime(scales[sigma])
        opt.step()
    st = opt.state[w2]
    assert st["band_ms"].shape == (9,) and st["band_n"][3] == st["band_n"][6] == st["band_n"][1] == keel_mod.BAND_MIN_OBS
    assert st["band_n"][8] == 3 * keel_mod.BAND_MIN_OBS and st["band_n"][0] == 0
    assert float(st["band_ms"][6] / st["band_ms"][3]) == pytest.approx(25.0, rel=1e-3)
    assert float(st["band_ms"][3] / st["band_ms"][1]) == pytest.approx(1e4, rel=1e-3)
    rel, counts = opt.band_stats()
    assert counts[1] == counts[3] == counts[6] == keel_mod.BAND_MIN_OBS and counts[0] == 0
    assert rel[6] / rel[3] == pytest.approx(5.0, rel=1e-3) and rel[0] == 0.0
    # the bands are trusted now: a step enters at the tensor's overall RMS (from the statistics before the step),
    # the lift capped at GAIN_MAX, and the band weight becomes the update gain
    for sigma, weight in ((loud, 1.0), (quiet, 2.0), (faint, 1.0)):
        opt.zero_grad()
        opt.observe(torch.tensor([sigma]))
        prime(scales[sigma])
        before = {p: opt.state[p]["band_ms"].clone() for p in (w2, w1)}
        raw = {p: p.grad.clone() for p in (w2, w1)}
        opt._bands_step()
        for p in (w2, w1):
            b = band_of(sigma, 8)
            expected = min(float((before[p][8] / before[p][b]).sqrt()), keel_mod.GAIN_MAX)
            assert float((p.grad / raw[p]).mean()) == pytest.approx(expected, rel=1e-4)
            if sigma == faint:
                assert expected == keel_mod.GAIN_MAX
            else:
                assert float(p.grad.square().mean().sqrt()) == pytest.approx(float(before[p][8].sqrt()), rel=1e-3)
        assert opt.update_gain == (weight if weight != 1.0 else None)
    # a step whose micro-batches span two bands is left alone; its band weight is the mean
    opt.zero_grad()
    opt.observe(torch.tensor([quiet, loud]))
    prime(1.0)
    opt._bands_step()
    assert torch.equal(w2.grad, base[0]) and opt.update_gain == pytest.approx(1.5) and opt._mixed_warned
    # a band below BAND_MIN_OBS observations is not trusted: scale 1
    opt.zero_grad()
    opt.observe(torch.tensor([0.75]))
    prime(1.0)
    opt._bands_step()
    assert torch.equal(w2.grad, base[0]) and float(opt.state[w2]["band_n"][5]) == 1.0
    opt.update_gain = None


def test_update_gain_scales_the_step_and_not_the_decay():
    torch.manual_seed(4)
    p0 = torch.randn(8, 6)
    g = torch.randn(8, 6)
    runs = {}
    for gain in (None, 0.5):
        p = torch.nn.Parameter(p0.clone())
        opt = Automagic5([p], lr=1e-3, fused=False, weight_decay=0.0)
        for _ in range(2):  # the first step only measures
            p.grad = g.clone()
            opt.update_gain = gain
            opt.step()
        runs[gain] = p0 - p.detach()
    # (the weights are O(1) and the steps O(1e-3): the deltas carry fp32 rounding of about 1e-7)
    assert torch.allclose(runs[0.5], runs[None] * 0.5, rtol=0.03, atol=2e-7) and runs[None].abs().max() > 5e-4


def test_bands_with_a_low_precision_parameter_use_the_accumulated_gradient():
    torch.manual_seed(5)
    p = torch.nn.Parameter(torch.randn(16, 8).to(torch.bfloat16))
    opt = Keel5([p], lr=1e-3, fused=False, bands=4)
    x = torch.randn(8, 3).to(torch.bfloat16)
    before = p.detach().clone()
    for i in range(10):
        opt.zero_grad()
        opt.observe(0.4)
        (p @ x).float().square().mean().backward()
        assert p.grad is None and getattr(p, "_accum_grad", None) is not None  # Automagic 3's accumulation hook
        opt.step()
        assert getattr(p, "_accum_grad", None) is None
    assert not torch.equal(before, p.detach()) and torch.isfinite(p).all()
    assert opt.state[p]["band_n"][band_of(0.4, 4)] == 10 and opt.state[p]["band_ms"].dtype == torch.float32


def test_draw_sigmas_pairs_the_steps_micro_batches():
    gen = torch.Generator().manual_seed(0)
    cfg = _cfg()
    assert pairs_sigma(cfg) and not pairs_sigma(_cfg(keel_pair_sigma=False)) \
        and not pairs_sigma(_cfg(optimizer="automagic5"))
    s1, carry = draw_sigmas(cfg, 1, gen, 0.0, 16, None, None)
    s2, carry2 = draw_sigmas(cfg, 3, gen, 0.0, 16, None, carry)
    s3, _ = draw_sigmas(cfg, 2, gen, 0.0, 16, None, carry2)
    assert carry is not None and carry2 is carry and s1.shape == (1,) and s2.shape == (3,) and s3.shape == (2,)
    assert torch.equal(s2, carry.expand(3)) and torch.equal(s3, carry.expand(2)) and float(s1[0]) == float(carry[0])
    unpaired = _cfg(keel_pair_sigma=False)
    u1, c1 = draw_sigmas(unpaired, 2, gen, 0.0, 16, None, None)
    u2, c2 = draw_sigmas(unpaired, 2, gen, 0.0, 16, None, c1)
    assert c1 is None and c2 is None and u1.shape == (2,) and not torch.equal(u1, u2)


def test_keel_trains_round_trips_and_converts_with_automagic5(tmp_path):
    model, injected, params = _model()
    cfg = _cfg()
    opt = build_optimizer(cfg, params, pairs=lora_mod.lora_pairs(injected))
    sched = build_scheduler(cfg, opt)
    before = [p.detach().clone() for p in params]
    for i in range(10):
        _step(model, params, opt, i, sigma=0.3)
        sched.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, params))
    lr = current_lr(opt, sched)
    assert abs(lr - 1e-4) > 1e-7  # the vote moved it
    st0 = opt.state[params[0]]
    assert st0["band_n"][band_of(0.3, 8)] == 10 and st0["band_ms"].dtype == torch.float32
    sd = opt.state_dict()
    torch.save(sd, tmp_path / "keel.pt")
    saved = torch.load(tmp_path / "keel.pt", weights_only=False)
    opt2 = build_optimizer(cfg, params, pairs=lora_mod.lora_pairs(injected))
    opt2.load_state_dict(saved)
    assert abs(current_lr(opt2, sched) - lr) < 1e-6 * lr
    st2 = opt2.state[params[0]]
    assert torch.equal(st2["band_ms"], st0["band_ms"]) and torch.equal(st2["band_n"], st0["band_n"])  # exact fp32
    _step(model, params, opt2, 11, sigma=0.3)
    assert opt2.state[params[0]]["band_n"][band_of(0.3, 8)] == 11
    # a changed band count starts the statistics fresh; a Keel5 state under Automagic 4 and back (the same state)
    opt4 = build_optimizer(_cfg(keel_bands=4), params, pairs=lora_mod.lora_pairs(injected))
    opt4.load_state_dict(torch.load(tmp_path / "keel.pt", weights_only=False))
    assert "band_ms" not in opt4.state[params[0]]
    _step(model, params, opt4, 12, sigma=0.3)
    assert opt4.state[params[0]]["band_ms"].shape == (5,)
    opt3 = build_optimizer(_cfg(optimizer="automagic5"), params)
    opt3.load_state_dict(torch.load(tmp_path / "keel.pt", weights_only=False))
    assert abs(current_lr(opt3, sched) - lr) < 1e-6 * lr
    _step(model, params, opt3, 13)
    opt5 = build_optimizer(cfg, params, pairs=lora_mod.lora_pairs(injected))
    opt5.load_state_dict(opt3.state_dict())
    _step(model, params, opt5, 14, sigma=0.3)
    assert all(torch.isfinite(p).all() for p in params)


def test_lora_pairs_and_the_lokr_case():
    model, injected, _ = _model()
    pairs = lora_mod.lora_pairs(injected)
    assert len(pairs) == len(injected)
    assert all(d.shape[0] == u.shape[1] == 4 for d, u in pairs)
    torch.manual_seed(0)
    lokr_model = MOSSImageTransformer(**TINY)
    lokr = lora_mod.inject_lora(lokr_model, 4, 4.0, TARGETS, kind="lokr", factor=4)
    assert lora_mod.lora_pairs(lokr) == []
    opt = build_optimizer(_cfg(), list(lora_mod.lora_parameters(lokr)), pairs=lora_mod.lora_pairs(lokr))
    assert isinstance(opt, Keel5) and opt.pairs == []


def test_keel_config_race_and_wizard_wiring(tmp_path):
    assert "keel5" in OPTIMIZERS and "keel5" in AUTOMAGIC
    _cfg().validate()
    with pytest.raises(ValueError, match="keel_gauge_eps"):
        _cfg(keel_gauge_eps=0).validate()
    from rulztrainer import race as R
    from rulztrainer.finetune import BYTES_PER_PARAM

    keys = {"keel_gauge", "keel_gauge_eps", "keel_cautious", "keel_pair_sigma", "keel_bands", "keel_band_weights",
            "keel_consensus", "keel_consensus_power", "keel_lookahead", "keel_lookahead_pullback", "keel_lookahead_lr",
            "keel_lookahead_lr_to", "keel_lookahead_grace", "keel_face_gain", "keel_face_gain_max", "keel_face_gain_beta"}
    _cfg(keel_lookahead_lr_to=0.0).validate()
    _cfg(keel_lookahead_lr_to=5e-5).validate()
    for bad in (dict(keel_lookahead_pullback=0), dict(keel_lookahead_lr=1.5), dict(keel_lookahead_lr_to=-1e-5),
                dict(keel_lookahead_lr_to=1e-3), dict(keel_lookahead_lr_to=2e-3), dict(keel_lookahead_grace=-1)):
        with pytest.raises(ValueError, match="keel_lookahead"):
            _cfg(**bad).validate()
    for bad in (dict(keel_face_gain=-1), dict(keel_face_gain_max=0.5), dict(keel_face_gain_beta=1)):
        with pytest.raises(ValueError, match="keel_face_gain"):
            _cfg(**bad).validate()
    assert _cfg(keel_face_gain=1.0).wants_regions() and not _cfg().wants_regions()
    with pytest.raises(ValueError, match="keel_consensus"):
        _cfg(keel_consensus=1.2).validate()
    with pytest.raises(ValueError, match="keel_consensus_power"):
        _cfg(keel_consensus_power=0).validate()
    assert keys <= set(R.RACE_KEYS["LR & optimizer"])
    TrainConfig(race=True, probe_every=10, face_refs=["ref.png"], steps=60, race_configs=[
        {"name": "a"}, {"name": "b", "optimizer": "keel5", "keel_gauge_eps": 0.1, "keel_cautious": False},
        {"name": "c", "optimizer": "keel5", "keel_bands": 1, "keel_pair_sigma": False, "keel_band_weights": ""},
        {"name": "d", "optimizer": "keel5", "keel_consensus": 1.0, "keel_consensus_power": 1.0},
        {"name": "e", "optimizer": "keel5", "keel_lookahead": True, "keel_lookahead_grace": 0},
        {"name": "f", "optimizer": "keel5", "keel_face_gain": 0.5, "keel_face_gain_max": 3}]).validate()
    assert BYTES_PER_PARAM["keel5"] == BYTES_PER_PARAM["automagic5"]
    import webui

    assert keys <= set(webui.RACE_LABELS)
    cfg = TrainConfig.from_dict({**_cfg().to_dict(), "dataset_dir": str(tmp_path), "trigger_word": "x"})
    rec = webui.wizard_recommendations(cfg, "character", [], None)
    assert "learning_rate" not in rec  # Keel5 sets its own rate, like Automagic


# ---------------------------------------------------------------- the accumulation hook and the consensus gate


def _micro_batches(p, grads, opt, sigma=None):
    """K backwards of one step through the hook: p's gradient of micro-batch k is grads[k]."""
    opt.zero_grad()
    for k, g in enumerate(grads):
        if sigma is not None:
            opt.observe(sigma[k] if isinstance(sigma, (list, tuple)) else sigma)
        (p * g).sum().backward()
        assert p.grad is None  # the hook took it


def test_hook_accumulates_the_micro_batches_and_gather_hands_the_sum_back():
    torch.manual_seed(6)
    p = torch.nn.Parameter(torch.randn(5, 4))
    q = torch.nn.Parameter(torch.randn(3))
    opt = Keel5([p, q], lr=1e-4, fused=False, bands=1, consensus=0.5)
    grads = [torch.randn(5, 4) for _ in range(3)]
    assert not opt._armed  # the hook waits for zero_grad(): a backward outside a step is left alone
    (p * grads[0]).sum().backward()
    assert p.grad is not None and not hasattr(p, "_accum_grad")
    _micro_batches(p, grads, opt)
    assert opt._votes[p] == 3 and torch.equal(opt._agree[p], sum(g.sign() for g in grads).to(torch.int8))
    assert q not in opt._votes  # q got no gradient
    expected = grads[0] + grads[1] + grads[2]  # the same fp32 sum autograd would have made, in the same order
    assert torch.equal(p._accum_grad, expected)
    opt.gather()
    assert torch.equal(p.grad, expected) and not hasattr(p, "_accum_grad") and q.grad is None
    opt.gather()  # idempotent
    assert torch.equal(p.grad, expected)
    # disarmed after the step: a backward then leaves p.grad alone (another optimizer's step in a race)
    opt.step()
    assert not opt._armed and not opt._agree
    (p * grads[0]).sum().backward()
    assert p.grad is not None and not hasattr(p, "_accum_grad")
    p.grad = None
    # a zero_grad drops a failed step's partial sums (an out-of-memory retry)
    opt.zero_grad()
    (p * grads[0]).sum().backward()
    assert hasattr(p, "_accum_grad")
    opt.zero_grad()
    assert not hasattr(p, "_accum_grad") and opt._armed


def test_a_left_out_step_disarms_and_a_retry_drops_the_face_reports():
    """A step left out for non-finite gradients never reaches step(): disarm() ends its accumulation, so an optimizer
    built on the same tensors afterwards (the reward stage's AdamW) gets its gradients; and zero_grad drops the face
    reports of micro-batches an out-of-memory retry runs again (and an inf report never reaches the gain)."""
    torch.manual_seed(8)
    pairs, params = _pairs(4)
    opt = Keel5(params, pairs=pairs, lr=1e-3, fused=False, bands=1, consensus=0.0, gauge=False, cautious=False,
               face_gain=1.0, face_gain_max=2.0, face_gain_beta=0.0)
    opt.zero_grad(set_to_none=True)
    up = pairs[0][1]
    opt.face_energy(up, torch.tensor(float("inf")), torch.tensor(float("inf")))
    (up * torch.randn_like(up)).sum().backward()
    assert hasattr(up, "_accum_grad") and opt._face_e
    opt.zero_grad(set_to_none=True)  # the retry: the failed attempt's reports go too
    assert not opt._face_e and not hasattr(up, "_accum_grad") and opt._armed
    opt.face_energy(up, torch.tensor(float("inf")), torch.tensor(float("inf")))
    opt.disarm()  # the step was left out
    assert not opt._armed and not opt._face_e
    adamw = torch.optim.AdamW(params, lr=1e-3)
    (up * torch.randn_like(up)).sum().backward()
    assert up.grad is not None and not hasattr(up, "_accum_grad")  # AdamW sees it
    adamw.zero_grad(set_to_none=True)
    opt.zero_grad(set_to_none=True)
    for (_, u), e in zip(pairs, (float("inf"), 0.5, 0.5, 0.5)):
        opt.face_energy(u, torch.tensor(e), torch.tensor(float("inf") if e == float("inf") else 1.0))
    for t in params:
        t.grad = torch.randn_like(t)
    opt.step()
    assert all(torch.isfinite(t).all() for t in params)
    assert all(torch.isfinite(opt.state[u]["face_gain"]).all() for _, u in pairs if "face_gain" in opt.state[u])


def test_more_than_127_votes_do_not_wrap_the_sign_sum():
    """The sign vote's sum starts in int8: past 127 votes (gradient accumulation 128, or 64 with the DOP pass) it
    widens instead of wrapping to -128, which flipped the gate's sign (power 1) or made it NaN."""
    p = torch.nn.Parameter(torch.zeros(3))
    opt = Keel5([p], lr=1e-4, fused=False, bands=1, consensus=0.5)
    opt.zero_grad()
    g = torch.ones(3)
    for _ in range(200):
        opt._vote(p, g)
    assert opt._votes[p] == 200 and torch.equal(opt._agree[p].long(), torch.full((3,), 200))
    gate = consensus_gate(opt._agree[p], opt._votes[p], 0.5, 1.0)
    assert torch.allclose(gate, torch.ones(3))


def test_two_optimizers_on_the_same_tensors_keep_out_of_each_others_steps():
    torch.manual_seed(7)
    p = torch.nn.Parameter(torch.randn(4, 4))
    a = Keel5([p], lr=1e-4, fused=False, bands=1, consensus=0.5)
    b = Keel5([p], lr=1e-4, fused=False, bands=1, consensus=0.5)
    _micro_batches(p, [torch.randn(4, 4), torch.randn(4, 4)], b)  # a never zeroed: its hook is not armed
    assert p in b._agree and p not in a._agree and b._votes[p] == 2
    b.step()
    assert not hasattr(p, "_accum_grad")


def test_consensus_gate_formula_and_fair_signs():
    agree = torch.tensor([4, 2, 0, -2, -4], dtype=torch.int8)
    gate = consensus_gate(agree, 4, 0.5, 2.0)
    assert torch.allclose(gate, torch.tensor([1.0, 0.625, 0.5, 0.625, 1.0]))
    assert torch.allclose(consensus_gate(agree, 4, 1.0, 2.0), torch.tensor([1.0, 0.25, 0.0, 0.25, 1.0]))
    assert torch.allclose(consensus_gate(agree, 4, 1.0, 1.0), torch.tensor([1.0, 0.5, 0.0, 0.5, 1.0]))
    assert torch.equal(consensus_gate(agree, 4, 0.0, 2.0), torch.ones(5))
    # fair random signs over K = 4: E[gate] = floor + (1 - floor) E[a^2] = 0.5 + 0.5 x 0.25
    torch.manual_seed(8)
    p = torch.nn.Parameter(torch.randn(256, 256))
    opt = Keel5([p], lr=1e-4, fused=False, bands=1, consensus=0.5)
    _micro_batches(p, [torch.randn(256, 256).sign() for _ in range(4)], opt)
    gate = opt._element_gain(p)
    assert gate.shape == p.shape and abs(float(gate.mean()) - 0.625) < 0.01
    assert opt.gate_mean() == pytest.approx(float(gate.mean()))
    rows = opt._element_gain(p, 10, 20)
    assert torch.equal(rows, gate[10:20])
    opt.zero_grad()
    assert opt._element_gain(p) is None  # nothing seen this step


def test_consensus_gate_scales_the_update_where_the_micro_batches_disagree():
    torch.manual_seed(9)
    p0 = torch.randn(8, 8)
    base = torch.rand(8, 8) + 0.5
    disagree = torch.zeros(8, 8, dtype=torch.bool)
    disagree[:4] = True  # the top half: the two micro-batches point opposite ways (and do not cancel: a
    g1 = base.clone()  # tensor whose gradient rows are exactly zero is a degenerate case for the factored moment)
    g2 = torch.where(disagree, -0.5 * base, base)
    moved = {}
    for consensus in (0.0, 0.5, 1.0):
        p = torch.nn.Parameter(p0.clone())
        opt = Keel5([p], lr=1e-3, fused=False, bands=1, consensus=consensus, weight_decay=0.0)
        for _ in range(2):  # the first step only measures
            _micro_batches(p, [g1, g2], opt)
            opt.step()
        moved[consensus] = (p0 - p.detach()).abs()
    agree_rows, disagree_rows = ~disagree, disagree
    # the agreeing half moves the same whatever the gate (it acts after the second moment and the balance); the
    # disagreeing half moves by the floor: half as far at 0.5, not at all under the hard AND-mask
    assert (moved[0.0] > 0).all()
    assert torch.allclose(moved[0.5][agree_rows], moved[0.0][agree_rows], rtol=0.03, atol=2e-7)
    assert torch.allclose(moved[1.0][agree_rows], moved[0.0][agree_rows], rtol=0.03, atol=2e-7)
    assert torch.allclose(moved[0.5][disagree_rows], moved[0.0][disagree_rows] * 0.5, rtol=0.03, atol=2e-7)
    assert torch.equal(moved[1.0][disagree_rows], torch.zeros_like(moved[1.0][disagree_rows]))
    # a partial disagreement moves by the gate: 3 of 4 agree -> 0.625 of the ungated step
    g3 = torch.where(disagree, -0.5 * base, base)
    moved2 = {}
    for consensus in (0.0, 0.5):
        p = torch.nn.Parameter(p0.clone())
        opt = Keel5([p], lr=1e-3, fused=False, bands=1, consensus=consensus, weight_decay=0.0)
        for _ in range(2):
            _micro_batches(p, [g1, g1, g1, g3], opt)
            opt.step()
        moved2[consensus] = (p0 - p.detach()).abs()
    assert torch.allclose(moved2[0.5][disagree_rows], moved2[0.0][disagree_rows] * 0.625, rtol=0.03, atol=2e-7)
    assert torch.allclose(moved2[0.5][agree_rows], moved2[0.0][agree_rows], rtol=0.03, atol=2e-7)


def test_bands_scale_each_micro_batch_by_its_own_band_through_the_hook():
    torch.manual_seed(11)
    p = torch.nn.Parameter(torch.randn(6, 5))
    base = torch.randn(6, 5)
    opt = Keel5([p], lr=1e-4, fused=False, bands=8, consensus=0.0, gauge=False)
    quiet, loud = 0.3, 0.9  # bands 3 and 6; the loud band's gradients are 5x the quiet band's
    scales = {quiet: 1.0, loud: 5.0}
    for i in range(2 * keel_mod.BAND_MIN_OBS):
        sigma = (quiet, loud)[i % 2]
        _micro_batches(p, [base * scales[sigma]], opt, sigma=sigma)
        opt.step()
    st = opt.state[p]
    assert st["band_n"][3] == st["band_n"][6] == keel_mod.BAND_MIN_OBS and st["band_n"][8] == 2 * keel_mod.BAND_MIN_OBS
    assert float(st["band_ms"][6] / st["band_ms"][3]) == pytest.approx(25.0, rel=1e-3)
    gain = opt._band_gain[p]
    assert gain.shape == (8,) and float(gain[0]) == 1.0  # an unseen band is not scaled
    expect = {b: min(float((st["band_ms"][8] / st["band_ms"][b]).sqrt()), keel_mod.GAIN_MAX) for b in (3, 6)}
    assert float(gain[3]) == pytest.approx(expect[3], rel=1e-5) and float(gain[6]) == pytest.approx(expect[6], rel=1e-5)
    assert expect[3] > 1.0 > expect[6]
    # a mixed step through the hook: each micro-batch scaled by its own band, both bands observed
    _micro_batches(p, [base, base * 5.0], opt, sigma=[quiet, loud])
    assert opt._cnt[p] == [0, 0, 0, 1, 0, 0, 1, 0]
    opt.gather()
    assert torch.allclose(p.grad, base * expect[3] + base * 5.0 * expect[6], rtol=1e-5)
    n_before = st["band_n"].clone()
    opt.step()
    assert torch.equal(st["band_n"] - n_before, torch.tensor([0, 0, 0, 1, 0, 0, 1, 0, 1], dtype=torch.float32))
    assert not opt._mixed_warned  # the per-step note is for loops without the hook
    # a micro-batch whose images span bands is left alone (no band, no statistics)
    _micro_batches(p, [base], opt, sigma=torch.tensor([quiet, loud]))
    assert opt._cur_band is None and p not in opt._pw
    opt.gather()
    assert torch.equal(p.grad, base)
    opt.step()


def test_bands_fallback_without_the_hook_is_the_per_step_path():
    torch.manual_seed(12)
    p = torch.nn.Parameter(torch.randn(6, 5))
    opt = Keel5([p], lr=1e-4, fused=False, bands=8, consensus=0.5, gauge=False)
    for i in range(keel_mod.BAND_MIN_OBS + 1):  # the loop sums the micro-batches itself (the parallel race)
        opt.zero_grad()
        opt.observe(0.3)
        p.grad = torch.randn(6, 5)
        opt.step()
    assert opt.state[p]["band_n"][3] == keel_mod.BAND_MIN_OBS + 1 and "hook" in opt._noted  # the gate note, once


class _Wrap:
    """A LoRA wrapper stand-in for DataParallelLoRA: adapter_params() only."""

    def __init__(self, **ps):
        self.ps = ps

    def adapter_params(self):
        return self.ps


def test_replica_gradients_join_scaled_by_the_band_and_vote():
    from rulztrainer.multigpu import DataParallelLoRA

    torch.manual_seed(13)
    p = torch.nn.Parameter(torch.randn(6, 5))
    pr = torch.nn.Parameter(p.detach().clone())  # the replica's copy: not the optimizer's parameter
    dp = DataParallelLoRA({"w": _Wrap(down=p)}, [(None, {"w": _Wrap(down=pr)}, "cpu")])
    opt = Keel5([p], lr=1e-4, fused=False, bands=8, consensus=0.5, gauge=False)
    base = torch.randn(6, 5)
    for i in range(2 * keel_mod.BAND_MIN_OBS):  # the band statistics, through the primary's hook
        _micro_batches(p, [base * (1.0, 5.0)[i % 2]], opt, sigma=(0.3, 0.9)[i % 2])
        opt.gather()
        dp.reduce_grads(take=opt.take_replica)  # no replica gradient yet
        opt.step()
    gain = float(opt._band_gain[p][3])
    assert gain > 1.0
    # a step at sigma 0.3 (paired): one micro-batch on the primary, one on the replica, both agreeing
    _micro_batches(p, [base], opt, sigma=0.3)
    opt.observe(0.3, hook=False)  # the replica's micro-batch, as work() reports it
    assert opt._cur_band == 3 and opt._step_bands == [3, 3]
    (pr * (2.0 * base)).sum().backward()
    dp.reduce_grads(take=opt.take_replica)  # the step loop's order: the replicas first, then the gather
    opt.gather()
    assert pr.grad is None
    assert torch.allclose(p.grad, 3.0 * base * gain, rtol=1e-5)  # both shares scaled by the band
    assert opt._votes[p] == 2 and torch.equal(opt._element_gain(p), torch.ones(6, 5))
    opt.step()
    assert opt.take_replica(p, base) is base  # disarmed after the step: untouched
    gain = float(opt._band_gain[p][3])  # the band statistics moved with the step
    # the replica disagreeing everywhere: the gate falls to its floor
    _micro_batches(p, [base], opt, sigma=0.3)
    opt.observe(0.3, hook=False)
    (pr * (-0.5 * base)).sum().backward()
    dp.reduce_grads(take=opt.take_replica)
    opt.gather()
    assert torch.allclose(p.grad, 0.5 * base * gain, rtol=1e-5)
    assert torch.equal(opt._element_gain(p), torch.full((6, 5), 0.5))
    # a step whose observations span bands: the replica's share joins unscaled (and still votes)
    _micro_batches(p, [base], opt, sigma=0.3)
    opt.observe(0.9, hook=False)
    (pr * base).sum().backward()
    opt.gather()  # the other order (a gather before the reduce) adds up the same
    dp.reduce_grads(take=opt.take_replica)
    assert torch.allclose(p.grad, base * gain + base, rtol=1e-5) and opt._votes[p] == 2
    opt.step()


# ---------------------------------------------------------------- the probe-gated lookahead


class _Average:
    """A LoraEMA stand-in: the parameters and their fp32 shadow."""

    def __init__(self, params):
        self.params = list(params)
        self.shadow = [p.detach().float().clone() for p in self.params]


def test_lookahead_anchors_accepts_holds_and_pulls():
    torch.manual_seed(14)
    p = torch.nn.Parameter(torch.randn(6, 5))
    q = torch.nn.Parameter(torch.randn(3))
    off = Keel5([p, q], lr=1e-4, fused=False, bands=1, consensus=0.0)
    assert off.on_probe(50.0, 1.0) is None and not off.state  # the lookahead off: nothing, no state
    opt = Keel5([p, q], lr=1e-3, min_lr=1e-5, fused=False, bands=1, consensus=0.0, lookahead=True,
               lookahead_pullback=0.5, lookahead_lr=0.7, lookahead_grace=2)
    assert opt.anchor_score is None and opt.on_probe(None, 1.0) is None  # no face found: nothing
    assert opt.on_probe(50.0, 1.0) == "anchor" and opt.anchor_score == 50.0
    for t in (p, q):  # the anchor: an fp32 copy of the weights; the state initialised as a step would
        st = opt.state[t]
        assert torch.equal(st["anchor"], t.detach()) and st["anchor"].dtype == torch.float32
        assert st["anchor"].data_ptr() != t.data_ptr() and "lr" in st and float(st["anchor_score"]) == 50.0
    for _ in range(2):  # the first step only measures
        _micro_batches(p, [torch.randn(6, 5)], opt)
        opt.step()
    moved = p.detach().clone()
    assert not torch.equal(moved, opt.state[p]["anchor"])  # the step moved the weights, not the anchor
    assert opt.on_probe(51.0, 1.0) == "rising" and opt.anchor_score == 50.0  # not above the band, but up: no pull
    assert opt.on_probe(52.0, 1.0) == "accept" and opt.anchor_score == 52.0  # beats 50 + 1: the new anchor
    assert torch.equal(opt.state[p]["anchor"], moved)
    anchor = moved.clone()
    lr0 = opt.state[p]["lr"].clone()
    kept = {k: v.clone() for k, v in opt.state[p].items()
            if torch.is_tensor(v) and k not in ("anchor", "anchor_score", "lr", "move_scale")}
    scale0 = opt.state[p]["move_scale"].clone() if "move_scale" in opt.state[p] else None
    # two misses hold, a rise since the previous probe holds too (any rise), the next miss pulls
    assert opt.on_probe(51.0, 1.0) == "hold"
    assert opt.on_probe(50.0, 1.0) == "hold"
    assert opt.on_probe(50.5, 1.0) == "rising"
    with torch.no_grad():
        p.add_(0.1)  # training wandered
    before = p.detach().clone()
    assert opt.on_probe(50.0, 1.0) == "pull"
    assert torch.allclose(p.detach(), anchor + 0.5 * (before - anchor))
    assert torch.allclose(opt.state[p]["lr"], lr0 * 0.7)
    assert opt.anchor_score == 52.0 and torch.equal(opt.state[p]["anchor"], anchor)  # the anchor stays
    for k, v in kept.items():
        assert torch.equal(opt.state[p][k], v), k  # the second moments and the sign history stay
    if scale0 is not None:  # Automagic 5's recent moves shrink with the pull (4.160.0)
        assert torch.allclose(opt.state[p]["move_scale"], scale0 * 0.5)
    assert opt.on_probe(49.0, 1.0) == "hold"  # the grace count started over
    assert opt.on_probe(48.0, 1.0) == "hold"
    assert opt.on_probe(47.0, 1.0) == "pull"
    # the lr factor stays within the rails
    for st in opt.state.values():
        st["lr"].fill_(1e-5)
    opt._misses = 3
    assert opt.on_probe(46.0, 1.0) == "pull" and float(opt.state[p]["lr"]) == pytest.approx(1e-5)


@pytest.mark.parametrize("cls", [Keel5, Keel3])
def test_lookahead_lr_to_sets_absolute_lr_in_place(cls):
    torch.manual_seed(140)
    p = torch.nn.Parameter(torch.randn(4, 4))
    q = torch.nn.Parameter(torch.randn(3))
    with pytest.raises(ValueError, match="lookahead_lr_to"):
        cls([p, q], lr=1e-4, fused=False, lookahead_lr_to=-1e-6)

    # lookahead_lr_to > 0: every lr mirror is set in place to the clamped absolute value, ignoring lookahead_lr
    opt = cls([p, q], lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0, lookahead=True,
              lookahead_pullback=0.5, lookahead_lr=0.7, lookahead_lr_to=5e-5, lookahead_grace=0)
    for _ in range(2):
        opt.zero_grad()
        p.grad = torch.randn_like(p)
        q.grad = torch.randn_like(q)
        opt.step()
    assert opt.on_probe(50.0, 1.0) == "anchor"
    mirrors_before = {t: opt.state[t]["lr"] for t in (p, q)}
    group_lr_before = opt._group_lr[0]
    assert group_lr_before is mirrors_before[p]
    assert opt.on_probe(49.0, 1.0) == "pull"
    for t in (p, q):
        assert opt.state[t]["lr"] is mirrors_before[t]
        assert float(opt.state[t]["lr"]) == pytest.approx(5e-5)
    assert opt._group_lr[0] is group_lr_before and float(opt._group_lr[0]) == pytest.approx(5e-5)

    # below min_lr lands on min_lr; above max_lr clamps to max_lr (still in place)
    opt.lookahead_lr_to = 1e-6
    assert opt.on_probe(48.0, 1.0) == "pull"
    for t in (p, q):
        assert opt.state[t]["lr"] is mirrors_before[t]
        assert float(opt.state[t]["lr"]) == pytest.approx(1e-5)
    opt.lookahead_lr_to = 5e-3
    assert opt.on_probe(47.0, 1.0) == "pull"
    for t in (p, q):
        assert opt.state[t]["lr"] is mirrors_before[t]
        assert float(opt.state[t]["lr"]) == pytest.approx(1e-3)

    # lookahead_lr_to == 0: old multiply behaviour unchanged
    opt_mul = cls([p, q], lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0, lookahead=True,
                  lookahead_pullback=0.5, lookahead_lr=0.7, lookahead_lr_to=0.0, lookahead_grace=0)
    assert opt_mul.on_probe(50.0, 1.0) == "anchor"
    mul_mirrors = {t: opt_mul.state[t]["lr"] for t in (p, q)}
    lr0 = float(opt_mul.state[p]["lr"])
    assert opt_mul.on_probe(49.0, 1.0) == "pull"
    for t in (p, q):
        assert opt_mul.state[t]["lr"] is mul_mirrors[t]
        assert float(opt_mul.state[t]["lr"]) == pytest.approx(lr0 * 0.7)


def test_lookahead_lr_to_below_floor_warns_in_build_optimizer(caplog):
    _, inj, pa = _model(43)
    cfg = _cfg(keel_lookahead=True, keel_lookahead_lr_to=1e-6, learning_rate=2e-4, automagic_min_lr=4e-5)
    with caplog.at_level("WARNING", logger="rulztrainer.trainer"):
        opt = build_optimizer(cfg, pa, pairs=lora_mod.lora_pairs(inj))
    assert opt.lookahead_lr_to == pytest.approx(1e-6)
    assert any("keel_lookahead_lr_to" in r.message and "automagic_min_lr" in r.message for r in caplog.records)


@pytest.mark.parametrize("cls", [Keel5, Keel3])
def test_lookahead_lock_lowers_max_lr_and_caps_future_steps(cls, caplog):
    torch.manual_seed(141)
    p = torch.nn.Parameter(torch.randn(4, 4))
    q = torch.nn.Parameter(torch.randn(3))
    with caplog.at_level("INFO", logger="rulztrainer"):
        opt = cls([p, q], lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0,
                  **_history(cls), lookahead=True, lookahead_pullback=0.5, lookahead_lr=0.7,
                  lookahead_lr_to=5e-5, lookahead_lock=True, lookahead_grace=0)
    assert any("pull lowers Max lr" in r.message for r in caplog.records)
    for _ in range(2):
        opt.zero_grad()
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        opt.step()
    assert opt.on_probe(50.0, 1.0) == "anchor"
    mirrors_before = {t: opt.state[t]["lr"] for t in (p, q)}
    caplog.clear()
    with caplog.at_level("INFO", logger="rulztrainer"):
        assert opt.on_probe(49.0, 1.0) == "pull"
    assert any("Max lr now 5e-05" in r.message for r in caplog.records)
    assert opt.param_groups[0]["max_lr"] == pytest.approx(5e-5)
    for t in (p, q):
        assert opt.state[t]["lr"] is mirrors_before[t]
        assert float(opt.state[t]["lr"]) == pytest.approx(5e-5)
        assert float(opt.state[t]["locked_max_lr"]) == pytest.approx(5e-5)
        assert opt.state[t]["locked_max_lr"].dtype == torch.float32 and opt.state[t]["locked_max_lr"].dim() == 0

    # Consistent-sign gradients that would otherwise push lr up must never take it above 5e-5
    for _ in range(20):
        opt.zero_grad()
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        opt.step()
        for t in (p, q):
            assert opt.state[t]["lr"] is mirrors_before[t]
            assert float(opt.state[t]["lr"]) <= 5e-5 + 1e-12

    # Late-joining param gets locked_max_lr copied and lr clamped to locked max_lr
    r = torch.nn.Parameter(torch.randn(2, 2))
    opt.param_groups[0]["params"].append(r)
    opt._rebuild_group_index()
    opt._refresh_group_lrs()
    opt.zero_grad()
    r.grad = torch.ones_like(r)
    opt.step()
    assert float(opt.state[r]["locked_max_lr"]) == pytest.approx(5e-5)
    assert float(opt.state[r]["lr"]) <= 5e-5 + 1e-12


@pytest.mark.parametrize("cls", [Keel5, Keel3])
def test_lookahead_lock_with_lr_to_zero_and_lock_off(cls):
    torch.manual_seed(142)
    p = torch.nn.Parameter(torch.randn(4, 4))
    q = torch.nn.Parameter(torch.randn(3))
    # lock on + lr_to == 0: max_lr becomes the post-multiply lr
    opt = cls([p, q], lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0,
              lookahead=True, lookahead_pullback=0.5, lookahead_lr=0.7, lookahead_lr_to=0.0,
              lookahead_lock=True, lookahead_grace=0)
    assert opt.on_probe(50.0, 1.0) == "anchor"
    lr0 = float(opt.state[p]["lr"])
    assert opt.on_probe(49.0, 1.0) == "pull"
    expected = lr0 * 0.7
    assert opt.param_groups[0]["max_lr"] == pytest.approx(expected)
    assert float(opt.state[p]["lr"]) == pytest.approx(expected)
    assert float(opt.state[p]["locked_max_lr"]) == pytest.approx(expected)

    # lock off: max_lr unchanged after a pull
    opt_off = cls([p, q], lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0,
                  lookahead=True, lookahead_pullback=0.5, lookahead_lr=0.7, lookahead_lr_to=5e-5,
                  lookahead_lock=False, lookahead_grace=0)
    assert opt_off.on_probe(50.0, 1.0) == "anchor"
    assert opt_off.on_probe(49.0, 1.0) == "pull"
    assert opt_off.param_groups[0]["max_lr"] == pytest.approx(1e-3)
    assert all("locked_max_lr" not in opt_off.state[t] for t in (p, q))


@pytest.mark.parametrize("cls", [Keel5, Keel3])
def test_lookahead_lock_survives_state_dict_round_trip(cls):
    torch.manual_seed(143)
    p1 = torch.nn.Parameter(torch.randn(4, 4))
    q1 = torch.nn.Parameter(torch.randn(3))
    kw = dict(lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0, **_history(cls),
              lookahead=True, lookahead_pullback=0.5, lookahead_lr=0.7, lookahead_lr_to=5e-5,
              lookahead_lock=True, lookahead_grace=0)
    o1 = cls([p1, q1], **kw)
    for _ in range(2):
        o1.zero_grad()
        p1.grad = torch.ones_like(p1)
        q1.grad = torch.ones_like(q1)
        o1.step()
    assert o1.on_probe(50.0, 1.0) == "anchor"
    assert o1.on_probe(49.0, 1.0) == "pull"
    assert o1.param_groups[0]["max_lr"] == pytest.approx(5e-5)
    sd = o1.state_dict()
    # Bump saved lr in state_dict above locked value to confirm load clamps mirrors back to locked max_lr
    for st in sd["state"].values():
        if "lr" in st:
            st["lr"] = torch.tensor(2e-4, dtype=torch.float32)

    p2 = torch.nn.Parameter(p1.detach().clone())
    q2 = torch.nn.Parameter(q1.detach().clone())
    o2 = cls([p2, q2], **kw)  # fresh optimizer with original constructor max_lr=1e-3
    o2.load_state_dict(sd)
    assert o2.param_groups[0]["max_lr"] == pytest.approx(5e-5)
    for t in (p2, q2):
        assert float(o2.state[t]["lr"]) == pytest.approx(5e-5)
        assert float(o2.state[t]["locked_max_lr"]) == pytest.approx(5e-5)
    # Further steps stay capped at 5e-5
    for _ in range(12):
        o2.zero_grad()
        p2.grad = torch.ones_like(p2)
        q2.grad = torch.ones_like(q2)
        o2.step()
        assert float(o2.state[p2]["lr"]) <= 5e-5 + 1e-12


def test_keel_lookahead_lr_to_config_check_only_applies_to_keel():
    base = dict(datasets=[{"path": "a"}], automagic_min_lr=2e-5, automagic_max_lr=1e-3, keel_lookahead_lr_to=2e-3)
    for name in ("keel5", "keel5_fb", "keel3", "keel3_fb"):
        with pytest.raises(ValueError, match="keel_lookahead_lr_to"):
            TrainConfig(optimizer=name, **base).validate()
    # Non-Keel5 optimizers are never refused for keel_lookahead_lr_to >= automagic_max_lr
    for name in ("adamw8bit", "automagic3", "automagic5"):
        TrainConfig(optimizer=name, **base).validate()


def test_lookahead_follows_the_weight_average():
    torch.manual_seed(15)
    p = torch.nn.Parameter(torch.randn(4, 4))
    avg = _Average([p])
    with torch.no_grad():
        avg.shadow[0].add_(0.25)  # the average lags the raw weights
    opt = Keel5([p], lr=1e-3, fused=False, bands=1, consensus=0.0, lookahead=True, lookahead_grace=0)
    assert opt.on_probe(60.0, 1.0, avg) == "anchor"
    assert torch.equal(opt.state[p]["anchor"], avg.shadow[0])  # the weights that scored: the average
    assert opt.state[p]["anchor"].data_ptr() != avg.shadow[0].data_ptr()
    anchor = avg.shadow[0].clone()
    raw0 = p.detach().clone()
    with torch.no_grad():
        avg.shadow[0].sub_(0.1)
    sh0 = avg.shadow[0].clone()
    assert opt.on_probe(59.0, 1.0, avg) == "pull"  # grace 0: the first miss pulls
    assert torch.allclose(p.detach(), anchor + 0.5 * (raw0 - anchor))
    assert torch.allclose(avg.shadow[0], anchor + 0.5 * (sh0 - anchor))


def test_an_anchor_before_the_first_step_leaves_training_bitwise():
    ma, inja, pa = _model(4)
    mb, injb, pb = _model(4)
    oa = build_optimizer(_cfg(keel_lookahead=True), pa, pairs=lora_mod.lora_pairs(inja))
    ob = build_optimizer(_cfg(), pb, pairs=lora_mod.lora_pairs(injb))
    assert oa.on_probe(40.0, 1.0) == "anchor"  # probe_at_start: the state is initialised before any gradient
    for s in range(6):
        _step(ma, pa, oa, s)
        _step(mb, pb, ob, s)
        assert all(torch.equal(a, b) for a, b in zip(pa, pb)), s
    assert oa.on_probe(45.0, 1.0) == "accept"
    assert all(torch.equal(oa.state[a]["anchor"], a.detach()) for a in pa)


def test_lookahead_state_round_trips_and_is_dropped_without_it():
    ma, inja, pa = _model(3)
    opt = build_optimizer(_cfg(keel_lookahead=True), pa, pairs=lora_mod.lora_pairs(inja))
    for s in range(2):
        _step(ma, pa, opt, s)
    assert opt.on_probe(55.0, 1.0) == "anchor"
    _step(ma, pa, opt, 2)
    sd = opt.state_dict()
    mb, injb, pb = _model(3)
    with torch.no_grad():
        for a, b in zip(pa, pb):
            b.copy_(a)
    ob = build_optimizer(_cfg(keel_lookahead=True), pb, pairs=lora_mod.lora_pairs(injb))
    ob.load_state_dict(sd)
    assert ob.anchor_score == 55.0
    for a, b in zip(pa, pb):
        assert torch.equal(ob.state[b]["anchor"], opt.state[a]["anchor"])
        assert ob.state[b]["anchor"].dtype == torch.float32
    # the restored optimizer goes on from the restored anchor
    ob._misses = 2
    before = [b.detach().clone() for b in pb]
    assert ob.on_probe(54.0, 1.0) == "pull"
    for b, x, a in zip(pb, before, pa):
        assert torch.allclose(b.detach(), torch.lerp(x, opt.state[a]["anchor"], 0.5), atol=1e-7)
    # the lookahead off: the anchor is dropped on load; Automagic 4 loads the state and steps
    mc, injc, pc = _model(3)
    oc = build_optimizer(_cfg(), pc, pairs=lora_mod.lora_pairs(injc))
    oc.load_state_dict(sd)
    assert all("anchor" not in oc.state[c] and "anchor_score" not in oc.state[c] for c in pc)
    assert oc.anchor_score is None and oc.on_probe(60.0, 1.0) is None
    md, injd, pd = _model(3)
    od = build_optimizer(_cfg(optimizer="automagic5"), pd)
    od.load_state_dict(sd)
    _step(md, pd, od, 3)


def test_trainer_hands_the_probe_decision_to_keel_and_syncs_the_replicas_after_a_pull():
    from types import SimpleNamespace

    from rulztrainer.trainer import Trainer

    torch.manual_seed(16)
    p = torch.nn.Parameter(torch.randn(4, 4))
    opt = Keel5([p], lr=1e-3, fused=False, bands=1, consensus=0.0, lookahead=True, lookahead_grace=0)
    synced = []
    dp = SimpleNamespace(sync_weights=lambda: synced.append(True))
    me = SimpleNamespace(controller=SimpleNamespace(combined_ema=50.0), cfg=_cfg(likeness_noise_band=2.0), dp=dp,
                         ema=None)
    Trainer._keel_probe(me, opt, None, True)
    assert opt.anchor_score == 50.0 and not synced
    me.controller.combined_ema = 51.0  # within the band, but up since the previous probe: no pull
    Trainer._keel_probe(me, opt, None, True)
    assert not synced
    me.controller.combined_ema = 49.0  # a miss, and grace 0 pulls: the replicas follow
    Trainer._keel_probe(me, opt, None, True)
    assert synced == [True]
    me.controller.combined_ema = 48.0
    Trainer._keel_probe(me, opt, None, False)  # the parallel race: no sync
    assert synced == [True]
    me.controller = None  # no probes: nothing
    Trainer._keel_probe(me, opt, None, True)
    plain = Automagic5([p], lr=1e-3, fused=False)
    me.controller = SimpleNamespace(combined_ema=60.0)
    Trainer._keel_probe(me, plain, None, True)  # another optimizer: nothing
    assert synced == [True]


def test_an_async_probe_anchors_the_copy_that_scored_and_pulls_the_live_weights():
    from types import SimpleNamespace

    from rulztrainer.trainer import Trainer

    model, injected, params = _model(17)
    opt = build_optimizer(_cfg(keel_lookahead=True, keel_lookahead_grace=0), params,
                          pairs=lora_mod.lora_pairs(injected))
    sent = lora_mod.lora_state(injected)  # what went to the probe GPU
    with torch.no_grad():
        for p in params:  # training went on while it rendered
            p.add_(0.5)
    live = [p.detach().clone() for p in params]
    me = SimpleNamespace(controller=SimpleNamespace(combined_ema=50.0), cfg=_cfg(likeness_noise_band=1.0), dp=None,
                         ema=None, injected=injected)
    Trainer._keel_probe(me, opt, scored=sent)
    assert opt.anchor_score == 50.0
    for name, m in injected.items():
        for part, p in m.adapter_params().items():
            assert torch.equal(opt.state[p]["anchor"], sent[name]["params"][part].float())  # the copy, not the live
            assert not torch.equal(opt.state[p]["anchor"], p.detach().float())
    me.controller.combined_ema = 49.0  # a miss, grace 0: the pull moves the live weights toward the copy
    Trainer._keel_probe(me, opt, scored=sent)
    for p, x in zip(params, live):
        assert torch.allclose(p.detach().float(), torch.lerp(x.float(), opt.state[p]["anchor"], 0.5), atol=1e-2)


# ---------------------------------------------------------------- the face-token gain


def _face_pair(seed: int, n_in: int = 8, n_out: int = 6, rank: int = 4):
    torch.manual_seed(seed)
    m = lora_mod.LoRALinear(torch.nn.Linear(n_in, n_out), rank, float(rank))
    for p in m.adapter_params().values():
        torch.nn.init.normal_(p)
    return m


def test_face_token_mask_is_row_major_over_the_cells():
    assert lora_mod.face_token_mask(None, 3, 4) is None
    m = lora_mod.face_token_mask((1, 0, 3, 2), 3, 4)
    assert m.shape == (12,) and m.dtype == torch.bool and m.nonzero().flatten().tolist() == [1, 2, 5, 6]


def test_face_tap_reports_the_face_and_the_whole_gradient_energy():
    m = _face_pair(20)
    got = []
    layout = {"sample": 0, "img": (1, 3), "txt": (0, 1)}  # tokens 1 to 3 are the image, 0 and 4 text
    mask = torch.tensor([True, False, True])
    lora_mod.arm_face_tap({"a": m}, [mask, None], lambda: layout, lambda p, ef, et: got.append((p, ef, et)))
    x = torch.randn(2, 5, 8)
    w = torch.randn(2, 5, 6)
    (m(x) * w).sum().backward()
    assert len(got) == 1 and got[0][0] is m.lora_up.weight
    h = x @ m.lora_down.weight.T
    du = w * m.scale  # the gradient of the LoRA output before its scale
    g = du[0].T @ h[0]  # sample 0 alone: sample 1 has no face
    gf = (du[0, 1:4] * mask[:, None].float()).T @ h[0, 1:4]
    assert torch.allclose(got[0][2], g.pow(2).sum(), rtol=1e-4)
    assert torch.allclose(got[0][1], gf.pow(2).sum(), rtol=1e-4)
    assert torch.allclose(m.lora_up.weight.grad, m.scale * (g + du[1].T @ h[1]), rtol=1e-4)  # the real gradient
    # an image-only input (a double-stream block's image side) is all image tokens; a text-only one is skipped
    got.clear()
    (m(x[:, 1:4]) * w[:, 1:4]).sum().backward()
    assert len(got) == 1 and torch.allclose(got[0][2], (du[0, 1:4].T @ h[0, 1:4]).pow(2).sum(), rtol=1e-4)
    got.clear()
    (m(x[:, :2]) * w[:, :2]).sum().backward()
    assert not got
    with torch.no_grad():  # no gradient: no hook
        m(x)
    lora_mod.disarm_face_tap({"a": m})
    assert m.face_sink is None and m.face_masks is None
    (m(x) * w).sum().backward()
    assert not got


def test_face_tap_under_activation_checkpointing_reports_each_layer_once_with_the_same_energies():
    from rulztrainer import alignment as A

    out = {}
    for ckpt in (False, True):
        model, injected, params = _model(21)
        model.gradient_checkpointing = ckpt
        model._rz_taps = taps = A.Taps()
        names = {m.lora_up.weight: n for n, m in injected.items()}
        got = []
        mask = torch.zeros(16, dtype=torch.bool)  # 4 x 4 latent cells
        mask[5:11] = True
        lora_mod.arm_face_tap(injected, [mask], lambda: taps.layout,
                              lambda p, ef, et: got.append((names[p], float(ef), float(et))))
        g = torch.Generator().manual_seed(1)
        x = torch.randn(1, 128, 4, 4, generator=g).to(torch.bfloat16)
        c = torch.randn(1, 5, 32, generator=g).to(torch.bfloat16)
        taps.begin([[]], attention=False)
        loss = model(x, torch.tensor([300.0]), c).float().pow(2).mean()
        taps.stop()
        loss.backward()
        taps.end()
        lora_mod.disarm_face_tap(injected)
        assert sorted(n for n, _, _ in got) == sorted(injected)  # every LoRA layer once
        assert all(0 < ef <= et * (1 + 1e-4) for _, ef, et in got)
        out[ckpt] = {n: (ef, et) for n, ef, et in got}
    for n in injected:
        assert out[False][n] == pytest.approx(out[True][n], rel=1e-3), n


def _pairs(seed: int, n: int = 3):
    torch.manual_seed(seed)
    pairs = [(torch.nn.Parameter(torch.randn(4, 8)), torch.nn.Parameter(torch.randn(6, 4))) for _ in range(n)]
    return pairs, [t for pair in pairs for t in pair]


def test_face_gain_scales_each_pair_by_its_share_against_the_median():
    pairs, params = _pairs(22)
    ref, rparams = _pairs(22)
    kw = dict(lr=1e-3, fused=False, bands=1, consensus=0.0, gauge=False, cautious=False)
    with pytest.raises(ValueError, match="face_gain_max"):
        Keel5(params, face_gain_max=0.5, **kw)
    with pytest.raises(ValueError, match="face_gain_beta"):
        Keel5(params, face_gain_beta=1.0, **kw)
    opt = Keel5(params, pairs=pairs, face_gain=1.0, face_gain_max=2.0, face_gain_beta=0.0, **kw)
    plain = Keel5(rparams, pairs=ref, **kw)
    grads = [torch.randn_like(t) for t in params]
    gains = (1.6, 1.0, 0.5)  # shares 0.8, 0.5, 0.2 against the median 0.5, the last clamped at 1 / 2
    for s in range(3):
        deltas = []
        for o, ps in ((opt, params), (plain, rparams)):
            o.zero_grad(set_to_none=True)
            if o is opt and s == 2:  # the face tap's reports, two micro-batches each: summed
                for (_, up), share in zip(pairs, (0.8, 0.5, 0.2)):
                    opt.face_energy(up, torch.tensor(share), torch.tensor(1.0))
                    opt.face_energy(up, torch.tensor(share), torch.tensor(1.0))
            before = [t.detach().clone() for t in ps]
            for t, g in zip(ps, grads):
                t.grad = g.clone()
            o.step()
            deltas.append([t.detach() - b for t, b in zip(ps, before)])
        for i, ((down, up), gain) in enumerate(zip(pairs, gains)):
            for k in (2 * i, 2 * i + 1):
                if s < 2:
                    assert torch.equal(deltas[0][k], deltas[1][k])
                else:
                    assert torch.allclose(deltas[0][k], gain * deltas[1][k], rtol=1e-4, atol=1e-6), (i, k)  # a few ulps of p
            if s == 2:
                assert float(opt.state[up]["face_gain"]) == pytest.approx(gain)
                assert float(opt.state[down]["face_gain"]) == pytest.approx(gain)  # the pair's down the same
    assert opt.face_gain_stats() == pytest.approx((0.5, 1.0, 1.6, 3))
    assert not opt._face_e  # the step's reports are cleared
    opt.face_energy(pairs[0][1], torch.tensor(1.0), torch.tensor(1.0))  # outside a step: ignored
    assert not opt._face_e
    # the EMA keeps most of the previous gain; a pair reported without energy keeps its gain
    opt.face_gain_beta = 0.5
    opt.zero_grad(set_to_none=True)
    for (_, up), share in zip(pairs[:2], (0.8, 0.2)):
        opt.face_energy(up, torch.tensor(share), torch.tensor(1.0))
    opt.face_energy(pairs[2][1], torch.tensor(0.0), torch.tensor(0.0))
    for t, g in zip(params, grads):
        t.grad = g.clone()
    opt.step()
    # the median of the two reported shares is the lower middle (0.2, torch's median): gains 4 -> 2 (clamped) and 1
    assert float(opt.state[pairs[0][1]]["face_gain"]) == pytest.approx(0.5 * 1.6 + 0.5 * 2.0)
    assert float(opt.state[pairs[1][1]]["face_gain"]) == pytest.approx(0.5 * 1.0 + 0.5 * 1.0)
    assert float(opt.state[pairs[2][1]]["face_gain"]) == pytest.approx(0.5)


def test_face_gain_on_without_a_report_leaves_training_bitwise():
    ma, inja, pa = _model(5)
    mb, injb, pb = _model(5)
    oa = build_optimizer(_cfg(keel_face_gain=1.0), pa, pairs=lora_mod.lora_pairs(inja))
    ob = build_optimizer(_cfg(), pb, pairs=lora_mod.lora_pairs(injb))
    for s in range(4):
        _step(ma, pa, oa, s)
        _step(mb, pb, ob, s)
        assert all(torch.equal(a, b) for a, b in zip(pa, pb)), s
    assert oa.face_gain_stats() is None


def test_face_gain_state_round_trips_and_is_dropped_without_it():
    pairs, params = _pairs(23)
    kw = dict(lr=1e-3, fused=False, bands=1, consensus=0.0)
    opt = Keel5(params, pairs=pairs, face_gain=1.0, face_gain_beta=0.0, **kw)
    grads = [torch.randn_like(t) for t in params]
    for s in range(2):
        opt.zero_grad(set_to_none=True)
        for (_, up), share in zip(pairs, (0.9, 0.3, 0.6)):
            opt.face_energy(up, torch.tensor(share), torch.tensor(1.0))
        for t, g in zip(params, grads):
            t.grad = g.clone()
        opt.step()
    sd = opt.state_dict()
    for face_gain in (1.0, 0.0):
        pairs2, params2 = _pairs(23)
        o2 = Keel5(params2, pairs=pairs2, face_gain=face_gain, **kw)
        o2.load_state_dict(sd)
        for a, b in zip(params, params2):
            if face_gain > 0:
                assert torch.equal(o2.state[b]["face_gain"], opt.state[a]["face_gain"])
                assert o2.state[b]["face_gain"].dtype == torch.float32 and o2.state[b]["face_gain"].dim() == 0
            else:
                assert "face_gain" not in o2.state[b]
    _, params3 = _pairs(23)
    o3 = Automagic5(params3, lr=1e-3, fused=False)
    o3.load_state_dict(sd)
    for t, g in zip(params3, grads):
        t.grad = g.clone()
    o3.step()


def test_the_trainer_installs_the_layout_taps_for_the_face_gain():
    from types import SimpleNamespace

    from rulztrainer import alignment as A
    from rulztrainer.trainer import Trainer

    model, _, _ = _model(6)
    me = SimpleNamespace(race_rows=None, ft=None, race_parallel=False, replicas=[(model, None, None)])
    Trainer._setup_alignment(me, _cfg(keel_face_gain=1.0), [])
    taps = model._rz_taps
    assert isinstance(taps, A.Taps) and not taps.hidden_layers and not taps.attn_layers
    model2, _, _ = _model(6)
    me.replicas = [(model2, None, None)]
    Trainer._setup_alignment(me, _cfg(), [])
    assert not hasattr(model2, "_rz_taps")
    me.race_parallel = True  # the parallel race: no tap
    Trainer._setup_alignment(me, _cfg(keel_face_gain=1.0), [])
    assert not hasattr(model2, "_rz_taps")
    model3, _, _ = _model(6)  # the face-and-body version the same
    me.race_parallel = False
    me.replicas = [(model3, None, None)]
    Trainer._setup_alignment(me, _cfg(optimizer="keel5_fb", keel_face_gain=1.0), [])
    assert isinstance(model3._rz_taps, A.Taps)


# ---------------------------------------------------------------- the face-and-body version (keel_fb)


def test_magnitude_vote_weighs_each_gradient_by_its_size():
    torch.manual_seed(30)
    p = torch.nn.Parameter(torch.randn(16, 8))
    g1 = torch.rand(16, 8) + 0.5
    g2 = torch.where(torch.rand(16, 8) < 0.5, -1.0, 1.0) * 1e-3 * g1  # a micro-batch with little to say: tiny,
    with pytest.raises(ValueError, match="consensus_mode"):  # random signs
        Keel5([p], lr=1e-4, fused=False, bands=1, consensus_mode="votes")
    sign = Keel5([p], lr=1e-4, fused=False, bands=1, consensus=0.5)
    _micro_batches(p, [g1, g2], sign)
    sign.gather()
    gs = sign._element_gain(p)
    sign.step()  # disarmed: its hook leaves the next optimizer's step on the same tensor alone
    mag = Keel5([p], lr=1e-4, fused=False, bands=1, consensus=0.5, consensus_mode="magnitude")
    _micro_batches(p, [g1, g2], mag)
    assert torch.equal(mag._mag[p], g1.abs() + g2.abs()) and p not in mag._agree  # the sizes, until gather()
    mag.gather()
    assert p not in mag._mag
    ratio = (g1 + g2).abs() / (g1.abs() + g2.abs())
    assert torch.allclose(mag._agree[p], ratio) and mag._agree[p].dtype == torch.float32
    assert torch.equal(p.grad, g1 + g2)
    disagree = g2 < 0
    # the sign vote: the disagreeing elements fall to the floor; the magnitude vote: they barely move from 1
    gm = mag._element_gain(p)
    assert torch.equal(gs[disagree], torch.full_like(gs[disagree], 0.5))
    assert torch.equal(gs[~disagree], torch.ones_like(gs[~disagree]))
    assert (gm > 0.99).all() and (gm[disagree] < 1.0).all() and (gm[~disagree] == 1.0).all()  # the same way: 1
    assert torch.allclose(gm, consensus_gate(ratio, 1, 0.5, 2.0))
    rows = mag._element_gain(p, 4, 9)
    assert torch.equal(rows, gm[4:9]) and torch.allclose(mag._agree[p], ratio)  # the ratio is left as it is
    want = (float(gm.sum()) + float(gm[4:9].sum())) / (gm.numel() + 40)  # the full call and the rows, once each
    assert mag.gate_mean() == pytest.approx(want)
    mag.step()
    assert not mag._mag and not mag._agree
    # a gradient exactly 0 in every micro-batch: ratio 0 (the floor), not NaN
    z1, z2 = g1.clone(), g1.clone()
    z1[0], z2[0] = 0.0, 0.0
    _micro_batches(p, [z1, z2], mag)
    mag.gather()
    assert torch.equal(mag._agree[p][0], torch.zeros(8)) and torch.equal(mag._agree[p][1:], torch.ones(15, 8))
    assert torch.equal(mag._element_gain(p)[0], torch.full((8,), 0.5))
    mag.step()


def test_magnitude_vote_in_the_replica_path_matches_the_hook():
    torch.manual_seed(31)
    p = torch.nn.Parameter(torch.randn(6, 5))
    grads = [torch.randn(6, 5) for _ in range(3)]
    grads[1][2] = 0.0  # a row the second gradient says nothing about
    kw = dict(lr=1e-4, fused=False, bands=1, consensus=0.5, consensus_mode="magnitude")
    ref = Keel5([p], **kw)
    _micro_batches(p, grads, ref)  # all three through the hook
    ref.gather()
    ref_ratio, ref_gate = ref._agree[p].clone(), ref._element_gain(p).clone()
    ref.step()  # disarmed: its hook leaves the next optimizer's step on the same tensor alone
    opt = Keel5([p], **kw)
    _micro_batches(p, grads[:1], opt)  # the primary's micro-batch through the hook, the other two as replicas
    for g in grads[1:]:  # as reduce_grads does, before the gather (the step loop's order): the sums stay open
        g = opt.take_replica(p, g)
        p.grad = g.clone() if p.grad is None else p.grad.add_(g)
    assert p in opt._mag and p not in opt._agree
    opt.gather()
    assert opt._votes[p] == 3 and torch.allclose(p.grad, sum(grads), rtol=1e-6, atol=1e-7)
    assert torch.allclose(opt._agree[p], ref_ratio, rtol=1e-6, atol=1e-7)  # the same sums, in another order
    assert torch.allclose(opt._element_gain(p), ref_gate, rtol=1e-6, atol=1e-7)
    opt.step()
    # a reduce after the gather: the ratio is carried forward (the sum of sizes behind it recovered)
    late = Keel5([p], **kw)
    _micro_batches(p, grads[:1], late)
    late.gather()
    for g in grads[1:]:
        p.grad.add_(late.take_replica(p, g))
    assert late._votes[p] == 3 and torch.allclose(late._agree[p], ref_ratio, rtol=1e-5, atol=1e-6)
    assert torch.allclose(late._element_gain(p), ref_gate, rtol=1e-5, atol=1e-6)
    late.step()
    # a replica's gradient for a tensor the primary never touched: one vote, 1 where it has a gradient, no gate
    q = torch.nn.Parameter(torch.randn(3))
    o2 = Keel5([q], **kw)
    o2.zero_grad()
    gq = torch.tensor([1.0, 0.0, -2.0])
    assert torch.equal(o2.take_replica(q, gq), gq) and torch.equal(o2._mag[q], gq.abs())
    q.grad = gq.clone()  # as the reduce does
    o2.gather()
    assert torch.equal(o2._agree[q], torch.tensor([1.0, 0.0, 1.0])) and q not in o2._mag
    assert o2._votes[q] == 1 and o2._element_gain(q) is None


def test_body_token_mask_is_the_person_outside_the_face():
    from rulztrainer import regions as RG

    bw, bh = 4 * RG.CELL, 3 * RG.CELL  # a 4 x 3 cell grid
    person = np.zeros((bh, bw), dtype=bool)
    person[:, RG.CELL:3 * RG.CELL] = True  # the middle two columns
    face = (RG.CELL, 0, 2 * RG.CELL, RG.CELL)  # the cell (1, 0)
    rm = RG.build_weight_map(bw, bh, face, person, 3.0, 1.5, 0.3, face_margin=0.0, feather=0)
    assert rm.has_person and rm.face_cells == (1, 0, 2, 1)
    m = lora_mod.body_token_mask(rm, 3, 4)
    assert m.shape == (12,) and m.dtype == torch.bool
    assert m.nonzero().flatten().tolist() == [2, 5, 6, 9, 10]  # the person's cells minus the face cell (1)
    assert lora_mod.body_token_mask(RG.uniform_region_map(bw, bh), 3, 4) is None  # no person
    assert lora_mod.body_token_mask(rm, 4, 4) is None  # another grid: not this map
    assert lora_mod.body_token_mask(None, 3, 4) is None
    whole = RG.build_weight_map(bw, bh, (0, 0, bw, bh), person, 3.0, 1.5, 0.3, face_margin=0.0, feather=0)
    assert whole.has_person and lora_mod.body_token_mask(whole, 3, 4) is None  # the face box covers the person
    flipped = RG.flip_region_map(rm, bw)
    assert lora_mod.body_token_mask(flipped, 3, 4).nonzero().flatten().tolist() == [1, 5, 6, 9, 10]


def test_face_tap_reports_the_body_energy_as_a_fourth_value():
    m = _face_pair(32)
    got = []
    layout = {"sample": 0, "img": (1, 3), "txt": (0, 1)}
    face = torch.tensor([True, False, False])
    body = torch.tensor([False, True, True])
    lora_mod.arm_face_tap({"a": m}, [face, None, None], lambda: layout, lambda *a: got.append(a),
                          body_masks=[body, body, None])  # sample 1: a body without a face; sample 2: neither
    assert m.body_masks is not None
    x = torch.randn(3, 5, 8)
    w = torch.randn(3, 5, 6)
    (m(x) * w).sum().backward()
    assert len(got) == 1 and len(got[0]) == 4 and got[0][0] is m.lora_up.weight
    h = x @ m.lora_down.weight.T
    du = w * m.scale
    g = du[0].T @ h[0] + du[1].T @ h[1]  # samples 0 and 1 count; 2 has neither mask
    gf = (du[0, 1:4] * face[:, None].float()).T @ h[0, 1:4]
    gb = sum((du[j, 1:4] * body[:, None].float()).T @ h[j, 1:4] for j in (0, 1))
    assert torch.allclose(got[0][1], gf.pow(2).sum(), rtol=1e-4)
    assert torch.allclose(got[0][2], g.pow(2).sum(), rtol=1e-4)
    assert torch.allclose(got[0][3], gb.pow(2).sum(), rtol=1e-4)
    # a batch with body masks only: the face energy reports 0, not nothing
    got.clear()
    lora_mod.arm_face_tap({"a": m}, [None, None, None], lambda: layout, lambda *a: got.append(a),
                          body_masks=[body, None, None])
    (m(x) * w).sum().backward()
    assert len(got) == 1 and float(got[0][1]) == 0.0 and float(got[0][3]) > 0
    assert torch.allclose(got[0][2], (du[0].T @ h[0]).pow(2).sum(), rtol=1e-4)
    # without body masks the report has three values (the plain face tap)
    got.clear()
    lora_mod.arm_face_tap({"a": m}, [face, None, None], lambda: layout, lambda *a: got.append(a))
    (m(x) * w).sum().backward()
    assert len(got) == 1 and len(got[0]) == 3
    lora_mod.disarm_face_tap({"a": m})
    assert m.body_masks is None and m.face_masks is None and m.face_sink is None


def test_face_and_body_gain_combines_the_two_shares():
    pairs, params = _pairs(33)
    kw = dict(lr=1e-3, fused=False, bands=1, consensus=0.0, gauge=False, cautious=False, face_gain=1.0,
              face_gain_max=4.0, face_gain_beta=0.0)
    with pytest.raises(ValueError, match="body_weight"):
        Keel5(params, pairs=pairs, body_weight=-1, **kw)
    opt = Keel5(params, pairs=pairs, body_weight=1.0, **kw)
    grads = [torch.randn_like(t) for t in params]

    def step(reports):
        opt.zero_grad(set_to_none=True)
        for (_, up), r in zip(pairs, reports):
            opt.face_energy(up, *[torch.tensor(float(v)) for v in r])
        for t, g in zip(params, grads):
            t.grad = g.clone()
        opt.step()
        return [float(opt.state[up]["face_gain"]) for _, up in pairs]

    # face shares 0.8, 0.5, 0.2 (ratios 1.6, 1, 0.4 against the median 0.5) and body shares the mirror: the
    # geometric mean with equal weight is sqrt(1.6 x 0.4) = 0.8 for the outer pairs, 1 for the middle one
    assert step([(0.8, 1.0, 0.2), (0.5, 1.0, 0.5), (0.2, 1.0, 0.8)]) == pytest.approx([0.8, 1.0, 0.8], rel=1e-5)
    assert [float(opt.state[d]["face_gain"]) for d, _ in pairs] == pytest.approx([0.8, 1.0, 0.8], rel=1e-5)
    # person-only photos (no face energy anywhere): the body ratio alone
    assert step([(0.0, 1.0, 0.2), (0.0, 1.0, 0.5), (0.0, 1.0, 0.8)]) == pytest.approx([0.4, 1.0, 1.6], rel=1e-5)
    # face crops (no body energy anywhere): the face ratio alone
    assert step([(0.8, 1.0, 0.0), (0.5, 1.0, 0.0), (0.2, 1.0, 0.0)]) == pytest.approx([1.6, 1.0, 0.4], rel=1e-5)
    # reports without a body value at all (the plain face tap): the face path
    assert step([(0.8, 1.0), (0.5, 1.0), (0.2, 1.0)]) == pytest.approx([1.6, 1.0, 0.4], rel=1e-5)
    # the body weight tilts the mean: weight 3 -> exp((log r_face + 3 log r_body) / 4)
    opt.body_weight = 3.0
    w0 = math.exp((math.log(1.6) + 3 * math.log(0.4)) / 4)
    w2 = math.exp((math.log(0.4) + 3 * math.log(1.6)) / 4)
    assert step([(0.8, 1.0, 0.2), (0.5, 1.0, 0.5), (0.2, 1.0, 0.8)]) == pytest.approx([w0, 1.0, w2], rel=1e-5)
    # a pair reported without any energy keeps its gain; the others move (the median is now over the two)
    before = [float(opt.state[up]["face_gain"]) for _, up in pairs]
    after = step([(0.8, 1.0, 0.2), (0.0, 0.0, 0.0), (0.2, 1.0, 0.8)])
    assert after[1] == before[1] and after[0] != before[0] and after[2] != before[2]
    assert opt.face_gain_stats()[3] == 3 and not opt._face_e
    # a pair with no face energy while the face is present elsewhere: its face ratio is the floor, the gain
    # finite and clamped (shares 0, 0.5, 0.2 -> median 0.2; body 0.2, 0.5, 0.8 -> median 0.5; weight 3)
    got = step([(0.0, 1.0, 0.2), (0.5, 1.0, 0.5), (0.2, 1.0, 0.8)])
    assert got == pytest.approx([0.25, 2.5 ** 0.25, 1.6 ** 0.75], rel=1e-5) and all(math.isfinite(v) for v in got)


def test_keel_fb_is_keel_with_the_body_share_and_the_magnitude_vote():
    from rulztrainer import race as R
    from rulztrainer.finetune import BYTES_PER_PARAM

    assert "keel5_fb" in OPTIMIZERS and "keel5_fb" in AUTOMAGIC and KEEL == ("keel5", "keel5_fb", "keel3", "keel3_fb")
    assert keel_consensus_mode("auto", "keel5") == "sign" and keel_consensus_mode("auto", "keel5_fb") == "magnitude"
    assert keel_consensus_mode("sign", "keel5_fb") == "sign" and keel_consensus_mode("Magnitude", "keel5") == "magnitude"
    with pytest.raises(ValueError, match="keel_consensus_mode"):
        _cfg(keel_consensus_mode="votes").validate()
    with pytest.raises(ValueError, match="keel_body_weight"):
        _cfg(optimizer="keel5_fb", keel_body_weight=-0.5).validate()
    _cfg(optimizer="keel5_fb", keel_band_weights="subject", keel_consensus_mode="magnitude").validate()
    # the person masks are wanted by keel_fb's gain alone
    fb = _cfg(optimizer="keel5_fb", keel_face_gain=1.0)
    assert fb.wants_person_masks() and fb.wants_regions()
    assert not _cfg(optimizer="keel5_fb").wants_person_masks()  # the gain is off
    assert not _cfg(optimizer="keel5_fb", keel_face_gain=1.0, keel_body_weight=0).wants_person_masks()
    assert _cfg(keel_face_gain=1.0).wants_regions() and not _cfg(keel_face_gain=1.0).wants_person_masks()  # plain
    assert {"keel_consensus_mode", "keel_body_weight"} <= set(R.RACE_KEYS["LR & optimizer"])
    assert BYTES_PER_PARAM["keel5_fb"] == BYTES_PER_PARAM["keel5"]
    import webui

    assert {"keel_consensus_mode", "keel_body_weight"} <= set(webui.RACE_LABELS)
    TrainConfig(race=True, probe_every=10, face_refs=["ref.png"], steps=60, race_configs=[
        {"name": "a", "optimizer": "keel5"}, {"name": "b", "optimizer": "keel5_fb"},
        {"name": "c", "optimizer": "keel5_fb", "keel_consensus_mode": "sign", "keel_body_weight": 0.5}]).validate()
    # build_optimizer: one class, the vote and the body weight resolved per name
    model, injected, params = _model(34)
    pairs = lora_mod.lora_pairs(injected)
    fbo = build_optimizer(_cfg(optimizer="keel5_fb", keel_face_gain=1.0), params, pairs=pairs)
    assert isinstance(fbo, Keel5) and fbo.consensus_mode == "magnitude" and fbo.body_weight == 1.0
    plain = build_optimizer(_cfg(keel_face_gain=1.0, keel_body_weight=2.0), params, pairs=pairs)
    assert plain.consensus_mode == "sign" and plain.body_weight == 0.0  # keel_body_weight is keel_fb's
    forced = build_optimizer(_cfg(optimizer="keel5_fb", keel_consensus_mode="sign", keel_body_weight=0.5), params,
                             pairs=pairs)
    assert forced.consensus_mode == "sign" and forced.body_weight == 0.5
    assert pairs_sigma(_cfg(optimizer="keel5_fb")) and not pairs_sigma(_cfg(optimizer="automagic5"))
    # a trained keel state resumes under keel_fb and back (one class)
    for i in range(3):
        _step(model, params, plain, i, sigma=0.3)
    fbo.load_state_dict(plain.state_dict())
    assert abs(current_lr(fbo, None) - current_lr(plain, None)) < 1e-12
    _step(model, params, fbo, 3, sigma=0.3)
    plain.load_state_dict(fbo.state_dict())
    _step(model, params, plain, 4, sigma=0.3)
    assert all(torch.isfinite(t).all() for t in params)


def test_keel_fb_with_its_switches_off_is_automagic5_bitwise():
    ma, _, pa = _model(35)
    mb, injb, pb = _model(35)
    oa = build_optimizer(_cfg(optimizer="automagic5"), pa)
    ob = build_optimizer(_cfg(optimizer="keel5_fb", keel_gauge=False, keel_cautious=False, keel_bands=1), pb,
                         pairs=lora_mod.lora_pairs(injb))
    assert ob.consensus_mode == "magnitude" and ob.consensus == 0.0 and ob.body_weight == 1.0
    for i in range(4):
        assert _step(ma, pa, oa, i) == _step(mb, pb, ob, i)
    assert all(torch.equal(a, b) for a, b in zip(pa, pb))



# ---------------------------------------------------------------- Keel5 on Automagic 3 (keel3, keel3_fb)


def test_keel3_with_its_switches_off_is_automagic3_bitwise():
    from rulztrainer.optimizers.automagic3 import Automagic3
    from rulztrainer.optimizers.keel import Keel3

    ma, _, pa = _model(40)
    mb, injb, pb = _model(40)
    mc, injc, pc = _model(40)
    oa = build_optimizer(_cfg(optimizer="automagic3"), pa)
    ob = build_optimizer(_cfg(optimizer="keel3", keel_gauge=False), pb, pairs=lora_mod.lora_pairs(injb))  # bands unseen
    oc = build_optimizer(_cfg(optimizer="keel3_fb", keel_gauge=False, keel_bands=1), pc,
                         pairs=lora_mod.lora_pairs(injc))
    assert isinstance(ob, Keel3) and isinstance(oc, Keel3) and isinstance(oa, Automagic3)
    assert not isinstance(oa, Keel3) and not isinstance(ob, Keel5) and not hasattr(ob, "sensitivity_quantile")
    assert ob.consensus_mode == "sign" and oc.consensus_mode == "magnitude" and oc.body_weight == 1.0
    assert len(ob._hook_handles) == len(pb)
    for i in range(8):
        la = _step(ma, pa, oa, i)
        assert la == _step(mb, pb, ob, i) == _step(mc, pc, oc, i, sigma=0.3)
    assert all(torch.equal(a, b) and torch.equal(a, c) for a, b, c in zip(pa, pb, pc))
    assert current_lr(oa, None) == current_lr(ob, None) == current_lr(oc, None)


def test_keel3_gauge_bands_and_consensus_change_the_step_and_stay_finite():
    ma, _, pa = _model(41)
    mb, injb, pb = _model(41)
    oa = build_optimizer(_cfg(optimizer="automagic3"), pa)
    cfg = _cfg(optimizer="keel3", keel_band_weights="identity", keel_consensus=0.5)
    ob = build_optimizer(cfg, pb, pairs=lora_mod.lora_pairs(injb))
    for i in range(12):
        _step(ma, pa, oa, i)
        _step(mb, pb, ob, i, sigma=(0.3 if i % 2 else 0.9))
    assert any(not torch.equal(a, b) for a, b in zip(pa, pb))
    assert all(torch.isfinite(p).all() for p in pb)
    assert cfg.automagic_min_lr <= current_lr(ob, None) <= cfg.automagic_max_lr
    share = ob.cautious_share()
    assert share is not None and 0.0 < share <= 1.0
    rel, counts = ob.band_stats()
    assert counts[band_of(0.3, 8)] == 6 and counts[band_of(0.9, 8)] == 6
    assert ob.update_gain is None  # cleared after every step
    assert not any("sens_ref" in st for st in ob.state.values())  # Automagic 3 has no sensitivity reference


def test_update_gain_scales_the_step_and_not_the_decay_on_automagic3():
    from rulztrainer.optimizers.automagic3 import Automagic3

    torch.manual_seed(4)
    p0 = torch.randn(8, 6)
    g = torch.randn(8, 6)
    runs = {}
    for gain in (None, 0.5):
        for wd in (0.0, 0.1):
            p = torch.nn.Parameter(p0.clone())
            opt = Automagic3([p], lr=1e-3, fused=False, weight_decay=wd, polarity_history=4)
            assert opt.update_gain is None and opt._element_gain(p) is None
            for _ in range(2):
                p.grad = g.clone()
                opt.update_gain = gain
                opt.step()
            runs[gain, wd] = p0 - p.detach()
    assert torch.allclose(runs[0.5, 0.0], runs[None, 0.0] * 0.5, rtol=0.03, atol=2e-7)
    assert runs[None, 0.0].abs().max() > 5e-4
    # the decay is not scaled by the gain: the difference the decay makes is the same at both gains
    d_none = runs[None, 0.1] - runs[None, 0.0]
    d_half = runs[0.5, 0.1] - runs[0.5, 0.0]
    assert torch.allclose(d_none, d_half, rtol=0.05, atol=2e-7) and d_none.abs().max() > 1e-7


def test_keel3_consensus_gate_and_element_gain_reach_automagic3s_update():
    from rulztrainer.optimizers.keel import Keel3

    torch.manual_seed(9)
    p0 = torch.randn(8, 8)
    base = torch.rand(8, 8) + 0.5
    disagree = torch.zeros(8, 8, dtype=torch.bool)
    disagree[:4] = True
    g1 = base.clone()
    g2 = torch.where(disagree, -0.5 * base, base)
    moved = {}
    for consensus in (0.0, 0.5, 1.0):
        p = torch.nn.Parameter(p0.clone())
        opt = Keel3([p], lr=1e-3, fused=False, bands=1, consensus=consensus, weight_decay=0.0, polarity_history=4)
        for _ in range(2):
            _micro_batches(p, [g1, g2], opt)
            opt.step()
        moved[consensus] = (p0 - p.detach()).abs()
    assert (moved[0.0] > 0).all()
    assert torch.allclose(moved[0.5][~disagree], moved[0.0][~disagree], rtol=0.03, atol=2e-7)
    assert torch.allclose(moved[0.5][disagree], moved[0.0][disagree] * 0.5, rtol=0.03, atol=2e-7)
    assert torch.equal(moved[1.0][disagree], torch.zeros_like(moved[1.0][disagree]))
    # a hand-set face gain (the token gain's route into _element_gain) scales the second step the same way
    runs = {}
    for fg in (1.0, 0.25):
        p = torch.nn.Parameter(p0.clone())
        opt = Keel3([p], lr=1e-3, fused=False, bands=1, consensus=0.0, weight_decay=0.0, polarity_history=4,
                    face_gain=1.0)
        _micro_batches(p, [g1], opt)
        opt.step()
        mid = p.detach().clone()
        opt.state[p]["face_gain"] = torch.tensor(fg)
        _micro_batches(p, [g1], opt)
        opt.step()
        runs[fg] = (mid - p.detach()).abs()
    assert runs[1.0].max() > 0 and torch.allclose(runs[0.25], runs[1.0] * 0.25, rtol=0.03, atol=2e-7)


def test_keel3_band_weight_is_the_update_gain_of_the_step():
    from rulztrainer.optimizers.keel import Keel3

    torch.manual_seed(11)
    p0 = torch.randn(8, 6)
    g = torch.rand(8, 6) + 0.5
    moved = {}
    for weights in (None, [0.5] * 4):
        p = torch.nn.Parameter(p0.clone())
        opt = Keel3([p], lr=1e-3, fused=False, bands=4, band_weights=weights, consensus=0.0, weight_decay=0.0,
                    polarity_history=4)
        for _ in range(2):
            opt.zero_grad()
            opt.observe(0.5)
            (p * g).sum().backward()
            opt.step()
        moved[weights is not None] = (p0 - p.detach()).abs()
    assert torch.allclose(moved[True], moved[False] * 0.5, rtol=0.03, atol=2e-7)


def test_keel3_lookahead_pulls_and_the_state_round_trips(tmp_path):
    ma, inja, pa = _model(42)
    cfg = _cfg(optimizer="keel3", keel_lookahead=True, keel_lookahead_grace=0)
    opt = build_optimizer(cfg, pa, pairs=lora_mod.lora_pairs(inja))
    for s in range(3):
        _step(ma, pa, opt, s, sigma=0.3)
    assert opt.on_probe(55.0, 1.0) == "anchor"
    anchor = [opt.state[p]["anchor"].clone() for p in pa]
    for s in range(3, 6):
        _step(ma, pa, opt, s, sigma=0.3)
    before = [p.detach().clone() for p in pa]
    assert any(not torch.equal(a, b) for a, b in zip(anchor, before))
    lr_before = [float(opt.state[p]["lr"]) for p in pa]
    assert opt.on_probe(50.0, 1.0) == "pull"
    for p, x, a in zip(pa, before, anchor):
        assert torch.allclose(p.detach(), torch.lerp(x, a, 0.5), atol=1e-7)
    for p, lr in zip(pa, lr_before):
        assert float(opt.state[p]["lr"]) == pytest.approx(max(lr * 0.7, cfg.automagic_min_lr), rel=1e-5)
    # save / load round trip: lr, band statistics and the anchor come back exactly
    torch.save(opt.state_dict(), tmp_path / "keel3.pt")
    saved = torch.load(tmp_path / "keel3.pt", weights_only=False)
    mb, injb, pb = _model(42)
    ob = build_optimizer(cfg, pb, pairs=lora_mod.lora_pairs(injb))
    ob.load_state_dict(saved)
    assert abs(current_lr(ob, None) - current_lr(opt, None)) < 1e-6 * current_lr(opt, None)
    assert ob.anchor_score == 55.0
    for a, b in zip(pa, pb):
        assert torch.equal(ob.state[b]["anchor"], opt.state[a]["anchor"])
        assert torch.equal(ob.state[b]["band_ms"], opt.state[a]["band_ms"])
    _step(mb, pb, ob, 7, sigma=0.3)
    assert all(torch.isfinite(p).all() for p in pb)
    # a keel3 state resumes under automagic3, automagic5 and keel5, and an automagic3 state under keel3
    for name in ("automagic3", "automagic5", "keel5"):
        m, inj, p = _model(42)
        o = build_optimizer(_cfg(optimizer=name), p, pairs=lora_mod.lora_pairs(inj))
        o.load_state_dict(saved)
        _step(m, p, o, 8)
        assert all(torch.isfinite(t).all() for t in p)
    m3, inj3, p3 = _model(42)
    o3 = build_optimizer(_cfg(optimizer="automagic3"), p3)
    for s in range(3):
        _step(m3, p3, o3, s)
    o4 = build_optimizer(cfg, p3, pairs=lora_mod.lora_pairs(inj3))
    o4.load_state_dict(o3.state_dict())
    assert abs(current_lr(o4, None) - current_lr(o3, None)) < 1e-6 * current_lr(o3, None)
    _step(m3, p3, o4, 9, sigma=0.3)
    # a keel5 state under keel3 and back: the shared parts carry over, each base's own state starts fresh
    mk, injk, pk = _model(42)
    ok = build_optimizer(_cfg(optimizer="keel5"), pk, pairs=lora_mod.lora_pairs(injk))
    for s in range(3):
        _step(mk, pk, ok, s, sigma=0.3)
    assert any("recent_move" in st for st in ok.state.values())
    o5 = build_optimizer(cfg, pk, pairs=lora_mod.lora_pairs(injk))
    o5.load_state_dict(ok.state_dict())
    assert abs(current_lr(o5, None) - current_lr(ok, None)) < 0.5 * current_lr(ok, None)
    _step(mk, pk, o5, 4, sigma=0.3)
    assert all(torch.isfinite(t).all() for t in pk)
    ok.load_state_dict(o5.state_dict())
    assert not any("sign_history" in st for st in ok.state.values())
    _step(mk, pk, ok, 5, sigma=0.3)
    assert all(torch.isfinite(t).all() for t in pk)


def test_keel3_late_joining_parameter_starts_at_the_groups_lr():
    from rulztrainer.optimizers.keel import Keel3

    torch.manual_seed(12)
    a = torch.nn.Parameter(torch.randn(6, 4))
    b = torch.nn.Parameter(torch.randn(6, 4))
    opt = Keel3([a, b], lr=1e-3, min_lr=1e-6, fused=False, bands=1, consensus=0.0, polarity_history=2)
    for _ in range(6):  # b has no gradient: only a trains and its lr moves
        a.grad = torch.randn(6, 4)
        opt.step()
    lr_a = float(opt.state[a]["lr"])
    assert lr_a != pytest.approx(1e-3, rel=1e-2) and b not in opt.state
    a.grad, b.grad = torch.randn(6, 4), torch.randn(6, 4)
    opt.step()
    # b started at a's adapted lr (the two are nudged alike from then on), not at the 1e-3 start
    assert float(opt.state[b]["lr"]) == pytest.approx(float(opt.state[a]["lr"]), rel=1e-6)


def test_keel3_config_and_trainer_wiring():
    from rulztrainer import race as R
    from rulztrainer.finetune import BYTES_PER_PARAM
    from rulztrainer.optimizers.keel import Keel3
    from rulztrainer.runplan import optimizer_state_bytes

    for name in ("keel3", "keel3_fb"):
        assert name in OPTIMIZERS and name in AUTOMAGIC and name in KEEL
        _cfg(optimizer=name).validate()
        assert pairs_sigma(_cfg(optimizer=name))
        assert optimizer_state_bytes(name, 8, True) == optimizer_state_bytes("keel5", 8, True) == 5.0
    assert keel_consensus_mode("auto", "keel3") == "sign" and keel_consensus_mode("auto", "keel3_fb") == "magnitude"
    assert BYTES_PER_PARAM["keel3"] == BYTES_PER_PARAM["keel3_fb"] == BYTES_PER_PARAM["automagic3"]
    with pytest.raises(ValueError, match="keel_body_weight"):
        _cfg(optimizer="keel3_fb", keel_body_weight=-0.5).validate()
    fb = _cfg(optimizer="keel3_fb", keel_face_gain=1.0)
    assert fb.wants_person_masks() and fb.wants_regions()
    assert not _cfg(optimizer="keel3_fb").wants_person_masks()
    assert _cfg(optimizer="keel3", keel_face_gain=1.0).wants_regions()
    assert not _cfg(optimizer="keel3", keel_face_gain=1.0).wants_person_masks()
    TrainConfig(race=True, probe_every=10, face_refs=["ref.png"], steps=60, race_configs=[
        {"name": "a", "optimizer": "keel5"}, {"name": "b", "optimizer": "keel3"},
        {"name": "c", "optimizer": "keel3_fb", "keel_consensus_mode": "sign"}]).validate()
    assert "optimizer" in R.RACE_KEYS["LR & optimizer"]
    # build_optimizer: the class and the settings resolved per name
    model, injected, params = _model(43)
    pairs = lora_mod.lora_pairs(injected)
    fbo = build_optimizer(_cfg(optimizer="keel3_fb", keel_face_gain=1.0), params, pairs=pairs)
    assert isinstance(fbo, Keel3) and fbo.consensus_mode == "magnitude" and fbo.body_weight == 1.0
    plain = build_optimizer(_cfg(optimizer="keel3", keel_face_gain=1.0, keel_body_weight=2.0), params, pairs=pairs)
    assert isinstance(plain, Keel3) and plain.consensus_mode == "sign" and plain.body_weight == 0.0
    assert not hasattr(plain, "max_vote") and not hasattr(plain, "vote") and not isinstance(plain, Automagic5)
    for i in range(3):
        _step(model, params, plain, i, sigma=0.3)
    fbo.load_state_dict(plain.state_dict())
    _step(model, params, fbo, 3, sigma=0.3)
    plain.load_state_dict(fbo.state_dict())
    _step(model, params, plain, 4, sigma=0.3)
    assert all(torch.isfinite(t).all() for t in params)


def _locked_keel(cls, lock=True, seed=151):
    """A Keel5 whose lookahead has pulled once with Pull to lr 5e-5 (locked when `lock`), on two parameters."""
    torch.manual_seed(seed)
    p = torch.nn.Parameter(torch.randn(4, 4))
    q = torch.nn.Parameter(torch.randn(3))
    opt = cls([p, q], lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0,
              **_history(cls), lookahead=True, lookahead_pullback=0.5, lookahead_lr=0.7,
              lookahead_lr_to=5e-5, lookahead_lock=lock, lookahead_grace=0)
    for _ in range(2):
        opt.zero_grad()
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        opt.step()
    assert opt.on_probe(50.0, 1.0) == "anchor"
    assert opt.on_probe(49.0, 1.0) == "pull"
    return opt, p, q


@pytest.mark.parametrize("cls", [Keel5, Keel3])
def test_reset_at_max_leaves_a_locked_group_alone(cls):
    from rulztrainer.trainer import reset_lr_at_ceiling

    opt, p, q = _locked_keel(cls)
    assert opt.param_groups[0]["max_lr"] == pytest.approx(5e-5)
    counter = reset_lr_at_ceiling(opt, 1e-5)  # the lr sits on the locked ceiling: no reset may undo the pull
    assert counter is None or int(counter) == 0
    for t in (p, q):
        assert float(opt.state[t]["lr"]) == pytest.approx(5e-5)


@pytest.mark.parametrize("cls", [Keel5, Keel3])
def test_a_relay_carries_the_lock_and_drops_a_stale_one(cls):
    from types import SimpleNamespace

    from rulztrainer.race import follow_leader

    win, p, q = _locked_keel(cls)
    fol = cls([p, q], lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0,
              **_history(cls), lookahead=True, lookahead_pullback=0.5, lookahead_lr=0.7,
              lookahead_lr_to=5e-5, lookahead_lock=True, lookahead_grace=0)
    w = SimpleNamespace(name="win", weights={}, state={"optimizer": win}, offloaded=[])
    f = SimpleNamespace(name="fol", weights={}, state={"optimizer": fol}, offloaded=[])
    follow_leader(w, f)  # the winner locked: the follower's ceiling follows the state it took over
    assert fol.param_groups[0]["max_lr"] == pytest.approx(5e-5)
    for _ in range(10):
        fol.zero_grad()
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        fol.step()
        assert all(float(fol.state[t]["lr"]) <= 5e-5 * (1 + 1e-6) for t in (p, q))

    fresh, _, _ = _locked_keel(cls, lock=False, seed=152)  # a winner that never locked
    w2 = SimpleNamespace(name="win2", weights={}, state={"optimizer": fresh}, offloaded=[])
    fresh_params = fresh.param_groups[0]["params"]
    fol2 = cls(fresh_params, lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0,
               **_history(cls), lookahead=True, lookahead_lr_to=5e-5, lookahead_lock=True, lookahead_grace=0)
    fol2.param_groups[0]["max_lr"] = 5e-5  # as if the follower had locked in an earlier round
    f2 = SimpleNamespace(name="fol2", weights={}, state={"optimizer": fol2}, offloaded=[])
    follow_leader(w2, f2)
    assert fol2.param_groups[0]["max_lr"] == pytest.approx(1e-3)
    assert not any("locked_max_lr" in st for st in fol2.state.values())


@pytest.mark.parametrize("cls", [Keel5, Keel3])
def test_a_saved_lock_is_dropped_when_the_lock_is_switched_off_for_the_resume(cls):
    opt, p, q = _locked_keel(cls)
    sd = opt.state_dict()
    off = cls([p, q], lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0,
              **_history(cls), lookahead=True, lookahead_lr_to=5e-5, lookahead_lock=False, lookahead_grace=0)
    off.load_state_dict(sd)
    assert off.param_groups[0]["max_lr"] == pytest.approx(1e-3)
    assert not any("locked_max_lr" in st for st in off.state.values())
