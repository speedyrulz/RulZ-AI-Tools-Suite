"""Keel 5's history gate (keel_history): each element's step scaled by how consistent its recent moves are, which
works at gradient accumulation 1. Off it is Keel 5's step bitwise; on, noise steps at about 1 - 0.89 c of its size and
a steady direction at full size, after a warm-up; and the batched and the per-tensor step agree
(tests/interp_automagic5.py checks the fused one)."""
import logging
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.optimizers.automagic5 import HISTORY_Z0, Automagic5  # noqa: E402
from rulztrainer.optimizers.keel import NOISE_GATE, Keel5  # noqa: E402
from rulztrainer.trainer import build_optimizer  # noqa: E402

OFF = dict(gauge=False, cautious=False, bands=1, consensus=0.0)


def _keel(params, history, **kw):
    return Keel5(params, lr=1e-3, min_lr=1e-3, max_lr=1e-3 + 1e-12, fused=False, use_triton=False, seed=3,
                 history=history, **{**OFF, **kw})


def _train(opt, params, grads):
    for gs in grads:
        opt.zero_grad()
        for p, g in zip(params, gs):
            p.grad = g.clone()
        opt.step()


def _noise(shape, steps, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [[torch.randn(*shape, generator=g)] for _ in range(steps)]


def test_off_is_the_step_without_it_bitwise():
    def run(kw):
        torch.manual_seed(0)
        ps = [torch.nn.Parameter((torch.randn(*s) * 0.05).to(torch.bfloat16)) for s in ((8, 64), (64, 8)) * 3]
        opt = Keel5(ps, lr=1e-3, fused=False, use_triton=False, seed=3, **OFF, **kw)
        g = torch.Generator().manual_seed(1)
        _train(opt, ps, [[(torch.randn(p.shape, generator=g) * 1e-2).to(p.dtype) for p in ps] for _ in range(6)])
        return ps, opt

    a, _ = run({})
    b, ob = run({"history": 0.0})
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert ob.history_mean() is None
    assert TrainConfig().keel_history == 0.0


def test_the_noise_level_is_the_recent_moves_own_on_noise():
    """The scale the gate divides by is the RMS the recent moves really have after t steps of noise, early and late."""
    p = torch.nn.Parameter(torch.zeros(64, 256))
    opt = _keel([p], 0.0)
    for t, gs in enumerate(_noise((64, 256), 200), 1):
        _train(opt, [p], [gs])
        if t in (5, 40, 200):
            st = opt.state[p]
            rms = (st["recent_move"].float() * st["move_scale"]).square().mean().sqrt().item()
            _, inv = opt._history_scale(float(t))
            assert rms * inv * HISTORY_Z0 == pytest.approx(1.0, rel=0.05), t
    assert NOISE_GATE == pytest.approx(
        torch.randn(1_000_000, generator=torch.Generator().manual_seed(0)).div(HISTORY_Z0).square().clamp(max=1)
        .mean().item(), abs=0.003)


@pytest.mark.parametrize("batch", [False, True])
def test_steady_elements_step_in_full_and_noisy_ones_shrink_after_the_warm_up(batch):
    """Half of each matrix's columns get the same gradient at every step, the other half noise. Past the warm-up the
    steady half moves as far as with the gate off and the noisy half at about its floor; in the first 64 steps nothing
    differs."""
    shape, c = (32, 64), 0.8
    steady = torch.sign(torch.randn(*shape, generator=torch.Generator().manual_seed(5)))
    grads = []
    for g in _noise(shape, 200, seed=1):
        x = g[0].clone()
        x[:, :32] = steady[:, :32]
        grads.append([x, x.clone()])

    def run(history):
        ps = [torch.nn.Parameter(torch.zeros(*shape)) for _ in range(2)]
        opt = _keel(ps, history, batch=batch)
        _train(opt, ps, grads[:64])
        at64 = ps[0].detach().clone()
        _train(opt, ps, grads[64:128])
        opt._hist_sum.clear()
        opt._hist_n = 0
        moved = []
        for gs in grads[128:]:
            w = ps[0].detach().clone()
            _train(opt, ps, [gs])
            moved.append((ps[0].detach() - w).abs())
        return at64, torch.stack(moved).mean(0), opt

    a64, am, _ = run(0.0)
    b64, bm, opt = run(c)
    assert torch.equal(a64, b64)  # (the warm-up)
    assert (bm[:, :32] / am[:, :32]).mean().item() == pytest.approx(1.0, abs=0.01)
    noisy = (bm[:, 32:].mean() / am[:, 32:].mean()).item()
    assert 1 - c < noisy < 1 - c + 0.35 * c  # (a little over the floor at this instant: a large update is itself in m)
    assert opt.history_mean() == pytest.approx((1.0 + noisy) / 2, abs=0.05)


def test_the_warm_up_ramps_and_a_pull_restarts_it():
    p = torch.nn.Parameter(torch.zeros(4, 8))
    opt = _keel([p], 0.6)
    c = lambda age: opt._history_scale(age)[0]  # noqa: E731
    assert c(1) == c(64) == 0.0 and c(96) == pytest.approx(0.3) and c(128) == c(5000) == pytest.approx(0.6)
    st = {"step": 1000}
    opt._shrink_history(st, 0.0)  # pulled back all the way: no moves left
    assert st["move_age"] == 0.0 and opt._history_age(st) == 1.0
    st = {"step": 1000}
    opt._shrink_history(st, 0.5)  # half the average left is what 44 steps build up
    assert st["move_age"] == pytest.approx(math.log(0.5) / math.log(63 / 64), rel=1e-6)
    opt._advance(st)
    assert st["step"] == 1001 and st["move_age"] == pytest.approx(45.0, abs=0.1)


def test_a_lookahead_pull_reaches_the_gate_and_the_state_round_trips():
    w = torch.nn.Parameter(torch.zeros(4, 8))
    opt = _keel([w], 0.5, lookahead=True, lookahead_pullback=0.5)
    grads = _noise((4, 8), 80)
    _train(opt, [w], grads[:1])
    assert opt.on_probe(50.0, 1.0) == "anchor"
    _train(opt, [w], grads[1:])
    assert "move_age" not in opt.state[w]
    assert opt.pull_back()
    age = opt.state[w]["move_age"]
    assert 0.0 < age < 40.0
    _train(opt, [w], grads[:1])
    assert opt.state[w]["move_age"] == age + 1.0
    w2 = torch.nn.Parameter(w.detach().clone())
    o2 = _keel([w2], 0.5, lookahead=True)
    o2.load_state_dict(opt.state_dict())
    assert o2.state[w2]["move_age"] == age + 1.0


_SHAPES = [(8, 64), (64, 8)] * 6 + [(40,)] * 3 + [(1, 24)] * 2 + [(4, 4, 3)] * 3


@pytest.mark.parametrize("ages", ["same", "mixed"])
def test_the_batched_gate_is_the_per_tensor_gate(ages):
    """One step from the same state, 200 steps in (or each tensor at an age of its own, the warm-up's included)."""
    def run(batch):
        torch.manual_seed(0)
        ps = [torch.nn.Parameter(torch.randn(*s) * 0.05) for s in _SHAPES]
        opt = _keel(ps, 0.7, batch=batch)
        g = torch.Generator().manual_seed(2)
        for i, p in enumerate(ps):
            opt._init_state(p, opt.param_groups[0])
            st = opt.state[p]
            st["step"] = 200 if ages == "same" else 40 + 11 * i
            st["recent_move"].copy_(torch.randint(-127, 128, p.shape, generator=g))
            st["move_scale"].fill_(0.4 / 127)
        _train(opt, ps, [[torch.randn(p.shape, generator=g) * 1e-2 for p in ps]])
        return ps, opt

    (a, oa), (b, ob) = run(False), run(True)
    for x, y in zip(a, b):
        assert (x - y).abs().max().item() < 1e-7
    gated = [p for p in a if ages == "same" or oa.state[p]["step"] > 64]  # (the others are still warming up)
    assert 0 < len(gated) and (ages == "same" or len(gated) < len(a))
    assert oa._hist_n == ob._hist_n == sum(p.numel() for p in gated)
    assert oa.history_mean() == pytest.approx(ob.history_mean(), rel=1e-5)
    assert 0.3 < ob.history_mean() < 1.0


def test_the_vote_and_the_recent_moves_see_the_ungated_update():
    """The gate is a step size: one step with it on and off leaves the same recent moves and the same lr."""
    def run(history):
        p = torch.nn.Parameter(torch.zeros(8, 32))
        opt = Keel5([p], lr=1e-3, min_lr=1e-5, max_lr=1e-1, fused=False, use_triton=False, seed=3, history=history, **OFF)
        g = _noise((8, 32), 1)[0]
        opt._init_state(p, opt.param_groups[0])
        opt.state[p]["step"] = 500
        opt.state[p]["recent_move"].copy_(torch.randint(-127, 128, p.shape,
                                                        generator=torch.Generator().manual_seed(1)))
        opt.state[p]["move_scale"].fill_(0.2 / 127)
        _train(opt, [p], [g])
        return p, opt.state[p]

    (p0, s0), (p1, s1) = run(0.0), run(1.0)
    assert torch.equal(s0["recent_move"], s1["recent_move"]) and torch.equal(s0["lr"], s1["lr"])
    assert (p1.abs() <= p0.abs() + 1e-12).all() and p1.abs().sum() < 0.8 * p0.abs().sum()


def test_build_optimizer_passes_it_and_the_log_reports_it(caplog, monkeypatch):
    from rulztrainer.optimizers import keel as K

    monkeypatch.setattr(K, "LOG_EVERY", 5)
    w = torch.nn.Parameter(torch.zeros(4, 8))
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        opt = build_optimizer(TrainConfig(optimizer="keel5", keel_history=0.4, learning_rate=1e-4, steps=10), [w])
        assert isinstance(opt, Keel5) and opt.history == 0.4
        opt._init_state(w, opt.param_groups[0])
        opt.state[w]["step"] = 300
        _train(opt, [w], _noise((4, 8), 5))
    text = caplog.text
    assert "history gate 0.4: " in text and "off for the first 64 steps, full strength from step 128" in text
    assert "Keel: history gate mean 0." in text
    assert opt.history_mean() is None  # (the count starts over after the line)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        k3 = build_optimizer(TrainConfig(optimizer="keel3", keel_history=0.4, learning_rate=1e-4, steps=10), [w])
    assert not hasattr(k3, "history") and "keel_history is ignored with keel3" in caplog.text
    a5 = build_optimizer(TrainConfig(optimizer="automagic5", keel_history=0.4, learning_rate=1e-4, steps=10), [w])
    assert isinstance(a5, Automagic5) and a5.history == 0.0


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_the_strength_is_a_share(bad):
    with pytest.raises(ValueError, match="history"):
        _keel([torch.nn.Parameter(torch.zeros(2, 2))], bad)
    with pytest.raises(ValueError, match="keel_history"):
        TrainConfig(optimizer="keel5", keel_history=bad).validate()
