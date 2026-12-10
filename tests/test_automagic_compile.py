"""Automagic 4's compiled slab pass (compile_slabs, optimizers/automagic4.py _slab_pass2_impl): on CPU (no Triton here)
the UNcompiled function stands in for the compiled one, against the eager _update_large: the same weights, history
bytes, votes and adapted lr; a failure falls back to eager with nothing half-written; the setting is off by default
and only reaches Automagic-4-based fine-tunes. One test traces it with dynamo (backend aot_eager) where dynamo runs."""
import logging
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.optimizers import automagic4 as A4  # noqa: E402
from rulztrainer.optimizers.automagic4 import Automagic4  # noqa: E402

R, C = 37, 16  # bucket_elems 64 -> slabs of 4 rows, the last of 1 row


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(A4, "_compile_off", False)
    monkeypatch.setattr(A4, "_compiled_fn", None)
    monkeypatch.setattr(A4, "_compile_noted", set())
    yield


def _as_compiled(monkeypatch, fn=None):
    """Run the compiled path on CPU with `fn` (default: the raw impl) as the compiled function."""
    monkeypatch.setattr(A4, "_compile_ready", lambda device: True)
    monkeypatch.setattr(A4, "_slab_fn", lambda: fn or A4._slab_pass2_impl)


class _Gain(Automagic4):
    """A per-element gain (as Keel's consensus gate) and/or a changing update_gain (Keel's band weight)."""
    gain_kind = "none"
    calls = 0

    def _element_gain(self, p, i0=0, i1=None):
        type(self).calls += 1
        if self.gain_kind == "elem":
            i1 = p.shape[0] if i1 is None else i1  # by absolute element (the gate is rows i0:i1 of one tensor)
            base = torch.arange(i0 * p.shape[1], i1 * p.shape[1], dtype=torch.float32).reshape(i1 - i0, -1)
            return 1.0 + 0.5 * torch.sin(base * 0.37)
        if self.gain_kind == "scalar":
            return torch.tensor(0.7)
        return None


def _run(compiled, monkeypatch, steps=14, H=4, wd=0.0, gain="none", ugain=False, vote="graded",
         dtype=torch.float32, seed=0, shape=(R, C)):
    torch.manual_seed(seed)
    p = nn.Parameter(torch.randn(shape).mul_(0.02).to(dtype))
    cls = type("G", (_Gain,), {"gain_kind": gain, "calls": 0})
    opt = cls([p], lr=1e-3, min_lr=1e-8, max_lr=1.0, polarity_history=H, fused=False, weight_decay=wd,
              bucket_elems=64, vote=vote, compile_slabs=compiled)
    votes = []
    orig = opt._accumulate_vote

    def rec(gi, num, den):
        votes.append((float(num), float(den)))
        orig(gi, num, den)

    opt._accumulate_vote = rec
    gen = torch.Generator().manual_seed(seed + 1)
    lrs, idxs = [], []
    for s in range(steps):
        if ugain:
            opt.update_gain = None if s % 3 == 0 else 0.5 + 0.1 * s
        p.grad = torch.randn(shape, generator=gen).to(dtype)
        opt.step()
        lrs.append(opt.get_learning_rates()[0])
        idxs.append(opt.state[p]["hist_idx"])
    st = opt.state[p]
    return dict(w=p.detach().clone(), hist=st["sign_history"].clone(), votes=votes, lrs=lrs, idxs=idxs,
                calls=cls.calls)


def _same(a, b, exact_w=False):
    assert torch.equal(a["hist"], b["hist"]), "sign history bytes differ"
    assert len(a["votes"]) == len(b["votes"]) > 0
    for (an, ad), (bn, bd) in zip(a["votes"], b["votes"]):
        assert bd == pytest.approx(ad, rel=1e-6)
        assert bn / bd == pytest.approx(an / ad, rel=1e-5, abs=1e-7)
    assert b["lrs"] == pytest.approx(a["lrs"], rel=1e-6)
    if exact_w:
        assert torch.equal(a["w"], b["w"])
    else:
        torch.testing.assert_close(b["w"], a["w"], rtol=0, atol=1e-7)


@pytest.mark.parametrize("gain", ["none", "elem", "scalar"])
@pytest.mark.parametrize("wd", [0.0, 0.05])
def test_the_compiled_pass_matches_eager(monkeypatch, gain, wd):
    eager = _run(False, monkeypatch, wd=wd, gain=gain)
    _as_compiled(monkeypatch)
    comp = _run(True, monkeypatch, wd=wd, gain=gain)
    assert set(eager["idxs"]) == set(range(4))  # every history position, idx 0 included, voted on
    _same(eager, comp)


@pytest.mark.parametrize("H", [2, 3, 8])
def test_the_compiled_pass_matches_eager_for_other_windows_and_the_extremes_vote(monkeypatch, H):
    for vote in ("graded", "extremes"):
        eager = _run(False, monkeypatch, H=H, steps=3 * H + 2, vote=vote, gain="elem", wd=0.01)
        _as_compiled(monkeypatch)
        comp = _run(True, monkeypatch, H=H, steps=3 * H + 2, vote=vote, gain="elem", wd=0.01)
        monkeypatch.undo()
        assert set(eager["idxs"]) == set(range(H))
        _same(eager, comp)


def test_the_compiled_pass_applies_a_changing_update_gain_after_the_vote(monkeypatch):
    eager = _run(False, monkeypatch, ugain=True, wd=0.02, gain="elem")
    _as_compiled(monkeypatch)
    comp = _run(True, monkeypatch, ugain=True, wd=0.02, gain="elem")
    _same(eager, comp)


def test_the_compiled_pass_on_bf16_rounds_stochastically(monkeypatch):
    """bf16: the rounding draws differ from eager's, so one step: the sign plane is the same and every weight is one
    of the two bf16 neighbours of the exact fp32 result."""
    eager = _run(False, monkeypatch, steps=2, dtype=torch.bfloat16, wd=0.01)
    _as_compiled(monkeypatch)
    comp = _run(True, monkeypatch, steps=2, dtype=torch.bfloat16, wd=0.01)
    assert torch.equal(eager["hist"], comp["hist"])
    diff = (eager["w"].float() - comp["w"].float()).abs()
    ulp = eager["w"].float().abs().mul(2.0 ** -7).clamp(min=1e-30)
    assert bool((diff <= ulp * 1.01).all())


def test_a_failing_compiled_call_falls_back_to_eager_with_nothing_half_written(monkeypatch, caplog):
    calls = {"n": 0}

    def flaky(*args):
        calls["n"] += 1
        if calls["n"] == 2:  # the second slab of the first real step
            raise RuntimeError("inductor said no\nsecond line")
        return A4._slab_pass2_impl(*args)

    eager = _run(False, monkeypatch, wd=0.01, gain="elem")
    _as_compiled(monkeypatch, flaky)
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        comp = _run(True, monkeypatch, wd=0.01, gain="elem")
    _same(eager, comp)
    assert calls["n"] == 2 and A4._compile_off  # off for the process after the failure
    # _element_gain once per slab and step (Keel's counts the gate): 13 updating steps x 10 slabs eagerly; the compiled
    # path joins the 1-row last slab to the one before (9), also for the slabs redone eagerly in that step
    assert eager["calls"] == 13 * 10 and comp["calls"] == 9 + 12 * 10
    warned = [r for r in caplog.records if "compile_slabs failed" in r.getMessage()]
    assert len(warned) == 1 and "inductor said no" in warned[0].getMessage()


def test_off_by_default_and_eager_without_cuda_or_triton(monkeypatch, caplog):
    assert TrainConfig().automagic_compile_slabs is False
    p = nn.Parameter(torch.randn(R, C))
    assert Automagic4([p]).compile_slabs is False
    assert Automagic4([p]).compile_slabs is False
    opt = Automagic4([p], compile_slabs=True)
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        assert opt._slab_compiler(p) is None  # CPU weights: eager, said once
        assert opt._slab_compiler(p) is None
    assert sum("needs the weights on a CUDA GPU" in r.getMessage() for r in caplog.records) == 1
    monkeypatch.setattr(A4, "_compile_ready", lambda device: True)
    monkeypatch.setattr(A4, "_slab_fn", lambda: "fn")
    assert opt._slab_compiler(p) == "fn"
    assert opt._slab_compiler(nn.Parameter(torch.randn(R, C, dtype=torch.float64))) is None  # no such rounding
    monkeypatch.setattr(A4, "_compile_off", True)
    assert opt._slab_compiler(p) is None


def test_the_off_path_never_calls_the_compiled_function(monkeypatch):
    def boom(*a):
        raise AssertionError("called")

    _as_compiled(monkeypatch, boom)
    _run(False, monkeypatch, steps=6)


@pytest.mark.parametrize("name", ["keel", "keel_fb", "automagic4", "keel3", "keel3_fb", "automagic3"])
def test_build_optimizer_passes_it_only_to_automagic4_based_finetunes(name, caplog, monkeypatch):
    from rulztrainer import trainer
    from rulztrainer.trainer import build_optimizer

    monkeypatch.setattr(trainer, "_compile_slabs_noted", set())
    def build(**kw):
        w = nn.Parameter(torch.randn(8, 8))
        return build_optimizer(TrainConfig(optimizer=name, learning_rate=1e-3, weight_decay=0.0, **kw),
                               [{"params": [w], "lr": 1e-3, "name": "finetune"}] if kw.get("finetune") else [w])

    a4 = name in ("keel", "keel_fb", "automagic4")
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        on = build(finetune=True, automagic_compile_slabs=True)
        lora = build(automagic_compile_slabs=True)
        off = build(finetune=True)
    assert getattr(on, "compile_slabs", False) is a4
    assert getattr(lora, "compile_slabs", False) is False
    assert getattr(off, "compile_slabs", False) is False
    assert any("automagic_compile_slabs" in r.getMessage() and "no effect" in r.getMessage()
               for r in caplog.records)  # the LoRA build (and an Automagic 3 fine-tune) said so


def _dynamo_runs():
    try:
        f = torch.compile(lambda x: x * 2, backend="aot_eager", fullgraph=True)
        return bool(torch.equal(f(torch.ones(2)), torch.full((2,), 2.0)))
    except Exception:
        return False


def test_dynamo_traces_it_whole_with_a_bounded_number_of_graphs(monkeypatch):
    """The real torch.compile wrapper (fullgraph, dynamic shapes) with the aot_eager backend, which needs neither
    Triton nor a C++ compiler: no graph break, the eager results, and no new graph once every variant ran (the
    history position, update_gain and lr change every step and must not recompile)."""
    if not _dynamo_runs():
        pytest.skip("dynamo does not run here")
    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters

    dynamo.reset()
    counters.clear()
    monkeypatch.setattr(A4, "_COMPILE_BACKEND", "aot_eager")
    monkeypatch.setattr(A4, "_compile_ready", lambda device: True)
    limit = getattr(dynamo.config, "recompile_limit", None)
    seen = []
    real_slab_fn = A4._slab_fn

    def watching():
        fn = real_slab_fn()

        def call(*a):
            seen.append(getattr(dynamo.config, "recompile_limit", None))
            return fn(*a)

        return call

    monkeypatch.setattr(A4, "_slab_fn", watching)
    try:
        eager = _run(False, monkeypatch, ugain=True, wd=0.01, gain="elem", steps=12)
        comp = _run(True, monkeypatch, ugain=True, wd=0.01, gain="elem", steps=12)
        assert not A4._compile_off
        _same(eager, comp)
        # two graphs: without and with the vote (every slab height, history position, lr and update_gain in one)
        assert counters["stats"].get("unique_graphs", 0) == 2, dict(counters["stats"])
        # fresh optimizers (the next fine-tune windows), other shapes (a 1-row last slab joins the one before): none
        _run(True, monkeypatch, ugain=True, wd=0.01, gain="elem", steps=12, seed=3, shape=(53, 24))
        _run(True, monkeypatch, ugain=True, wd=0.01, gain="elem", steps=12, seed=4, shape=(45, 32))
        assert counters["stats"].get("unique_graphs", 0) == 2, dict(counters["stats"])
        # a 0-dim gain (Keel without the consensus gate, or none): its own two
        _run(True, monkeypatch, ugain=True, wd=0.01, gain="none", steps=12, seed=5)
        _run(True, monkeypatch, ugain=True, wd=0.01, gain="scalar", steps=12, seed=6, shape=(61, 16))
        assert counters["stats"].get("unique_graphs", 0) == 4, dict(counters["stats"])
        assert not counters["graph_break"], dict(counters["graph_break"])
        # torch's recompile limit is never touched (it is global; the model compile owns it), and 4 graphs fit in 8
        if limit is not None:
            assert seen and set(seen) == {limit}
            assert getattr(dynamo.config, "recompile_limit") == limit
    finally:
        dynamo.reset()
