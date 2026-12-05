"""rulzllm.multi.twocopies on its own: assign_by_tokens (the M0 spike's tests on token counts), the gradient sum, the
serial-pass rule of the card pool, the balancer. CPU only."""
from __future__ import annotations

import functools
import gc
import random
import threading
import time
import weakref

import pytest
import torch

from rulzllm.multi import twocopies as tc


# ------------------------------------------------------------------------------------------------ assign_by_tokens
def test_faster_card_gets_more_tokens():
    lengths = [10, 20, 30, 40, 50, 60, 70, 80]
    a = tc.assign_by_tokens(lengths, [1.0, 3.0])
    tok = [sum(lengths[i] for i in x) for x in a]
    assert tok[1] > tok[0]
    assert sorted(i for x in a for i in x) == list(range(8))  # every sample exactly once, none split
    assert abs(tok[1] / tok[0] - 3.0) < 0.6


def test_equal_speeds_roughly_equal():
    lengths = [13, 61, 40, 22, 33, 28, 51, 17]
    a = tc.assign_by_tokens(lengths, [2.0, 2.0])
    tok = [sum(lengths[i] for i in x) for x in a]
    assert abs(tok[0] - tok[1]) <= max(lengths)


def test_deterministic_and_sorted():
    lengths = [5, 5, 5, 9, 9, 1, 1, 1]
    runs = [tc.assign_by_tokens(lengths, [1.5, 1.0]) for _ in range(5)]
    assert all(r == runs[0] for r in runs) and all(x == sorted(x) for x in runs[0])
    assert tc.assign_by_tokens([7, 7], [1.0, 1.0]) == [[0], [1]]  # ties: the lower card first


def test_one_huge_sample_alone_on_the_faster_card():
    lengths = [1000, 10, 20, 30, 40]
    a = tc.assign_by_tokens(lengths, [1.0, 1.4])
    assert a[1] == [0]
    assert max(tc.predicted_seconds(lengths, a, [1.0, 1.4])) == pytest.approx(1000 / 1.4)


def test_a_card_may_get_nothing_and_bad_speeds_are_refused():
    assert tc.assign_by_tokens([500], [1.0, 1.0]) == [[0], []]
    assert tc.assign_by_tokens([], [1.0, 2.0]) == [[], []]
    for bad in ([1.0, 0.0], [], [1.0, -2.0], [float("nan"), 1.0]):
        with pytest.raises(ValueError):
            tc.assign_by_tokens([1, 2], bad)


def test_makespan_bound_random():
    rng = random.Random(7)
    for _ in range(300):
        lengths = [rng.randint(1, 100) for _ in range(rng.randint(1, 30))]
        speeds = [rng.uniform(0.3, 3.0), rng.uniform(0.3, 3.0)]
        a = tc.assign_by_tokens(lengths, speeds)
        total, longest = sum(lengths), max(lengths)
        worst = max(tc.predicted_seconds(lengths, a, speeds))
        assert worst <= (total + longest) / sum(speeds) + 1e-9
        assert worst >= max(total / sum(speeds), longest / max(speeds)) - 1e-9


# ------------------------------------------------------------------------------------------------ gradients
class _Lora:
    """Stands in for a LoraSet: named_parameters() in a fixed order."""

    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.params = [(f"m{i}.lora_{ab}", torch.nn.Parameter(torch.randn(3, 2, generator=g)))
                       for i in range(2) for ab in "AB"]

    def named_parameters(self):
        return list(self.params)

    def parameters(self):
        return [p for _, p in self.params]


def test_reduce_grads_sum_adds_and_clears():
    a, b = _Lora(0), _Lora(1)
    for p in a.parameters()[:3]:
        p.grad = torch.ones_like(p)
    gb = []
    for i, p in enumerate(b.parameters()):
        p.grad = torch.full_like(p, 2.0 + i)
        gb.append(p.grad.clone())
    tc.reduce_grads_sum(a, [b])
    got = [p.grad for p in a.parameters()]
    assert all(torch.equal(got[i], 1 + gb[i]) for i in range(3))  # summed, never averaged
    assert torch.equal(got[3], gb[3])  # the primary had none: the replica's alone
    assert all(p.grad is None for p in b.parameters())
    c = _Lora(2)
    c.params = c.params[:3]
    with pytest.raises(ValueError, match="differ"):
        tc.reduce_grads_sum(a, [c])


def test_copy_lora_in_place():
    a, b = _Lora(0), _Lora(1)
    same = [id(p) for p in b.parameters()]
    tc.copy_lora(a, b)
    assert [id(p) for p in b.parameters()] == same
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


# ------------------------------------------------------------------------------------------------ shapes
def test_shape_keys():
    """The coarse key (default) is the class a plain @triton.jit kernel specializes an integer on: (== 1, % 16 == 0);
    the fine key (kernels that autotune by length) is the exact count."""
    assert tc.shape_key(1) == (True, False) and tc.shape_key(16) == (False, True) and tc.shape_key(17) == (False, False)
    assert tc.shape_key(8192) == tc.shape_key(16) and tc.shape_key(8193) == tc.shape_key(17)
    f = functools.partial(tc.shape_key, fine=True)
    assert f(1) == (1,) and f(16) == (16,) and f(17) == (17,) and f(8193) == (8193,)
    assert tc.pass_keys(5000, 1200, tile=2048) == {("tokens", False, False), ("tokens", False, True),
                                                   ("rows", False, True)}
    assert tc.pass_keys(5000, 1200, tile=2048, fine=True) == {("tokens", 5000), ("tokens", 2048), ("tokens", 904),
                                                              ("rows", 1200)}
    assert tc.pass_keys(1000, 999, tile=2048, fine=True) == {("tokens", 1000), ("rows", 999)}
    # flash-linear-attention's L2-norm kernels tune on ceil(tokens x heads / 65536): with 8 heads 20,001 and 25,001
    # tokens tune differently (NB 3 and 4) inside one power-of-two bucket (32768); the exact length tells them apart
    assert -(-20001 * 8 // 65536) != -(-25001 * 8 // 65536)
    assert tc.pass_keys(20001, 10, fine=True) != tc.pass_keys(25001, 10, fine=True)


def test_rental_lengths_fall_into_a_few_classes():
    """The RE data's lengths (7.7k-16.4k tokens a sample) make the old rule run a pass alone for nearly every new
    sample (a new bucket or remainder each time); the coarse classes are a small fixed set, seen within a step or
    two."""
    from types import SimpleNamespace

    samples = [SimpleNamespace(input_ids=[0] * n, n_trained=t)
               for n, t in ((9941, 3127), (15308, 4211), (16384, 5000), (7701, 2048), (12345, 1))]
    coarse = tc.samples_keys(samples, tile=2048)
    allowed = {(kind, one, div) for kind in ("tokens", "rows") for one in (False, True) for div in (False, True)}
    assert coarse <= allowed and len(coarse) <= 5
    assert tc.samples_keys(samples[:3], tile=2048) <= {("tokens", False, False), ("tokens", False, True),
                                                       ("rows", False, False), ("rows", False, True)}
    assert len(tc.samples_keys(samples, tile=2048, fine=True)) > 2 * len(coarse)


def test_autotunes_by_length(tiny_tokenizer):
    """The fine key only where a kernel autotunes by length: linear-attention (Gated DeltaNet) layers, or a quantized
    Linear with an int8 backward other than bf16; a plain Qwen3 keys coarsely."""
    from torch import nn

    from test_model_common import tiny_model, tiny_qwen36

    vocab = len(tiny_tokenizer)
    assert tc.autotunes_by_length(tiny_model(vocab)) is None and tc.autotunes_by_length(None) is None
    assert "linear-attention" in tc.autotunes_by_length(tiny_qwen36(vocab, moe=False))

    class Int8Linear(nn.Module):
        int8_backward, int8_matmul = "int8", True

    model = tiny_model(vocab)
    model.model.layers[0].mlp.add_module("q", Int8Linear())
    assert "int8_backward int8" in tc.autotunes_by_length(model)
    model.model.layers[0].mlp.q.int8_backward = "bf16"
    assert tc.autotunes_by_length(model) is None


# ------------------------------------------------------------------------------------------------ the card pool
def _overlap_jobs(pool, kind, keys_per_card, rec, wait=0.6):
    """One job per card; each tries to meet the other at a barrier: met = the two ran at the same time."""
    barrier = threading.Barrier(len(keys_per_card))

    def job(card):
        def fn():
            assert torch.is_grad_enabled() is (kind == "grad")
            try:
                barrier.wait(timeout=wait)
                met = True
            except threading.BrokenBarrierError:
                met = False
            rec.append((card, kind, met))
            return card
        return fn

    return pool.run(kind, [tc.CardJob(c, job(c), frozenset(k)) for c, k in enumerate(keys_per_card)])


def test_serial_pass_rule():
    """A card's first grad pass, its first no-grad pass and a pass with a new shape run alone (the other card's job
    waits); passes with shapes both cards ran before overlap."""
    pool = tc.CardPool(["cpu", "cpu"])
    try:
        a, b = ("tokens", 1024, False), ("tokens", 2048, True)
        rec = []
        outs = _overlap_jobs(pool, "grad", [{a}, {a}], rec)  # first grad pass of both cards: alone, one after the other
        assert [o.result for o in outs] == [0, 1] and all(o.alone and o.ok for o in outs)
        assert rec == [(0, "grad", False), (1, "grad", False)]
        rec.clear()
        outs = _overlap_jobs(pool, "grad", [{a}, {a}], rec)  # known shapes: together
        assert sorted(rec) == [(0, "grad", True), (1, "grad", True)] and not any(o.alone for o in outs)
        rec.clear()
        _overlap_jobs(pool, "nograd", [{a}, {a}], rec)  # first no-grad pass: alone again
        assert rec == [(0, "nograd", False), (1, "nograd", False)]
        rec.clear()
        _overlap_jobs(pool, "nograd", [{a}, {a}], rec)
        assert sorted(rec) == [(0, "nograd", True), (1, "nograd", True)]
        rec.clear()
        outs = _overlap_jobs(pool, "grad", [{a}, {a, b}], rec)  # card 1 brings a new bucket: it runs alone
        assert [o.alone for o in outs] == [False, True]
        assert rec[0] == (1, "grad", False) and rec[1] == (0, "grad", False)  # the alone one first, then the other
        rec.clear()
        outs = _overlap_jobs(pool, "grad", [{b}, {b}], rec)  # card 0 has not run b yet (shapes are per card)
        assert [o.alone for o in outs] == [True, False]
        rec.clear()
        _overlap_jobs(pool, "grad", [{a, b}, {b}], rec)
        assert sorted(rec) == [(0, "grad", True), (1, "grad", True)]
        assert pool.needs_alone(0, "grad", {a, b}) is False and pool.needs_alone(1, "nograd", {b}) is True
    finally:
        pool.close()


def test_pool_failures():
    """Out of memory comes back as text (the exception and its traceback are let go: the failed pass's tensors can be
    freed); other errors come back as the exception; a job is not started after an alone job failed; a failed pass
    marks nothing as seen."""
    pool = tc.CardPool(["cpu", "cpu"])
    try:
        held = []

        def oom():
            t = torch.ones(1000)
            held.append(weakref.ref(t))
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB (simulated)\nmore text")

        started = []
        outs = pool.run("grad", [tc.CardJob(0, oom), tc.CardJob(1, lambda: started.append(1))])
        assert outs[0].oom == "CUDA out of memory. Tried to allocate 2.00 GiB (simulated)" and outs[0].error is None
        assert outs[1].ran is False and started == []  # card 1 never started: the step runs again anyway
        gc.collect()
        assert held[0]() is None  # nothing kept the failed pass's tensor alive
        assert pool.needs_alone(0, "grad") and pool.needs_alone(1, "grad")

        def boom():
            raise ValueError("a real bug")

        outs = pool.run("grad", [tc.CardJob(0, lambda: 1), tc.CardJob(1, lambda: 2)])  # both alone, both fine
        assert [o.result for o in outs] == [1, 2]
        outs = pool.run("grad", [tc.CardJob(0, boom), tc.CardJob(1, lambda: time.sleep(0.05) or 2)])
        assert isinstance(outs[0].error, ValueError) and outs[1].result == 2  # together: both finish
        with pytest.raises(ValueError):
            pool.run("grad", [tc.CardJob(0, lambda: 1), tc.CardJob(0, lambda: 2)])
        with pytest.raises(ValueError):
            pool.run("sideways", [])
    finally:
        pool.close()


# ------------------------------------------------------------------------------------------------ the balancer
def _feed(b, steps, speeds, tokens=1000):
    for _ in range(steps):
        for card, s in enumerate(speeds):
            b.observe(card, tokens, tokens / s)


def test_balancer_readiness_and_refresh():
    b = tc.Balancer(2)
    assert b.speeds() == [1.0, 1.0] and b.shares() == [0.5, 0.5] and b.measured() == [None, None]
    _feed(b, 2, [3000, 1500])
    assert not b.ready() and b.update(2) is False and b.speeds() == [1.0, 1.0]
    b.observe(0, 1000, 1000 / 3000)
    assert not b.ready()  # card 1 has two timed steps only
    b.observe(1, 1000, 1000 / 1500)
    assert b.ready() and b.update(3) is True
    assert b.speeds() == pytest.approx([3000, 1500]) and b.decided_at == 3
    assert b.shares() == pytest.approx([2 / 3, 1 / 3])
    _feed(b, 20, [1500, 3000])  # the speeds turn round, but the next look is 25 steps after the last one
    assert b.update(10) is False and b.update(27) is False and b.speeds() == pytest.approx([3000, 1500])
    assert b.update(28) is True and b.speeds() == pytest.approx([1500, 3000]) and b.checked_at == 28
    assert b.predict([3000, 3000]) == pytest.approx([2.0, 1.0])


def test_balancer_window_is_token_weighted():
    b = tc.Balancer(1, window=12)
    b.observe(0, 100, 1.0)
    b.observe(0, 900, 1.0)
    assert b.measured() == [500.0]  # sum of tokens / sum of seconds, not a mean of the two ratios
    for _ in range(12):
        b.observe(0, 50, 1.0)
    assert b.measured() == [50.0] and b.timed(0) == 12
    b.observe(0, 0, 1.0)  # an empty share is not a timing
    assert b.timed(0) == 12


def test_balancer_hysteresis():
    b = tc.Balancer(2)
    _feed(b, 3, [3000, 2900])  # 3.4% apart: equal speeds stay
    assert b.update(3) is False and b.speeds() == [1.0, 1.0] and b.checked_at == 3
    b = tc.Balancer(2)
    _feed(b, 3, [3000, 2870])  # 4.5% apart
    assert b.update(3) is False
    b = tc.Balancer(2)
    _feed(b, 3, [3000, 2850])  # 5.3% apart: the faster card gets the larger share
    assert b.update(3) is True and b.shares()[0] > 0.5
    b = tc.Balancer(2)
    _feed(b, 3, [3000, 2500])
    assert b.update(3) is True and b.speeds() == pytest.approx([3000, 2500])
    _feed(b, 12, [3100, 2560])  # both moved a little (under 5% against the other): no change
    assert b.update(28) is False and b.speeds() == pytest.approx([3000, 2500])
    _feed(b, 12, [6000, 5000])  # both twice as fast: no share moved, no change
    assert b.update(53) is False
    _feed(b, 12, [3000, 2000])
    assert b.update(78) is True and b.speeds() == pytest.approx([3000, 2000])


def test_balancer_cap_and_even():
    b = tc.Balancer(2)
    _feed(b, 3, [5000, 500])
    assert b.update(3) is True and b.speeds() == pytest.approx([5000, 1250])  # 4:1 at most
    assert [len(x) for x in tc.assign_by_tokens([10] * 10, b.speeds())] == [8, 2]
    e = tc.Balancer(2, "even")
    _feed(e, 30, [5000, 1000])
    assert e.update(3) is False and e.update(30) is False and e.speeds() == [1.0, 1.0]
    assert e.measured() == pytest.approx([5000, 1000])  # still measured (status, predicted seconds)
    with pytest.raises(ValueError):
        tc.Balancer(2, "grow")


def test_balancer_restore():
    b = tc.Balancer(2)
    _feed(b, 3, [3000, 1000])
    b.update(5)
    saved = b.state()
    assert saved == {"mode": "auto", "speeds": [3000.0, 1000.0], "decided_at": 5, "checked_at": 5}
    c = tc.Balancer(2)
    assert c.restore(saved) and c.speeds() == [3000.0, 1000.0] and c.decided_at == 5 and c.timed(0) == 0
    assert not tc.Balancer(2, "even").restore(saved)
    assert not tc.Balancer(3).restore(saved) and not tc.Balancer(2).restore(None)
    assert c.status()["shares"] == [0.75, 0.25]
