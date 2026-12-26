"""Automagic 5 (rulztrainer.optimizers.automagic5, ported from ai-toolkit) and Keel 5 on it: the vote pools, the lr
controller's direction on agreeing and alternating gradients, the gain hooks Keel 5 uses, the state round trip, the
per-pool lr reset, and the removal of Automagic 4 / Keel / keel_fb (a saved config or training state naming one loads
as its replacement). CPU only: these run the unfused PyTorch path; the fused Triton kernels run through triton's
interpreter in a child process (tests/interp_automagic5.py) against it."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.config import (AUTOMAGIC, KEEL, KEEL_FB, ON_A5, OPTIMIZERS, REMOVED_KEYS,  # noqa: E402
                                REMOVED_OPTIMIZERS, TrainConfig)
from rulztrainer.optimizers.automagic3 import Automagic3  # noqa: E402
from rulztrainer.optimizers.automagic5 import Automagic5  # noqa: E402
from rulztrainer.optimizers.keel import Keel5  # noqa: E402
from rulztrainer.trainer import build_optimizer, reset_lr_at_ceiling  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _params(shapes, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(s, generator=g).to(dtype)) for s in shapes]


def _step(opt, params, grads, seed):
    for p, g in zip(params, grads):
        p.grad = g.to(p.dtype).clone()
    torch.manual_seed(seed)  # the recent moves are rounded stochastically: the same draws for a comparison
    opt.step()


def test_pools_split_vectors_and_depth_chunks_of_the_matrices():
    few = _params([(4, 4), (4, 4), (3,)])
    opt = Automagic5(few, lr=1e-3, fused=False)
    assert [r for _, _, r, _ in opt._pools] == ["1d", "heads", "heads"]  # up to 6 matrices: a pool each
    many = _params([(4, 4)] * 20 + [(5,)])
    opt = Automagic5(many, lr=1e-3, fused=False)
    roles = [r for _, _, r, _ in opt._pools]
    assert roles[0] == "1d" and roles[-1] == "late" and set(roles[1:-1]) == {"mid"}
    assert sum(len(ps) for _, ps, _, _ in opt._pools) == len(many)  # every tensor in exactly one pool
    flat = Automagic5(many, lr=1e-3, fused=False, auto_pools=False)
    assert len(flat._pools) == 1


def test_the_lr_rises_on_agreeing_gradients_and_falls_on_alternating_ones():
    up_p, down_p = _params([(8, 8), (8,)], seed=1), _params([(8, 8), (8,)], seed=1)
    up = Automagic5(up_p, lr=1e-4, min_lr=1e-8, max_lr=1.0, fused=False)
    down = Automagic5(down_p, lr=1e-4, min_lr=1e-8, max_lr=1.0, fused=False)
    base = [torch.rand(8, 8) + 0.5, torch.rand(8) + 0.5]
    for s in range(20):
        _step(up, up_p, base, s)  # the same direction every step: the gradient agrees with the recent moves
        _step(down, down_p, [g * (1 if s % 2 else -1) for g in base], s)  # flips every step: it disagrees
    assert all(float(up.state[p]["lr"]) > 1e-4 for p in up_p)
    assert all(float(down.state[p]["lr"]) < 1e-4 for p in down_p)


def test_a_bf16_weight_keeps_its_small_steps_through_the_rounding_remainder():
    p = _params([(16, 16)], dtype=torch.bfloat16)[0]
    start = p.detach().float().clone()
    opt = Automagic5([p], lr=1e-6, min_lr=1e-8, max_lr=1e-6, fused=False)  # far below bf16's resolution near 1
    g = torch.ones(16, 16)
    for s in range(40):
        _step(opt, [p], [g], s)
    assert not torch.equal(p.detach().float(), start)  # the remainder carried the sub-ulp steps into the weight
    assert "kahan_rem" in opt.state[p] and "kahan_rem" not in opt.state_dict()["state"][0]  # transient, never saved


def test_update_gain_scales_the_step_and_element_gain_gates_it():
    shapes = [(6, 6), (6,)]
    grads = [torch.randn(6, 6, generator=torch.Generator().manual_seed(3)), torch.ones(6)]
    moved = {}
    for name, gain in (("plain", None), ("half", 0.5)):
        ps = _params(shapes, seed=2)
        before = [p.detach().clone() for p in ps]
        opt = Automagic5(ps, lr=1e-3, fused=False, weight_decay=0.0)
        opt.update_gain = gain
        _step(opt, ps, grads, 0)
        moved[name] = [(b - p.detach()) for p, b in zip(ps, before)]
    for a, b in zip(moved["plain"], moved["half"]):
        assert torch.allclose(b, 0.5 * a, rtol=1e-3, atol=1e-7)  # (a weight near 1 rounds the difference)
    ps = _params(shapes, seed=2)
    before = [p.detach().clone() for p in ps]
    gated = Automagic5(ps, lr=1e-3, fused=False, weight_decay=0.0)
    gated._element_gain = lambda p: torch.zeros(()) if p.dim() == 2 else None  # gate the matrix shut
    _step(gated, ps, grads, 0)
    assert torch.equal(ps[0].detach(), before[0]) and not torch.equal(ps[1].detach(), before[1])
    assert int(gated.state[ps[0]]["recent_move"].abs().sum()) == 0  # the controller saw the gated (zero) move


def test_state_round_trip_keeps_each_pools_lr_and_the_moves():
    ps = _params([(4, 4)] * 10 + [(4,)], seed=4)
    opt = Automagic5(ps, lr=1e-3, fused=False)
    gen = torch.Generator().manual_seed(9)
    for s in range(6):
        _step(opt, ps, [torch.randn(p.shape, generator=gen) + (0.5 if i < 5 else -0.2) for i, p in enumerate(ps)], s)
    lrs = {pi: float(opt.state[pool[0]]["lr"]) for pi, (_, pool, _, _) in enumerate(opt._pools)}
    assert len(set(lrs.values())) > 1  # the pools moved apart
    ps2 = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    opt2 = Automagic5(ps2, lr=1e-3, fused=False)
    opt2.load_state_dict(opt.state_dict())
    for pi, (_, pool, _, _) in enumerate(opt2._pools):
        assert all(float(opt2.state[p]["lr"]) == pytest.approx(lrs[pi], rel=1e-6) for p in pool)
    for a, b in zip(ps, ps2):
        assert torch.equal(opt.state[a]["recent_move"], opt2.state[b]["recent_move"])
        assert opt2.state[b]["recent_move"].dtype == torch.int8 and opt2.state[b]["move_scale"].dtype == torch.float32


def test_the_lr_reset_acts_on_each_pool():
    ps = _params([(4, 4)] * 10 + [(4,)], seed=5)
    opt = Automagic5(ps, lr=1e-3, min_lr=1e-5, max_lr=2e-3, fused=False)
    _step(opt, ps, [torch.ones(p.shape) for p in ps], 0)
    hot = opt._pools[-1][1]
    for p in hot:
        opt.state[p]["lr"].fill_(2e-3)  # only the last pool at the ceiling
    counter = reset_lr_at_ceiling(opt, 5e-4)
    assert int(counter) == 1
    assert all(float(opt.state[p]["lr"]) == pytest.approx(5e-4) for p in hot)
    assert all(float(opt.state[p]["lr"]) == pytest.approx(1e-3) for _, pool, _, _ in opt._pools[:-1] for p in pool)


def test_keel5_a_late_parameter_starts_at_its_pools_lr_and_a_new_group_gets_pools():
    a, b = _params([(4,), (4,)], seed=6)  # two vectors: one "1d" pool
    opt = Keel5([a, b], lr=1e-3, min_lr=1e-6, fused=False, bands=1, consensus=0.0, gauge=False)
    for s in range(4):
        _step(opt, [a], [torch.ones(4)], s)  # b has no gradient yet: no state
    adapted = float(opt.state[a]["lr"])
    assert adapted > 1e-3 and len(opt.state[b]) == 0
    _step(opt, [a, b], [torch.ones(4), torch.ones(4)], 9)
    assert float(opt.state[b]["lr"]) == pytest.approx(float(opt.state[a]["lr"]), rel=1e-6)  # one pool, one lr
    c = torch.nn.Parameter(torch.randn(4, 4))
    opt.add_param_group({"params": [c]})
    assert len(opt._pools) == 2 and opt._param_pool_index[c] == 1 and len(opt._group_lr) == 2


def _adapting(kind, ps, **kw):
    """An optimizer whose rate climbs from its first steps on (Automagic 3's vote waits for a full sign window)."""
    more = {"polarity_history": 2} if kind is Automagic3 else {}
    return kind(ps, lr=1e-4, min_lr=1e-6, max_lr=1e-1, fused=False, **more, **kw)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("kind", [Automagic3, Automagic5])
def test_a_late_parameter_starts_at_the_rate_the_others_have_reached(kind, batch):
    """A layer whose first gradient comes late (a mixed photo and video run's video-only layers, the sound layers
    before the first clip with sound) trains at the pool's rate from its first step, not at the configured start."""
    late, a, b = _params([(4,), (4,), (4,)], seed=6)  # vectors: one pool, with the late one its first
    opt = _adapting(kind, [late, a, b], batch=batch)
    for s in range(6):
        _step(opt, [a, b], [torch.ones(4), torch.ones(4)], s)
    adapted = float(opt.state[a]["lr"])
    assert adapted > 1.05e-4 and len(opt.state[late]) == 0
    assert reset_lr_at_ceiling(opt, 0.0).item() == 0
    _step(opt, [late, a, b], [torch.ones(4)] * 3, 9)
    lrs = {float(opt.state[p]["lr"]) for p in (late, a, b)}
    assert len(lrs) == 1 and lrs.pop() > adapted  # one rate, which went on from where it was
    assert opt.get_avg_learning_rate() > adapted  # (what the log and the Monitor show)
    # the reset and the late taper write the first mirror over the pool: with a late one first they threw the rate away
    before = float(opt.state[a]["lr"])
    assert reset_lr_at_ceiling(opt, 0.0).item() == 0 and float(opt.state[a]["lr"]) == before


@pytest.mark.parametrize("kind", [Automagic3, Automagic5])
def test_a_late_parameter_does_not_pull_the_late_tapers_rate_down(kind):
    from rulztrainer import lrtaper

    cfg = TrainConfig(optimizer="automagic5", steps=100, automagic_taper=0.5, automagic_taper_to=1e-6,
                      automagic_min_lr=1e-6, automagic_max_lr=1e-1, learning_rate=1e-4)
    late, a = _params([(4,), (4,)], seed=6)
    opt = _adapting(kind, [late, a])
    for s in range(12):
        _step(opt, [a], [torch.ones(4)], s)
    rate = float(opt.state[a]["lr"])
    assert rate > 1.1e-4
    held = lrtaper.before_step(cfg, opt, 50)
    _step(opt, [late, a], [torch.ones(4), torch.ones(4)], 50)
    lrtaper.after_step(cfg, opt, 50, held)
    assert float(opt.state[a]["lr"]) == float(opt.state[late]["lr"]) == pytest.approx(rate, rel=0.01)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("lr", [1e-4, 3e-3])  # (the second above max_lr: every start is clamped)
@pytest.mark.parametrize("kind", [Automagic3, Automagic5])
def test_a_run_whose_parameters_all_train_from_step_1_keeps_its_numbers(kind, lr, batch, monkeypatch):
    """The late start is the only change: with a gradient on every parameter at step 1, the weights and the state are
    those of an optimizer that starts every parameter at the configured rate, bit for bit."""
    def run(rule):
        with monkeypatch.context() as m:
            if not rule:
                m.setattr(Automagic3, "_shared_lr", lambda self, p, group: None)
            ps = _params([(6, 4)] * 9 + [(5,)] * 3, seed=8)
            opt = kind(ps, lr=lr, min_lr=2e-5, max_lr=1e-3, fused=False, batch=batch)
            gen = torch.Generator().manual_seed(3)
            for s in range(14):
                _step(opt, ps, [torch.randn(p.shape, generator=gen) + 0.3 for p in ps], s)
            return ps, opt

    (pa, oa), (pb, ob) = run(True), run(False)
    assert float(oa.state[pa[0]]["lr"]) != pytest.approx(lr)  # (it adapted, or was clamped)
    for a, b in zip(pa, pb):
        assert torch.equal(a, b) and oa.state[a].keys() == ob.state[b].keys()
        for key, v in oa.state[a].items():
            w = ob.state[b][key]
            assert torch.equal(v, w) if isinstance(v, torch.Tensor) else v == w, key


def test_a_lowered_max_lr_holds_from_the_first_step_after_a_resume():
    ps = _params([(4, 4)] * 8, seed=4)
    opt = Automagic5(ps, lr=1e-3, min_lr=1e-6, max_lr=1e-1, fused=False)
    for s in range(3):
        _step(opt, ps, [torch.ones(p.shape) for p in ps], s)
    for low, high, want in ((1e-6, 5e-4, 5e-4), (5e-3, 1e-1, 5e-3)):
        again = Automagic5(ps, lr=2e-4, min_lr=low, max_lr=high, fused=False)
        again.load_state_dict(opt.state_dict())
        assert all(float(again.state[p]["lr"]) == pytest.approx(want, rel=1e-6) for p in ps)


def test_build_optimizer_names_and_settings():
    assert set(ON_A5) <= set(AUTOMAGIC) and {"keel5", "keel5_fb"} <= set(KEEL) and "keel5_fb" in KEEL_FB
    for gone in REMOVED_OPTIMIZERS:
        assert gone not in OPTIMIZERS and gone not in AUTOMAGIC
    ps = _params([(4, 4), (4,)])
    a5 = build_optimizer(TrainConfig(optimizer="automagic5", automagic_polarity_history=16), ps)
    assert type(a5) is Automagic5 and not a5.fused
    k5 = build_optimizer(TrainConfig(optimizer="keel5_fb"), ps)
    assert isinstance(k5, Keel5) and k5.consensus_mode == "magnitude" and k5.body_weight == 1.0


def test_a_config_naming_a_removed_optimizer_loads_as_its_replacement(tmp_path):
    for old, new in REMOVED_OPTIMIZERS.items():
        cfg = TrainConfig.from_dict({"optimizer": old, "automagic_vote": "graded", "automagic_max_lr_change": 0.05,
                                     "automagic_sensitivity_quantile": 0.9, "automagic_compile_slabs": False})
        assert cfg.optimizer == new
        cfg.validate()
    path = tmp_path / "old.yaml"
    path.write_text("optimizer: keel_fb\nautomagic_vote: graded\nlearning_rate: 0.0002\n", encoding="utf-8")
    cfg, _, unknown = TrainConfig.load_report(path)
    assert cfg.optimizer == "keel5_fb" and cfg.learning_rate == 2e-4 and unknown == []
    assert not set(REMOVED_KEYS) & set(TrainConfig().to_dict())
    same = {"optimizer": "adamw"}
    assert TrainConfig.upgrade(same) is same  # nothing to change: the mapping itself


def test_a_training_state_saved_with_automagic4_resumes_under_automagic5(tmp_path, monkeypatch, caplog):
    from rulztrainer import trainer as T

    ps = _params([(4, 4), (4,)], seed=7)
    a3 = build_optimizer(TrainConfig(optimizer="automagic3"), ps)  # a sign-history state, as Automagic 4's was
    for s in range(3):
        _step(a3, ps, [torch.ones(p.shape) for p in ps], s)
    sd = a3.state_dict()
    for st in sd["state"].values():
        st["sens_ref"] = torch.tensor(1.0)  # Automagic 4's sensitivity reference
    opt = build_optimizer(TrainConfig(optimizer="automagic5"), ps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    torch.save({"optimizer": sd, "scheduler": sched.state_dict(), "config": {"optimizer": "automagic4"}, "step": 3,
                "torch_gen": torch.Generator().get_state()}, tmp_path / "train_state.pt")
    monkeypatch.setattr(T.lora_mod, "load_lora_weights", lambda inj, path: len(inj))
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg = TrainConfig(optimizer="automagic5")
    with caplog.at_level("INFO", logger="rulztrainer"):
        try:
            tr.load_state(tmp_path, [], opt, sched, torch.Generator(), None)
        except (AttributeError, KeyError, TypeError):
            pass  # the parts of a resume after the optimizer need a whole trainer; the optimizer has loaded by then
    assert any("automagic4, which RulZ AI Trainer no longer has" in r.message for r in caplog.records)
    assert not any("sens_ref" in st or "sign_history" in st for st in opt.state.values())
    assert all(st["recent_move"].dtype == torch.int8 for st in opt.state.values())


# ------------------------------------------------------------------ 4.160.0: Keel5's three fixes


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_unfused_step_leaves_the_global_random_stream_alone(dtype):
    """Automagic 5 rounds its recent moves (and a bf16 weight's remainder) with a generator of its own, seeded from
    `seed`: the trainer's own draws after a step are those of a run with any other optimizer, and the same seed gives
    the same steps."""
    def run(seed):
        ps = _params([(6, 5), (5,)], seed=3, dtype=dtype)
        opt = Automagic5(ps, lr=1e-3, fused=False, seed=seed)
        torch.manual_seed(123)
        before = torch.get_rng_state()
        for s in range(4):
            for p in ps:
                p.grad = torch.full_like(p, 0.5) + 0.1 * s
            opt.step()
        assert torch.equal(torch.get_rng_state(), before)  # no draw from the global stream
        return [p.detach().clone() for p in ps], [opt.state[p]["recent_move"].clone() for p in ps]

    w1, m1 = run(7)
    w2, m2 = run(7)
    assert all(torch.equal(a, b) for a, b in zip(w1 + m1, w2 + m2))
    _, m3 = run(8)
    assert any(not torch.equal(a, b) for a, b in zip(m1, m3))  # another seed, other roundings


def test_build_optimizer_seeds_automagic5_from_the_run():
    opt = build_optimizer(TrainConfig(optimizer="automagic5", learning_rate=1e-4, seed=1234), _params([(4, 4)]))
    assert opt._seed == 1234
    opt = build_optimizer(TrainConfig(optimizer="keel5", learning_rate=1e-4, seed=99), _params([(4, 4)]))
    assert opt._seed == 99


def _final_disagreements(cautious, steps=12):
    """Elements whose weight moved with the gradient (against descent) over Keel5 steps on random gradients, with
    only the final-update mask possibly on (no pairs, so no gauge-level mask; no gains)."""
    (w,) = _params([(16, 12)], seed=5)
    opt = Keel5([w], lr=1e-2, fused=False, bands=1, consensus=0.0, gauge=False, cautious=cautious, seed=1)
    gen = torch.Generator().manual_seed(11)
    bad, shares = 0, []
    for s in range(steps):
        g = torch.randn(w.shape, generator=gen) + (0.8 if s % 2 else -0.3)
        before = w.detach().clone()
        w.grad = g
        opt.step()
        moved = w.detach() - before
        bad += int(((moved * g) > 0).sum())  # a step along +grad climbs the loss
        shares.append(opt.final_mask_share())
    return bad, shares


def test_keel5s_cautious_mask_holds_on_automagic5s_final_update():
    """Automagic 5's rotation can flip an element's sign; with keel_cautious Keel5 masks the final direction, so no
    element ever steps up its gradient, and the share kept is reported."""
    bad_off, shares_off = _final_disagreements(cautious=False)
    bad_on, shares_on = _final_disagreements(cautious=True)
    assert bad_off > 0  # without the mask the rotation does flip some
    assert bad_on == 0
    assert all(s is None for s in shares_off)  # the mask off: nothing counted
    assert all(0.0 < s <= 1.0 for s in shares_on) and min(shares_on) < 1.0  # some steps had elements masked


def test_a_lookahead_pull_shrinks_the_recent_moves_and_drops_the_bf16_remainder():
    (w,) = _params([(8, 6)], seed=2, dtype=torch.bfloat16)
    opt = Keel5([w], lr=1e-3, fused=False, bands=1, consensus=0.0, gauge=False, lookahead=True,
                lookahead_pullback=0.5, seed=3)
    for s in range(3):
        w.grad = torch.ones_like(w) * (1.0 + s)
        opt.step()
    assert opt.on_probe(50.0, 1.0) == "anchor"
    for s in range(3):
        w.grad = torch.ones_like(w)
        opt.step()
    st = opt.state[w]
    assert "kahan_rem" in st
    scale = float(st["move_scale"])
    assert opt.pull_back()
    assert float(st["move_scale"]) == pytest.approx(scale * 0.5)
    assert "kahan_rem" not in st
    w.grad = torch.ones_like(w)
    opt.step()  # the next step starts a new remainder
    assert "kahan_rem" in st


class _HostReads(TorchDispatchMode):
    """Counts the reads of a tensor's value back to the host (each one waits for the GPU)."""

    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket is torch.ops.aten._local_scalar_dense:
            self.n += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("name,history", [("automagic5", 0.0), ("keel5", 0.0), ("keel5", 0.5), ("automagic3", 0.0),
                                          ("keel3", 0.0)])
def test_a_step_reads_nothing_back_from_the_gpu(name, history):
    """Upstream's unfused step added each matrix's new direction with alpha=<a 0-dim tensor>, which reads the tensor
    back to the host: two GPU syncs per matrix per step. A step (not one that writes the periodic log) reads none,
    Automagic 3's with its sign window full and voting too, and Keel 5's with its history gate past the warm-up."""
    g = torch.Generator().manual_seed(0)
    params, pairs = [], []
    for _ in range(4):
        d = torch.nn.Parameter(torch.randn(4, 32, generator=g).to(torch.bfloat16) * 0.02)
        u = torch.nn.Parameter(torch.randn(32, 4, generator=g).to(torch.bfloat16) * 0.02)
        params += [d, u]
        pairs.append((d, u))
    opt = build_optimizer(TrainConfig(optimizer=name, learning_rate=1e-4, steps=100, keel_history=history), params,
                          pairs=pairs)

    def step(seed):
        gg = torch.Generator().manual_seed(seed)
        for p in params:
            p.grad = (torch.randn(p.shape, generator=gg) * 1e-3).to(p.dtype)
        if hasattr(opt, "observe"):
            opt.observe(torch.tensor([0.5]))
        if hasattr(opt, "gather"):
            opt.gather()
        opt.step()

    for i in range(9):  # past Automagic 3's window of 8: the lr vote runs
        step(i)
    if history:
        for i, p in enumerate(params):  # (the tensors at different ages, one of them warming up)
            opt.state[p]["step"] = 200 if i else 20
    with _HostReads() as reads:
        step(9)
    assert reads.n == 0
    if history:
        assert opt._hist_n == sum(p.numel() for p in params[1:])


def test_the_fused_step_matches_the_unfused_one_with_keels_hooks():
    """tests/interp_automagic5.py: the fused Triton step against the unfused PyTorch step with an element gain (one
    value, one per element), an update gain, the final sign mask and the history gate, in fp32 (one step, float order only), bf16 with
    each Kahan width and fp16 (five steps, stochastic rounding apart). Exit 3 = the interpreter cannot run here."""
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    res = subprocess.run([sys.executable, str(ROOT / "tests" / "interp_automagic5.py")], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=900)
    if res.returncode == 3:
        pytest.skip(res.stdout.strip() or "the triton interpreter is not available")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert res.stdout.strip().startswith("OK:")


class _Hooked(Automagic5):
    """Automagic 5 with fixed hooks, as Keel 5 sets them, and the mask counts summed."""

    def __init__(self, *a, gains=None, ug=None, mask=False, **k):
        super().__init__(*a, **k)
        self.gains, self.mask, self.kept, self.seen = gains or {}, mask, 0.0, 0.0
        self.update_gain = ug

    def _element_gain(self, p, i0=0, i1=None):
        return self.gains.get(id(p))

    def _sign_mask(self, p):
        return self.mask

    def _note_sign_mask(self, kept, seen):
        self.kept += float(kept)
        self.seen += float(seen)


# LoRA pairs over several vote pools, vectors, 1-row matrices, a 3-d stack, and one tensor of its own shape
_BATCH_SHAPES = [(8, 64), (64, 8)] * 12 + [(40,)] * 3 + [(1, 24)] * 2 + [(4, 4, 3)] * 3 + [(6, 6)]


def _batched_run(batch, gain_kind, ug, mask, steps=1, late=False):
    torch.manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(*s) * 0.05) for s in _BATCH_SHAPES]
    g = torch.Generator().manual_seed(1)
    gains = {}
    for i, p in enumerate(ps):
        if gain_kind == "one" and i % 3:
            gains[id(p)] = torch.tensor(0.7)
        elif gain_kind == "all" and i % 3:
            gains[id(p)] = torch.rand(p.shape, generator=g) + 0.25
    opt = _Hooked(ps, lr=1e-3, fused=False, use_triton=False, batch=batch, gains=gains, ug=ug, mask=mask, seed=3,
                  weight_decay=0.01)
    for st in range(steps):
        gg = torch.Generator().manual_seed(100 + st)
        for i, p in enumerate(ps):
            p.grad = None if (late and st == 0 and i in (2, 3, 7)) else torch.randn(p.shape, generator=gg) * 1e-2
        opt.step()
    return ps, opt


@pytest.mark.parametrize("gain_kind,ug,mask,late", [(None, None, False, False), ("one", 0.5, True, False),
                                                     ("all", None, True, True), ("all", 0.5, False, True)])
def test_the_batched_step_is_the_per_tensor_step(gain_kind, ug, mask, late):
    """The tensors of one shape step together (_update_batch) with the same maths as one at a time: after the first
    step (and after the second, with some tensors joining a step late) the weights and every statistic agree to
    float order, the int8 recent moves to one rounding step, and the mask's counts exactly."""
    steps = 2 if late else 1
    a, oa = _batched_run(False, gain_kind, ug, mask, steps, late)
    b, ob = _batched_run(True, gain_kind, ug, mask, steps, late)
    # on a second step the moves' stochastic rounding (different draws) reaches the int8 scale and the lr vote:
    # up to about one rounding step of 127, and the weights through the lr
    by_moves = 2.0 / 127.0 if steps > 1 else 1e-4
    for x, y in zip(a, b):
        assert (x - y).abs().max().item() < (1e-5 if steps > 1 else 1e-6)
        sa, sb = oa.state[x], ob.state[y]
        assert sa["step"] == sb["step"]
        for k in ("exp_avg_sq_row", "exp_avg_sq_col", "dom_u", "dom_v", "exp_avg_sq"):
            if k in sa:
                assert torch.allclose(sa[k], sb[k], rtol=1e-4, atol=1e-12), k
        for k in ("move_scale", "lr"):
            assert torch.allclose(sa[k], sb[k], rtol=by_moves, atol=0.0), k
        moves = (sa["recent_move"].float() - sb["recent_move"].float()).abs().max().item()
        assert moves <= float(steps)  # one rounding step a step
    assert (oa.kept, oa.seen) == (ob.kept, ob.seen)
    if not late:  # (a late step's pools are checked through the lrs above)
        assert oa._group_dot == ob._group_dot or all(x is None for x in oa._group_dot)


def test_a_batch_bigger_than_a_chunk_splits_and_a_big_tensor_keeps_its_own_step(monkeypatch):
    calls = []
    real = Automagic5._update_batch

    def spy(self, ps, *a):
        calls.append(len(ps))
        return real(self, ps, *a)

    monkeypatch.setattr(Automagic5, "_update_batch", spy)
    monkeypatch.setattr(Automagic5, "BATCH_CHUNK_NUMEL", 8 * 64 * 5)  # five LoRA factors a chunk
    monkeypatch.setattr(Automagic5, "BATCH_MAX_NUMEL", 8 * 64)
    torch.manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(8, 64) * 0.05) for _ in range(12)] + [torch.nn.Parameter(torch.randn(9, 64))]
    opt = Automagic5(ps, lr=1e-3, fused=False, use_triton=False)
    for p in ps:
        p.grad = torch.randn_like(p) * 1e-2
    opt.step()
    assert calls == [5, 5, 2]  # the 9 x 64 tensor is over BATCH_MAX_NUMEL: its own step
    assert all(opt.state[p]["step"] == 1 and p.grad is None for p in ps)


@pytest.mark.parametrize("name", ["automagic5", "keel5", "automagic3", "keel3"])
def test_a_lora_step_launches_a_few_operations_per_tensor_not_one_set_each(name):
    """A LoRA of 40 small tensors: Automagic 5's and Automagic 3's steps (and Keel's on each) run each shape's
    tensors as one batch, so they dispatch a small part of the operations the same step one tensor at a time does."""
    class Count(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.n += 1
            return func(*args, **(kwargs or {}))

    def count(batch):
        g = torch.Generator().manual_seed(0)
        params, pairs = [], []
        for _ in range(20):
            d = torch.nn.Parameter(torch.randn(8, 64, generator=g).to(torch.bfloat16) * 0.02)
            u = torch.nn.Parameter(torch.randn(64, 8, generator=g).to(torch.bfloat16) * 0.02)
            params += [d, u]
            pairs.append((d, u))
        opt = build_optimizer(TrainConfig(optimizer=name, learning_rate=1e-4, steps=100), params, pairs=pairs)
        opt.batch = batch
        grads = [[(torch.randn(p.shape, generator=g) * 1e-3).to(p.dtype) for p in params] for _ in range(4)]
        for i in range(4):
            for p, gr in zip(params, grads[i]):
                p.grad = gr
            if hasattr(opt, "observe"):
                opt.observe(torch.tensor([0.5]))
            if hasattr(opt, "gather"):
                opt.gather()
            if i < 3:
                opt.step()
                continue
            with Count() as c:
                opt.step()
        return c.n

    one_by_one, batched = count(False), count(True)
    assert batched * 4 < one_by_one, (batched, one_by_one)


# ---- ai-toolkit's changes of 21 Dec 2026 (4.170.0): the bf16 weight of 0, momentum, and the seeding left out

@pytest.mark.parametrize("batch", [True, False])
def test_a_rank_1_gradient_is_followed_from_the_first_step(batch):
    """ai-toolkit seeds the tracked direction with the whole first gradient; a rank-1 one (a modulation layer's LoRA at
    batch size 1) then leaves only rounding noise to scale up, and the step ignores the gradient. Left out here."""
    gen = torch.Generator().manual_seed(0)
    ps = _params([(16, 512)] * 2)
    opt = Automagic5(ps, lr=1e-3, fused=False, batch=batch)
    g = [torch.randn(16, 1, generator=gen) @ torch.randn(1, 512, generator=gen) for _ in ps]
    for s in range(4):
        before = [p.detach().clone() for p in ps]
        _step(opt, ps, g, s)
        for p, b, q in zip(ps, before, g):
            assert float(torch.nn.functional.cosine_similarity((b - p.detach()).view(-1), q.view(-1), dim=0)) > 0.3


@pytest.mark.parametrize("batch", [True, False])
@pytest.mark.parametrize("bits", [4, 8, 16])
def test_a_bf16_weight_of_zero_is_not_stuck_on_its_leftover_remainder(bits, batch):
    ps = _params([(8, 8)] * 2, dtype=torch.bfloat16)
    opt = Automagic5(ps, lr=1e-3, fused=False, kahan_bits=bits, batch=batch)
    for p in ps:
        with torch.no_grad():
            p[0, :2] = 0.0
        opt._init_state(p, opt.param_groups[0])
        opt._get_kahan_rem(p, opt.state[p]).view(-1)[:2] = 0xBB if bits == 4 else -5
    _step(opt, ps, [torch.ones(8, 8) + torch.eye(8) for _ in ps], 0)
    for p in ps:
        assert torch.isfinite(p).all() and (p[0, :2] != 0).all()


@pytest.mark.parametrize("batch", [True, False])
def test_momentum_steps_along_the_average_of_the_updates(batch):
    grads = [torch.randn(6, 6, generator=torch.Generator().manual_seed(s)) for s in range(2)]
    ps = _params([(6, 6)] * 2)
    opt = Automagic5(ps, lr=1e-3, min_lr=1e-3, max_lr=1e-3, beta1=0.9, beta2=0.99, fused=False, batch=batch)
    plain_ps = _params([(6, 6)] * 2)
    plain = Automagic5(plain_ps, lr=1e-3, min_lr=1e-3, max_lr=1e-3, beta2=0.99, fused=False, batch=batch)
    avg = torch.zeros(6, 6)
    for s, g in enumerate(grads):
        a, b = ps[0].detach().clone(), plain_ps[0].detach().clone()
        _step(opt, ps, [g, g], s)
        _step(plain, plain_ps, [g, g], s)
        avg = 0.9 * avg + 0.1 * (b - plain_ps[0].detach()) / 1e-3  # (the plain step is the newest update)
        assert torch.allclose((a - ps[0].detach()) / 1e-3, avg, atol=0.01)  # (the int8 average, fp32 weights near 1)
    with pytest.raises(ValueError, match="beta1"):
        Automagic5(ps, beta1=1.0)


def test_momentum_is_automagic5s_alone(caplog):
    opt = build_optimizer(TrainConfig(optimizer="automagic5", automagic_momentum=0.9), _params([(4, 4)]))
    assert opt.use_momentum and opt.move_decay == 0.9 and opt.param_groups[0]["beta2"] == 0.99
    off = build_optimizer(TrainConfig(optimizer="automagic5"), _params([(4, 4)]))
    assert not off.use_momentum and off.move_decay == 63 / 64 and off.param_groups[0]["beta2"] == 0.999
    with caplog.at_level("WARNING", logger="rulztrainer"):
        keel = build_optimizer(TrainConfig(optimizer="keel5", automagic_momentum=0.9), _params([(4, 4)]))
        build_optimizer(TrainConfig(optimizer="automagic3", automagic_momentum=0.9), _params([(4, 4)]))
    assert not keel.use_momentum and keel.move_decay == 63 / 64
    assert caplog.text.count("automagic_momentum is ignored") == 2
    with pytest.raises(ValueError, match="automagic_momentum"):
        TrainConfig(automagic_momentum=1.0, datasets=[{"path": "a"}]).validate()
