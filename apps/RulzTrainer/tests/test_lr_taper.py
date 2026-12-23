"""The late taper of a self-tuned learning rate (automagic_taper, automagic_taper_to; rulztrainer/lrtaper.py): off by
default, a cosine down to Min lr or to a rate of the user's own, on every Automagic and Keel, over a resume, a bad step,
a pull and a race. CPU only."""
import copy
import logging
import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lrtaper  # noqa: E402
from rulztrainer.config import AUTOMAGIC, TrainConfig  # noqa: E402
from rulztrainer.trainer import build_optimizer, build_scheduler, current_lr, lr_at_floor  # noqa: E402
from test_run_safety import _go, _job, _status, rig  # noqa: E402,F401  (a fixture: the trainer's own loop, tiny model)

STEPS = 40


def _cfg(**kw):
    base = dict(optimizer="keel5", steps=STEPS, learning_rate=1e-4, automagic_min_lr=2e-5, automagic_max_lr=1e-3,
                automagic_taper=0.25, automagic_depth_rates=True, keel_gauge=False, keel_consensus=0.0)
    return TrainConfig(**{**base, **kw})


def _params(n=16, dim=8):
    torch.manual_seed(0)
    return [nn.Parameter(torch.randn(dim, dim) * 0.1) for _ in range(n)]


def _step(opt, params, signs=1.0):
    """One update whose gradients always point one way (the optimizer wants a higher rate); signs=None: random ones."""
    for p in params:
        p.grad = torch.randn_like(p) if signs is None else torch.full_like(p, signs)
        if hasattr(opt, "gather"):
            opt.gather()
    opt.step()
    opt.zero_grad(set_to_none=True)


def _run(cfg, opt, params, first=0, last=None, bad=(), signs=1.0):
    """The rates after every step, as the trainer's loop steps them."""
    seen = []
    for t in range(first, cfg.steps if last is None else last):
        held = lrtaper.before_step(cfg, opt, t)
        if t not in bad:
            _step(opt, params, signs)
        if held is not None:
            lrtaper.after_step(cfg, opt, t, held)
        seen.append(_rates(opt))
    return seen


def _rates(opt):
    return [float(lrtaper.rate_mirrors(opt, ps)[0]) for _, ps in lrtaper.rate_units(opt)
            if lrtaper.rate_mirrors(opt, ps)]


def _fill(opt, *rates):
    for (_, ps), r in zip(lrtaper.rate_units(opt), rates):
        lrtaper.fill_mirrors(lrtaper.rate_mirrors(opt, ps), torch.tensor(r))


def test_off_by_default_and_only_for_the_self_tuning_optimizers():
    assert TrainConfig().automagic_taper == 0 and TrainConfig().automagic_taper_to == 0
    assert lrtaper.start_step(_cfg(automagic_taper=0.0)) is None
    assert lrtaper.start_step(_cfg(optimizer="adamw")) is None
    assert lrtaper.start_step(_cfg()) == 30
    assert lrtaper.start_step(_cfg(automagic_taper=1.0)) == 0
    assert lrtaper.start_step(_cfg(automagic_taper=0.001)) is None  # (not one step of 40)
    # LoRA Isolation trains with AdamW whatever the optimizer field says: no taper there either
    assert lrtaper.start_step(_cfg(isolation=True, dop_weight=1.0, trigger_word="x")) is None
    opt = build_optimizer(_cfg(automagic_taper=0.0), _params())
    assert lrtaper.before_step(_cfg(automagic_taper=0.0), opt, STEPS - 1) is None


def test_the_curve_is_one_before_the_taper_and_zero_at_the_last_step():
    cfg = _cfg()
    assert [lrtaper.weight(cfg, s) for s in (0, 29, 30, 40)] == [1.0, 1.0, 1.0, 0.0]
    assert lrtaper.weight(cfg, 35) == pytest.approx(0.5)
    assert [lrtaper.due(cfg, s) for s in (0, 29, 30, 39, 40)] == [False, False, True, True, False]


@pytest.mark.parametrize("name", AUTOMAGIC)
def test_every_self_tuning_optimizer_falls_to_min_lr_though_it_wants_more(name):
    cfg, params = _cfg(optimizer=name), _params()
    opt = build_optimizer(cfg, params)
    seen = _run(cfg, opt, params)
    top = seen[29]
    assert all(r > 1e-4 for r in top)  # it climbed, and goes on wanting to
    for t in range(30, STEPS):
        w = 0.5 * (1 + math.cos(math.pi * (t + 1 - 30) / 10))
        assert seen[t] == pytest.approx([2e-5 + (r - 2e-5) * w for r in top], rel=1e-3)
    assert seen[-1] == pytest.approx([2e-5] * len(top))
    for _, ps in lrtaper.rate_units(opt):  # every mirror of a rate holds it (a step reads any of them)
        assert len({float(m) for m in lrtaper.rate_mirrors(opt, ps)}) == 1


def test_without_it_the_same_run_keeps_its_rate():
    cfg, params = _cfg(automagic_taper=0.0), _params()
    opt = build_optimizer(cfg, params)
    assert all(r >= 1e-4 for r in _run(cfg, opt, params)[-1])


def test_a_rate_of_your_own_may_go_under_min_lr_and_a_higher_one_ends_there():
    cfg, params = _cfg(automagic_min_lr=1e-4, automagic_taper_to=1e-5), _params()
    opt = build_optimizer(cfg, params)
    seen = _run(cfg, opt, params)
    assert all(r >= 1e-4 for r in seen[29]) and seen[-1] == pytest.approx([1e-5] * 2)
    assert opt.param_groups[0]["min_lr"] == pytest.approx(1e-5)
    cfg, params = _cfg(automagic_taper_to=8e-5), _params()
    opt = build_optimizer(cfg, params)
    assert _run(cfg, opt, params)[-1] == pytest.approx([8e-5] * 2)
    assert opt.param_groups[0]["min_lr"] == pytest.approx(2e-5)  # Min lr itself stays


def test_min_lr_comes_down_no_faster_than_the_curve():
    """A rate that sits on a high Min lr falls along the cosine, not at once."""
    cfg, params = _cfg(automagic_min_lr=1e-4, automagic_taper_to=1e-5), _params()
    opt = build_optimizer(cfg, params)
    _step(opt, params)
    for t in range(30, STEPS):
        if t == 30:
            _fill(opt, 1e-4, 1e-4)
        held = lrtaper.before_step(cfg, opt, t)
        w = lrtaper.weight(cfg, t + 1)
        assert opt.param_groups[0]["min_lr"] == pytest.approx(1e-5 + 9e-5 * w)
        lrtaper.after_step(cfg, opt, t, held)
        assert _rates(opt) == pytest.approx([1e-5 + 9e-5 * w] * 2, rel=1e-3)


def test_each_rate_has_its_own_curve_and_a_low_one_is_left_alone():
    cfg, params = _cfg(automagic_taper_to=5e-5), _params()
    opt = build_optimizer(cfg, params)
    _step(opt, params)
    _fill(opt, 4e-4, 3e-5)
    seen = _run(cfg, opt, params, first=30, bad=range(30, STEPS))  # (no update: the taper alone)
    assert seen[4][0] == pytest.approx(5e-5 + 3.5e-4 * 0.5, rel=1e-3)
    assert all(s[1] == pytest.approx(3e-5) for s in seen)  # under the end already: nothing to lower
    assert seen[-1] == pytest.approx([5e-5, 3e-5])


def test_what_the_optimizer_lowers_itself_stays_lower():
    cfg, params = _cfg(automagic_taper=1.0, automagic_max_lr=5e-4), _params()
    opt = build_optimizer(cfg, params)
    _step(opt, params)
    _fill(opt, 4e-4, 4e-4)
    held = lrtaper.before_step(cfg, opt, 1)
    _fill(opt, 4e-4, 6e-5)  # (its votes took the second rate down)
    lrtaper.after_step(cfg, opt, 1, held)
    assert _rates(opt)[1] == pytest.approx(6e-5) and _rates(opt)[0] < 4e-4


def test_a_bad_step_moves_the_curve_on():
    cfg = _cfg()
    ends = []
    for bad in ((), (39,), (33, 34, 39)):
        params = _params()
        opt = build_optimizer(cfg, params)
        ends.append(_run(cfg, opt, params, bad=bad)[-1])
    assert all(e == pytest.approx([2e-5, 2e-5]) for e in ends)


@pytest.mark.parametrize("name", ["automagic3", "automagic5", "keel3", "keel5"])
@pytest.mark.parametrize("to", [0.0, 5e-6])
def test_a_resume_inside_the_taper_goes_on_as_if_never_stopped(name, to):
    cfg = _cfg(optimizer=name, automagic_taper_to=to)
    whole, params = _params(), _params()
    opt = build_optimizer(cfg, whole)
    want = _run(cfg, opt, whole)
    opt = build_optimizer(cfg, params)
    _run(cfg, opt, params, last=37)
    state = copy.deepcopy(opt.state_dict())
    again = build_optimizer(cfg, params)
    lrtaper.set_floor(cfg, again, 37)  # (as trainer.load_state does)
    again.load_state_dict(state)
    assert _rates(again) == pytest.approx(want[36], rel=1e-6)
    got = _run(cfg, again, params, first=37)
    assert got[-1] == pytest.approx(want[-1], rel=1e-6)
    for a, b in zip(got, want[37:]):
        assert a == pytest.approx(b, rel=1e-3)


@pytest.mark.parametrize("name", ["automagic3", "keel3", "keel5"])
def test_the_trainers_resume_keeps_a_rate_that_is_under_min_lr(tmp_path, monkeypatch, name):
    """Automagic 3 clamps a loaded rate to Min lr, so load_state brings that down to the taper's curve first."""
    import test_isolation_optimizer as IO

    cfg, params = _cfg(optimizer=name, automagic_min_lr=1e-4, automagic_max_lr=2e-4, automagic_taper_to=1e-5), _params()
    opt = build_optimizer(cfg, params)
    _run(cfg, opt, params, last=38)
    low = _rates(opt)
    assert max(low) < 9e-5
    IO._saved(tmp_path, opt, build_scheduler(cfg, opt), cfg.to_dict(), name)
    state = torch.load(tmp_path / "train_state.pt", weights_only=False)
    torch.save({**state, "step": 38}, tmp_path / "train_state.pt")
    step, again = IO._resume(tmp_path, monkeypatch, cfg, params)
    assert step == 38 and _rates(again) == pytest.approx(low, rel=1e-6)
    assert _run(cfg, again, params, first=38)[-1] == pytest.approx([1e-5] * len(low))
    torch.save({**state, "step": 20}, tmp_path / "train_state.pt")  # (before the taper: Min lr as it is)
    _, early = IO._resume(tmp_path, monkeypatch, cfg, params)
    assert early.param_groups[0]["min_lr"] == pytest.approx(1e-4)


def test_a_run_made_longer_gets_its_floor_back():
    short, longer = _cfg(automagic_taper_to=1e-5), _cfg(automagic_taper_to=1e-5, steps=400)
    params = _params()
    opt = build_optimizer(short, params)
    _run(short, opt, params)
    assert _rates(opt) == pytest.approx([1e-5, 1e-5])
    again = build_optimizer(longer, params)
    assert not lrtaper.due(longer, 40)
    again.load_state_dict(copy.deepcopy(opt.state_dict()))
    seen = _run(longer, again, params, first=40, last=60)
    assert again.param_groups[0]["min_lr"] == pytest.approx(2e-5)
    assert seen[0][0] >= 2e-5 * 0.999 and seen[-1][0] > 3e-5  # Min lr holds again, and the rate adapts from there


def test_a_rate_first_used_inside_the_taper_starts_lower():
    """A fine-tune's new window: a fresh optimizer, whose first step makes its state."""
    cfg, params = _cfg(), _params()
    opt = build_optimizer(cfg, params)
    held = lrtaper.before_step(cfg, opt, 35)
    assert held == [None, None]
    _step(opt, params)
    lrtaper.after_step(cfg, opt, 35, held)
    keep = lrtaper.weight(cfg, 36) / lrtaper.weight(cfg, 35)
    assert _rates(opt) == pytest.approx([2e-5 + 8e-5 * keep] * 2, rel=1e-3)
    empty = build_optimizer(cfg, _params())  # a step whose gradients were bad: still no state
    lrtaper.after_step(cfg, empty, 35, lrtaper.before_step(cfg, empty, 35))
    assert _rates(empty) == []


def test_a_pull_inside_the_taper_still_ends_at_the_end_rate():
    cfg, params = _cfg(), _params()
    opt = build_optimizer(cfg, params)
    _run(cfg, opt, params, last=36)
    _fill(opt, 3e-4, 3e-4)  # (a lookahead pull to a rate of its own, or the likeness controller)
    seen = _run(cfg, opt, params, first=36)
    assert seen[0][0] < 3e-4 and seen[-1] == pytest.approx([2e-5, 2e-5])


def test_one_floor_that_gives_way_to_a_low_start_rate():
    """The default Min lr at or above the start rate is a fifth of it (automagic_floor): the taper ends there."""
    cfg = _cfg(learning_rate=1e-5)
    assert lrtaper.end_rate(cfg) == pytest.approx(2e-6)
    params = _params()
    opt = build_optimizer(cfg, params)
    assert _run(cfg, opt, params)[-1] == pytest.approx([2e-6, 2e-6])
    assert lr_at_floor(opt, current_lr(opt, None))


def test_it_reads_nothing_back_from_the_gpu():
    """No value is brought to the CPU per step (each would wait for the GPU)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Reads(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            Reads.n += func.overloadpacket is torch.ops.aten._local_scalar_dense
            return func(*args, **(kwargs or {}))

    cfg, params = _cfg(), _params()
    opt = build_optimizer(cfg, params)
    _step(opt, params)
    with Reads():
        lrtaper.after_step(cfg, opt, 32, lrtaper.before_step(cfg, opt, 32))
    assert Reads.n == 0


def test_the_log_says_when_it_starts_and_where_it_ends(caplog):
    params = _params()
    with caplog.at_level(logging.INFO):
        cfg = _cfg(automagic_min_lr=1e-4, automagic_taper_to=1e-5)
        opt = build_optimizer(cfg, params)
        build_scheduler(cfg, opt)
        assert "Late taper: from step 31 to the last step, 40, the adapted lr falls to 1e-05 (under Min lr 0.0001" \
            in caplog.text
        caplog.clear()
        build_scheduler(cfg, opt, offset=5)  # a fine-tune's next window says it no second time
        assert "Late taper" not in caplog.text
        _run(cfg, opt, params, last=32)
        assert caplog.text.count("Late taper: the learning rate falls from here (step 31) to 1e-05 at step 40") == 1
        caplog.clear()
        lrtaper.before_step(cfg, opt, 30, who="[b] ")
        assert "[b] Late taper" in caplog.text
        caplog.clear()
        cfg = _cfg(automagic_taper=0.0, lr_scheduler="cosine")
        build_scheduler(cfg, opt)
        assert "automagic_taper lowers it at the end of the run" in caplog.text


def test_config_validation():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match="automagic_taper is a share"):
            _cfg(automagic_taper=bad).validate()
    with pytest.raises(ValueError, match="automagic_taper_to must be 0"):
        _cfg(automagic_taper_to=-1e-5).validate()
    with pytest.raises(ValueError, match="automagic_taper_to must be below automagic_max_lr"):
        _cfg(automagic_taper_to=1e-3).validate()
    _cfg(automagic_taper=0.0, automagic_taper_to=5.0).validate()  # not read while the taper is off
    _cfg(optimizer="adamw", automagic_taper_to=5.0).validate()
    _cfg(automagic_taper=1.0, automagic_taper_to=1e-6).validate()


def test_a_race_can_compare_it():
    from rulztrainer.race import RACE_KEYS

    assert {"automagic_taper", "automagic_taper_to"} <= set(RACE_KEYS["LR & optimizer"])


def test_the_parallel_race_tapers_each_configuration(monkeypatch):
    import test_race_parallel as RP
    from rulztrainer import dataset as D
    from rulztrainer import trainer as T

    monkeypatch.setattr(D, "load_batch", lambda batch, cfg, rng: (torch.randn(1, 4, 1, 1), torch.zeros(1, 2, 3),
                                                                torch.ones(1, 2, dtype=torch.bool), None))
    monkeypatch.setattr(T, "sample_sigmas",
                        lambda cfg, n, gen, shift, tokens, arch, strata=None: torch.full((n,), 0.5))
    fake, (a, b, _), _ = RP._lane_setup()
    for v, share in ((a, 0.5), (b, 0.0)):
        v.cfg = TrainConfig(**{**v.cfg.to_dict(), "optimizer": "keel5", "steps": 8, "learning_rate": 1e-4,
                               "automagic_taper": share, "automagic_groups": "single", "keel_gauge": False})
        v.state["optimizer"] = build_optimizer(v.cfg, v.state["params"])
        v.state["scheduler"] = build_scheduler(v.cfg, v.state["optimizer"])
    lanes = fake._rp_plan([a, b])
    fake._rp_place(lanes)
    for _ in range(8):
        fake._rp_step(lanes)
    assert max(_rates(a.state["optimizer"])) == pytest.approx(2e-5)
    assert fake.rp_rates.runs["a"]["rows"][-1][:2] == [8, 2e-5]  # the chart's last point is its last step
    assert min(_rates(b.state["optimizer"])) > 5e-5



def _watch(monkeypatch):
    """Every rate the trainer's loop left behind, by its step."""
    seen, real = {}, lrtaper.after_step

    def after(cfg, optimizer, step, held):
        real(cfg, optimizer, step, held)
        seen[step + 1] = _rates(optimizer)

    monkeypatch.setattr(lrtaper, "after_step", after)
    return seen


def test_the_trainers_own_loop_tapers_and_does_not_call_it_a_stall(rig, monkeypatch, caplog):  # noqa: F811
    cfg, faults, _ = rig
    cfg.optimizer, cfg.learning_rate, cfg.steps, cfg.automagic_taper = "keel5", 1e-4, 12, 0.5
    faults[12] = "nan"  # (the last step: its update is skipped, the curve still ends)
    monkeypatch.setattr("rulztrainer.trainer.LR_FLOOR_WARN_STEPS", 1)
    seen = _watch(monkeypatch)
    with caplog.at_level(logging.INFO):
        tr = _go(cfg)
    assert tr.skipped_steps == 1 and sorted(seen) == [7, 8, 9, 10, 11, 12]
    assert seen[12] == pytest.approx([2e-5] * len(seen[12]))
    assert all(a[0] > b[0] for a, b in zip([seen[s] for s in sorted(seen)], [seen[s] for s in sorted(seen)][1:]))
    assert "Late taper: from step 7 to the last step, 12" in caplog.text and "sat on its floor" not in caplog.text
    st = _status(cfg)  # the last step's rate is read whatever the 20 steps between two reads
    assert st["lr"] == pytest.approx(2e-5, rel=0.01) and st["lr_pools"]["rows"][-1][0] == 12


@pytest.mark.parametrize("name", ["keel3", "keel5"])
def test_a_crash_inside_the_taper_resumes_on_the_same_rates(rig, monkeypatch, name):  # noqa: F811
    cfg, faults, _ = rig
    cfg.optimizer, cfg.learning_rate, cfg.steps, cfg.automagic_taper = name, 1e-4, 12, 0.5
    cfg.automagic_taper_to, cfg.save_state, cfg.save_every = 2e-6, True, 10
    first = _watch(monkeypatch)
    faults[11] = "crash"
    with pytest.raises(RuntimeError, match="the GPU fell off"):
        _go(cfg)
    assert sorted(first) == [7, 8, 9, 10] and max(first[10]) < 5e-5
    state = _job(cfg) / "state_000010"
    assert state.is_dir()
    faults.clear()
    cfg.resume_state = str(state)
    held, real = [], lrtaper.before_step

    def before(cfg, optimizer, step, who=""):
        out = real(cfg, optimizer, step, who)
        if out is not None:
            held.append([float(t) for t in out])
        return out

    monkeypatch.setattr(lrtaper, "before_step", before)
    second = _watch(monkeypatch)
    _go(cfg)
    assert held[0] == pytest.approx(first[10], rel=1e-6)  # the rate goes on from where the crashed run left it
    assert sorted(second) == [11, 12] and second[12] == pytest.approx([2e-6] * len(second[12]))
