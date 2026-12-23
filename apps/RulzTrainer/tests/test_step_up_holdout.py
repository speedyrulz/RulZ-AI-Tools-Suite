"""step_up_holdout: resolution_step_up follows the held-out photos' subject score instead of the probes' likeness.

The config's rules (what it needs, what it is refused with, ignored without the step-up), the sweep's own count per
resolution stage and the one resolution it reads at (saved and read back), the controller standing back, and the
trainer on stubs: the pictures pinned to the highest resolution whatever the stage, the step-up and the stop decided
in the loop from the sweeps that are in, a sweep from before a stage counting nothing for it, the stop held while a
timestep switch is pending, and the probes taking over when the sweeps fail. Beside Keel's lookahead on the held-out
photos: one sweep that pulls, switches the timestep type and steps up, and the stop counting from zero once the last
type began. CPU stubs only: no model, no GPU."""
import logging
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import regionsweep as RS  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.dataset import Item  # noqa: E402
from rulztrainer.likeness import LikenessController  # noqa: E402
from test_regionsweep import FakeArch, Scalar, Toy, _probes  # noqa: E402


def _cfg(**kw):
    return TrainConfig(**{**dict(steps=1000, resolutions=[0.25, 1.0], resolution_step_up=True, step_up_holdout=True,
                                 holdout_images=2, probe_every=10, face_refs=["face.png"]), **kw})


# ---------------------------------------------------------------- the config
def test_the_default_is_off_and_it_is_no_race_key():
    from rulztrainer import race

    cfg = TrainConfig()
    assert cfg.step_up_holdout is False and not cfg.step_up_by_holdout()
    assert "step_up_holdout" not in race.ALLOWED


def test_with_it_the_held_out_photos_run_beside_the_step_up():
    cfg = _cfg()
    cfg.validate()
    assert cfg.step_up_by_holdout() and cfg.wants_region_sweep()
    _cfg(holdout_images=0, holdout_percent=10).validate()


def test_without_it_the_held_out_photos_are_still_refused_with_the_step_up_and_the_refusal_names_it():
    with pytest.raises(ValueError, match="step_up_holdout"):
        _cfg(step_up_holdout=False).validate()
    with pytest.raises(ValueError, match="resolution_step_up"):
        _cfg(step_up_holdout=False, holdout_images=0, region_sweep_every=1).validate()


def test_it_needs_held_out_photos():
    with pytest.raises(ValueError, match="step_up_holdout follows the held-out photos"):
        _cfg(holdout_images=0).validate()


def test_it_still_needs_the_probes_and_says_why():
    with pytest.raises(ValueError, match="falls back on"):
        _cfg(probe_every=0).validate()
    with pytest.raises(ValueError, match="falls back on"):
        _cfg(face_refs=[]).validate()


def test_without_the_step_up_it_is_ignored_not_refused():
    cfg = _cfg(resolution_step_up=False, holdout_images=0, probe_every=0, face_refs=[])
    cfg.validate()
    assert cfg.step_up_holdout and not cfg.step_up_by_holdout()


def test_not_with_the_pulls_stepping_up_but_with_the_lookahead_on_the_held_out_photos():
    keel = dict(optimizer="keel5", keel_lookahead=True, learning_rate=1e-4)
    with pytest.raises(ValueError, match="set one of them"):
        _cfg(keel_lookahead_step_up=True, **keel).validate()
    _cfg(keel_lookahead_holdout=True, **keel).validate()
    _cfg(keel_lookahead_step_up=True, optimizer="adamw").validate()  # (ignored there: the lookahead does not act)


@pytest.mark.parametrize("family", ["ltx2", "wan22_14b", "ostris_mgit"])
def test_the_families_that_cannot_act_on_held_out_photos_have_a_rule_for_it(family):
    from rulztrainer import capabilities

    rule = capabilities.rules_for(family)["step_up_holdout"]
    assert rule.only == (False,) and rule.when == ("resolution_step_up", (True,))
    assert "step_up_holdout" in capabilities.violations(family, {"resolution_step_up": True, "step_up_holdout": True})
    assert "step_up_holdout" not in capabilities.violations(family, {"resolution_step_up": False,
                                                                     "step_up_holdout": True})


# ---------------------------------------------------------------- the sweep's count per stage
def _gain(model, value):
    with torch.no_grad():
        model.gain[:, 4:6] = value


def test_a_sweep_counts_the_held_out_score_per_stage(tmp_path):
    model = Toy()
    sweep = RS.RegionSweep(tmp_path, _probes(1, 2), every=10, stages=True, side=1024)
    row = sweep.run(0, 0.0, model, "cpu")
    assert row["first"] and row["stage_counts"] is False and row["stage_since"] == 0 and row["stage_mark"] is None
    _gain(model, 0.5)
    row = sweep.run(10, 1.0, model, "cpu")  # the stage's mark
    assert row["stage_counts"] and row["stage_since"] == 0 and row["stage_mark"] == pytest.approx(0.75, abs=1e-3)
    row = sweep.run(20, 2.0, model, "cpu")  # no rise
    assert row["stage_since"] == 1
    _gain(model, 0.501)  # a creep under the band is no rise
    assert sweep.run(30, 3.0, model, "cpu")["stage_since"] == 2
    _gain(model, 0.7)
    row = sweep.run(40, 4.0, model, "cpu")
    assert row["stage_since"] == 0 and row["stage_mark"] == pytest.approx(0.91, abs=1e-3)
    assert row["stop"] is False  # (no holdout_patience here: the step-up's stop is the trainer's)


def test_a_new_stage_starts_the_count_over_and_a_sweep_from_before_it_counts_nothing(tmp_path):
    model = Toy()
    sweep = RS.RegionSweep(tmp_path, _probes(1, 2), every=10, stages=True, side=1024)
    sweep.run(0, 0.0, model, "cpu")
    _gain(model, 0.5)
    sweep.run(10, 1.0, model, "cpu")
    assert sweep.run(20, 2.0, model, "cpu")["stage_since"] == 1
    sweep.new_stage(25)
    assert (sweep.stage_since, sweep.stage_mark, sweep.stage_after, sweep.last_stage) == (0, None, 25, False)
    row = sweep.run(25, 2.5, model, "cpu")  # read at the step the stage began: it is the old stage's
    assert row["stage_counts"] is False and row["stage_since"] == 0 and row["stage_mark"] is None
    row = sweep.run(30, 3.0, model, "cpu")  # the new stage's mark, even though it is no higher than before
    assert row["stage_counts"] and row["stage_since"] == 0 and row["stage_mark"] == pytest.approx(0.75, abs=1e-3)
    assert sweep.run(40, 4.0, model, "cpu")["stage_since"] == 1
    assert sweep.best == (pytest.approx(0.75, abs=1e-3), 10)  # the run's best is one scale, across the stages


def test_at_the_highest_stage_a_late_sweep_from_before_a_timestep_switch_is_no_count(tmp_path):
    model = Toy()
    sweep = RS.RegionSweep(tmp_path, _probes(1, 2), every=10, stages=True, side=1024)
    sweep.run(0, 0.0, model, "cpu")
    _gain(model, 0.5)
    sweep.run(10, 1.0, model, "cpu")
    sweep.count_after = 30  # (the trainer's: a switch at step 30)
    assert sweep.run(20, 2.0, model, "cpu")["stage_since"] == 1  # a step-up is no early stop: it counts
    sweep.new_stage(20, last=True)
    sweep.run(25, 2.5, model, "cpu")  # the mark
    assert sweep.run(30, 3.0, model, "cpu")["stage_since"] == 0  # from before the switch: no count toward the stop
    assert sweep.run(40, 4.0, model, "cpu")["stage_since"] == 1


def test_the_stage_count_and_the_side_are_saved_and_a_state_of_another_side_is_not_carried_on(tmp_path):
    model = Toy()
    sweep = RS.RegionSweep(tmp_path, _probes(1, 2), every=10, stages=True, side=1024)
    sweep.run(0, 0.0, model, "cpu")
    _gain(model, 0.5)
    sweep.run(10, 1.0, model, "cpu")
    sweep.new_stage(15)
    sweep.run(20, 2.0, model, "cpu")
    sweep.run(30, 3.0, model, "cpu")
    again = RS.RegionSweep(tmp_path, _probes(1, 2), every=10, resume=True, stages=True, side=1024)
    assert not again.late and (again.stage_since, again.stage_after) == (1, 15)
    assert again.stage_mark == pytest.approx(0.75, abs=1e-3) and again.side == 1024
    other = RS.RegionSweep(tmp_path, _probes(1, 2), every=10, resume=True, stages=True, side=512)
    assert other.late and other.base == {}  # read at another resolution: the baseline starts over
    plain = RS.RegionSweep(tmp_path, _probes(1, 2), every=10, resume=True)
    assert plain.late  # ... and a run without the pinned side does not read a pinned state as its own


def test_a_sweep_without_stages_is_as_it_was(tmp_path):
    import json

    sweep = RS.RegionSweep(tmp_path, _probes(1, 1), every=10)
    row = sweep.run(0, 0.0, Toy(), "cpu")
    assert not {"stage_since", "stage_mark", "stage_counts"} & set(row)
    saved = json.loads((tmp_path / RS.STATE_FILE).read_text(encoding="utf-8"))
    assert not {"side", "stage_since", "stage_mark", "stage_after"} & set(saved)
    assert not RS.RegionSweep(tmp_path, _probes(1, 1), every=10, resume=True).late  # (a state without a side)


# ---------------------------------------------------------------- the controller stands back
def _ctl(**kw):
    return LikenessController(_cfg(likeness_normalize=False, probe_ema=0.0, step_up_patience=1,
                                   step_up_stop_patience=1, **kw))


def test_a_probe_stall_neither_steps_up_nor_stops_while_the_sweeps_decide():
    ctl = _ctl()
    ctl.sweeps_step_up = True
    ctl.update(10, 60.0, None, None, None)
    for step in (20, 30):
        _, acts = ctl.update(step, 50.0, None, None, None)
        assert "step_up" not in acts and "stop" not in acts
    assert ctl.stage == 0 and not ctl.stopped and ctl.stage_since_improve == 2  # (the count goes on)
    ctl.enter_stage(ctl.n_stages - 1)
    ctl.update(40, 60.0, None, None, None)
    _, acts = ctl.update(50, 50.0, None, None, None)
    assert "stop" not in acts and not ctl.stopped
    # the same stalls without it step up and stop, as ever
    plain = _ctl()
    plain.update(10, 60.0, None, None, None)
    assert plain.update(20, 50.0, None, None, None)[1].get("step_up") == 1


# ---------------------------------------------------------------- the trainer on stubs
SIDES = (512, 1024)


def _stub(tmp_path, n=12, sides=SIDES, **cfg_kw):
    """A trainer stand-in with n photos cached at every side (the same photo, one item per side), the held-out ones
    split off, the lowest stage's batcher and a controller."""
    from safetensors.torch import save_file

    from rulztrainer.dataset import BucketBatcher, items_for_side
    from rulztrainer.regions import RegionMap, save_region_map
    from rulztrainer.trainer import Status, Trainer

    items = []
    for i in range(n):
        for side in sides:
            lat, txt, reg = (tmp_path / f"p{i:02d}_{side}.{kind}.safetensors" for kind in ("lat", "txt", "reg"))
            if not lat.exists():
                save_file({"latent": torch.zeros(4, 3, 4)}, str(lat))
                save_file({"embeds": torch.zeros(2, 4)}, str(txt))
                parts = torch.zeros(7, 3, 4, dtype=torch.uint8)
                parts[0][:, :2], parts[3][:, 2:] = 255, 255  # background left, face right
                save_region_map(reg, RegionMap(torch.ones(1, 3, 4), torch.zeros(1, 3, 4, dtype=torch.bool), None, None,
                                               True, parts, "p"))
            items.append(Item(image=tmp_path / f"p{i:02d}.jpg", caption="c", width=64, height=48, latent_path=lat,
                              latent_flip_path=None, text_path=txt, region_path=reg, side=side))
    t = Trainer.__new__(Trainer)
    t.cfg = _cfg(job_name="t", output_dir=str(tmp_path), **cfg_kw)
    t.job_dir = tmp_path / "job"
    t.job_dir.mkdir(exist_ok=True)
    t.arch, t.status = FakeArch(), Status(t.job_dir / "status.json")
    t.race = t.race_rows = t.ft = t.ema = t.dp = t.region_watch = t.sweep = t.batcher = t.person_likeness = None
    t.region_watch_off, t.holdout_items, t.holdout_stop, t.reg_items = "", [], False, []
    t.sides, t.res_stage = list(sides), 0
    t.all_items = t._split_holdout(t.cfg, items)
    t.batcher = BucketBatcher(items_for_side(t.all_items, sides[0]), 1, 0)
    t.controller = LikenessController(t.cfg)
    t.entered = []

    def enter(stage, step, initial=False, carry_reg=True):
        t.res_stage = stage
        t.batcher = BucketBatcher(items_for_side(t.all_items, sides[stage]), 1, 0)
        t.entered.append((stage, step))

    t._enter_stage = enter
    model = Scalar()
    model.train()
    t.replicas = [(model, {}, "cpu")]
    return t, model


def _set(model, value):
    with torch.no_grad():
        model.gain.fill_(value)


def _sweep(t, model, step):
    t._run_sweep(model, {}, step)
    t._su_tick(step)


def test_the_sweeps_read_at_the_highest_resolution_whatever_the_stage(tmp_path):
    t, _ = _stub(tmp_path)
    t._setup_sweep(t.cfg, 0)
    t._su_setup(0)
    paths = {p["latent_path"] for p in t.sweep.probes}
    assert len(t.sweep.probes) == 12 and sum(p["held"] for p in t.sweep.probes) == 2
    assert all(path.endswith("_1024.lat.safetensors") for path in paths)  # ... while the batcher trains at 512
    assert {it.side for it in t.batcher.items} == {512}
    assert t.sweep.side == 1024 and t.sweep.stages and t.sweep.patience == 0 and t.controller.sweeps_step_up
    # without the toggle (and without the step-up: the two are refused together) the pictures are the batcher's
    t.cfg.resolution_step_up = False
    train, held = t._sweep_pictures(t.batcher.items, t.cfg)
    assert {it.side for it in train + held} == {512}


def test_holdout_patience_is_replaced_by_the_step_ups_stop_and_the_log_says_so(tmp_path, caplog):
    t, _ = _stub(tmp_path, holdout_patience=3)
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        t._setup_sweep(t.cfg, 0)
    assert t.sweep.patience == 0
    assert "holdout_patience is replaced by step_up_stop_patience" in caplog.text
    assert "every picture is read at 1 MP, the highest resolution" in caplog.text


def test_a_stall_steps_up_and_a_stall_at_the_highest_stops_the_run(tmp_path, caplog):
    t, model = _stub(tmp_path, step_up_patience=1, step_up_stop_patience=2)
    t._setup_sweep(t.cfg, 0)
    t._su_setup(0)
    _sweep(t, model, 0)  # the first sweep: the start
    _set(model, 0.5)
    _sweep(t, model, 10)  # the stage's mark
    assert t.entered == [] and t.su_queue == []
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        _sweep(t, model, 20)  # no rise: one sweep is the patience
    assert t.entered == [(1, 20)] and t.res_stage == 1 and t.controller.stage == 1
    assert "the held-out subject score stalled for 1 sweep(s) at stage 1 (stage best 75.0%)" in caplog.text
    assert (t.sweep.stage_after, t.sweep.last_stage, t.sweep.stage_since) == (20, True, 0)
    assert {p["latent_path"].rsplit("_", 1)[1] for p in t.sweep.probes} == {"1024.lat.safetensors"}  # the same pictures
    _sweep(t, model, 30)  # the highest stage's mark
    _sweep(t, model, 40)
    assert not t.holdout_stop  # one sweep without a rise: the stop's patience is two
    _sweep(t, model, 50)
    assert t.holdout_stop and t.su_stop and t.entered == [(1, 20)]


def test_a_rise_keeps_the_stage_and_a_sweep_from_before_the_stage_counts_nothing(tmp_path):
    t, model = _stub(tmp_path, sides=(512, 768, 1024), resolutions=[0.25, 0.5625, 1.0], step_up_patience=1)
    t._setup_sweep(t.cfg, 0)
    t._su_setup(0)
    _sweep(t, model, 0)
    for step, gain in ((10, 0.3), (20, 0.5), (30, 0.7)):  # it rises: the stage goes on
        _set(model, gain)
        _sweep(t, model, step)
    assert t.entered == []
    _sweep(t, model, 40)  # flat: up to the second stage
    assert t.entered == [(1, 40)] and not t.sweep.last_stage
    # two results come in at once, read before the stage began (a second GPU's, late): neither counts for it
    stale = {"stage_counts": True, "stage_since": 5, "stage_mark": 0.9}
    t.su_queue = [(35, dict(stale)), (40, dict(stale))]
    t._su_tick(41)
    assert t.entered == [(1, 40)] and t.su_queue == []
    _sweep(t, model, 50)  # the second stage's mark
    _sweep(t, model, 60)  # flat again: the last stage
    assert t.entered == [(1, 40), (2, 60)] and t.sweep.last_stage and not t.holdout_stop


def test_one_tick_steps_up_once_however_many_sweeps_are_in(tmp_path):
    t, model = _stub(tmp_path, sides=(512, 768, 1024), resolutions=[0.25, 0.5625, 1.0], step_up_patience=1)
    t._setup_sweep(t.cfg, 0)
    t._su_setup(0)
    row = {"stage_counts": True, "stage_since": 3, "stage_mark": 0.4}
    t.su_queue = [(10, dict(row)), (20, dict(row))]
    t._su_tick(21)
    assert t.entered == [(1, 21)]  # the second row was read before the new stage began


def test_the_stop_waits_while_a_timestep_switch_is_pending_and_nothing_acts_at_the_last_step(tmp_path):
    t, model = _stub(tmp_path, step_up_stop_patience=1)
    t._setup_sweep(t.cfg, 0)
    t.res_stage = 1
    t._su_setup(0)
    assert t.sweep.last_stage
    row = {"stage_counts": True, "stage_since": 2, "stage_mark": 0.4}
    t.sweep.hold_stop = True
    t.su_queue = [(10, dict(row))]
    t._su_tick(11)
    assert not t.holdout_stop
    t.sweep.hold_stop, t.sweep.count_after = False, 30
    t.su_queue = [(20, dict(row))]  # read before the switch: no stop on it
    t._su_tick(21)
    assert not t.holdout_stop
    t.su_queue = [(40, dict(row))]
    t._su_tick(t.cfg.steps)  # the last step: the run is over anyway
    assert not t.holdout_stop and t.su_queue == []
    t.su_queue = [(40, dict(row))]
    t._su_tick(41)
    assert t.holdout_stop and t.su_stop


def test_failed_sweeps_hand_both_decisions_back_to_the_probes(tmp_path, caplog):
    t, model = _stub(tmp_path, step_up_patience=1)
    t._setup_sweep(t.cfg, 0)
    t._su_setup(0)
    t.controller.stage_since_improve, t.controller.stage_best = 7, 55.0  # (it counted while the sweeps decided)
    t.su_queue = [(10, {"stage_counts": True, "stage_since": 9, "stage_mark": 0.4})]
    t.sweep.fail(10, RuntimeError("out of memory"))
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        t._su_tick(11)
        t._su_tick(12)
    assert t.entered == [] and t.su_queue == [] and t.controller.sweeps_step_up is False
    assert (t.controller.stage_since_improve, t.controller.stage_best) == (0, None)  # the next probe is the baseline
    assert caplog.text.count("the held-out sweeps failed, so from here the likeness probes step") == 1


def test_sweeps_that_cannot_start_leave_the_step_up_with_the_probes(tmp_path, caplog):
    t, _ = _stub(tmp_path)
    t.region_watch_off = "no parts maps"
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        t._setup_sweep(t.cfg, 0)
        t._su_setup(0)
    assert t.sweep is None and t.controller.sweeps_step_up is False
    assert "the held-out sweeps are not running" in caplog.text
    t._su_tick(5)  # nothing to do, nothing raised


def test_a_resume_carries_the_stage_and_its_count(tmp_path):
    t, model = _stub(tmp_path, step_up_patience=2)
    t._setup_sweep(t.cfg, 0)
    t._su_setup(0)
    _sweep(t, model, 0)
    _set(model, 0.5)
    for step in (10, 20, 30):
        _sweep(t, model, step)
    assert t.entered == [(1, 30)]
    _sweep(t, model, 40)
    _sweep(t, model, 50)
    assert t.sweep.stage_since == 1
    # a resume at step 55, in the second stage: the same pictures, the same baseline, the count as it was
    r, model2 = _stub(tmp_path, step_up_patience=2)
    r.cfg.resume_state, r.res_stage = "state.pt", 1
    r._setup_sweep(r.cfg, 55)
    r._su_setup(55)
    assert not r.sweep.late and r.sweep.last_stage and (r.sweep.stage_since, r.sweep.stage_after) == (1, 30)
    assert {p["latent_path"].rsplit("_", 1)[1] for p in r.sweep.probes} == {"1024.lat.safetensors"}
    _set(model2, 0.5)
    _sweep(r, model2, 60)
    assert r.holdout_stop and r.su_stop  # the second sweep without a rise at the highest
    # a resume from a state saved before the saved sweeps' stage began: the count starts at the resume
    e, _ = _stub(tmp_path, step_up_patience=2)
    e.cfg.resume_state, e.res_stage = "state.pt", 0
    e._setup_sweep(e.cfg, 25)
    e._su_setup(25)
    assert (e.sweep.stage_since, e.sweep.stage_mark, e.sweep.stage_after, e.sweep.last_stage) == (0, None, 25, False)


# ---------------------------------------------------------------- beside Keel's lookahead on the held-out photos
def _pair(tmp_path, answers, **kw):
    """A lookahead stand-in (test_lookahead_stages) that follows the held-out sweeps, with a timestep switch to come,
    the step-up on the same sweeps and a real RegionSweep read by the toy model."""
    from test_lookahead_stages import FakeOpt, _trainer

    cfg = _cfg(optimizer="keel5", keel_lookahead=True, learning_rate=1e-4, keel_lookahead_holdout=True,
               keel_lookahead_switch1="logit_normal", timestep_sampling="style", timestep_buckets=4,
               step_up_patience=1, **kw)
    cfg.validate()
    sweep = RS.RegionSweep(tmp_path, _probes(1, 2), every=10, stages=True, side=1024, sigmas=RS.LOOKAHEAD_SIGMAS)
    ctl = LikenessController(cfg)
    t = _trainer(cfg, "holdout", sweep, ctl)
    t.sides, t.res_stage, t.person_likeness, t.region_watch = cfg.training_sides(), 0, None, None
    t.su_queue, t.su_stop, t.entered, t.job_dir = [], False, [], tmp_path
    t._save_switch_lora = lambda *a, **k: None

    def enter(stage, step, initial=False, carry_reg=True):
        t.res_stage = stage
        t.entered.append((stage, step))

    t._enter_stage = enter
    t._su_setup(0)
    t._la_hold_refresh()
    opt, model = FakeOpt(answers), Toy()

    def step(at):  # a sweep at this step, then the loop's two ticks, as in the training loop
        t.la_now = at
        t._sweep_after(sweep.run(at, at / 10, model, "cpu"), {}, at)
        t._la_tick(at, opt)
        t._su_tick(at)

    return t, sweep, opt, model, step


def test_one_sweep_can_pull_switch_the_timestep_type_and_step_up(tmp_path):
    t, sweep, opt, model, step = _pair(tmp_path, ["accept", "pull", "accept", "hold"], step_up_stop_patience=1)
    assert t.controller.sweeps_step_up and sweep.hold_stop  # (a switch is to come: the stops wait)
    step(0)
    assert opt.drops == 1 and t.su_queue == []  # the first sweep: the lookahead's scale starts, no count
    _gain(model, 0.5)
    step(10)
    assert [round(c[0]) for c in opt.calls] == [75] and t.entered == []
    step(20)  # no rise: the lookahead pulls (and switches), the step-up moves on, both from this one sweep
    assert [round(c[0]) for c in opt.calls] == [75, 75] and t.ts_stage == 1
    assert t.entered == [(1, 20)] and sweep.last_stage and sweep.stage_after == 20
    assert not sweep.hold_stop and sweep.count_after == 20 and not t.holdout_stop
    step(30)  # the highest stage's mark
    assert not t.holdout_stop
    step(40)  # one sweep without a rise at the highest, after the last type began: the stop
    assert t.holdout_stop and t.su_stop and len(opt.calls) == 4


def test_at_the_highest_stage_the_stop_counts_from_zero_once_the_last_timestep_type_began(tmp_path):
    t, sweep, opt, model, step = _pair(tmp_path, ["accept", "hold", "hold", "hold", "hold", "pull", "hold", "hold"],
                                       step_up_stop_patience=2)
    step(0)
    _gain(model, 0.5)
    step(10)
    step(20)  # flat: the step-up moves to the highest stage; the lookahead holds, so its switch is still to come
    assert t.entered == [(1, 20)] and t.ts_stage == 0 and sweep.hold_stop
    for at in (30, 40, 50):  # the mark, then two sweeps without a rise: the patience is reached, the stop waits
        step(at)
    assert sweep.stage_since == 2 and not t.holdout_stop
    step(60)  # the lookahead pulls: the last timestep type begins here, and the stops count from zero
    assert t.ts_stage == 1 and not sweep.hold_stop and sweep.count_after == 60
    assert sweep.stage_since == 0 and not t.holdout_stop  # (the sweep of step 60 itself is no count toward it)
    step(70)
    assert sweep.stage_since == 1 and not t.holdout_stop  # one sweep since the switch: not two yet
    step(80)
    assert sweep.stage_since == 2 and t.holdout_stop and t.su_stop
