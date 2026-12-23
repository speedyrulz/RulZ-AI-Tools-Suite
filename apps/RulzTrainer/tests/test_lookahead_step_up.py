"""keel_lookahead_step_up: every Keel lookahead pull also steps up to the next resolution stage of resolution_step_up.

The config's refusals, the controller's stall trigger handing the step-ups to the pulls (and keeping its stop at the
highest stage), the trainer's decisions on a stub (a pull steps up with or without a timestep switch, one line per pull,
nothing at the highest stage, the last step or without the setting; the maximum-steps switch steps up too; a lookahead
with nothing to follow gives the step-ups back to the stall), and the pull count across a save and resume. CPU stubs
only: no model, no GPU."""
import copy
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.likeness import LikenessController  # noqa: E402
from test_lookahead_stages import FakeOpt, _stepped, _trainer  # noqa: E402


def _cfg(**kw):
    return TrainConfig(**{**dict(optimizer="keel5", keel_lookahead=True, learning_rate=1e-4, steps=100,
                                 resolutions=[0.25, 0.5, 1.0], resolution_step_up=True, probe_every=10,
                                 face_refs=["face.png"], keel_lookahead_step_up=True), **kw})


# ---------------------------------------------------------------- the config
def test_the_default_is_off_and_it_is_no_race_key():
    from rulztrainer import race

    cfg = TrainConfig()
    assert cfg.keel_lookahead_step_up is False and not cfg.lookahead_steps_up()
    assert "keel_lookahead_step_up" not in race.ALLOWED


def test_it_acts_with_keel_the_lookahead_and_resolution_step_up():
    for opt in ("keel5", "keel5_fb", "keel3", "keel3_fb"):
        cfg = _cfg(optimizer=opt)
        cfg.validate()
        assert cfg.lookahead_steps_up()
    assert not _cfg(keel_lookahead_step_up=False).lookahead_steps_up()


def test_with_the_held_out_photos_it_is_refused():
    with pytest.raises(ValueError, match="resolution_step_up"):  # (the held-out photos' own refusal comes first)
        _cfg(keel_lookahead_holdout=True, holdout_images=2).validate()


@pytest.mark.parametrize("change", [dict(keel_lookahead=False), dict(resolution_step_up=False)])
def test_without_the_lookahead_or_the_step_up_it_is_ignored_not_refused(change):
    cfg = _cfg(**change)
    cfg.validate()
    assert cfg.keel_lookahead_step_up and not cfg.lookahead_steps_up()


def test_the_held_out_source_is_refused_by_name_too():
    with pytest.raises(ValueError, match="keel_lookahead_holdout"):
        _cfg(keel_lookahead_holdout=True, holdout_images=2).validate_lookahead_stages()


def test_another_optimizer_ignores_it_as_its_page_hides_it():
    cfg = _cfg(optimizer="adamw", resolution_step_up=False, keel_lookahead=False)
    cfg.validate()
    assert not cfg.lookahead_steps_up()


# ---------------------------------------------------------------- the controller
def _ctl(**kw):
    return LikenessController(_cfg(likeness_normalize=False, probe_ema=0.0, step_up_patience=1,
                                   step_up_stop_patience=1, **kw))


def test_the_stall_trigger_steps_up_nothing_while_the_pulls_own_it():
    ctl = _ctl()
    ctl.pulls_step_up = True
    ctl.update(10, 60.0, None, None, None)
    _, acts = ctl.update(20, 50.0, None, None, None)
    _, acts2 = ctl.update(30, 50.0, None, None, None)
    assert "step_up" not in acts and "step_up" not in acts2 and ctl.stage == 0 and not ctl.stopped
    # the same stalls without it step up, as ever
    plain = _ctl()
    plain.update(10, 60.0, None, None, None)
    _, acts = plain.update(20, 50.0, None, None, None)
    assert acts.get("step_up") == 1 and plain.stage == 1


def test_the_stop_at_the_highest_stage_is_unchanged():
    ctl = _ctl()
    ctl.pulls_step_up = True
    ctl.enter_stage(ctl.n_stages - 1)
    ctl.update(10, 60.0, None, None, None)
    _, acts = ctl.update(20, 50.0, None, None, None)
    assert acts.get("stop") and ctl.stopped


# ---------------------------------------------------------------- the trainer on a stub
def _stepper(cfg, controller=None, people=None):
    t = _trainer(cfg, "probes", None, controller)
    t.sides, t.res_stage, t.la_pulls = cfg.training_sides(), 0, 0
    t.person_likeness = people
    t.entered = []

    def enter(stage, step, initial=False, carry_reg=True):
        t.res_stage = stage
        t.entered.append((stage, step))

    t._enter_stage = enter
    return t


def _chain(**kw):
    return _cfg(keel_lookahead_switch1="logit_normal", keel_lookahead_switch2="identity", timestep_sampling="style",
                **kw)


def test_each_pull_steps_up_and_says_so_in_one_line(caplog):
    ctl = _ctl()
    people = type("People", (), {"stages": [], "enter_stage": lambda self, s: self.stages.append(s)})()
    t = _stepper(_chain(), ctl, people)
    opt = FakeOpt(["hold", "pull", "pull", "pull", "pull"])
    t.la_now = 10
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 10, "probe")  # a hold: nothing
    assert t.entered == [] and t.la_pulls == 0
    caplog.set_level(logging.INFO, logger="rulztrainer")
    t.la_now = 20
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 20, "probe")  # pull 1: switch 1 and 0.25 -> 0.5 MP
    assert t.entered == [(1, 20)] and t.ts_stage == 1 and ctl.stage == 1 and people.stages == [1]
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Lookahead pull")]
    assert lines == ["Lookahead pull 1: timestep sampling style -> logit_normal, resolution 0.25 -> 0.5 MP "
                     "(stage 2 of 3)"]
    t.la_now = 30
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 30, "probe")  # pull 2: switch 2 and 0.5 -> 1 MP
    assert t.entered == [(1, 20), (2, 30)] and t.ts_stage == 2 and ctl.stage == 2
    t.la_now = 40
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 40, "probe")  # pull 3: nothing left to step up to
    assert t.entered == [(1, 20), (2, 30)] and t.la_pulls == 3
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Lookahead pull")]
    assert lines[1:] == ["Lookahead pull 2: timestep sampling logit_normal -> identity, resolution 0.5 -> 1 MP "
                         "(stage 3 of 3)", "Lookahead pull 3: resolution stays at 1 MP (the highest)"]


def test_a_pull_without_switches_steps_up_too_and_starts_a_stage_for_the_optimizer():
    t = _stepper(_cfg(), _ctl())
    opt = FakeOpt(["pull"])
    t.la_now = 15
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 15, "probe")
    assert t.entered == [(1, 15)] and t.ts_stage == 0 and opt.stages == 1
    # with a switch the switch has started the stage: once only
    sw = _stepper(_chain(), _ctl())
    opt2 = FakeOpt(["pull"])
    sw.la_now = 15
    sw._la_decide(opt2, 50.0, 1.0, 0.0, None, True, None, 15, "probe")
    assert sw.entered == [(1, 15)] and sw.ts_stage == 1 and opt2.stages == 1
    # at the highest stage nothing is entered and no stage starts
    top = _stepper(_cfg(), _ctl())
    top.res_stage = 2
    opt3 = FakeOpt(["pull"])
    top.la_now = 15
    top._la_decide(opt3, 50.0, 1.0, 0.0, None, True, None, 15, "probe")
    assert top.entered == [] and opt3.stages == 0


def test_after_a_step_up_without_a_switch_the_next_lower_score_is_the_mark_not_a_miss():
    """A real Keel: the anchor was scored at the old resolution; the first score at the new one sets the progress mark,
    so the stages are not raced through by misses against the old anchor."""
    opt, _, _ = _stepped()
    answers = []
    on_probe = opt.on_probe
    opt.on_probe = lambda *a, **kw: answers.append(on_probe(*a, **kw)) or answers[-1]
    t = _stepper(_cfg(), _ctl())
    for i, score in enumerate((60.0, 55.0, 55.0, 55.0, 50.0, 50.0)):
        t.la_now = 10 * (i + 1)
        t._la_decide(opt, score, 1.0, 0.0, None, True, None, t.la_now, "probe")
    assert answers == ["anchor", "hold", "hold", "pull", "mark", "hold"]
    assert t.entered == [(1, 40)] and opt.anchor_score == 60.0


def test_no_step_up_at_the_last_step_after_the_loop_or_without_the_setting():
    for cfg, now, closed in ((_cfg(), 100, False), (_cfg(), 50, True), (_cfg(keel_lookahead_step_up=False), 50, False),
                             (_cfg(keel_lookahead=False), 50, False)):
        t = _stepper(cfg, _ctl())
        t.la_now, t.la_closed = now, closed
        t._la_decide(FakeOpt(["pull"]), 50.0, 1.0, 0.0, None, True, None, now, "probe")
        assert t.entered == [] and t.res_stage == 0


def test_the_maximum_steps_switch_steps_up_too():
    t = _stepper(_chain(keel_lookahead_stage1_max=30), _ctl())
    t.holdout_stop = False
    opt = FakeOpt()
    t.la_now = 30
    t._la_limit_tick(30, opt)
    assert t.ts_stage == 1 and t.entered == [(1, 30)] and t.la_pulls == 1 and len(opt.pulled) == 1


def test_the_pulls_own_the_step_ups_only_while_the_lookahead_has_something_to_follow(caplog):
    ctl = _ctl()
    t = _stepper(_cfg(), ctl)
    assert t._la_step_up_refresh() and ctl.pulls_step_up
    caplog.set_level(logging.WARNING, logger="rulztrainer")
    t.la_source = "none"
    assert not t._la_step_up_refresh() and not ctl.pulls_step_up
    assert any("step_up_patience" in r.getMessage() for r in caplog.records)
    t.la_source = "probes"
    assert not t._la_step_up_refresh(False) and not ctl.pulls_step_up  # the lookahead does not act
    off = _stepper(_cfg(keel_lookahead_step_up=False), ctl)
    assert not off._la_step_up_refresh() and not ctl.pulls_step_up


def test_setup_hands_the_step_ups_to_the_pulls():
    ctl = _ctl()
    t = _stepper(_cfg(), ctl)
    t._la_setup(t.cfg, FakeOpt(), 0)
    assert t.la_source == "probes" and ctl.pulls_step_up
    off = _stepper(_cfg(), ctl)
    off._la_setup(off.cfg, object(), 0)  # an optimizer with no lookahead: the stall trigger steps up
    assert not ctl.pulls_step_up


def test_the_pull_count_and_the_stage_survive_a_resume():
    ctl = _ctl()
    t = _stepper(_chain(), ctl)
    opt = FakeOpt(["pull"])
    t.la_now = 20
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 20, "probe")
    saved = copy.deepcopy(t._la_state(opt))
    assert saved["pulls"] == 1 and saved["stage"] == 1
    assert ctl.resume_state()["stage"] == 1 and t.res_stage == 1  # (the train state saves res_stage beside it)
    r = _stepper(_chain(), _ctl())
    r._la_resume(saved, FakeOpt())
    assert r.la_pulls == 1 and r.ts_stage == 1
    r.controller.load_resume_state(ctl.resume_state())
    assert r.controller.stage == 1
    old = _stepper(_chain(), _ctl())
    old._la_resume({k: v for k, v in saved.items() if k != "pulls"}, FakeOpt())  # a state saved before the count
    assert old.la_pulls == 0


def test_a_config_round_trip_keeps_it():
    again = TrainConfig.from_dict(_cfg().to_dict())
    assert again.keel_lookahead_step_up is True and again.lookahead_steps_up()
