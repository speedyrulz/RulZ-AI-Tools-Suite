"""Keel's lookahead on the held-out photos' score and its timestep switches (keel_lookahead_holdout,
keel_lookahead_switch1 / 2 and their pull lrs).

The optimizer's progress mark (a stage after a switch is judged against its own start, not the old anchor), the
config's refusals, the capabilities table, the trainer's decisions on a stub (a late result, a pull that syncs the
copies and switches, no pull at the last step, the early-stop holds, a source that died, save and resume) and the region
sweep's fourth noise level. Everything runs on CPU with stubs: no model, no GPU."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import capabilities, regionsweep as RS  # noqa: E402
from rulztrainer.app import rules  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.likeness import LikenessController  # noqa: E402
from rulztrainer.optimizers.keel import Keel  # noqa: E402
from rulztrainer.trainer import Trainer, draw_sigmas, make_strata  # noqa: E402
from test_regionsweep import Toy, _probes  # noqa: E402


# ---------------------------------------------------------------- the optimizer: the progress mark
def _stepped(**kw):
    """A Keel with two parameters that has stepped twice (a pull needs the state a step makes)."""
    torch.manual_seed(31)
    p = torch.nn.Parameter(torch.randn(4, 4))
    q = torch.nn.Parameter(torch.randn(3))
    opt = Keel([p, q], lr=5e-4, min_lr=1e-5, max_lr=1e-3, fused=False, bands=1, consensus=0.0, lookahead=True,
               lookahead_pullback=0.5, lookahead_lr=0.7, **{"lookahead_grace": 2, **kw})
    for _ in range(2):
        opt.zero_grad()
        p.grad, q.grad = torch.randn_like(p), torch.randn_like(q)
        opt.step()
    return opt, p, q


def test_without_a_stage_the_decisions_are_the_old_ones():
    """No start_stage(): the mark is the anchor's own score, so "mark" and "progress" never come and the run of
    answers is the one tests/test_keel.py's lookahead test pins."""
    opt, p, q = _stepped()
    got = [opt.on_probe(s, 1.0) for s in (50.0, 51.0, 52.0, 51.0, 50.0, 50.5, 50.0, 49.0, 48.0, 47.0)]
    assert got == ["anchor", "rising", "accept", "hold", "hold", "rising", "pull", "hold", "hold", "pull"]
    assert opt.mark is None and not opt.mark_pending


def test_a_new_stage_is_judged_by_its_own_start_not_the_old_anchor():
    opt, p, q = _stepped()
    assert opt.on_probe(60.0, 1.0) == "anchor"
    opt.start_stage()
    assert opt.mark_pending
    assert opt.on_probe(40.0, 1.0) == "mark" and opt.mark == 40.0 and not opt.mark_pending  # sets the mark, no miss
    assert opt.on_probe(45.0, 1.0) == "progress" and opt.mark == 45.0  # far below the anchor, but climbing
    assert opt.on_probe(50.0, 1.0) == "progress" and opt.anchor_score == 60.0
    # the climb stops: the misses count from the last progress, the grace holds, then it pulls
    assert opt.on_probe(49.0, 1.0) == "hold"
    assert opt.on_probe(48.5, 1.0) == "hold"
    assert opt.on_probe(48.0, 1.0) == "pull"
    assert opt.mark is None  # after a pull the anchor's score is the reference again
    assert opt.on_probe(47.0, 1.0) == "hold"
    # a score above the anchor's band is still an accept, in a stage too
    opt.start_stage()
    assert opt.on_probe(62.0, 1.0) == "accept" and opt.anchor_score == 62.0 and not opt.mark_pending


def test_a_pull_can_take_its_own_lr_and_the_rise_band_can_be_wider():
    opt, p, q = _stepped(lookahead_grace=0)
    assert opt.on_probe(50.0, 1.0) == "anchor"
    assert opt.on_probe(49.0, 1.0, lr_to=2e-5) == "pull"
    assert float(opt.state[p]["lr"]) == pytest.approx(2e-5) and float(opt.state[q]["lr"]) == pytest.approx(2e-5)
    assert opt.on_probe(48.0, 1.0, lr_to=1e-9) == "pull"  # (below Min lr lands on Min lr, as the setting does)
    assert float(opt.state[p]["lr"]) == pytest.approx(1e-5)
    lr = float(opt.state[p]["lr"])
    assert opt.on_probe(47.0, 1.0) == "pull" and float(opt.state[p]["lr"]) == pytest.approx(max(1e-5, lr * 0.7))
    # a rise of 0.4 is "rising" with the default rise band and a miss with a wider one
    assert opt.on_probe(47.4, 1.0) == "rising"
    opt._last_score = 47.0
    assert opt.on_probe(47.4, 1.0, rise_band=1.0) == "pull"


def test_dropping_the_anchor_starts_the_scale_over_and_a_loaded_state_has_no_mark():
    opt, p, q = _stepped()
    assert opt.on_probe(50.0, 1.0) == "anchor"
    opt.start_stage()
    opt.drop_anchor()
    assert opt.anchor_score is None and "anchor" not in opt.state[p] and not opt.mark_pending and opt.mark is None
    assert opt.on_probe(10.0, 1.0) == "anchor" and opt.anchor_score == 10.0  # another scale: a fresh anchor
    opt.mark, opt.mark_pending = 5.0, True
    opt.load_state_dict(opt.state_dict())
    assert opt.mark is None and not opt.mark_pending  # the trainer puts them back from its own state (_la_resume)


# ---------------------------------------------------------------- the config
def _cfg(**kw):
    return TrainConfig(**{**dict(optimizer="keel", keel_lookahead=True, learning_rate=1e-4, steps=100,
                                 holdout_images=2), **kw})


def test_the_defaults_change_nothing_and_the_new_settings_are_not_race_keys():
    cfg = TrainConfig()
    assert (cfg.keel_lookahead_holdout, cfg.keel_lookahead_switch1, cfg.keel_lookahead_switch1_lr,
            cfg.keel_lookahead_switch2, cfg.keel_lookahead_switch2_lr) == (False, "", 0.0, "", 0.0)
    assert cfg.lookahead_switches() == [] and not cfg.lookahead_holdout_on()
    from rulztrainer import race

    new = {"keel_lookahead_holdout", "keel_lookahead_switch1", "keel_lookahead_switch1_lr", "keel_lookahead_switch2",
           "keel_lookahead_switch2_lr"}
    assert not new & race.ALLOWED


def test_the_switches_come_as_a_chain_and_act_only_with_keel_and_the_lookahead():
    cfg = _cfg(keel_lookahead_switch1="logit_normal", keel_lookahead_switch1_lr=2e-5,
               keel_lookahead_switch2="identity", timestep_sampling="style")
    cfg.validate()
    assert cfg.lookahead_switches() == [("logit_normal", 2e-5), ("identity", 0.0)]
    # not acting: ignored, never refused (a switch2 without switch1, a negative lr, an unknown sampling)
    for off in (dict(keel_lookahead=False), dict(optimizer="adamw")):
        bad = _cfg(keel_lookahead_switch2="identity", keel_lookahead_switch1_lr=-1.0,
                   keel_lookahead_holdout=True, holdout_images=0, **off)
        bad.validate()
        assert bad.lookahead_switches() == [] and not bad.lookahead_holdout_on()


@pytest.mark.parametrize("change,word", [
    (dict(keel_lookahead_switch1="nosuch"), "keel_lookahead_switch1"),
    (dict(keel_lookahead_switch1="shift"), "keel_lookahead_switch1"),
    (dict(keel_lookahead_switch1="logsnr", logsnr_std=0), "logsnr_std"),
    (dict(keel_lookahead_switch1="logsnr", logsnr_std=float("nan")), "logsnr_std"),
    (dict(keel_lookahead_switch1="style", keel_lookahead_switch1_lr=-1e-5), "keel_lookahead_switch1_lr"),
    (dict(keel_lookahead_switch1="style", keel_lookahead_switch1_lr=1.0), "keel_lookahead_switch1_lr"),
    (dict(keel_lookahead_switch2="style"), "keel_lookahead_switch2"),
    (dict(keel_lookahead_holdout=True, holdout_images=0), "holdout_images"),
    (dict(keel_lookahead_switch1="style", clean_share=0.1), "clean_share"),
    (dict(keel_lookahead_switch1="style", finetune=True), "fine-tune"),
])
def test_the_refusals_name_the_setting(change, word):
    with pytest.raises(ValueError, match=word):
        _cfg(**change).validate()


def test_a_race_refuses_both(monkeypatch):
    for change in (dict(keel_lookahead_holdout=True), dict(keel_lookahead_switch1="style")):
        cfg = _cfg(race=[{"name": "a"}, {"name": "b"}], **change)
        with pytest.raises(ValueError, match="race"):
            cfg.validate_lookahead_stages()


def test_the_families_that_cannot_are_in_the_capabilities_table_and_only_while_the_lookahead_is_on():
    for family in ("ltx2", "ltx25", "wan22_14b"):
        assert "keel_lookahead_holdout" in capabilities.rules_for(family)
    for family in ("wan22_14b", "minimax_h3_image"):
        assert {"keel_lookahead_switch1", "keel_lookahead_switch2"} <= set(capabilities.rules_for(family))
    assert "keel_lookahead_holdout" not in capabilities.rules_for("sdxl")
    assert not any(k in capabilities.rules_for("flux2_klein")
                   for k in ("keel_lookahead_holdout", "keel_lookahead_switch1"))
    # the rule holds only with the lookahead on: config.validate refuses it then, and skips it otherwise
    with pytest.raises(ValueError, match="keel_lookahead_holdout"):
        _cfg(model_arch="ltx2", keel_lookahead_holdout=True, holdout_images=0).validate()
    with pytest.raises(ValueError, match="keel_lookahead_switch1"):
        _cfg(model_arch="minimax_h3_image", keel_lookahead_switch1="style").validate()
    _cfg(model_arch="ltx2", keel_lookahead_holdout=True, keel_lookahead=False, holdout_images=0).validate()
    _cfg(model_arch="ltx2", keel_lookahead_holdout=True, optimizer="adamw", holdout_images=0).validate()
    _cfg(model_arch="sdxl", keel_lookahead_holdout=True, keel_lookahead_switch1="style").validate()


# ---------------------------------------------------------------- the page's visibility rules
def test_the_timestep_settings_show_for_a_switch_target_too():
    base = {"timestep_sampling": "logit_normal", "optimizer": "keel", "keel_lookahead": True,
            "keel_lookahead_switch1": "", "keel_lookahead_switch2": ""}
    assert rules.ts_params_shown(base) == {"logsnr_mean": False, "logsnr_std": False, "content_power": False,
                                           "sigmoid_scale": False, "logit_mean": True, "logit_std": True}
    both = {**base, "timestep_sampling": "style", "keel_lookahead_switch1": "sigmoid",
            "keel_lookahead_switch2": "logsnr"}
    assert rules.ts_params_shown(both) == {"logsnr_mean": True, "logsnr_std": True, "content_power": True,
                                           "sigmoid_scale": True, "logit_mean": False, "logit_std": False}
    # a switch that does not act (lookahead off, or another optimizer) shows nothing extra
    for off in ({"keel_lookahead": False}, {"optimizer": "adamw"}):
        shown = rules.ts_params_shown({**both, **off})
        assert shown["sigmoid_scale"] is False and shown["content_power"] is True and shown["logsnr_mean"] is False
    for key in ("keel_lookahead_holdout", "keel_lookahead_switch1", "keel_lookahead_switch1_lr",
                "keel_lookahead_switch2", "keel_lookahead_switch2_lr"):
        assert rules.visible(key, {"optimizer": "keel"}) and not rules.visible(key, {"optimizer": "adamw"})


# ---------------------------------------------------------------- the trainer on a stub
class FakeOpt:
    """What the trainer asks of the optimizer: on_probe (scripted answers), start_stage, drop_anchor, mark."""

    def __init__(self, answers=()):
        self.answers, self.calls, self.stages, self.drops = list(answers), [], 0, 0
        self.mark, self.mark_pending = None, False

    def on_probe(self, score, band, ema=None, weights=None, **kw):
        self.calls.append((score, band, kw))
        return self.answers.pop(0) if self.answers else "hold"

    def start_stage(self):
        self.stages += 1

    def drop_anchor(self):
        self.drops += 1


class Status(dict):
    pass


def _trainer(cfg, source="probes", sweep=None, controller=None):
    t = Trainer.__new__(Trainer)
    t.cfg, t.race = cfg, None
    t.ts_stage, t.ts_draw_cfg, t.ts_cfgs, t.ts_starts, t.ts_strata = 0, None, {}, [0], make_strata(cfg)
    t.la_source, t.la_queue, t.la_now, t.la_last_switch, t.la_closed = source, [], 0, -1, False
    t.status, t.dp, t.ema, t.injected = Status(), None, None, {}
    t.controller, t.sweep, t.holdout_stop = controller, sweep, False
    return t


def _chain(**kw):
    return _cfg(keel_lookahead_switch1="logit_normal", keel_lookahead_switch1_lr=2e-5,
                keel_lookahead_switch2="identity", timestep_sampling="style", timestep_buckets=4, **kw)


def test_a_pull_switches_the_draws_the_deck_and_the_optimizers_stage():
    t = _trainer(_chain())
    opt = FakeOpt(["hold", "pull", "pull", "pull"])
    gen = lambda: torch.Generator().manual_seed(5)  # noqa: E731
    old_deck = t.ts_strata
    style = [draw_sigmas(t.ts_draw_cfg or t.cfg, 4, gen(), 0.0, 16, None, None, t.ts_strata)[0] for _ in range(1)][0]
    t.la_now = 10
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 9, "probe")  # a hold: nothing changes
    assert t.ts_stage == 0 and opt.stages == 0 and opt.calls[0][2] == {"lr_to": 2e-5}  # the 1st switch's lr is passed
    t.la_now = 20
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 19, "probe")  # the 1st pull
    assert (t.ts_stage, opt.stages, t.la_last_switch, t.ts_starts) == (1, 1, 20, [0, 20])
    assert t.ts_draw_cfg.timestep_sampling == "logit_normal" and t.cfg.timestep_sampling == "style"  # cfg untouched
    assert t.ts_strata is not old_deck  # the deck is made again for the new curve
    logit = draw_sigmas(t.ts_draw_cfg or t.cfg, 4, gen(), 0.0, 16, None, None, t.ts_strata)[0]
    assert not torch.allclose(style, logit)  # the drawn sigmas really changed
    assert t.status["timestep_stage"]["sampling"] == "logit_normal" and t.status["timestep_stage"]["stage"] == 2
    t.la_now = 30
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 29, "probe")  # the 2nd pull: no lr set for it
    assert t.ts_stage == 2 and opt.calls[-1][2] == {} and t.ts_draw_cfg.timestep_sampling == "identity"
    t.la_now = 40
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 39, "probe")  # a pull after the last switch: as ever
    assert t.ts_stage == 2 and opt.stages == 2 and t.ts_starts == [0, 20, 30]


def test_a_result_scored_before_the_switch_is_not_used_and_a_pull_syncs_the_copies():
    t = _trainer(_chain())
    t.dp = SimpleNamespace(syncs=0, sync_weights=lambda: setattr(t.dp, "syncs", t.dp.syncs + 1))
    opt = FakeOpt(["pull", "pull"])
    t.la_now = 20
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 20, "held-out sweep")
    assert t.dp.syncs == 1 and t.ts_stage == 1
    n = len(opt.calls)
    t._la_decide(opt, 40.0, 1.0, 0.0, None, True, None, 15, "held-out sweep")  # an async result from before
    t._la_decide(opt, 40.0, 1.0, 0.0, None, True, None, 20, "probe")  # at the switch's own step: before it too
    assert len(opt.calls) == n and t.ts_stage == 1
    t._la_decide(opt, 40.0, 1.0, 0.0, None, True, None, 21, "probe")  # after it: used
    assert len(opt.calls) == n + 1 and t.ts_stage == 2
    # without switches nothing is skipped (the old behaviour)
    plain = _trainer(_cfg())
    plain.la_last_switch = 100
    opt2 = FakeOpt(["hold"])
    plain._la_decide(opt2, 40.0, 1.0, 0.0, None, True, None, 5, "probe")
    assert len(opt2.calls) == 1


def test_the_held_out_sweeps_decide_and_the_probes_stay_out_of_it():
    sweep = SimpleNamespace(failed=False, probes=[{"held": True}], since_best=3, sigmas=RS.LOOKAHEAD_SIGMAS,
                            hold_stop=False)
    cfg = _chain(keel_lookahead_holdout=True)
    t = _trainer(cfg, "holdout", sweep)
    opt = FakeOpt(["accept", "pull"])
    t.controller = None
    t._keel_probe(opt)  # a probe: with the held-out source it does nothing here
    assert opt.calls == []
    first = {"first": True}
    held = lambda v: {"held": {"subject": v}}  # noqa: E731
    t.la_queue = [(0, first, None), (10, held(0.5), None), (20, held(0.4), None)]
    t.la_now = 21
    t._la_tick(21, opt)
    assert opt.drops == 1  # the first sweep started a scale
    assert [c[0] for c in opt.calls] == [50.0, 40.0] and opt.calls[0][1] == pytest.approx(100.0 * RS.STALL)
    assert t.ts_stage == 1  # the pull of the second one switched
    # no decision at the last step, nor while the run is stopping
    t.la_queue = [(30, held(0.3), None)]
    t._la_tick(cfg.steps, opt)
    t.la_queue = [(31, held(0.3), None)]
    t.holdout_stop = True
    t._la_tick(31, opt)
    assert len(opt.calls) == 2


def test_the_early_stops_wait_for_the_last_type_and_count_from_zero():
    ctl = LikenessController.__new__(LikenessController)
    ctl.hold_stops, ctl.since_improve, ctl.stage_since_improve = False, 7, 6
    sweep = SimpleNamespace(failed=False, probes=[{"held": True}], since_best=5, hold_stop=False,
                            sigmas=RS.LOOKAHEAD_SIGMAS)
    sweep.restart_patience = lambda: setattr(sweep, "since_best", 0)
    t = _trainer(_chain(keel_lookahead_holdout=True), "holdout", sweep, ctl)
    t._la_hold_refresh()
    assert ctl.hold_stops and sweep.hold_stop  # two switches to come
    opt = FakeOpt(["pull", "pull"])
    t.la_now = 10
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 10, "probe")
    assert ctl.hold_stops and sweep.hold_stop and ctl.since_improve == 7  # one more to come
    t.la_now = 20
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 20, "probe")
    assert not ctl.hold_stops and not sweep.hold_stop  # the last type: stops count again, from now
    assert (ctl.since_improve, ctl.stage_since_improve, sweep.since_best) == (0, 0, 0)
    assert ctl.count_after == sweep.count_after == 20  # a result from before the switch is no count


def test_a_late_probe_from_before_the_last_switch_is_no_count_toward_the_stop():
    for step_up in (False, True):
        kw = dict(resolutions=[0.25, 0.5], resolution_step_up=True, step_up_stop_patience=1) if step_up else {}
        ctl = LikenessController(_cfg(likeness_patience=1, likeness_normalize=False, probe_ema=0.0, **kw))
        if step_up:
            ctl.stage = ctl.n_stages - 1
        ctl.update(50, 60.0, None, None, None)
        ctl.count_after = 100  # the last switch
        _, acts = ctl.update(90, 50.0, None, None, None)  # in late, from before it
        assert not acts.get("stop") and not ctl.stopped and ctl.since_improve == ctl.stage_since_improve == 0
        _, acts = ctl.update(110, 50.0, None, None, None)
        assert acts.get("stop") and ctl.stopped


def test_a_late_probe_still_counts_toward_the_next_resolution():
    ctl = LikenessController(_cfg(likeness_normalize=False, probe_ema=0.0, resolutions=[0.25, 0.5],
                                  resolution_step_up=True, step_up_patience=1))
    ctl.update(50, 60.0, None, None, None)
    ctl.count_after = 100
    _, acts = ctl.update(100, 50.0, None, None, None)
    assert acts.get("step_up") == 1 and not ctl.stopped


def test_a_late_sweep_is_no_count_and_the_new_count_survives_a_resume(tmp_path):
    parts = np.zeros((4, 4), np.uint8)
    probes = [{"key": "a", "parts": parts, "held": True, "load": None}]
    sweep = RS.RegionSweep(tmp_path, probes, 10, patience=1)
    n = len(RS.COLUMNS)
    read = lambda loss: {"a": [[[loss] * n, [1000] * n]] * len(sweep.sigmas)}  # noqa: E731
    sweep.record(0, 0.0, ["a"], read(1.0), 0.0)
    sweep.record(10, 1.0, ["a"], read(0.5), 0.0)
    sweep.hold_stop = True
    assert not sweep.record(20, 2.0, ["a"], read(0.5), 0.0)["stop"] and sweep.since_best == 1
    sweep.restart_patience()  # the last switch, at step 35
    sweep.hold_stop, sweep.count_after = False, 35
    again = RS.RegionSweep(tmp_path, probes, 10, patience=1, resume=True)
    assert again.since_best == 0 and len(again.history) == 3  # what a resume reads
    assert not sweep.record(30, 3.0, ["a"], read(0.5), 0.0)["stop"] and sweep.since_best == 0  # in late
    assert sweep.record(40, 4.0, ["a"], read(0.5), 0.0)["stop"]


def test_a_reward_stages_probes_do_not_keep_the_stops_waiting():
    ctl = SimpleNamespace(hold_stops=True)
    t = _trainer(_chain(probe_every=0), "probes", None, ctl)
    t._la_hold_refresh()
    assert not t._la_alive() and not ctl.hold_stops


def test_a_held_out_source_that_died_hands_over_to_the_probes_or_switches_off():
    sweep = SimpleNamespace(failed=True, probes=[{"held": True}], since_best=0, hold_stop=True, sigmas=RS.SIGMAS)
    ctl = SimpleNamespace(hold_stops=True)
    t = _trainer(_chain(keel_lookahead_holdout=True, probe_every=50), "holdout", sweep, ctl)
    opt = FakeOpt()
    t._la_tick(5, opt)
    assert t.la_source == "probes" and opt.drops == 1  # the anchor was on another scale
    t2 = _trainer(_chain(keel_lookahead_holdout=True), "holdout", sweep, None)
    t2._la_tick(5, opt)
    assert t2.la_source == "none" and not sweep.hold_stop  # nothing to follow: the stops are free again


def test_the_stage_is_saved_and_comes_back_on_resume():
    t = _trainer(_chain(keel_lookahead_holdout=True), "holdout", SimpleNamespace(
        failed=False, probes=[{"held": True}], since_best=0, hold_stop=False, sigmas=RS.LOOKAHEAD_SIGMAS))
    opt = FakeOpt(["pull"])
    t.la_now = 12
    t._la_decide(opt, 50.0, 1.0, 0.0, None, True, None, 12, "held-out sweep")
    opt.mark, opt.mark_pending = 33.0, False
    saved = t._la_state(opt)
    assert saved["stage"] == 1 and saved["starts"] == [0, 12] and saved["source"] == "holdout" and saved["mark"] == 33.0
    r = _trainer(_chain(keel_lookahead_holdout=True), "holdout")
    opt2 = FakeOpt()
    r._la_resume(copy.deepcopy(saved), opt2)
    assert r.ts_stage == 1 and r.ts_draw_cfg.timestep_sampling == "logit_normal" and r.ts_starts == [0, 12]
    assert opt2.mark == 33.0 and opt2.drops == 0 and r.ts_strata is not None  # the deck was made for the stage
    # a stage saved for more switches than this run has is cut back; a state of another source drops the anchor
    short = _trainer(_cfg(keel_lookahead_switch1="identity", keel_lookahead_holdout=True), "holdout")
    short._la_resume({**saved, "stage": 2, "starts": [0, 12, 30]}, FakeOpt())
    assert short.ts_stage == 1
    other = _trainer(_chain(keel_lookahead_holdout=True), "holdout")
    opt3 = FakeOpt()
    other._la_resume({**saved, "source": "probes"}, opt3)
    assert opt3.drops == 1 and opt3.mark is None
    # a state saved before this feature: stage 0, the anchor kept when the source is the old one (the probes)
    plain = _trainer(_chain())
    opt4 = FakeOpt()
    plain._la_resume(None, opt4)
    assert plain.ts_stage == 0 and opt4.drops == 0
    assert _trainer(TrainConfig())._la_state(opt4) is None  # nothing acts: nothing saved


def test_the_run_report_names_the_chain():
    from rulztrainer import runreport

    cfg = _chain().to_dict()
    run = SimpleNamespace(cfg=cfg, status={"timestep_stage": {"stage": 2, "count": 3, "starts": [0, 120]}})
    assert runreport.noise_chain(run) == "style -> logit_normal (from step 120) -> identity (never reached)"
    done = SimpleNamespace(cfg=cfg, status={"timestep_stage": {"stage": 3, "count": 3, "starts": [0, 120, 300]}})
    assert runreport.noise_chain(done) == "style -> logit_normal (from step 120) -> identity (from step 300)"
    assert runreport.noise_chain(SimpleNamespace(cfg=TrainConfig().to_dict(), status={})) == ""


# ---------------------------------------------------------------- the region sweep's fourth level
def test_the_sweep_reads_the_fourth_level_last_and_keeps_its_levels_in_its_state(tmp_path):
    assert RS.LOOKAHEAD_SIGMAS[:3] == RS.SIGMAS and len(RS.LOOKAHEAD_SIGMAS) == 4
    model = Toy()
    three = RS.RegionSweep(tmp_path, _probes(1, 1), every=10)
    four = RS.RegionSweep(tmp_path / "four", _probes(1, 1), every=10, sigmas=RS.LOOKAHEAD_SIGMAS)
    (tmp_path / "four").mkdir()
    assert three.sigmas == RS.SIGMAS and four.sigmas == RS.LOOKAHEAD_SIGMAS
    three.run(0, 0.0, model, "cpu")
    calls = model.calls
    four.run(0, 0.0, model, "cpu")
    assert model.calls == calls + 1  # one batched forward either way
    import json

    assert json.loads((tmp_path / "region_sweep.json").read_text(encoding="utf-8"))["sigmas"] == list(RS.SIGMAS)
    assert json.loads((tmp_path / "four" / "region_sweep.json").read_text(encoding="utf-8"))["sigmas"] == list(
        RS.LOOKAHEAD_SIGMAS)
    # a resume reads the state back only at the same levels (else it counts as a late first sweep: start again)
    def late(folder, **kw):
        return RS.RegionSweep(folder, _probes(1, 1), every=10, resume=True, **kw).late

    assert late(tmp_path) is False and late(tmp_path, sigmas=RS.LOOKAHEAD_SIGMAS) is True
    assert late(tmp_path / "four", sigmas=RS.LOOKAHEAD_SIGMAS) is False and late(tmp_path / "four") is True


def test_the_picture_cache_is_keyed_by_the_levels():
    pr = {"key": "x.png", "held": False}
    assert RS._cache_identity(pr, RS.SIGMAS) != RS._cache_identity(pr, RS.LOOKAHEAD_SIGMAS)
