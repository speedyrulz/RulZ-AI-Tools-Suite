"""The audit of 2027-01-02, what crossed the groups: the region watch of a run resumed from an older step, the classic
Monitor's after-queue choice when it cannot be saved, and the path a caption search builds per picture."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_regionsteer import STEER, _run, _watch  # noqa: E402

from rulztrainer import regionwatch as RW  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

RULES = dict(ahead=0.0, boost=1.5, prior=0.5)


def _numbers(watch) -> dict:
    return {"epoch": watch.epoch, "history": watch.history, "class_gain": watch.class_gain,
            "prior_weight": watch.prior_weight, "steering": watch.steering,
            "pictures": {k: vars(st) for k, st in watch.stats.items()}}


def _ahead(i, e):
    """The background runs further ahead of the subject every epoch, so the weights go on falling."""
    return dict(face=0.6, hair=0.9, skin=0.6, background=max(0.1, 0.7 - 0.05 * e))


def _trained(tmp_path, epochs=12):
    """A steered run that wrote its state every epoch, with a copy of its numbers at each epoch's step."""
    watch, items, rng, state = _watch(tmp_path, **RULES)
    then = {}
    for _ in range(epochs):
        _run(watch, items, 1, _ahead, rng, state)
        if watch.history:
            then[watch.history[-1]["step"]] = copy.deepcopy((_numbers(watch), watch.learned_ema))
    assert watch.steering and watch.class_gain and watch.prior_weight > 0
    return watch, items, then


def test_a_resume_from_an_older_step_forgets_the_epochs_after_it(tmp_path):
    watch, items, then = _trained(tmp_path)
    steps = sorted(then)
    for step in (steps[1], steps[3], steps[-1]):
        again = RW.RegionWatch(items, tmp_path, resume=True, steer={**STEER, **RULES}, resume_step=step + 1)
        numbers, ema = then[step]
        assert _numbers(again) == numbers and not again.late
        assert again.learned_ema == pytest.approx(ema, abs=1e-3)
    assert then[steps[1]][0]["pictures"] != then[steps[-1]][0]["pictures"]


def test_an_epoch_too_old_to_be_kept_starts_the_pictures_weights_again(tmp_path, monkeypatch):
    monkeypatch.setattr(RW, "PAST", 2)
    watch, items, then = _trained(tmp_path)
    step = sorted(then)[3]
    again = RW.RegionWatch(items, tmp_path, resume=True, steer={**STEER, **RULES}, resume_step=step)
    assert again.class_gain == then[step][0]["class_gain"] and again.epoch == then[step][0]["epoch"]
    assert not any(st.gain or st.contrast_log for st in again.stats.values())
    assert all(st.start_n for st in again.stats.values())  # (each picture's own start is from before that step)


def test_a_watch_whose_every_epoch_is_later_starts_again(tmp_path):
    _watch_, items, then = _trained(tmp_path)
    again = RW.RegionWatch(items, tmp_path, resume=True, steer=STEER, resume_step=min(then) - 1)
    assert again.late and not again.frozen and not again.history and not again.steering
    assert not again.class_gain and not again.learned_ema and again.prior_weight == 0 and again.epoch == 0
    assert not any(vars(st)["seen"] for st in again.stats.values())
    assert not any(c.points() for c in again.loss_curves.values())


def test_the_trainer_tells_the_region_watch_which_step_it_resumes(tmp_path):
    _watch_, items, then = _trained(tmp_path)
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg = TrainConfig(region_watch=True, resume_state="s")
    tr.job_dir, tr.race_rows, tr.region_watch_off = tmp_path, None, ""
    step = sorted(then)[2]
    assert tr._make_region_watch(items, step).history[-1]["step"] == step


# ---------------------------------------------------------------- webui.py


def test_a_picture_without_a_json_caption_model_builds_one_path(tmp_path, monkeypatch):
    import webui

    made = []

    class Counted(type(tmp_path)):
        def with_suffix(self, suffix):
            made.append(suffix)
            return super().with_suffix(suffix)

    photo = tmp_path / "a.png"
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(webui, "Path", Counted)
    assert webui.caption_target(photo, False) == (tmp_path / "a.txt", False) and made == [".txt"]
    assert webui.caption_target(photo, True) == (tmp_path / "a.json", True)
    (tmp_path / "a.json").unlink()
    assert webui.caption_target(photo, True) == (tmp_path / "a.txt", False)


def test_an_after_queue_choice_that_cannot_be_saved_changes_nothing(monkeypatch):
    import webui

    after = webui.rulz_power.AfterQueue()
    after.configure("nothing")
    monkeypatch.setattr(webui, "AFTER_QUEUE", after)

    def save(path, value):
        raise PermissionError(13, "read-only")

    monkeypatch.setattr(webui.rulz_power, "save", save)
    with pytest.raises(OSError):
        webui.after_queue_choose("shutdown", "")
    assert after.action == "nothing"
    saved = []
    monkeypatch.setattr(webui.rulz_power, "save", lambda path, value: saved.append(value))
    webui.after_queue_choose("command", "echo done")
    assert saved == [{"action": "command", "command": "echo done"}]
    assert (after.action, after.command) == ("command", "echo done")
