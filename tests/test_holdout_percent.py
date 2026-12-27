"""holdout_percent: hold out a share of the photos (at least 10, at most a fifth) instead of a fixed number. And which
photos a resumed run holds out: the ones its training state names."""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

from rulztrainer import regionsweep
from rulztrainer.config import TrainConfig
from rulztrainer.trainer import Trainer


@pytest.mark.parametrize("percent, photos, want", [
    (12, 140, 17),   # round(16.8)
    (5, 140, 10),    # under 10: raised to 10
    (20, 140, 28),   # exactly a fifth
    (20, 60, 12),
    (5, 30, 6),      # sets under 50 hold out a fifth, fewer than 10
    (10, 10, 2),
    (0, 140, 0),
])
def test_holdout_count_from_a_percentage(percent, photos, want):
    assert TrainConfig(holdout_percent=percent).holdout_count(photos) == want


def test_a_fixed_number_is_unchanged():
    cfg = TrainConfig(holdout_images=3)
    assert cfg.holdout_count(140) == 3 and cfg.holds_out() and cfg.wants_region_sweep()
    assert not TrainConfig().holds_out() and TrainConfig().holdout_count(140) == 0


def test_percent_turns_the_holdout_features_on():
    cfg = TrainConfig(holdout_percent=10, holdout_track_best=True, holdout_patience=2)
    assert cfg.holds_out() and cfg.wants_region_sweep()
    cfg.validate()


@pytest.mark.parametrize("kw, text", [
    (dict(holdout_percent=-1), "holdout_percent"),
    (dict(holdout_percent=21), "holdout_percent"),
    (dict(holdout_percent=10, holdout_images=3), "set one of them"),
    (dict(holdout_track_best=True), "holdout_percent"),
    (dict(region_sweep_pictures=-1), "holdout_percent"),
])
def test_validation(kw, text):
    with pytest.raises(ValueError, match=text):
        TrainConfig(**kw).validate()


def _items(n):
    return [SimpleNamespace(image=f"p{i:03d}.png", category="image", tracked=True) for i in range(n)]


def test_split_holdout_by_percentage(monkeypatch):
    monkeypatch.setattr(regionsweep, "whole_photo", lambda it: True)
    t = Trainer.__new__(Trainer)
    t.region_watch_off = ""
    items = _items(140)
    train = t._split_holdout(TrainConfig(holdout_percent=12), items)
    assert len(t.holdout_items) == 17 and len(train) == 123
    t2 = Trainer.__new__(Trainer)
    t2.region_watch_off = ""
    assert len(t2._split_holdout(TrainConfig(holdout_images=4), items)) == 136 and len(t2.holdout_items) == 4
    t3 = Trainer.__new__(Trainer)
    t3.region_watch_off = ""
    with pytest.raises(ValueError, match="at least"):
        t3._split_holdout(TrainConfig(holdout_percent=10), _items(8))


def test_a_too_small_set_names_the_setting_in_use():
    with pytest.raises(ValueError, match="^holdout_images needs"):
        regionsweep.check_holdout(8, 2)
    with pytest.raises(ValueError, match="^holdout_percent needs"):
        regionsweep.check_holdout(8, 2, "holdout_percent")
    t = Trainer.__new__(Trainer)
    t.region_watch_off = ""
    with pytest.raises(ValueError, match="holdout_percent needs a set of at least 10"):
        t._split_holdout(TrainConfig(holdout_percent=10), _items(8))
    with pytest.raises(ValueError, match="holdout_images needs a set of at least 10"):
        t._split_holdout(TrainConfig(holdout_images=2), _items(8))


def test_the_guided_extra_is_on_for_a_number_or_a_percentage():
    from rulztrainer.app import guide

    ex = next(e for e in guide.EXPERIMENTS if e["key"] == "holdout_images")
    for images, percent, want in ((0, 0, False), (3, 0, True), (0, 10, True)):
        wz = SimpleNamespace(w={"holdout_images": SimpleNamespace(value=images),
                                "holdout_percent": SimpleNamespace(value=percent), "x": None})
        assert guide.Guide.experiment_on(wz, ex) is want
    assert ex["also_off"] == {"holdout_percent": 0.0}


# ---------------------------------------------------------------- a resumed run


def _photos(folder, names):
    return [SimpleNamespace(image=f"{folder}/{n}.png", dataset=folder, category="image", tracked=True) for n in names]


def _named(files):
    return sorted(str(f).replace("\\", "/").rsplit("/", 1)[-1][:-4] for f in files)


@pytest.fixture
def resume(monkeypatch, caplog, tmp_path):
    """resume(items, cfg, state) -> (the held-out photos, how many items train, the warnings): _split_holdout of a run
    that resumes from `state` (None: a fresh run)."""
    monkeypatch.setattr(regionsweep, "whole_photo", lambda it: True)

    def go(items, cfg, state=None):
        t = Trainer.__new__(Trainer)
        t.region_watch_off = ""
        if state is not None:
            cfg.resume_state = str(tmp_path / "state_000100")
            t._resume_state_cache = (cfg.resume_state, state)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="rulztrainer"):
            train = t._split_holdout(cfg, items)
        return t.holdout_items, len(train), [r.getMessage() for r in caplog.records]

    return go


def _state(held, **kw):
    """What save_state keeps of it, as plain lists."""
    return {"config": TrainConfig(**kw).to_dict(), "holdout": [list(regionsweep.photo_name(it)) for it in held]}


ALL = [f"{i:02d}" for i in range(50)]


def test_a_resumed_run_holds_out_the_photos_its_state_names(resume):
    """The pick goes by a photo's place in the sorted list: one photo more or fewer moved it."""
    without = [n for n in ALL if n != "30"]
    held, _, _ = resume(_photos("/set", without), TrainConfig(holdout_images=5))
    assert _named(it.image for it in held) == ["04", "14", "24", "35", "45"]
    state = _state(held, holdout_images=5)
    now, train, said = resume(_photos("/set", ALL), TrainConfig(holdout_images=5), state)
    assert _named(it.image for it in now) == ["04", "14", "24", "35", "45"] and train == 45 and not said
    now, _, said = resume(_photos("/set", without[3:]), TrainConfig(holdout_images=5), state)
    assert _named(it.image for it in now) == ["04", "14", "24", "35", "45"] and not said


def test_a_share_of_the_photos_stays_the_saved_ones_when_its_number_moves(resume):
    held, _, _ = resume(_photos("/set", ALL[:49]), TrainConfig(holdout_percent=20))
    assert len(held) == 9
    now, _, said = resume(_photos("/set", ALL), TrainConfig(holdout_percent=20), _state(held, holdout_percent=20))
    assert now and _named(it.image for it in now) == _named(it.image for it in held) and not said  # (a fresh pick: 10)
    kept = _named(it.image for it in held)
    small = _photos("/set", sorted(kept + [n for n in ALL if n not in kept][:31]))
    # at most a fifth, as at a fresh start: 8 of 40, all of them saved ones
    now, _, said = resume(small, TrainConfig(holdout_percent=20), _state(held, holdout_percent=20))
    assert len(now) == 8 and set(_named(it.image for it in now)) < set(kept)
    assert len(said) == 1 and "in training from here on" in said[0] and "has trained on them" not in said[0]


def test_nothing_takes_the_place_of_a_held_out_photo_that_is_gone(resume):
    state = _state(_photos("/set", ["04", "14"]), holdout_images=2)
    now, _, said = resume(_photos("/set", [n for n in ALL if n != "04"]), TrainConfig(holdout_images=2), state)
    assert _named(it.image for it in now) == ["14"]
    assert len(said) == 1 and "04.png not among this run's photos any more" in said[0] and "has trained" not in said[0]


def test_another_number_of_held_out_photos_counts_and_is_said(resume):
    state = _state(_photos("/set", ["04", "14", "24"]), holdout_images=3)
    now, _, said = resume(_photos("/set", ALL), TrainConfig(holdout_images=1), state)
    assert _named(it.image for it in now) == ["14"] and "04.png, 24.png held out until now" in said[0]
    now, _, said = resume(_photos("/set", ALL), TrainConfig(holdout_images=5), state)
    names = _named(it.image for it in now)
    assert len(names) == 5 and {"04", "14", "24"} < set(names)
    added = ", ".join(f"{n}.png" for n in names if n not in ("04", "14", "24"))
    assert len(said) == 1 and f"{added} not held out then, so the LoRA has trained on them" in said[0]
    none = {"config": TrainConfig().to_dict(), "holdout": []}  # the run before held out nothing
    now, _, said = resume(_photos("/set", ALL), TrainConfig(holdout_images=2), none)
    assert _named(it.image for it in now) == ["12", "37"] and "12.png, 37.png not held out then" in said[0]


def test_a_dataset_that_moved_keeps_its_held_out_photos(resume):
    """Two datasets with the same file names, trained on another machine."""
    state = {"config": TrainConfig(holdout_images=2).to_dict(),
             "holdout": [["C:\\data\\anna", "03.png"], ["C:\\data\\ben", "07.png"]]}
    here = _photos("/workspace/anna", ALL[:20]) + _photos("/workspace/ben", ALL[:20])
    now, _, said = resume(here, TrainConfig(holdout_images=2), state)
    assert sorted(it.image for it in now) == ["/workspace/anna/03.png", "/workspace/ben/07.png"] and not said
    # ben is gone, and what is left has a photo of the same name as the one held out there: that one was trained on
    now, _, said = resume(_photos("/data/anna", ALL[:20]), TrainConfig(holdout_images=2), state)
    assert _named(it.image for it in now) == ["03"] and len(said) == 1 and "07.png not among this run's photos" in said[0]
    # a renamed folder: picked afresh, which holds out the same photos while the set is the same
    state = _state(_photos("/set", ["05", "15"]), holdout_images=2)
    now, _, said = resume(_photos("/renamed", ALL[:20]), TrainConfig(holdout_images=2), state)
    assert _named(it.image for it in now) == ["05", "15"] and not said
    now, _, said = resume(_photos("/renamed", ALL[:19]), TrainConfig(holdout_images=2), state)
    assert _named(it.image for it in now) == ["04", "14"] and len(said) == 1
    assert "04.png, 14.png not held out then" in said[0] and "05.png, 15.png not among this run's photos" in said[0]
    now, _, said = resume(_photos("/set", [f"x{n}" for n in ALL[:20]]), TrainConfig(holdout_images=2), state)
    assert len(now) == 2 and len(said) == 1  # other pictures altogether: a fresh pick, and it says so


def test_a_state_without_the_names_picks_as_before_and_says_when_the_last_sweep_held_out_others(resume, tmp_path):
    cfg = TrainConfig(holdout_images=5)
    old = {"config": cfg.to_dict()}
    now, _, said = resume(_photos("/set", ALL), cfg, old)  # no sweep either
    assert _named(it.image for it in now) == ["05", "15", "25", "35", "45"] and not said

    def swept(names):
        (tmp_path / "region_sweep.json").write_text(json.dumps({"held": [f"D:\\set\\{n}.png" for n in names]}),
                                                    encoding="utf-8")

    swept(["05", "15", "25", "45"])  # the same ones (the fifth had no parts map, so no sweep read it)
    assert resume(_photos("/set", ALL), cfg, old)[2] == []
    swept(["04", "15", "25", "35", "45"])
    now, _, said = resume(_photos("/set", ALL), cfg, old)
    assert _named(it.image for it in now) == ["05", "15", "25", "35", "45"]
    assert len(said) == 1 and "its last sweep held out 04.png" in said[0] and "this run 05.png" in said[0]


def test_photo_names_have_no_backslashes_and_survive_a_file_outside_its_folder(tmp_path):
    inside = SimpleNamespace(image=tmp_path / "set" / "sub" / "a.png", dataset=str(tmp_path / "set"))
    assert regionsweep.photo_name(inside) == (str(tmp_path / "set"), "sub/a.png")
    other = SimpleNamespace(image=tmp_path / "b.png", dataset=str(tmp_path / "set"))
    assert regionsweep.photo_name(other) == (str(tmp_path / "set"), (tmp_path / "b.png").as_posix())
