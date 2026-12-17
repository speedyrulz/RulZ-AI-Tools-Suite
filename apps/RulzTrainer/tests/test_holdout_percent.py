"""holdout_percent: hold out a share of the photos (at least 10, at most a fifth) instead of a fixed number."""
from __future__ import annotations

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
