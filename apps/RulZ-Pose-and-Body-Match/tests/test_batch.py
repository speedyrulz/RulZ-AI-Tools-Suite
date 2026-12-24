"""Batch matching without a window (posematch.batch): one input's matches are those of a normal
search, grouping, the statuses, and an image the engine or the worker fails on."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from posematch import batch
from posematch.batch import BatchRow, BatchSettings, analyse_row, match_input, match_row
from posematch.contract import JOINT_INDEX, Person, ScoreWeights
from posematch.engine.errors import EngineAnalyseError, NotEnoughVramError, WorkerCrashed, WorkerStopped
from posematch.engine.fake import FakeEngine, fake_person, make_fake_image
from posematch.engine.runner import FileAnalysis, InProcessRunner
from posematch.imageio import ImageReadError
from posematch.library import add_sources, group_similar, index_library, load_reference_set, rank_references
from posematch.library.view import ViewFilters, visible_entries
from posematch.query_options import QueryOptions, adjust_query

REFS = (
    ("front.png", 0, {}), ("p30.png", 30, {}), ("p30_arm.png", 30, {"raised_arm": True}),
    ("p30_right.png", 30, {"raised_right_arm": True}), ("p90.png", 90, {}), ("m60.png", -60, {}),
    ("waist.png", 30, {"hide_legs": True}), ("two.png", -30, {"second_person": True}),
)

SETTINGS = {
    "defaults": BatchSettings(top_n=4),
    "one": BatchSettings(top_n=1),
    "no mirror": BatchSettings(allow_mirror=False),
    "weights": BatchSettings(weights=ScoreWeights(pose=1.0, facing=3.0), top_n=5),
    "everyone": BatchSettings(everyone=True, top_n=20),
    "wanted facing": BatchSettings(query=QueryOptions(facing="profile_right")),
    "no legs": BatchSettings(query=QueryOptions(ignored=frozenset({"legs"})), top_n=5),
    "minimum score": BatchSettings(filters=ViewFilters(min_score=90.0), top_n=10),
    "show only": BatchSettings(filters=ViewFilters(facings=frozenset({"three_quarter"}), legs_in_frame=True)),
}


class TwoPoses(FakeEngine):
    """The fake engine, but the second person of a picture is turned another way than the first, so
    that ranking everyone differs from ranking the main people."""

    def analyse(self, image_rgb, boxes=None):
        people = super().analyse(image_rgb, boxes)
        if len(people) > 1:
            people[1] = fake_person(30, raised_arm=True, scale=0.5, center_x=0.8, det_score=0.8)
        return people


def library(tmp_path: Path, refs=REFS):
    folder, data = tmp_path / "refs", tmp_path / "data"
    for name, yaw, options in refs:
        make_fake_image(folder / name, yaw, **options)
    add_sources(data, "L", [folder])
    index_library(data, "L", runner=InProcessRunner(TwoPoses(), "cpu"))
    return load_reference_set(data, "L", "fake-v1", True)


def key(entry):
    return (Path(entry.path).name, entry.person, round(entry.total, 6), entry.mirrored)


def normal_search(refset, person, settings: BatchSettings):
    """What a search shows: the calls the window and its result list make."""
    result = rank_references(
        refset, adjust_query(person, settings.query), weights=settings.weights,
        allow_mirror=settings.allow_mirror, everyone=settings.everyone,
    )
    return visible_entries(result.people, settings.filters, settings.top_n)


@pytest.mark.parametrize("name", list(SETTINGS))
def test_one_input_gives_what_a_search_gives(tmp_path, name):
    refset = library(tmp_path)
    person = fake_person(30, raised_arm=True)
    settings = SETTINGS[name]
    found = match_input(refset, person, settings)
    assert [key(e) for e in found] == [key(e) for e in normal_search(refset, person, settings)]
    assert found and len(found) <= settings.top_n


def test_the_cases_really_differ(tmp_path):
    """The settings above are not all the same search: mirroring, everyone and the options act."""
    refset = library(tmp_path)
    person = fake_person(30, raised_arm=True)
    plain = [key(e) for e in match_input(refset, person, BatchSettings(top_n=20))]
    assert any(mirrored for *_, mirrored in plain)
    for name in ("no mirror", "everyone", "wanted facing", "no legs", "minimum score", "show only"):
        other = [key(e) for e in match_input(refset, person, dataclasses.replace(SETTINGS[name], top_n=20))]
        assert other != plain, name


BURSTS = tuple(
    (f"{name}{i}.png", yaw, {}) for name, yaw in (("a", 0), ("b", 60), ("c", 120)) for i in range(10)
)


def whole_list_groups(refset, person, settings):
    """The reference answer: the whole filtered list grouped at once, each group's best kept."""
    result = rank_references(refset, person, weights=settings.weights, everyone=settings.everyone)
    shown = visible_entries(result.people, settings.filters, len(result.people))
    rows = [e.row for e in shown]
    found = group_similar(
        [(e.file_id, e.person, e.mirrored) for e in shown], refset.ref_joints[rows], refset.ref_conf[rows],
        limit=settings.group_limit,
    )
    return [shown[g[0]] for g in found.groups]


def test_with_group_on_top_n_counts_groups(tmp_path):
    refset = library(tmp_path, BURSTS)
    person = fake_person(10)
    settings = BatchSettings(group=True, top_n=3)
    found = match_input(refset, person, settings)
    assert [key(e) for e in found] == [key(e) for e in whole_list_groups(refset, person, settings)][:3]
    assert sorted(Path(e.path).name[0] for e in found) == ["a", "b", "c"]  # one of each burst
    assert [Path(e.path).name[0] for e in match_input(refset, person, BatchSettings(top_n=3))] == ["a"] * 3
    assert len(match_input(refset, person, dataclasses.replace(settings, top_n=2))) == 2
    assert len(match_input(refset, person, dataclasses.replace(settings, top_n=50))) == 3


def test_more_of_the_list_is_grouped_when_the_top_gives_too_few_groups(tmp_path, monkeypatch):
    refset = library(tmp_path, BURSTS)
    person = fake_person(10)
    monkeypatch.setattr(batch, "_GROUP_FIRST", 1)
    sizes = []
    real = batch.group_similar

    def counted(ids, *args, **kwargs):
        sizes.append(len(ids))
        return real(ids, *args, **kwargs)

    monkeypatch.setattr(batch, "group_similar", counted)
    found = match_input(refset, person, BatchSettings(group=True, top_n=1))
    assert sizes == [4] and len(found) == 1
    sizes.clear()
    settings = BatchSettings(group=True, top_n=2)
    found = match_input(refset, person, settings)
    assert sizes == [8, 30]  # the 8 best are one burst, so one group: the whole list is grouped
    assert len(found) == 2
    assert [key(e) for e in found] == [key(e) for e in whole_list_groups(refset, person, settings)][:2]


def test_the_settings_are_frozen_and_checked():
    settings = BatchSettings()
    assert settings.top_n == 3 and not settings.group
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.top_n = 5
    for bad in ({"top_n": 0}, {"group_limit": 101.0}, {"group_limit": float("nan")}):
        with pytest.raises(ValueError):
            BatchSettings(**bad)


def torso_only() -> Person:
    person = fake_person(0)
    conf = person.conf.copy()
    for name, index in JOINT_INDEX.items():
        if not name.endswith("_shoulder"):
            conf[index] = 0.0
    return dataclasses.replace(person, conf=conf)


def test_a_rows_status_and_sentence(tmp_path):
    refset = library(tmp_path)
    row = BatchRow(0, "in.png", "ok", people=(torso_only(), fake_person(30)), width=96, height=144)
    poor = match_row(refset, row, 0, BatchSettings())
    assert (poor.status, poor.error, poor.entries) == ("not_enough_body", batch.NOT_ENOUGH_BODY, ())
    good = match_row(refset, row, 1, BatchSettings())
    assert (good.status, good.error, good.person, len(good.entries)) == ("ok", "", 1, 3)
    none = match_row(refset, row, 1, BatchSettings(filters=ViewFilters(min_limbs=11)))
    assert (none.status, none.error, none.entries) == ("ok", batch.NOTHING_PASSES, ())
    assert row.entries == () and row.person == 0  # the row given is not changed
    for wrong in (-1, 2):
        with pytest.raises(ValueError):
            match_row(refset, row, wrong, BatchSettings())


# -- analysing one input --------------------------------------------------------------------------


class Script:
    """A runner that raises the next of `errors` on each call, then answers with one fake person."""

    def __init__(self, *errors) -> None:
        self.errors = list(errors)
        self.next_paths: list = []

    def analyse_file(self, path, *, on_event=None, next_path=None):
        self.next_paths.append(next_path)
        if self.errors:
            raise self.errors.pop(0)
        return FileAnalysis(96, 144, [fake_person(0)], 0.0)


def row_of(runner, *, next_path="next.png", stop=False):
    return analyse_row(
        runner, 2, __file__, next_path,  # this file stands for an input that is there
        should_stop=lambda: stop, on_event=lambda _name: None, describe=lambda exc: f"said: {exc}",
    )


@pytest.mark.parametrize("error", [
    WorkerCrashed("WorkerCrashed", "exit code 3"), EngineAnalyseError("MemoryError", "no memory"),
])
def test_an_image_that_reading_ahead_may_have_broken_is_tried_once_more(error):
    runner = Script(error)
    row, cause = row_of(runner)
    assert (row.status, row.index, row.path, cause) == ("ok", 2, __file__, None)
    assert runner.next_paths == ["next.png", None]
    for kwargs in ({"next_path": None}, {"stop": True}):  # nothing read ahead, or the batch is to stop
        runner = Script(error)
        row, cause = row_of(runner, **kwargs)
        assert row.status == "engine_error" and cause is error and len(runner.next_paths) == 1
        assert row.error.startswith("said: ")
    runner = Script(error, error)
    assert row_of(runner)[0].status == "engine_error" and len(runner.next_paths) == 2


def test_a_file_that_is_not_there_is_unreadable_and_never_given_to_the_runner(tmp_path):
    runner = Script()
    row, cause = analyse_row(
        runner, 0, str(tmp_path / "gone.png"), None, should_stop=lambda: False,
        on_event=lambda _name: None, describe=str,
    )
    assert (row.status, cause, runner.next_paths) == ("unreadable", None, []) and "gone.png" in row.error


def test_what_is_the_images_fault_and_what_is_not():
    original = RuntimeError("boom")
    wrapped = EngineAnalyseError("RuntimeError", "boom")
    wrapped.__cause__ = original
    row, cause = row_of(Script(wrapped))
    assert row.status == "engine_error" and cause is original  # as an analysis raises it
    row, cause = row_of(Script(ImageReadError("cannot read in.png")))
    assert (row.status, row.error, cause) == ("unreadable", "cannot read in.png", None)
    row, cause = row_of(Script(ImageReadError("in.png is locked", temporary=True)))
    assert (row.status, cause) == ("engine_error", None)
    full = NotEnoughVramError("full", phase="analyse")
    for error in (full, WorkerStopped("stopped"), RuntimeError("load")):
        with pytest.raises(type(error)):
            row_of(Script(error))
