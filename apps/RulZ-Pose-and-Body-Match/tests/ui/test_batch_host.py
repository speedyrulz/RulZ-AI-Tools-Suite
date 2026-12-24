"""A batch on the engine thread (EngineHost.start_batch): the same matches as a search, searches in
between, how it ends (stop, unload, engine change, shutdown, failures), matching another person of a
row afterwards, and that a batch and an analysis keep out of each other's way. Fake engines."""

from __future__ import annotations

import dataclasses
import gc
import threading
import time
import weakref
from pathlib import Path

import numpy as np
import pytest

from posematch import batch, gpu
from posematch.batch import BatchRow, BatchSettings, match_input
from posematch.contract import ScoreWeights
from posematch.engine.errors import NotEnoughVramError, WorkerCrashed
from posematch.engine.fake import FakeEngine, fake_person, make_fake_image
from posematch.engine.runner import InProcessRunner
from posematch.library import add_sources
from posematch.library.view import ViewFilters, visible_entries
from posematch.query_options import QueryOptions, adjust_query
from posematch.ui import engine_host
from qtutil import pump
from test_engine_host import (  # noqa: F401 - hosts and make_host are fixtures, used by name
    Events, GateEngine, StopRunner, VramRunner, a_query, an_image, hosts, make_host, make_library,
)
from test_ui_flow import analyse, create_library, reference_folder, search
from test_ui_flow import build, windows  # noqa: F401 - the fixtures, used by name

BATCH_SIGNALS = (
    "batch_progress", "batch_row", "batch_finished", "batch_failed", "batch_ranked", "batch_rank_failed",
)


class BatchEvents(Events):
    """Every signal of a host, the batch's included."""

    def __init__(self, host) -> None:
        super().__init__(host)
        for name in BATCH_SIGNALS:
            getattr(host, name).connect(lambda *args, _n=name: self.items.append((_n, args)))

    def rows(self) -> list[BatchRow]:
        return [a[2] for a in self.of("batch_row")]

    def ended(self) -> list[tuple]:
        return self.of("batch_finished") + self.of("batch_failed")

    def summary(self):
        assert len(self.ended()) == 1 and not self.of("batch_failed"), self.ended()
        return self.of("batch_finished")[0][1]

    def error(self):
        assert len(self.ended()) == 1 and not self.of("batch_finished"), self.ended()
        return self.of("batch_failed")[0][1]


class StepEngine(GateEngine):
    """Each analyse waits for one `step()`; `waiting_for(n)` is true once n images have been begun."""

    def __init__(self) -> None:
        super().__init__()
        self.steps = threading.Semaphore(0)

    def analyse(self, image_rgb, boxes=None):
        self.analysed.append(int(image_rgb[0, 0, 0]))
        self.entered.set()
        assert self.steps.acquire(timeout=30), "the test never let the engine go on"
        return FakeEngine.analyse(self, image_rgb, boxes)

    def step(self, n: int = 1) -> None:
        self.steps.release(n)

    def waiting_for(self, n: int):
        return lambda: len(self.analysed) >= n


def inputs(tmp_path: Path, n: int, **options) -> list[Path]:
    return [make_fake_image(tmp_path / "in" / f"q{i}.png", -40 + 7 * i, **options) for i in range(n)]


@pytest.fixture
def start(qapp, tmp_path, make_host):
    """start(engines, ...) -> (host, events, engines made), with an analysed library "L"."""

    def build_host(engines=None, *, factory=None, refs=4):
        make_library(tmp_path, refs)
        from posematch.library import index_library

        index_library(tmp_path / "data", "L", runner=InProcessRunner(FakeEngine(), "cpu"))
        host, _, made = make_host(engines, factory=factory)
        return host, BatchEvents(host), made

    return build_host


def run(qapp, host, ev, paths, settings=BatchSettings(), token=1) -> None:
    assert host.start_batch(token, "L", paths, settings)
    pump(qapp, lambda: ev.ended(), what="the end of the batch")


def reference_set(qapp, host, ev):
    host.load_references(99, "L")
    pump(qapp, lambda: ev.of("references_ready"), what="the reference set")
    return ev.of("references_ready")[-1][1]


def key(entry):
    return (entry.path, entry.person, round(entry.total, 6), entry.mirrored)


# -- what a batch gives ---------------------------------------------------------------------------


def test_each_input_gets_a_row_then_the_summary(qapp, tmp_path, start):
    paths = inputs(tmp_path, 2)
    paths.append(make_fake_image(tmp_path / "in" / "nobody.png", 0, no_person=True))
    bad = tmp_path / "in" / "broken.png"
    bad.write_bytes(b"not an image")
    paths += [bad, tmp_path / "in" / "gone.png"]
    paths.append(make_fake_image(tmp_path / "in" / "two.png", 10, second_person=True))
    host, ev, _ = start()
    run(qapp, host, ev, paths)
    rows = ev.rows()
    assert [a[1] for a in ev.of("batch_row")] == list(range(6)) == [r.index for r in rows]
    assert [r.path for r in rows] == [str(p) for p in paths]
    assert [r.status for r in rows] == ["ok", "ok", "no_person", "unreadable", "unreadable", "ok"]
    assert [len(r.entries) for r in rows] == [3, 3, 0, 0, 0, 3]
    assert [len(r.people) for r in rows] == [1, 1, 0, 0, 0, 2]
    assert rows[0].error == "" and rows[2].error == batch.NO_PERSON and "broken.png" in rows[3].error
    assert (rows[0].width, rows[0].height, rows[0].person) == (96, 144, 0) and rows[3].width == 0
    assert [(a[1], a[2]) for a in ev.of("batch_progress")] == [(i, 6) for i in range(1, 7)]
    summary = ev.summary()
    assert (summary.total, summary.done, summary.stopped) == (6, 6, False)
    assert summary.counts == {"ok": 3, "no_person": 1, "unreadable": 2} and summary.seconds > 0
    assert not host.batch_running
    pump(qapp, lambda: host.status == "loaded", what="the status")  # sent just after the end
    names = ev.names()
    assert names.index("batch_row") < names.index("batch_progress") < names.index("batch_finished")


def test_no_inputs_is_a_batch_that_ends_at_once(qapp, tmp_path, start):
    host, ev, _ = start()
    run(qapp, host, ev, [])
    summary = ev.summary()
    assert (summary.total, summary.done, summary.stopped) == (0, 0, False)


VARIANTS = (
    BatchSettings(),
    BatchSettings(allow_mirror=False, top_n=4),
    BatchSettings(everyone=True, top_n=10, weights=ScoreWeights(pose=1.0, facing=4.0)),
    BatchSettings(query=QueryOptions(facing="back", ignored=frozenset({"legs"})), top_n=5),
    BatchSettings(filters=ViewFilters(min_score=70.0, facings=frozenset({"front", "three_quarter"}))),
    BatchSettings(group=True, group_limit=40.0),
)


IDS = ["default", "mirror", "everyone", "options", "filters", "group"]


@pytest.mark.parametrize("settings", VARIANTS, ids=IDS)
def test_a_batch_of_one_gives_what_the_host_gives_a_search(qapp, tmp_path, start, settings):
    image = make_fake_image(tmp_path / "q.png", 25, raised_right_arm=True, second_person=True)
    host, ev, _ = start(refs=6)
    run(qapp, host, ev, [image], settings)
    row = ev.rows()[0]
    host.search(5, image)
    pump(qapp, lambda: ev.of("input_ready"), what="the search")
    person = ev.of("input_ready")[0][1].people[0]
    refset = reference_set(qapp, host, ev)
    host.score(5, refset, adjust_query(person, settings.query), settings.weights, settings.allow_mirror,
               settings.everyone)
    pump(qapp, lambda: ev.of("ranked"), what="the ranking")
    result = ev.of("ranked")[0][1]
    if settings.group:
        shown = match_input(refset, person, settings)  # the window has no grouping of its own to call
    else:
        shown = visible_entries(result.people, settings.filters, settings.top_n)
    assert row.entries and [key(e) for e in row.entries] == [key(e) for e in shown]


def test_a_batch_of_one_gives_what_the_window_shows(qapp, tmp_path, build):  # noqa: F811
    window = build()
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    analyse(qapp, window)
    image = make_fake_image(tmp_path / "q.png", 25, raised_right_arm=True)
    search(qapp, window, image)
    controls = window.controls
    ranked = []
    window.host.ranked.connect(lambda _token, result: ranked.append(result))
    events = BatchEvents(window.host)
    changes = (
        lambda: None,
        lambda: controls.mirror_switch.setChecked(False),
        lambda: controls.search.facing_combo.setCurrentIndex(
            controls.search.facing_combo.findData("profile_right")),
        lambda: controls.search.part_switches["legs"].click(),
        lambda: controls.pose_slider.setValue(controls.pose_slider.maximum()),
        lambda: controls.min_score_spin.setValue(40),
    )
    seen = []
    for token, change in enumerate(changes, start=1):
        change()
        controls.flush_pending()
        window._apply_filters()
        before = len(ranked)
        window._request_score()
        pump(qapp, lambda: len(ranked) > before and window._current("rank", window._expect["rank"]),
             what="the ranking")
        pump(qapp, lambda: ranked[-1].settings["allow_mirror"] == controls.allow_mirror(), what="the newest")
        settings = BatchSettings(
            weights=controls.weights(), allow_mirror=controls.allow_mirror(),
            query=controls.query_options(), filters=controls.view_filters(), top_n=3,
        )
        finished = len(events.of("batch_finished"))
        assert window.host.start_batch(token, "Poses", [image], settings)
        pump(qapp, lambda: len(events.of("batch_finished")) > finished, what="the batch")
        row = events.rows()[-1]
        shown = window.results.model.entries()[:3]
        assert shown and [key(e) for e in row.entries] == [key(e) for e in shown], token
        seen.append([key(e) for e in row.entries])
    assert len({str(s) for s in seen}) > 3  # the changes did change what is shown


def test_the_settings_are_those_of_the_start(qapp, tmp_path, start):
    engine = StepEngine()
    host, ev, _ = start([engine])
    paths = inputs(tmp_path, 2)
    assert host.start_batch(1, "L", paths, BatchSettings(top_n=1))
    paths.clear()  # the list given is copied
    pump(qapp, engine.waiting_for(1), what="the first image")
    engine.step(2)
    pump(qapp, lambda: ev.ended(), what="the end")
    assert [len(r.entries) for r in ev.rows()] == [1, 1]


def test_rows_keep_no_ranking_and_no_image(qapp, tmp_path, start, monkeypatch):
    rankings: list[weakref.ref] = []
    real = batch.rank_references

    def watched(*args, **kwargs):
        result = real(*args, **kwargs)
        rankings.append(weakref.ref(result))
        rankings.append(weakref.ref(result.ranked[-1]))  # an entry that is not kept
        return result

    monkeypatch.setattr(batch, "rank_references", watched)
    host, ev, _ = start(refs=6)
    run(qapp, host, ev, inputs(tmp_path, 5), BatchSettings(top_n=2))
    gc.collect()
    assert len(rankings) == 10 and not [r for r in rankings if r() is not None]
    for row in ev.rows():
        assert len(row.entries) == 2
        assert not [v for v in vars(row).values() if isinstance(v, np.ndarray)]
    refset = weakref.ref(host._batch_kept.refset)
    host.forget_batch()
    # (the engine thread lets go of it just after the end of the batch)
    pump(qapp, lambda: gc.collect() >= 0 and refset() is None, what="the reference set to be freed")


# -- searches, stop, unload, engine change, shutdown ----------------------------------------------


def test_a_search_is_answered_between_two_images(qapp, tmp_path, start):
    engine = StepEngine()
    host, ev, _ = start([engine])
    assert host.start_batch(1, "L", inputs(tmp_path, 3), BatchSettings())
    pump(qapp, engine.waiting_for(1), what="the first image")
    host.search(7, an_image(tmp_path))
    engine.step()  # the first image
    pump(qapp, engine.waiting_for(2), what="the search")
    engine.step()  # the search
    pump(qapp, lambda: ev.of("input_ready"), what="the search's answer")
    assert host.status == "analysing" and host.batch_running
    engine.step(2)
    pump(qapp, lambda: ev.ended(), what="the end")
    assert ev.tokens("input_ready") == [7]
    assert ev.index_of("input_ready") < ev.index_of("batch_finished")
    assert ev.summary().done == 3 and [r.status for r in ev.rows()] == ["ok"] * 3


def test_stop_ends_after_the_current_image(qapp, tmp_path, start):
    engine = StepEngine()
    host, ev, _ = start([engine])
    assert host.start_batch(1, "L", inputs(tmp_path, 4), BatchSettings())
    engine.step()
    pump(qapp, engine.waiting_for(2), what="the second image")
    host.stop_batch()
    assert host.batch_running  # until its end is there
    engine.step()
    pump(qapp, lambda: ev.ended(), what="the end")
    summary = ev.summary()
    assert (summary.total, summary.done, summary.stopped) == (4, 2, True)
    assert len(ev.rows()) == 2 and len(engine.analysed) == 2 and not host.batch_running


def test_a_stop_before_the_batch_began_analyses_nothing(qapp, tmp_path, start):
    engine = StepEngine()
    host, ev, made = start([engine])
    host.search(1, an_image(tmp_path))
    pump(qapp, engine.waiting_for(1), what="the search to be busy")
    assert host.start_batch(1, "L", inputs(tmp_path, 2), BatchSettings())
    host.stop_batch()
    engine.step()
    pump(qapp, lambda: ev.ended(), what="the end")
    assert (ev.summary().done, ev.summary().stopped) == (0, True) and len(engine.analysed) == 1


def test_unload_now_stops_the_batch_and_unloads(qapp, tmp_path, start):
    engine = StepEngine()
    host, ev, _ = start([engine])
    assert host.start_batch(1, "L", inputs(tmp_path, 4), BatchSettings())
    engine.step()
    pump(qapp, engine.waiting_for(2), what="the second image")
    host.unload_now()
    engine.step()  # this runner cannot be stopped from outside: the image ends first
    pump(qapp, lambda: ev.ended() and not engine.loaded, what="the end and the unload")
    assert (ev.summary().done, ev.summary().stopped) == (2, True) and len(engine.analysed) == 2
    host.poll_status()
    assert host.status == "not loaded"


class BlocksAfter(StopRunner):
    """Analyses `n` images with the fake engine, then waits until it is stopped from outside."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n
        self.inner = InProcessRunner(FakeEngine(), "cpu")

    def analyse_file(self, path, **kwargs):
        if self.calls < self.n:
            self.calls += 1
            return self.inner.analyse_file(path, **kwargs)
        return super().analyse_file(path, **kwargs)


@pytest.mark.parametrize("end", ["unload_now", "set_engine", "shutdown"])
def test_a_runner_stopped_mid_image_ends_the_batch_as_stopped(qapp, tmp_path, start, end):
    runner = BlocksAfter(2)
    host, ev, _ = start(factory=lambda *a: runner)
    assert host.start_batch(1, "L", inputs(tmp_path, 5), BatchSettings())
    pump(qapp, lambda: len(ev.rows()) == 2 and runner.entered.is_set(), what="the third image")
    if end == "set_engine":
        host.set_engine("fake", "cpu", 5)
    elif end == "shutdown":
        host.shutdown(10)
        assert not host._engine_thread.is_alive() and not host._score_thread.is_alive()
        assert ev.ended()  # at once: nothing is delivered after shutdown
    else:
        host.unload_now()
    pump(qapp, lambda: ev.ended(), what="the end")
    summary = ev.summary()
    assert (summary.total, summary.done, summary.stopped) == (5, 2, True)
    assert summary.counts == {"ok": 2} and len(ev.rows()) == 2 and not host.batch_running


def test_after_an_engine_change_the_old_rows_are_dropped_but_the_end_arrives(qapp, tmp_path, start):
    engine = StepEngine()
    host, ev, made = start([engine, GateEngine()])
    assert host.start_batch(1, "L", inputs(tmp_path, 3), BatchSettings())
    engine.step(3)
    end = time.monotonic() + 20
    while len(engine.analysed) < 3 and time.monotonic() < end:  # nothing is delivered meanwhile
        time.sleep(0.005)
    host.set_engine("fake", "cpu", 5)
    pump(qapp, lambda: ev.ended(), what="the end")
    summary = ev.summary()
    assert (summary.done, summary.stopped) == (0, True) and not ev.rows() and not ev.of("batch_progress")
    run(qapp, host, BatchEvents(host), inputs(tmp_path, 1), token=2)  # the new engine takes the next one
    assert len(made) == 2 and host.batch_running is False


def test_an_engine_change_before_the_batch_began_still_ends_it(qapp, tmp_path, start):
    engine = StepEngine()
    host, ev, made = start([engine])
    host.search(1, an_image(tmp_path))
    pump(qapp, engine.waiting_for(1), what="the search to be busy")
    assert host.start_batch(1, "L", inputs(tmp_path, 2), BatchSettings())
    host.set_engine("fake", "cpu", 5)
    engine.step()
    pump(qapp, lambda: ev.ended(), what="the end")
    assert (ev.summary().done, ev.summary().stopped) == (0, True) and len(made) == 1


def test_shutdown_while_an_in_process_image_runs(qapp, tmp_path, start):
    engine = StepEngine()
    host, ev, _ = start([engine])
    assert host.start_batch(1, "L", inputs(tmp_path, 3), BatchSettings())
    engine.step()
    pump(qapp, lambda: len(ev.rows()) == 1 and len(engine.analysed) == 2, what="the second image")
    releaser = threading.Thread(target=lambda: (host._batch.stop.wait(20), engine.step()))
    releaser.start()
    host.shutdown(10)
    releaser.join(10)
    assert not host._engine_thread.is_alive()
    assert (ev.summary().done, ev.summary().stopped) == (1, True)
    assert not host.start_batch(2, "L", [], BatchSettings())  # after shutdown nothing starts


# -- failures --------------------------------------------------------------------------------------


@pytest.fixture
def slow_load(monkeypatch):
    """The batch's own load of the library waits for ``gate``."""
    real, gate, entered = engine_host.load_reference_set, threading.Event(), threading.Event()

    def load(*args):
        if threading.current_thread().name == "posematch-batch-load":
            entered.set()
            assert gate.wait(30)
        return real(*args)

    monkeypatch.setattr(engine_host, "load_reference_set", load)
    yield gate, entered
    gate.set()


@pytest.mark.parametrize("end", ["stop", "unload", "engine", "shutdown"])
def test_a_batch_can_be_ended_while_the_library_is_read(qapp, tmp_path, start, slow_load, end):
    _gate, entered = slow_load
    host, ev, _ = start()
    assert host.start_batch(1, "L", inputs(tmp_path, 2), BatchSettings())
    pump(qapp, entered.is_set, what="the load")
    {"stop": host.stop_batch, "unload": host.unload_now, "shutdown": host.shutdown,
     "engine": lambda: host.set_engine("fake", "cpu")}[end]()
    pump(qapp, lambda: ev.ended(), what="the end of the batch")
    assert ev.summary().stopped and ev.rows() == [] and not host.batch_running


def test_a_search_is_answered_while_the_library_is_read(qapp, tmp_path, start, slow_load):
    gate, entered = slow_load
    host, ev, _ = start()
    paths = inputs(tmp_path, 2)
    assert host.start_batch(1, "L", paths, BatchSettings())
    pump(qapp, entered.is_set, what="the load")
    host.search(5, paths[0])
    pump(qapp, lambda: ev.of("input_ready"), what="the search")
    assert not ev.ended()
    gate.set()
    pump(qapp, lambda: ev.ended(), what="the end of the batch")
    assert ev.summary().done == 2


@pytest.mark.parametrize("name", ["No such library", "Empty", "Unanalysed"])
def test_a_library_that_cannot_be_matched_fails_the_batch(qapp, tmp_path, start, name):
    empty = tmp_path / "empty"
    empty.mkdir()
    host, ev, made = start()
    add_sources(tmp_path / "data", "Empty", [empty])
    make_fake_image(tmp_path / "other" / "new.png", 0)
    add_sources(tmp_path / "data", "Unanalysed", [tmp_path / "other"])
    assert host.start_batch(1, name, inputs(tmp_path, 2), BatchSettings())
    pump(qapp, lambda: ev.ended(), what="the failure")
    error = ev.error()
    assert error.kind == "library_error" and error.message
    assert not ev.rows() and not made and not host.batch_running


@pytest.mark.parametrize("kind", ["not_enough_vram", "load_failed_vram"])
def test_a_model_that_cannot_load_fails_the_batch_and_marks_no_row(qapp, tmp_path, start, kind):
    class Full(GateEngine):
        def load(self, device):
            raise gpu.NotEnoughVram("only 900 MiB free", card_name="Card X", free_mib=900, need_mib=3000)

    made = []

    def factory(name, device, idle_s):
        first = VramRunner() if kind == "not_enough_vram" else InProcessRunner(Full(), device)
        made.append(first if not made else InProcessRunner(GateEngine(), device))
        return made[-1]

    host, ev, _ = start(factory=factory)
    assert host.start_batch(1, "L", inputs(tmp_path, 3), BatchSettings())
    pump(qapp, lambda: ev.ended(), what="the failure")
    assert ev.error().kind == "not_enough_vram" and not ev.rows() and not host.batch_running
    run(qapp, host, BatchEvents(host), inputs(tmp_path, 1), token=2)  # the failed runner was dropped
    assert len(made) == 2


def test_a_card_that_fills_up_during_an_image_fails_the_batch(qapp, tmp_path, start):
    class FullLater(StopRunner):
        inner = InProcessRunner(FakeEngine(), "cpu")

        def analyse_file(self, path, **kwargs):
            self.calls += 1
            if self.calls > 1:
                raise NotEnoughVramError("full", phase="analyse")
            return self.inner.analyse_file(path, **kwargs)

    host, ev, _ = start(factory=lambda *a: FullLater())
    run(qapp, host, ev, inputs(tmp_path, 3))
    assert ev.error().kind == "not_enough_vram" and [r.status for r in ev.rows()] == ["ok"]


class FailsOn(GateEngine):
    """Fails on the images whose number (in the order analysed) is in `bad`."""

    def __init__(self, bad) -> None:
        super().__init__()
        self.bad = set(bad)

    def analyse(self, image_rgb, boxes=None):
        found = super().analyse(image_rgb, boxes)
        if len(self.analysed) in self.bad:
            raise ValueError("odd picture")
        return found


def test_an_engine_error_stays_on_its_row(qapp, tmp_path, start):
    host, ev, _ = start([FailsOn({2})])
    run(qapp, host, ev, inputs(tmp_path, 3))
    assert [r.status for r in ev.rows()] == ["ok", "engine_error", "ok"]
    assert "odd picture" in ev.rows()[1].error and ev.summary().counts == {"ok": 2, "engine_error": 1}


def test_five_engine_errors_in_a_row_end_the_batch(qapp, tmp_path, start):
    paths = inputs(tmp_path, 14)
    broken = tmp_path / "in" / "broken.png"
    broken.write_bytes(b"not an image")
    paths.insert(9, broken)  # between the errors: it says nothing about the engine
    # engine calls 1-4 fail, 5 works (so the count starts again), 6 on fail
    engine = FailsOn({1, 2, 3, 4, 6, 7, 8, 9, 10, 11})
    host, ev, _ = start([engine])
    run(qapp, host, ev, paths)
    error = ev.error()
    assert error.kind == "other" and "odd picture" in error.message  # as an in-process analysis run says it
    statuses = [r.status for r in ev.rows()]
    assert statuses == ["engine_error"] * 4 + ["ok"] + ["engine_error"] * 4 + ["unreadable", "engine_error"]
    assert len(engine.analysed) == 10 and not host.batch_running
    gc.disable()  # nothing may hold the reference set in a cycle
    try:
        kept = weakref.ref(host._batch_kept.refset)
        host.forget_batch()
        pump(qapp, lambda: kept() is None, what="the reference set to go")
    finally:
        gc.enable()


def test_a_worker_that_dies_on_one_image_is_tried_again_as_in_an_analysis(qapp, tmp_path, start):
    class DiesOnce(StopRunner):
        inner = InProcessRunner(FakeEngine(), "cpu")

        def __init__(self) -> None:
            super().__init__()
            self.seen: list = []

        def analyse_file(self, path, **kwargs):
            self.seen.append((Path(path).name, kwargs.get("next_path") is not None))
            if len(self.seen) in (1, 4):
                raise WorkerCrashed("WorkerCrashed", "exit code 3")
            return self.inner.analyse_file(path, **kwargs)

    runner = DiesOnce()
    host, ev, _ = start(factory=lambda *a: runner)
    run(qapp, host, ev, inputs(tmp_path, 3))
    # q0 dies with q1 read ahead: again alone. q2 is the last: nothing read ahead, so no second try
    assert runner.seen == [("q0.png", True), ("q0.png", False), ("q1.png", True), ("q2.png", False)]
    assert [r.status for r in ev.rows()] == ["ok", "ok", "engine_error"]
    assert ev.summary().done == 3


# -- a batch and an analysis -------------------------------------------------------------------------


def test_no_analysis_while_a_batch_runs(qapp, tmp_path, start):
    engine = StepEngine()
    host, ev, _ = start([engine])
    assert host.start_batch(1, "L", inputs(tmp_path, 2), BatchSettings())
    pump(qapp, engine.waiting_for(1), what="the first image")
    assert host.start_index(1, "L") is False and not host.index_running
    assert host.start_batch(2, "L", [], BatchSettings()) is False  # nor a second batch
    engine.step(2)
    pump(qapp, lambda: ev.ended(), what="the end")
    assert ev.summary().done == 2 and ev.tokens("batch_finished") == [1]
    assert not ev.of("index_finished") and not ev.of("index_failed") and not ev.of("index_progress")
    assert host.start_index(2, "L") is True
    pump(qapp, lambda: ev.of("index_finished"), what="the analysis")


def test_no_batch_while_an_analysis_runs(qapp, tmp_path, start):
    engine = StepEngine()
    host, ev, _ = start([engine])
    make_fake_image(tmp_path / "refs" / "new.png", 5)
    again = []
    host.index_finished.connect(lambda *_: again.append(host.start_batch(3, "L", [], BatchSettings())))
    assert host.start_index(1, "L")
    pump(qapp, engine.waiting_for(1), what="the new image")
    assert host.index_running and host.start_batch(2, "L", [], BatchSettings()) is False
    assert not host.batch_running
    engine.step()
    pump(qapp, lambda: again and ev.ended(), what="the run, then a batch")
    assert again == [True] and not ev.of("index_finished")[0][1].stopped
    assert ev.tokens("batch_finished") == [3]


# -- another person of a row ---------------------------------------------------------------------------


def two_people(tmp_path: Path, n: int = 3) -> list[Path]:
    return inputs(tmp_path, n, second_person=True)


def test_another_person_of_a_row(qapp, tmp_path, start):
    settings = BatchSettings(top_n=2, query=QueryOptions(facing="front"))
    host, ev, made = start()
    paths = two_people(tmp_path) + [make_fake_image(tmp_path / "nobody.png", 0, no_person=True)]
    run(qapp, host, ev, paths, settings)
    host.unload_now()  # the engine is not needed
    analysed = len(made[0].analysed)
    rows = ev.rows()
    for row in rows[:3]:  # several at once: each is answered
        assert host.rank_batch_row(1, row, 1)
    assert not host.rank_batch_row(1, rows[0], 2) and not host.rank_batch_row(1, rows[0], -1)
    assert not host.rank_batch_row(1, rows[3], 0)  # nobody there
    assert not host.rank_batch_row(2, rows[0], 0)  # not that batch
    pump(qapp, lambda: len(ev.of("batch_ranked")) == 3, what="the three rows")
    assert [a[1] for a in ev.of("batch_ranked")] == [0, 1, 2] and ev.tokens("batch_ranked") == [1] * 3
    assert len(made[0].analysed) == analysed
    refset = reference_set(qapp, host, ev)
    for (_token, index, new), old in zip(ev.of("batch_ranked"), rows):
        assert (new.index, new.person, new.status, new.path) == (index, 1, "ok", old.path)
        assert new.people == old.people and len(new.entries) == 2
        assert [key(e) for e in new.entries] == [key(e) for e in match_input(refset, old.people[1], settings)]


def test_only_the_latest_person_of_a_row_is_answered_and_the_window_goes_first(
        qapp, tmp_path, start, monkeypatch):
    host, ev, _ = start()
    run(qapp, host, ev, two_people(tmp_path, 4))
    rows = ev.rows()
    refset = reference_set(qapp, host, ev)
    query = a_query()
    host.score(1, refset, query, ScoreWeights(), True)
    pump(qapp, lambda: ev.of("ranked"), what="a first ranking")
    comparison = host._last_comparison._last

    release, entered, order = threading.Event(), threading.Event(), []
    real = engine_host.match_row

    def held(refset_, row, person, settings):
        order.append((row.index, person))
        entered.set()
        assert release.wait(30)
        return real(refset_, row, person, settings)

    monkeypatch.setattr(engine_host, "match_row", held)
    assert host.rank_batch_row(1, rows[0], 1)
    pump(qapp, entered.is_set, what="the scoring thread to be busy")
    assert host.rank_batch_row(1, rows[1], 1) and host.rank_batch_row(1, rows[2], 1)
    assert host.rank_batch_row(1, rows[1], 0)  # replaces the one before for that row
    assert host.rank_batch_row(1, rows[0], 0)  # the one in flight is no longer wanted
    real_rank = engine_host.rank_references
    monkeypatch.setattr(engine_host, "rank_references",
                        lambda *a, **k: (order.append("window"), real_rank(*a, **k))[1])
    host.score(2, refset, query, ScoreWeights(pose=1.0, facing=0.5), True)  # asked last, served next
    release.set()
    pump(qapp, lambda: len(ev.of("batch_ranked")) == 3 and len(ev.of("ranked")) == 2, what="the answers")
    assert order == [(0, 1), "window", (1, 0), (2, 1), (0, 0)]
    assert sorted((a[1], a[2].person) for a in ev.of("batch_ranked")) == [(0, 0), (1, 0), (2, 1)]
    assert host._last_comparison._last is not None and host._last_comparison._last[3] is comparison[3]


def test_another_person_still_works_after_an_engine_change_until_forgotten(qapp, tmp_path, start):
    host, ev, _ = start()
    run(qapp, host, ev, two_people(tmp_path, 1))
    row = ev.rows()[0]
    host.set_engine("fake", "cpu", 5)
    assert host.rank_batch_row(1, row, 1)
    pump(qapp, lambda: ev.of("batch_ranked"), what="the row")
    assert ev.of("batch_ranked")[0][2].person == 1
    host.forget_batch()
    assert not host.rank_batch_row(1, row, 0)


def test_a_row_that_cannot_be_matched_again_says_why(qapp, tmp_path, start, monkeypatch):
    host, ev, _ = start()
    run(qapp, host, ev, two_people(tmp_path, 1))

    def broken(*args):
        raise RuntimeError("odd")

    monkeypatch.setattr(engine_host, "match_row", broken)
    assert host.rank_batch_row(1, ev.rows()[0], 1)
    pump(qapp, lambda: ev.of("batch_rank_failed"), what="the failure")
    token, index, error = ev.of("batch_rank_failed")[0]
    assert (token, index, error.kind) == (1, 0, "other") and not ev.of("batch_ranked")


def test_a_person_with_too_little_to_compare(qapp, tmp_path, start):
    host, ev, _ = start()
    run(qapp, host, ev, inputs(tmp_path, 1))
    row = ev.rows()[0]
    person = fake_person(0)
    poor = dataclasses.replace(person, conf=np.zeros_like(person.conf))
    assert host.rank_batch_row(1, dataclasses.replace(row, people=(poor,)), 0)
    pump(qapp, lambda: ev.of("batch_ranked"), what="the row")
    new = ev.of("batch_ranked")[0][2]
    assert (new.status, new.error, new.entries) == ("not_enough_body", batch.NOT_ENOUGH_BODY, ())
