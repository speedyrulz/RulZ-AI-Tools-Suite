"""The slowdowns left over from the speed audit of 2026-12 (0.3.5): removing a library, closing
the old engine and Unload now do not hold up the window."""

from __future__ import annotations

import threading
import time

import pytest

from posematch.engine.errors import WorkerStopped
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.engine.runner import InProcessRunner
from posematch.library import add_sources
from posematch.ui import library_panel
from posematch.ui.engine_host import EngineHost
from posematch.ui.main_window import REMOVING_BUSY_NOTE
from qtutil import pump, settle
from test_ui_flow import build, create_library, reference_folder, windows  # noqa: F401 - fixtures


class SlowRemove:
    """remove_library that waits for a gate, as it does with a large library."""

    def __init__(self, monkeypatch):
        self.gate, self.entered, self.threads = threading.Event(), threading.Event(), []
        self.real = library_panel.remove_library
        monkeypatch.setattr(library_panel, "remove_library", self)

    def __call__(self, *args):
        self.threads.append(threading.current_thread())
        self.entered.set()
        assert self.gate.wait(30)
        return self.real(*args)


def test_a_library_is_removed_in_the_background(qapp, tmp_path, monkeypatch, build):  # noqa: F811
    window = build()
    panel = window.library_panel
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    slow = SlowRemove(monkeypatch)
    panel._remove_library("Poses")  # returns at once
    assert slow.entered.wait(10) and slow.threads != [threading.current_thread()]
    assert panel.removing and panel.current_library() == "Poses" and "Removing" in panel.summary.text()
    for button in (panel.new_button, panel.add_button, panel.remove_library_button, panel.analyse_button,
                   panel.more_button, panel.combo):
        assert not button.isEnabled()
    panel._remove_library("Poses")  # a second one does nothing
    window._start_index("Poses")
    assert not panel.is_running() and window.note.toolTip() == REMOVING_BUSY_NOTE
    window._clear_results()
    assert not window.clearing
    window.open_settings()
    dialog = window.settings_dialog
    assert not dialog.clear_button.isEnabled() and dialog.clear_note.text() == "Not while a library is being removed"
    slow.gate.set()
    pump(qapp, lambda: not panel.removing, what="the removal")
    assert len(slow.threads) == 1 and panel.current_library() is None and panel.new_button.isEnabled()
    assert panel.summary.isHidden() and window.settings.last_library is None
    assert dialog.clear_button.isEnabled() and dialog.clear_note.isHidden()


@pytest.mark.parametrize("fails", [False, True])
def test_a_search_during_the_removal_reads_no_library_that_is_gone(
    qapp, tmp_path, monkeypatch, build, fails):  # noqa: F811
    window = build()
    panel = window.library_panel
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    entered, gate, failed = threading.Event(), threading.Event(), []
    real = library_panel.remove_library

    def remove(*args):  # as with a large library: the rows go first, then the long part
        if not fails:
            real(*args)
        entered.set()
        assert gate.wait(30)
        if fails:
            raise OSError("the disk is full")

    monkeypatch.setattr(library_panel, "remove_library", remove)
    window.host.references_failed.connect(lambda *a: failed.append(a))
    panel._remove_library("Poses")
    assert entered.wait(10)
    window.input_panel.use_path(str(make_fake_image(tmp_path / "q.png", 20)))
    pump(qapp, lambda: window._analysis is not None, what="the search")
    settle(qapp)
    assert failed == [] and window._refset is None
    gate.set()
    pump(qapp, lambda: not panel.removing, what="the removal")
    if fails:
        assert "disk is full" in panel.message.text() and panel.current_library() == "Poses"
        pump(qapp, lambda: window._refset is not None, what="the library to be read")
    else:
        assert panel.current_library() is None
    assert failed == []


def test_closing_the_window_waits_for_the_removal(qapp, tmp_path, monkeypatch, build):  # noqa: F811
    window = build()
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    slow = SlowRemove(monkeypatch)
    window.library_panel._remove_library("Poses")
    assert slow.entered.wait(10)
    threading.Timer(0.2, slow.gate.set).start()
    window.close()
    assert not slow.threads[0].is_alive() and not window.library_panel.removing
    settle(qapp)  # its answer arrives after the end and changes nothing
    from posematch.library.store import list_libraries
    assert list_libraries(window.data_dir) == []


class SlowClose(InProcessRunner):
    """A runner that may be closed from any thread and takes until the gate to close."""

    safe_to_stop_from_any_thread = True

    def __init__(self, gate):
        super().__init__(FakeEngine(), "cpu")
        self.gate, self.closers, self.done = gate, [], threading.Event()

    def close(self):
        if not self.closers:
            self.closers.append(threading.current_thread())
            assert self.gate.wait(30)
            super().close()
            self.done.set()


def test_the_old_engine_is_closed_in_the_background_and_before_the_new_one_starts(qapp, tmp_path):
    gate, made = threading.Event(), []

    def factory(_name, _device, _idle):
        made.append(SlowClose(gate))
        if len(made) == 2:
            assert made[0].done.is_set()  # two models never need the card's memory at once
        return made[-1]

    host = EngineHost(tmp_path / "data", "fake", "cpu", factory=factory)
    try:
        answers = []
        host.input_ready.connect(lambda token, _found: answers.append(token))
        image = make_fake_image(tmp_path / "q.png", 20)
        host.search(1, image)
        pump(qapp, lambda: answers == [1], what="the first search")
        host.set_engine("fake", "cpu", 5)  # returns while the old one is still closing
        assert not made[0].done.is_set() and host.status == "not loaded"
        host.search(2, image)
        settle(qapp, 0.3)
        assert len(made) == 1 and answers == [1]
        assert made[0].closers != [threading.current_thread()]
        gate.set()
        pump(qapp, lambda: answers == [1, 2], what="the search on the new engine")
        assert len(made) == 2 and host._closing == []
    finally:
        gate.set()
        host.shutdown()
    assert made[1].done.is_set()


def test_shutdown_waits_for_the_old_engine_and_starts_no_new_one(qapp, tmp_path):
    gate, made = threading.Event(), []
    host = EngineHost(tmp_path / "data", "fake", "cpu",
                      factory=lambda *_a: made.append(SlowClose(gate)) or made[-1])
    image = make_fake_image(tmp_path / "q.png", 20)
    host.search(1, image)
    pump(qapp, lambda: host.status == "loaded", what="the first engine")
    host.set_engine("fake", "cpu", 5)
    host.search(2, image)
    settle(qapp, 0.1)
    threading.Timer(0.2, gate.set).start()
    host.shutdown()
    assert made[0].done.is_set() and len(made) == 1 and not host._engine_thread.is_alive()


class SlowUnload(InProcessRunner):
    """A runner that may be unloaded from any thread; that waits for the gate, then ends a call in
    flight, as the EngineWorker does."""

    safe_to_stop_from_any_thread = True

    def __init__(self, delay=0.0):
        super().__init__(FakeEngine(), "cpu")
        self.gate, self.unloaders, self.stops, self.delay = threading.Event(), [], 0, delay

    def unload(self):
        self.unloaders.append(threading.current_thread())
        assert self.gate.wait(30)
        self.stops += 1
        super().unload()

    def analyse_file(self, path, **kwargs):
        before = self.stops
        found = super().analyse_file(path, **kwargs)
        time.sleep(self.delay)
        if self.stops != before:
            raise WorkerStopped("the worker was ended by unload() or close()")
        return found


def _host(tmp_path, runner):
    host = EngineHost(tmp_path / "data", "fake", "cpu", factory=lambda *_a: runner)
    answers = []
    host.input_ready.connect(lambda token, _found: answers.append(token))
    host.input_failed.connect(lambda token, error: answers.append((token, error.kind)))
    return host, answers


def test_unload_now_returns_at_once_and_a_later_search_waits_for_it(qapp, tmp_path):
    runner = SlowUnload(delay=0.1)
    host, answers = _host(tmp_path, runner)
    try:
        image = make_fake_image(tmp_path / "q.png", 20)
        host.search(1, image)
        pump(qapp, lambda: host.status == "loaded" and answers == [1], what="the first search")
        host.unload_now()  # returns while the engine is still being unloaded
        assert runner.stops == 0 and host.status == "not loaded" and runner.is_loaded
        host.poll_status()
        assert host.status == "not loaded"  # not "loaded" again while it ends
        host.search(2, image)
        settle(qapp, 0.3)
        assert answers == [1] and runner.unloaders != [threading.current_thread()]
        runner.gate.set()
        pump(qapp, lambda: len(answers) == 2, what="the second search")
        assert answers == [1, 2]  # the unload did not end it
        pump(qapp, lambda: host.status == "loaded", what="the engine to be loaded again")
    finally:
        runner.gate.set()
        host.shutdown()


def test_a_search_after_unload_now_during_an_index_run_is_answered(qapp, tmp_path):
    for i in range(8):
        make_fake_image(tmp_path / "refs" / f"{i}.png", 10.0 * i)
    add_sources(tmp_path / "data", "L", [tmp_path / "refs"])
    runner = SlowUnload(delay=0.1)
    host, answers = _host(tmp_path, runner)
    try:
        ended, seen = [], []
        host.index_finished.connect(lambda _token, summary: ended.append(summary.stopped))
        host.index_progress.connect(lambda *a: seen.append(a))
        host.start_index("run", "L")
        pump(qapp, lambda: seen, what="the first image of the run")
        host.unload_now()
        host.search(2, make_fake_image(tmp_path / "q.png", 20))
        settle(qapp, 0.4)
        assert answers == []
        runner.gate.set()
        pump(qapp, lambda: answers and ended, what="the search and the end of the run")
        assert answers == [2] and ended == [True]
    finally:
        runner.gate.set()
        host.shutdown()


def test_shutdown_waits_for_an_unload(qapp, tmp_path):
    runner = SlowUnload()
    host, answers = _host(tmp_path, runner)
    host.search(1, make_fake_image(tmp_path / "q.png", 20))
    pump(qapp, lambda: answers == [1], what="the search")
    host.unload_now()
    threading.Timer(0.2, runner.gate.set).start()
    host.shutdown()
    assert runner.stops >= 1 and not any(t.is_alive() for t in host._closing)


def test_unload_now_takes_back_a_search_that_waits_for_the_old_engine(qapp, tmp_path):
    gate, made, statuses, answers = threading.Event(), [], [], []
    host = EngineHost(tmp_path / "data", "fake", "cpu",
                      factory=lambda *_a: made.append(SlowClose(gate)) or made[-1])
    host.engine_status.connect(statuses.append)
    host.input_failed.connect(lambda token, error: answers.append((token, error.kind)))
    try:
        image = make_fake_image(tmp_path / "q.png", 20)
        host.search(1, image)
        pump(qapp, lambda: host.status == "loaded", what="the first engine")
        host.set_engine("fake", "cpu", 5)
        host.search(2, image)
        pump(qapp, lambda: host.status == "starting", what="the waiting search to show")
        host.unload_now()
        gate.set()
        pump(qapp, lambda: answers and host.status == "not loaded", what="the search to be taken back")
        settle(qapp)
        assert [token for token, _kind in answers] == [2] and len(made) == 1
        assert host.status == "not loaded"
    finally:
        gate.set()
        host.shutdown()


def test_a_search_for_the_new_engine_leaves_no_busy_status_when_it_is_taken_back(qapp, tmp_path):
    """The old run is still between two images while its engine closes."""
    for i in range(8):
        make_fake_image(tmp_path / "refs" / f"{i}.png", 10.0 * i)
    add_sources(tmp_path / "data", "L", [tmp_path / "refs"])
    gate, made, seen, answers = threading.Event(), [], [], []
    host = EngineHost(tmp_path / "data", "fake", "cpu",
                      factory=lambda *_a: made.append(SlowClose(gate)) or made[-1])
    host.input_failed.connect(lambda token, _error: answers.append(token))
    image = make_fake_image(tmp_path / "q.png", 20)

    def switch(*_args):
        if not seen:
            seen.append(1)
            host.set_engine("fake", "cpu", 5)
            host.search(2, image)

    host.index_progress.connect(switch)
    try:
        host.start_index("run", "L")
        pump(qapp, lambda: seen, what="the switch during the run")
        settle(qapp, 0.3)
        host.unload_now()
        gate.set()
        pump(qapp, lambda: answers == [2], what="the search to be taken back")
        settle(qapp)
        assert host.status == "not loaded" and host._active_run is None and len(made) == 1
    finally:
        gate.set()
        host.shutdown()


def test_a_refused_removal_keeps_what_is_shown(qapp, tmp_path, build):  # noqa: F811
    from posematch.library.lock import DataLock

    window = build()
    panel = window.library_panel
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    window.input_panel.use_path(str(make_fake_image(tmp_path / "q.png", 20)))
    pump(qapp, lambda: window._refset is not None and window._analysis is not None, what="the search")
    settle(qapp)
    shown = window._refset
    with DataLock(window.data_dir):
        panel._remove_library("Poses")
        pump(qapp, lambda: not panel.removing, what="the refusal")
    assert "wait for it to finish" in panel.message.text() and panel.current_library() == "Poses"
    assert window._refset is shown


def test_a_library_is_removed_when_no_thread_can_be_started(qapp, tmp_path, monkeypatch, build):  # noqa: F811
    window = build()
    panel = window.library_panel
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    real = threading.Thread.start

    def start(self):
        if self.name in ("posematch-remove", "posematch-closing"):
            raise RuntimeError("can't start new thread")
        real(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    panel._remove_library("Poses")
    panel_was_removing = panel.removing
    pump(qapp, lambda: not panel.removing, what="the removal")
    assert panel_was_removing and panel.current_library() is None and panel.new_button.isEnabled()
    panel._remove_thread = threading.Thread(name="posematch-remove")
    panel.finish_removing()  # the window closes before the answer: nothing to wait for
    gate = threading.Event()
    gate.set()
    runner = SlowClose(gate)
    window.host._runner = runner
    window.host.set_engine("fake", "cpu", 5)
    assert runner.done.is_set() and window.host._closing == []
