"""Optimization audit of 2026-12, the window: nothing is loaded, scored or restarted without a
reason, and closed or cleared things are freed."""

from __future__ import annotations

import gc
import threading
import weakref

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QFileDialog

from posematch.engine.fake import make_fake_image
from posematch.engine.worker_client import EngineWorker
from posematch.library import add_sources
from posematch.ui import input_panel as input_panel_module
from posematch.ui.dialogs import LibraryDialog
from posematch.ui.input_panel import _PreviewJobs
from posematch.ui.library_panel import LibraryPanel
from posematch.ui.settings import Settings

from qtutil import pump, settle
from test_ui_flow import (  # noqa: F401 - fixtures
    _mirrored_entry, _open, build, create_library, ready, reference_folder, search, windows,
)


def _free(qapp):
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


# -- the idle time ---------------------------------------------------------------------------------


def test_a_new_idle_time_keeps_the_engine_the_results_and_the_input(qapp, tmp_path, ready):  # noqa: F811
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    engine, runner, generation = window.engines[0], window.host._runner, window.host.generation
    calls, rows, analysis = engine.analyse_calls, window.results.model.rowCount(), window._analysis
    window.open_settings()
    window.settings_dialog.idle_spin.setValue(9)
    window.settings_dialog.apply_button.click()
    settle(qapp, 0.3)
    assert window.idle_minutes == 9 and window.settings.idle_minutes == 9
    assert window.host._runner is runner and window.host.generation == generation and runner.is_loaded
    assert engine.analyse_calls == calls
    assert window._analysis is analysis and window.results.model.rowCount() == rows > 0


def test_a_new_idle_time_reaches_the_running_worker_and_the_next_one(qapp, tmp_path, build):  # noqa: F811
    made = []

    def factory(name, device, idle_s):
        made.append(EngineWorker(name, device, idle_unload_s=idle_s))
        return made[-1]

    window = build(factory=factory)
    window.host.set_idle_minutes(7)  # no engine yet
    runner = window.host._runner_for(window.host.generation)
    assert made == [runner] and runner._idle_s == 420
    window.host.set_idle_minutes(3)
    assert window.host._runner is runner and runner._idle_s == 180


# -- the library panel -------------------------------------------------------------------------------


def test_removing_a_library_or_a_source_sends_one_signal(qapp, tmp_path):
    make_fake_image(tmp_path / "refs" / "a.png", 0)
    make_fake_image(tmp_path / "more" / "b.png", 0)
    for name in ("A", "B"):
        add_sources(tmp_path / "data", name, [tmp_path / "refs", tmp_path / "more"])
    panel = LibraryPanel(tmp_path / "data", Settings(), "fake-v1", "fake")
    seen = []
    panel.library_selected.connect(lambda name: seen.append(("selected", name)))
    panel.library_edited.connect(lambda: seen.append(("edited", None)))
    panel.sources.setCurrentRow(0)
    panel.remove_selected_source()
    assert seen == [("edited", None)] and panel.sources.count() == 1
    seen.clear()
    panel._remove_library("A")
    pump(qapp, lambda: not panel.removing, what="the removal")
    assert seen == [("selected", "B")]
    seen.clear()
    panel._remove_library("B")
    pump(qapp, lambda: not panel.removing, what="the removal")
    assert seen == [("selected", "")] and panel.current_library() is None


def test_the_pickers_of_the_library_dialog_are_freed(qapp, tmp_path):
    (tmp_path / "x").mkdir()
    dialog = LibraryDialog(tmp_path / "data")
    dialog.open()
    for _ in range(5):
        dialog.pick_folder()
        assert dialog.picker is not None and dialog.picker.isVisible()
        dialog.picker.reject()
        assert dialog.picker is None
        _free(qapp)
    dialog.pick_folder()
    dialog.picker.setDirectory(str(tmp_path / "x"))
    dialog.picker.accept()  # the chosen folder arrives before the picker goes
    _free(qapp)
    assert dialog.picker is None and dialog.findChildren(QFileDialog) == []
    assert dialog.paths() == [str(tmp_path / "x")]
    dialog.reject()
    dialog.deleteLater()


# -- the compare view ----------------------------------------------------------------------------------


def test_a_closed_compare_view_is_not_scored_and_is_right_when_opened_again(qapp, tmp_path, ready, monkeypatch):  # noqa: F811
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    compare = _open(qapp, window, _mirrored_entry(window))
    compare.close()
    scored, asked = [], []
    real = compare.update_scoring
    monkeypatch.setattr(compare, "update_scoring", lambda *a: (scored.append(a), real(*a))[1])
    monkeypatch.setattr(window.flipped_copies, "request", asked.append)
    value = window.controls.pose_slider.value()
    window.controls.pose_slider.setValue(value - 20 if value >= 20 else value + 20)
    settle(qapp, 0.3)
    assert scored == [] and asked == []
    pump(qapp, lambda: window.results.model.rowCount() > 0, what="the new ranking")
    entry = window.results.model.entries()[0]
    _open(qapp, window, entry)
    assert abs(compare.current_score().total - entry.total) < 0.01  # with the new weights
    window.controls.pose_slider.setValue(value)
    settle(qapp, 0.3)
    assert scored  # an open one follows the slider


# -- what the waiting threads keep ----------------------------------------------------------------------


def test_the_scoring_thread_keeps_no_set_or_result(qapp, tmp_path, ready):  # noqa: F811
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    refset, result = weakref.ref(window._refset), weakref.ref(window.results._result)
    assert refset() is not None and result() is not None
    window._invalidate()
    window.results.clear()
    settle(qapp, 0.2)
    gc.collect()
    assert refset() is None and result() is None
    assert window.host._last_comparison._last is None


def test_the_preview_thread_keeps_no_picture(monkeypatch):
    class Picture:
        pass

    pictures = []

    def decode(_path):
        picture = Picture()
        pictures.append(weakref.ref(picture))
        return picture, 1, 1

    monkeypatch.setattr(input_panel_module, "decode_preview", decode)
    sent = threading.Event()
    jobs = _PreviewJobs(lambda *_a: sent.set())
    jobs.submit(1, "a.png")
    assert sent.wait(10)
    for _ in range(200):
        if pictures[0]() is None:
            break
        threading.Event().wait(0.02)
    assert pictures[0]() is None
    jobs.close()
    jobs._thread.join(10)
    assert not jobs._thread.is_alive()
