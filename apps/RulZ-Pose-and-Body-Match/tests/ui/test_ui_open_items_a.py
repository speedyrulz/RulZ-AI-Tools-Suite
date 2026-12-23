"""Open audit items O1 O2 O3 O7 O8 O9 of the UI: nothing slow on the UI thread (cards lookup, clearing,
closing), dialogs freed when they finish, no second decode for Compare, and an error log."""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QDialog

from posematch.engine.fake import make_fake_image
from posematch.library import ClearResult
from posematch.ui import app as app_module
from posematch.ui import handover, input_panel
from posematch.ui import main_window as mw
from posematch.ui.errors import HostError
from qtutil import pump, settle
from test_ui_compare import env, make_window  # noqa: F401 - fixtures of the compare tests
from test_ui_flow import (  # noqa: F401 - the fixtures and helpers of the flow tests
    CARDS,
    build,
    create_library,
    analyse,
    ready,
    reference_folder,
    search,
    windows,
)


def flush_deletes() -> None:
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()


# -- O1: the card lookup runs in a thread --------------------------------------------------------


def _gated_lister(gate: threading.Event, seen: list):
    def lister():
        seen.append(threading.current_thread())
        assert gate.wait(10)
        return list(CARDS)

    return lister


def test_o1_the_settings_dialog_opens_before_the_cards_are_listed(qapp, tmp_path, build):
    window = build()
    gate, seen = threading.Event(), []
    window._card_lister = _gated_lister(gate, seen)
    started = time.monotonic()
    window.open_settings()
    dialog = window.settings_dialog
    try:
        assert time.monotonic() - started < 3  # the lister is still waiting for its gate
        assert dialog.cards_pending() and dialog.cards == []
        assert "Looking up" in dialog.card_note.text() and not dialog.card_note.isHidden()
        assert not dialog.card_combo.isEnabled()
        assert dialog.values()["device"] == "auto"  # the saved card value, as Apply would send it
    finally:
        gate.set()
    pump(qapp, lambda: not dialog.cards_pending(), what="the cards")
    assert seen and all(t is not threading.main_thread() for t in seen)
    assert [c.name for c in dialog.cards] == [c.name for c in CARDS]
    assert dialog.card_combo.isEnabled() and dialog.card_note.isHidden()
    assert "4060" in dialog.card_combo.currentData()
    assert dialog.changed() == {}  # the late fill is not a change the user made
    dialog.reject()


def test_o1_apply_before_the_answer_keeps_the_saved_card_and_the_late_answer_is_dropped(qapp, tmp_path, build):
    window = build()
    gate, seen = threading.Event(), []
    window._card_lister = _gated_lister(gate, seen)
    got = []
    window.open_settings()
    dialog = window.settings_dialog
    dialog.applied.connect(got.append)
    dialog.theme_combo.setCurrentIndex(dialog.theme_combo.findData("light"))
    dialog.apply_button.click()  # works while the lookup is still on its way
    assert got == [{"theme": "light"}]
    gate.set()  # the answer comes after the dialog closed
    for thread in threading.enumerate():
        if thread.name == "posematch-cards":
            thread.join(10)
    settle(qapp, 0.2)
    flush_deletes()
    assert window.settings_dialog is None


def test_o1_the_lookup_thread_does_not_keep_a_closed_dialog_alive(qapp, tmp_path, build):
    """The lookup thread must hold no reference to the dialog: if it dropped the last one, Python
    would free the Qt dialog from that thread, which can crash the process."""
    import gc
    import weakref

    window = build()
    gate, seen = threading.Event(), []
    window._card_lister = _gated_lister(gate, seen)
    window.open_settings()
    ref = weakref.ref(window.settings_dialog)
    try:
        window.settings_dialog.reject()  # closes while nvidia-smi is still "running"
        flush_deletes()
        assert window.settings_dialog is None
        gc.collect()
        assert ref() is None  # freed on the UI thread, although the lookup is still waiting
    finally:
        gate.set()
    for thread in threading.enumerate():
        if thread.name == "posematch-cards":
            thread.join(10)
    settle(qapp, 0.2)  # the late answer arrives for no one and is ignored


def test_o1_a_card_chosen_after_the_fill_is_a_change(qapp, tmp_path, build):
    window = build()
    window.open_settings()
    dialog = window.settings_dialog
    pump(qapp, lambda: not dialog.cards_pending(), what="the cards")
    dialog.card_combo.setCurrentIndex(0)
    assert dialog.changed() == {"device": CARDS[0].name}
    dialog.reject()


def test_o1_a_failing_lookup_is_shown_and_the_saved_name_kept(qapp, tmp_path, build):
    def broken():
        raise RuntimeError("boom")

    window = build()
    window.settings.device = "RTX 4060 Ti"
    window._card_lister = broken
    window.open_settings()
    dialog = window.settings_dialog
    pump(qapp, lambda: not dialog.cards_pending(), what="the lookup")
    assert "boom" in dialog.card_note.text() and not dialog.card_note.isHidden()
    assert dialog.values()["device"] == "RTX 4060 Ti" and dialog.changed() == {}
    dialog.reject()


# -- O2: clearing runs in a thread ---------------------------------------------------------------


def _gated_clear(monkeypatch, result=ClearResult(1, 2, 1, True)):
    gate, seen = threading.Event(), []

    def clear(_data):
        seen.append(threading.current_thread())
        assert gate.wait(20)
        return result

    monkeypatch.setattr(mw, "clear_analyses", clear)
    return gate, seen


def test_o2_clearing_runs_in_a_thread_and_refuses_a_second_clear_and_an_index_run(
        qapp, tmp_path, build, monkeypatch):
    window = build()
    gate, seen = _gated_clear(monkeypatch)
    started = []
    monkeypatch.setattr(window.host, "start_index", lambda *a: started.append(a))
    began = time.monotonic()
    window._clear_results()
    try:
        assert time.monotonic() - began < 3
        assert window.clearing and window.note.text() == mw.CLEARING_NOTE
        window._clear_results()  # a second clear is refused
        assert window.note.text() == mw.CLEARING_BUSY_NOTE
        window._confirm_clear_results()
        assert window.clear_dialog is None
        window._start_index("Poses")  # an index run is refused
        assert started == [] and not window.library_panel.is_running()
        assert window.note.text() == mw.CLEARING_BUSY_NOTE
    finally:
        gate.set()
    pump(qapp, lambda: not window.clearing, what="the clearing to end")
    assert len(seen) == 1 and seen[0] is not threading.main_thread()
    assert window.note.text() == "Cleared 1 saved analysis and 1 thumbnail."
    window._start_index("Poses")
    assert len(started) == 1  # allowed again


def test_o2_an_error_in_the_thread_becomes_the_same_notes(qapp, tmp_path, build, monkeypatch):
    import sqlite3

    from posematch.library import LockHeldError

    window = build()
    for exc, text in (
        (LockHeldError("busy"), mw.CLEAR_BUSY_NOTE),
        (sqlite3.OperationalError("database is locked"), "The saved results could not be cleared: database is locked"),
        (PermissionError("denied"), "denied"),
    ):
        def boom(_data, exc=exc):
            raise exc

        monkeypatch.setattr(mw, "clear_analyses", boom)
        window._clear_results()
        pump(qapp, lambda: not window.clearing, what="the clearing to end")
        assert window.note.toolTip() == text


def test_o2_closing_waits_for_a_clearing_that_is_running(qapp, tmp_path, build, monkeypatch):
    window = build()
    gate, _seen = _gated_clear(monkeypatch)
    done = threading.Event()
    real = mw.clear_analyses

    def finishing(data):
        try:
            return real(data)
        finally:
            done.set()

    monkeypatch.setattr(mw, "clear_analyses", finishing)
    window._clear_results()
    threading.Timer(0.3, gate.set).start()
    window.close()
    assert done.is_set()  # close returned only after the clearing had finished
    reloads = []
    monkeypatch.setattr(window, "_reload_and_rescore", lambda *a, **k: reloads.append(a))
    settle(qapp, 0.2)  # the clearing's queued answer arrives after close
    assert reloads == []  # and does nothing: the engine is already shut down


def test_o9_two_threads_logging_at_once_lose_no_error(tmp_path, hooks):
    """Review fix: rotating and appending are serialized, so concurrent errors are all kept."""
    log = app_module.error_log_path(tmp_path)
    log.parent.mkdir(parents=True)
    log.write_text("x" * (app_module.ERROR_LOG_MAX_BYTES + 10), encoding="utf-8")
    start = threading.Barrier(8)

    def write(i):
        start.wait()
        app_module._append_error_log(tmp_path, f"error {i}", "trace")

    threads = [threading.Thread(target=write, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    text = log.read_text(encoding="utf-8")
    old = log.with_name(app_module.ERROR_LOG_NAME + ".1").read_text(encoding="utf-8")
    assert all(f"error {i}\n" in text + old for i in range(8))


# -- O3: dialogs are freed when they finish ------------------------------------------------------


def _count(window) -> int:
    flush_deletes()
    return len(window.findChildren(QDialog))


def test_o3_dialogs_do_not_pile_up_as_hidden_children(qapp, tmp_path, build):
    window = build()
    vram = HostError("not_enough_vram", "Not enough video memory", "No room.", "", "RTX", 1000, 3072,
                     (("RTX", 1000), ("Other", 9000)))
    other = HostError("other", "Something failed", "Plain words.")
    base = _count(window)
    for _ in range(10):
        window.open_settings()
        dialog = window.settings_dialog
        assert dialog.isVisible()
        pump(qapp, lambda: not dialog.cards_pending(), what="the cards")
        dialog.clear_button.click()
        confirm = window.clear_dialog
        assert confirm is not None and confirm.isVisible()
        confirm.cancel_button.click()
        assert window.clear_dialog is None
        dialog.reject()
        assert window.settings_dialog is None
        window._show_vram(vram)
        window.vram_dialog.cancel_button.click()
        assert window.vram_dialog is None
        window._show_message(other)
        window.message_dialog.ok_button.click()
        assert window.message_dialog is None
    assert _count(window) == base


def test_o3_confirm_clear_works_when_the_settings_dialog_is_gone(qapp, tmp_path, build):
    window = build()
    window.open_settings()
    window.settings_dialog.reject()
    assert window.settings_dialog is None
    window._confirm_clear_results()  # does not read a deleted dialog
    confirm = window.clear_dialog
    assert confirm.parent() is window
    confirm.cancel_button.click()


# -- O7: closing hides the window first ----------------------------------------------------------


def test_o7_close_hides_the_window_and_sets_a_wait_cursor_before_it_waits(qapp, tmp_path, build, monkeypatch):
    window = build()
    seen = []

    def snapshot(name):
        seen.append((name, window.isVisible(), QApplication.overrideCursor() is not None))

    real_shutdown = window.host.shutdown
    monkeypatch.setattr(window.host, "shutdown", lambda *a: (snapshot("host"), real_shutdown(*a))[1])
    monkeypatch.setattr(window.flipped_copies, "shutdown", lambda *a: snapshot("flipped"))
    waits = []
    monkeypatch.setattr(handover, "wait_for_jobs", lambda t: (snapshot("jobs"), waits.append(t))[0] or True)
    assert window.isVisible()
    window.close()
    assert seen == [("host", False, True), ("flipped", False, True), ("jobs", False, True)]
    assert waits == [60.0]  # the wait is not shortened
    assert QApplication.overrideCursor() is None


# -- O8: Compare does not decode the input again, and keeps the last reference --------------------


def test_o8_open_compare_uses_the_input_panels_image(qapp, tmp_path, ready, monkeypatch):
    window = ready
    query = make_fake_image(tmp_path / "query.png", 30)
    search(qapp, window, query)
    pump(qapp, window.input_panel.image_view.hasImage, what="the input preview")
    decoded = []
    real = input_panel.decode_preview
    monkeypatch.setattr(input_panel, "decode_preview", lambda path: (decoded.append(path), real(path))[1])
    window.open_compare(window.results.model.entries()[0])
    compare = window.compare
    assert compare.input_view.hasImage()  # at once, no decode
    assert compare.input_view.source_size() == (window._analysis.width, window._analysis.height)
    pump(qapp, compare.reference_view.hasImage, what="the reference")
    assert str(query) not in decoded
    assert len(decoded) == 1  # the reference only
    # no preview yet (the panel is still decoding a newer input): the compare view decodes it itself
    window.input_panel.image_view.setImage(None)
    compare.clear()
    window.open_compare(window.results.model.entries()[1])
    pump(qapp, compare.input_view.hasImage, what="the fallback decode")
    assert str(query) in decoded


def test_o8_the_same_reference_is_not_decoded_again_but_a_changed_file_is(qapp, env, make_window, monkeypatch):
    decoded = []
    real = input_panel.decode_preview
    monkeypatch.setattr(input_panel, "decode_preview", lambda path: (decoded.append(path), real(path))[1])
    window = make_window()
    a, b = env.entry("a_front.png"), env.entry("c_m60.png")
    window.show_entry(env.ctx(a))
    pump(qapp, lambda: window.reference_view.hasImage() and window.input_view.hasImage(), what="the images")
    assert decoded.count(a.path) == 1
    window.show_entry(env.ctx(a))
    assert window.reference_view.hasImage()  # shown at once from the kept copy
    settle(qapp, 0.2)
    assert decoded.count(a.path) == 1
    # the mirrored copy is made once as well
    window.reference_view.set_flipped(True)
    first = window.reference_view._flipped_image
    window.reference_view.show_people(window.reference_view._raw_people, 0)
    assert first is not None and window.reference_view._flipped_image is first
    # another file replaces the kept one, and A is decoded again
    window.show_entry(env.ctx(b))
    pump(qapp, lambda: decoded.count(b.path) == 1, what="B's decode")
    pump(qapp, lambda: window._ref_cache[0][0] == b.path, what="B to replace A")
    window.show_entry(env.ctx(a))
    pump(qapp, lambda: decoded.count(a.path) == 2, what="A's second decode")
    # a changed file (size and mtime) is decoded again
    settle(qapp, 0.1)
    make_fake_image(Path(a.path), 10, size=(100, 150))
    window.show_entry(env.ctx(a))
    pump(qapp, lambda: decoded.count(a.path) == 3, what="the changed file")


def test_o8_the_input_decode_still_happens_without_an_input_image(qapp, env, make_window, monkeypatch):
    decoded = []
    real = input_panel.decode_preview
    monkeypatch.setattr(input_panel, "decode_preview", lambda path: (decoded.append(path), real(path))[1])
    window = make_window()
    window.show_entry(env.ctx(env.entries[0]))
    pump(qapp, window.input_view.hasImage, what="the input")
    assert str(env.query_path) in decoded


def test_o8_a_given_input_image_is_shown_without_a_decode(qapp, env, make_window, monkeypatch):
    image, width, height = real_preview = input_panel.decode_preview(str(env.query_path))
    decoded = []
    monkeypatch.setattr(input_panel, "decode_preview", lambda path: (decoded.append(path), real_preview)[1])
    window = make_window()
    window.show_entry(env.ctx(env.entries[0], input_image=image))
    assert window.input_view.hasImage() and window.input_view.source_size() == env.size
    pump(qapp, window.reference_view.hasImage, what="the reference")
    assert str(env.query_path) not in decoded


# -- O9: errors are logged -----------------------------------------------------------------------


class FakeWindow:
    def __init__(self, fail: bool = False) -> None:
        self.notes: list[tuple[str, str]] = []
        self.fail = fail

    def show_note(self, tone: str, text: str) -> None:
        if self.fail:
            raise RuntimeError("deleted")
        self.notes.append((tone, text))


@pytest.fixture
def hooks(monkeypatch):
    """sys.excepthook and threading.excepthook are put back after the test; the 'previous' hooks
    are recorders, so nothing is printed."""
    sys_calls, thread_calls = [], []
    monkeypatch.setattr(sys, "excepthook", lambda *a: sys_calls.append(a))
    monkeypatch.setattr(threading, "excepthook", lambda a: thread_calls.append(a))
    return sys_calls, thread_calls


def _raise(text="bad"):
    try:
        raise ValueError(text)
    except ValueError:
        return sys.exc_info()


def test_o9_an_error_is_logged_noted_and_passed_on(tmp_path, hooks):
    sys_calls, _ = hooks
    window = FakeWindow()
    app_module.install_error_hooks(tmp_path, window)
    sys.excepthook(*_raise("first problem"))
    log = (tmp_path / "logs" / "errors.log").read_text(encoding="utf-8")
    assert "ValueError: first problem" in log and "Traceback" in log
    assert log.startswith("[") and " UTC]" in log.splitlines()[0]
    assert len(sys_calls) == 1  # the previous hook still ran
    assert len(window.notes) == 1 and window.notes[0][0] == "error"
    assert "errors.log" in window.notes[0][1]
    sys.excepthook(*_raise("second"))
    assert "second" in (tmp_path / "logs" / "errors.log").read_text(encoding="utf-8")  # appended


def test_o9_a_thread_error_is_logged_with_the_thread_name_and_no_note(tmp_path, hooks):
    _, thread_calls = hooks
    window = FakeWindow()
    app_module.install_error_hooks(tmp_path, window)

    def boom():
        raise KeyError("from a thread")

    thread = threading.Thread(target=boom, name="posematch-test-thread")
    thread.start()
    thread.join()
    log = (tmp_path / "logs" / "errors.log").read_text(encoding="utf-8")
    assert "posematch-test-thread" in log and "KeyError" in log
    assert len(thread_calls) == 1 and window.notes == []  # not on the UI thread: no widget is touched


def test_o9_the_log_moves_aside_when_it_is_large_and_one_old_copy_is_kept(tmp_path, hooks):
    app_module.install_error_hooks(tmp_path, None)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "errors.log").write_text("x" * (app_module.ERROR_LOG_MAX_BYTES + 10), encoding="utf-8")
    sys.excepthook(*_raise("after the move"))
    assert (logs / "errors.log.1").read_text(encoding="utf-8").startswith("xxx")
    assert "after the move" in (logs / "errors.log").read_text(encoding="utf-8")
    assert (logs / "errors.log").stat().st_size < 10_000
    (logs / "errors.log").write_text("y" * (app_module.ERROR_LOG_MAX_BYTES + 10), encoding="utf-8")
    sys.excepthook(*_raise("again"))
    assert (logs / "errors.log.1").read_text(encoding="utf-8").startswith("yyy")  # one old copy only
    assert sorted(p.name for p in logs.iterdir()) == ["errors.log", "errors.log.1"]


def test_o9_a_hook_never_raises(tmp_path, hooks):
    sys_calls, thread_calls = hooks
    blocked = tmp_path / "file"
    blocked.write_text("not a folder", encoding="utf-8")
    app_module.install_error_hooks(blocked, FakeWindow())  # the log folder cannot be made
    sys.excepthook(*_raise())
    assert len(sys_calls) == 1
    app_module.install_error_hooks(tmp_path, FakeWindow(fail=True))  # the window is gone
    sys.excepthook(*_raise("window gone"))
    assert "window gone" in (tmp_path / "logs" / "errors.log").read_text(encoding="utf-8")

    def broken_previous(*_a):
        raise RuntimeError("previous hook failed")

    sys.excepthook = broken_previous
    threading.excepthook = broken_previous
    app_module.install_error_hooks(tmp_path, None)
    sys.excepthook(*_raise("x"))  # no raise
    thread = threading.Thread(target=lambda: 1 / 0)
    thread.start()
    thread.join()


def test_o9_main_installs_the_hooks(qapp, tmp_path, monkeypatch, hooks):
    fake = FakeWindow()
    fake.data_dir, fake.warnings = tmp_path, []
    fake.show = lambda: None
    monkeypatch.setattr(app_module, "create_window", lambda argv: fake)
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)
    assert app_module.main([]) == 0
    assert sys.excepthook.__name__ == "sys_hook"
    sys.excepthook(*_raise("from main"))
    assert "from main" in (tmp_path / "logs" / "errors.log").read_text(encoding="utf-8")
