"""Regression tests of the 2026-12 audit: bulk edits over a caption another program changed (B7) and
their progress (P1), Stop with a request in flight (B8), Settings without GPUs (B9), adding text inside a
word (B10), the Hugging Face token after Cancel (B12), settings that can't be saved (B13), Stop as the
model finishes loading (B15)."""
import os
import threading
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from captioner import backend, config, edits, main_window, settings_dialog
from captioner.config import DEFAULT_SETTINGS
from captioner.edits import END, START, make_edit
from captioner.model import IDLE, QUEUED
from test_review_undo import _add, _dialog, _file


# ------------------------------------------------------------------ B7: a caption changed behind the app's back
def test_bulk_replace_leaves_a_caption_another_program_changed(win, boxes, tmp_path):
    _add(win, tmp_path, ["a cat sits", "a cat runs", "a dog"])
    (tmp_path / "0.txt").write_text("written elsewhere about a cat", encoding="utf-8")
    d = _dialog(win)
    d.find_box.setText("cat")
    d.text_box.setText("fox")
    d.run()
    assert _file(tmp_path, 0) == "written elsewhere about a cat"  # not "a fox sits"
    assert _file(tmp_path, 1) == "a fox runs"
    assert win.model.items[0]["caption"] == "written elsewhere about a cat"  # shown as it is on disk now
    assert "1 left as they are" in d.note.text() and "Changed 1 caption(s)" in d.note.text()
    assert "0.txt" in win.log_view.toPlainText()


def test_bulk_edit_checks_a_file_the_app_wrote_by_its_stamp(win, tmp_path):
    _add(win, tmp_path, ["a cat sits", "a cat runs"])
    win.model.set_caption(0, "a cat stands")  # the app wrote it: it has a stamp now
    (tmp_path / "0.txt").write_text("a longer caption written elsewhere", encoding="utf-8")
    changed, failed, skipped = win._apply_changes([(0, "x"), (1, "a fox runs")], "find and replace")
    assert (changed, failed, skipped) == (1, [], ["0.txt"])
    assert _file(tmp_path, 0) == "a longer caption written elsewhere" and _file(tmp_path, 1) == "a fox runs"


def test_clear_captions_leaves_a_changed_file_and_says_so(win, boxes, tmp_path):
    _add(win, tmp_path, ["one", "two"])
    (tmp_path / "1.txt").write_text("two, but edited elsewhere", encoding="utf-8")
    win.grid.selectAll()
    win._clear_selected_captions()
    assert _file(tmp_path, 0) == "" and _file(tmp_path, 1) == "two, but edited elsewhere"
    assert boxes == ["Clear captions", "Clear captions"]  # the question, then the report of the skipped file


def test_bulk_edit_still_writes_untouched_files(win, tmp_path):
    _add(win, tmp_path, ["a cat", "a cat", None])
    assert win._apply_changes([(0, "a fox"), (1, "a fox")], "find and replace") == (2, [], [])
    assert _file(tmp_path, 0) == _file(tmp_path, 1) == "a fox"


# ------------------------------------------------------------------ P1: waiting
def test_bulk_edit_waits_with_a_cursor_and_no_dialog_for_a_few(win, tmp_path, monkeypatch):
    _add(win, tmp_path, ["a", "b"])
    seen, made = [], []
    monkeypatch.setattr(main_window, "QProgressDialog", lambda *a, **k: made.append(a))
    real_set = win.model.set_caption

    def spy(*a, **k):
        seen.append(QApplication.overrideCursor() and QApplication.overrideCursor().shape())
        return real_set(*a, **k)
    monkeypatch.setattr(win.model, "set_caption", spy)
    win._apply_changes([(0, "x"), (1, "y")], "edit")
    assert seen == [Qt.WaitCursor, Qt.WaitCursor] and made == []
    assert QApplication.overrideCursor() is None  # given back


class FakeProgress:
    made = []

    def __init__(self, text, cancel, lo, hi, parent=None):
        self.hi, self.values, self.closed = hi, [], False
        self.on_value = None
        FakeProgress.made.append(self)

    def setValue(self, v):
        self.values.append(v)
        if self.on_value:
            self.on_value(v)

    def close(self):
        self.closed = True

    def __getattr__(self, name):  # setWindowTitle, setMinimumDuration…
        return lambda *a, **k: None


def test_many_captions_get_a_progress_dialog_and_rows_can_move_meanwhile(win, tmp_path, monkeypatch):
    n = main_window.PROGRESS_FROM + 20
    paths = _add(win, tmp_path, [f"cat {i}" for i in range(n)])
    FakeProgress.made = []
    monkeypatch.setattr(main_window, "QProgressDialog", FakeProgress)
    monkeypatch.setattr(main_window, "PROGRESS_EVERY", 10)

    def events(v):  # what the dialog's events can do: a row goes (rows after it move up)
        if v == 20:
            win.model.remove_rows([0])
    orig = FakeProgress.setValue

    def setvalue(self, v):
        orig(self, v)
        events(v)
    monkeypatch.setattr(FakeProgress, "setValue", setvalue)
    changes = [(i, f"dog {i}") for i in range(n)]
    changed, failed, skipped = win._apply_changes(changes, "find and replace")
    assert failed == [] and skipped == []
    p = FakeProgress.made[0]
    assert p.hi == n and p.values[0] == 0 and p.closed and p.values == sorted(p.values)
    assert len(win.model.items) == n - 1 and changed == n  # row 0 was removed after its group was written
    for i in range(n):  # every image got its own caption, not a neighbour's
        assert _file(tmp_path, i) == f"dog {i}", i


def test_undo_waits_while_a_bulk_edit_writes(win, tmp_path):
    _add(win, tmp_path, ["a"])
    win.model.set_caption(0, "b")
    win.writing = True
    win.undo()
    assert _file(tmp_path, 0) == "b"
    win.writing = False
    win.undo()
    assert _file(tmp_path, 0) == "a"


# ------------------------------------------------------------------ B8: Stop with a request in flight
def test_a_refused_caption_click_says_what_stop_waits_for(win, tmp_path, monkeypatch):
    path = _add(win, tmp_path, ["one"])[0]
    release = threading.Event()

    def blocked(*a, **k):
        release.wait(10)
        raise backend.Stopped("stopped")
    monkeypatch.setattr(backend, "request_with_retry", blocked)
    monkeypatch.setattr(backend, "encode_image", lambda p, side: "x")
    ep = {"url": "http://127.0.0.1:9/v1", "model": "m", "slots": 1, "name": "ep"}
    win.engine.start([path], [ep], "", "", dict(DEFAULT_SETTINGS))
    try:
        deadline = time.time() + 5
        while win.engine.in_flight < 1 and time.time() < deadline:
            time.sleep(0.01)
        assert win.engine.in_flight == 1 and not win.engine.stopping
        win.stop_caption()
        assert win.engine.active and win.engine.stopping  # the request is still out there
        win.statusBar().clearMessage()
        win.caption("all")
        assert "Stopping: waiting for 1 request(s)" in win.statusBar().currentMessage()
    finally:
        release.set()
        deadline = time.time() + 5
        while win.engine.active and time.time() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)
    assert not win.engine.active and win.engine.in_flight == 0 and not win.engine.stopping


# ------------------------------------------------------------------ B9
def test_settings_without_detected_gpus_keep_the_saved_choice(monkeypatch):
    monkeypatch.setattr(settings_dialog, "detect_gpus", lambda: [])  # nvidia-smi timed out
    dlg = settings_dialog.SettingsDialog(dict(DEFAULT_SETTINGS, gpus=[0, 1]))
    assert dlg.result_settings()["gpus"] == [0, 1]


# ------------------------------------------------------------------ B10
@pytest.mark.parametrize("caption, text, new", [
    ("apple on table", "a ", "a apple on table"),
    ("Theodore sits", "The ", "The Theodore sits"),
    ("a man", "a ", "a man"),                      # a real start stays skipped
    ("The man", "the ", "The man"),
    ("OHWX,a man", "ohwx, ", "OHWX,a man"),         # the documented case
    ("ohwx", "ohwx", "ohwx"),                      # the whole caption
    ("ohwxman", "ohwx, ", "ohwx, ohwxman"),         # not there: the text has a comma where the caption has "m"
])
def test_adding_at_the_start_needs_a_word_boundary(caption, text, new):
    assert make_edit(START, text=text)(caption)[0] == new


@pytest.mark.parametrize("caption, text, new", [
    ("a tomcat", " cat", "a tomcat cat"),
    ("a cat", " cat", "a cat"),
    ("film grain", ", film grain", "film grain, film grain"),
    ("sunny, film grain", ", film grain", "sunny, film grain"),
    ("cat", "cat", "cat"),
])
def test_adding_at_the_end_needs_a_word_boundary(caption, text, new):
    assert make_edit(END, text=text)(caption)[0] == new


# ------------------------------------------------------------------ B12
class FakeVastDialog:
    saved_key = None

    def deleteLater(self):
        pass

    class _Token:
        def __init__(self, v):
            self.v = v

        def text(self):
            return self.v

    def __init__(self, s, n_sel, n_all, parent=None):
        self.hf_token = self._Token("hf_typed_token")

    def exec(self):
        return self.result

    def job(self):  # not reached when cancelled
        raise AssertionError("no job after Cancel")


def test_hf_token_is_saved_only_when_the_vast_dialog_is_accepted(win, monkeypatch):
    saved = []
    monkeypatch.setattr(main_window.config, "save_settings", lambda s: saved.append(dict(s)) or True)
    monkeypatch.setattr(main_window, "VastDialog", FakeVastDialog)
    win.s["hf_token"] = ""
    FakeVastDialog.result = 0  # Cancel
    win.caption_on_vast()
    assert saved == [] and win.s["hf_token"] == ""


# ------------------------------------------------------------------ B13
def test_save_retries_a_replace_another_program_blocks(tmp_path, monkeypatch):
    target = tmp_path / "settings.json"
    monkeypatch.setattr(config, "APP_DIR", tmp_path)
    monkeypatch.setattr(config, "_protected", set())
    monkeypatch.setattr(config, "REPLACE_WAIT", 0.001)
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(13, "in use")
        return real(src, dst)
    monkeypatch.setattr(config.os, "replace", flaky)
    assert config._save(target, {"a": 1}) is True and len(calls) == 3
    assert target.read_text(encoding="utf-8").count('"a": 1') == 1
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_save_that_cannot_replace_returns_false_and_leaves_no_temp_file(tmp_path, monkeypatch):
    target = tmp_path / "settings.json"
    target.write_text('{"old": true}', encoding="utf-8")
    monkeypatch.setattr(config, "APP_DIR", tmp_path)
    monkeypatch.setattr(config, "_protected", set())
    monkeypatch.setattr(config, "REPLACE_WAIT", 0.001)

    def blocked(src, dst):
        raise PermissionError(13, "in use")
    monkeypatch.setattr(config.os, "replace", blocked)
    assert config._save(target, {"a": 1}) is False
    assert target.read_text(encoding="utf-8") == '{"old": true}'
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_save_on_a_full_disk_returns_false(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "APP_DIR", tmp_path)
    monkeypatch.setattr(config, "_protected", set())

    def full(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(config.json, "dump", full)
    assert config._save(tmp_path / "settings.json", {"a": 1}) is False
    assert list(tmp_path.iterdir()) == []


def test_closing_still_stops_the_servers_when_saving_fails(win, monkeypatch):
    from PySide6.QtGui import QCloseEvent
    stopped = []

    def boom(s):
        raise OSError("disk")
    monkeypatch.setattr(main_window.config, "save_settings", boom)
    monkeypatch.setattr(win.servers, "stop", lambda: stopped.append("servers"))
    monkeypatch.setattr(win.engine, "cancel", lambda: stopped.append("engine"))
    with pytest.raises(OSError):  # the error is not hidden, but nothing is left running
        win.closeEvent(QCloseEvent())
    assert stopped == ["engine", "servers"]


# ------------------------------------------------------------------ B15
def test_stop_as_the_model_finishes_loading_unqueues_the_rows(win, tmp_path, monkeypatch):
    _add(win, tmp_path, ["a", "b"])
    win.model.set_statuses([0, 1], QUEUED)
    monkeypatch.setattr(win.servers, "running", lambda: True)
    win.pending_job = None  # Stop cleared it
    win.starting = True
    win._servers_ready([])
    assert [it["status"] for it in win.model.items] == [IDLE, IDLE]
    assert not win.a_stop.isEnabled()


# ------------------------------------------------------------------ fixes from the review of the audit diff
def test_bulk_edit_leaves_a_caption_it_cannot_read(win, tmp_path, monkeypatch):
    """A file another program changed and that can't be read now: what it holds is unknown, so it is not
    written over (it was, when a failed read counted as "unchanged")."""
    from captioner import model as model_mod
    _add(win, tmp_path, ["a cat sits", "a cat runs"])
    (tmp_path / "0.txt").write_text("changed elsewhere, a cat", encoding="utf-8")  # its stamp no longer matches
    real = model_mod.read_caption

    def locked(path):
        if os.path.basename(str(path)).startswith("0."):
            raise PermissionError(13, "locked", str(path))
        return real(path)
    monkeypatch.setattr(model_mod, "read_caption", locked)
    changed, failed, skipped = win._apply_changes([(0, "a fox sits"), (1, "a fox runs")], "find and replace")
    assert changed == 1 and len(failed) == 1 and "left as it is" in failed[0] and skipped == []
    assert _file(tmp_path, 0) == "changed elsewhere, a cat" and _file(tmp_path, 1) == "a fox runs"


def test_a_caption_that_arrives_while_a_bulk_edit_saves_is_kept(win, tmp_path, monkeypatch):
    """The progress dialog lets events in: a job's caption for a later image can land meanwhile. The bulk
    text was planned from the old caption, so it must not replace the new one."""
    n = main_window.PROGRESS_FROM + 20
    _add(win, tmp_path, [f"cat {i}" for i in range(n)])
    FakeProgress.made = []
    monkeypatch.setattr(main_window, "QProgressDialog", FakeProgress)
    monkeypatch.setattr(main_window, "PROGRESS_EVERY", 10)
    last = n - 1
    orig = FakeProgress.setValue

    def setvalue(self, v):
        orig(self, v)
        if v == 20:  # a job's caption for the last image is saved now
            win.model.set_caption(last, "a fresh caption from the model")
    monkeypatch.setattr(FakeProgress, "setValue", setvalue)
    changed, failed, skipped = win._apply_changes([(i, f"dog {i}") for i in range(n)], "find and replace")
    assert failed == [] and skipped == [f"{last}.txt"] and changed == n - 1
    assert _file(tmp_path, last) == "a fresh caption from the model"
    assert _file(tmp_path, 0) == "dog 0" and _file(tmp_path, last - 1) == f"dog {last - 1}"


@pytest.mark.parametrize("action,text,caption", [(START, "cat ", "cat_woman on a roof"),
                                                 (END, " cat", "a photo of a tom_cat")])
def test_an_underscore_belongs_to_the_word(action, text, caption):
    new, n = make_edit(action, text=text)(caption)
    assert n == 1 and new != caption


def test_a_caption_deleted_elsewhere_is_shown_as_having_no_file(win, tmp_path):
    """The bulk edit leaves it alone; the list must not think the file is still there (an undo would then
    write an empty file instead of leaving none)."""
    _add(win, tmp_path, ["a cat sits", "a cat runs"])
    (tmp_path / "0.txt").unlink()
    changed, failed, skipped = win._apply_changes([(0, "a fox sits"), (1, "a fox runs")], "find and replace")
    assert (changed, failed, skipped) == (1, [], ["0.txt"])
    assert not (tmp_path / "0.txt").exists()
    assert win.model.items[0]["caption"] == "" and win.model.items[0]["has_file"] is False
