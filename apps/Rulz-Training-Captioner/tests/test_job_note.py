"""The job note the window leaves for the launcher when a captioning job ends (docs/job-notes-contract.md)."""
import json
import os
import time

import pytest
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

import rulz_events


def _image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = QImage(16, 16, QImage.Format_RGB32)
    img.fill(QColor("green"))
    assert img.save(str(path))
    return str(path)


@pytest.fixture
def notes(monkeypatch, tmp_path):
    """A folder for notes (it exists, so the writer writes); every other test has none."""
    folder = tmp_path / "events"
    folder.mkdir()
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(folder))
    return folder


def _begin(win, tmp_path, engine=None, n=2, folder="holiday-set"):
    paths = [_image(tmp_path / folder / f"p{i}.png") for i in range(n)]
    win.model.add_paths(paths)
    QApplication.processEvents()
    win._begin_job(list(range(n)), engine or win.engine, "captioning")
    win.job_note["start"] -= 300  # ran five minutes
    return paths


def _read(folder):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.iterdir()) if p.suffix == ".json"]


def test_tests_write_nowhere_by_default():
    assert os.environ["RULZ_EVENTS_DIR"] == ""
    assert rulz_events.events_dir() is None


def test_finished_job_leaves_a_done_note(win, notes, tmp_path):
    paths = _begin(win, tmp_path)
    win.job_saved.update(paths)
    win._on_finished()
    (note,) = _read(notes)
    assert (note["app"], note["result"], note["title"], note["where"]) == ("training-captioner", "done", "holiday-set", "pc")
    assert note["done"] == 2 and note["failed"] == 0 and 299 <= note["seconds"] <= 310
    assert len(note["key"]) == 32


def test_failures_are_counted_and_nothing_saved_is_failed(win, notes, tmp_path):
    _begin(win, tmp_path)
    win.failures = 2
    win._on_finished()
    (note,) = _read(notes)
    assert note["result"] == "failed" and note["done"] == 0 and note["failed"] == 2


def test_stop_reason_is_failed_and_its_text_never_copied(win, notes, tmp_path, boxes):
    paths = _begin(win, tmp_path)
    win.job_saved.add(paths[0])
    win.engine.stop_reason = "No server responding at http://192.168.1.5:8080 secret-path C:\\x"
    win._on_finished()
    (note,) = _read(notes)
    assert note["result"] == "failed" and note["done"] == 1
    raw = next(notes.iterdir()).read_text(encoding="utf-8")
    assert "192.168" not in raw and "secret" not in raw


def test_the_note_is_there_before_the_warning_box_opens(win, notes, tmp_path, monkeypatch):
    """The box waits for you to come back to the PC; the note is what tells you to."""
    from PySide6.QtWidgets import QMessageBox

    _begin(win, tmp_path)
    win.engine.stop_reason = "No server responding"
    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: seen.append(len(_read(notes))))
    win._on_finished()
    assert seen == [1] and len(_read(notes)) == 1


def test_a_stop_by_the_user_writes_nothing(win, notes, tmp_path):
    _begin(win, tmp_path)
    win.stop_caption()
    win._on_finished()
    assert _read(notes) == []


def test_a_stop_of_a_vast_run_writes_nothing(win, notes, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    _begin(win, tmp_path, engine=win.vast)
    monkeypatch.setattr(win.vast, "cancel", lambda action: None)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: None)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: next(b for b in self.buttons() if b.text().replace("&", "") == "Stop"))
    win._stop_vast()
    assert win.job_note["stopped"]
    win._on_finished()
    assert _read(notes) == []


@pytest.mark.parametrize("how", ["stop_servers", "clear_list"])
def test_ending_a_job_another_way_writes_nothing_either(win, notes, tmp_path, monkeypatch, how):
    from PySide6.QtWidgets import QMessageBox

    _begin(win, tmp_path)
    win.failures = 1
    win.engine.active = win.run_managed = True
    monkeypatch.setattr(win.engine, "cancel", lambda: None)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    getattr(win, how)()
    win.engine.active = False
    win._on_finished()
    assert _read(notes) == []


def test_captions_kept_as_they_were_are_not_a_failure(win, notes, tmp_path):
    _begin(win, tmp_path)
    win._on_finished()  # nothing saved, nothing failed: every image kept the caption you typed meanwhile
    (note,) = _read(notes)
    assert note["result"] == "done" and note["done"] == 0


def test_a_new_job_clears_the_stop_flag(win, notes, tmp_path):
    _begin(win, tmp_path)
    win.stop_caption()
    paths = _begin(win, tmp_path, n=1)
    win.job_saved.update(paths)
    win._on_finished()
    assert len(_read(notes)) == 1


def test_vast_run_says_vast(win, notes, tmp_path):
    paths = _begin(win, tmp_path, engine=win.vast)
    win.job_saved.update(paths)
    win._on_finished()
    (note,) = _read(notes)
    assert note["where"] == "vast" and note["result"] == "done"


def test_recovery_download_writes_nothing(win, notes, tmp_path):
    paths = _begin(win, tmp_path, engine=win.vast)
    win.job_saved.update(paths)
    win.vast.recovering = True
    win._on_finished()
    assert _read(notes) == []


def test_late_signal_and_second_finish_write_nothing(win, notes, tmp_path):
    paths = _begin(win, tmp_path)
    win.job_saved.update(paths)
    win.engine.active = True  # the next job already started: a late signal of the old one
    win._on_finished()
    assert _read(notes) == []
    win.engine.active = False
    win._on_finished()
    win._on_finished()  # the note was used up with the first real end
    assert len(_read(notes)) == 1


def test_title_is_the_shared_folder_else_captions(win, tmp_path):
    a = _image(tmp_path / "one" / "a.png")
    b = _image(tmp_path / "two" / "b.png")
    assert win._job_title([a, b]) == tmp_path.name
    assert win._job_title([a]) == "one"
    assert win._job_title([]) == "Captions"


def test_a_job_under_a_minute_writes_nothing(win, notes, tmp_path):
    paths = _begin(win, tmp_path)
    win.job_note["start"] = time.time()
    win.job_saved.update(paths)
    win._on_finished()
    assert _read(notes) == []


def test_a_failing_writer_does_not_touch_the_job(win, notes, tmp_path, monkeypatch):
    paths = _begin(win, tmp_path)
    win.job_saved.update(paths)
    monkeypatch.setattr(rulz_events, "post_job_note", lambda *a, **k: 1 / 0)
    win._on_finished()  # must not raise
    assert not win.progress.isVisible() and not win.a_stop.isEnabled()
