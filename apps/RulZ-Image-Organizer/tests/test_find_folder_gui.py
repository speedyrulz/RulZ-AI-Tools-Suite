"""Find folder (offscreen): the look at the new place, the question, the safety backup and the move."""
import os
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QPushButton

from rulz import backup, duplicates, relocate
from rulz.ui import dialogs, worker
from test_scan_guard_gui import Dialogs, _library, _settle, _wait, asked, window  # noqa: F401 - fixtures


def _move(tmp_path, folder, name="new", leave=0):
    """The folder gets a new name; ``leave`` of its files are lost on the way."""
    new = tmp_path / name
    for path in sorted(folder.iterdir())[:leave]:
        path.unlink()
    folder.rename(new)
    return new


def _pick(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(path))


def _folder(window):
    return window.db.one("SELECT id, path FROM folders")


def _paths(window):
    return sorted(r[0] for r in window.db.q("SELECT path FROM photos"))


def _safety(data_dir):
    folder = data_dir / worker.SAFETY_FOLDER
    return sorted(p.name for p in folder.glob("*.zip")) if folder.is_dir() else []


def _found(window):
    window.navigate(window.LIBRARY)
    window.library.list.setCurrentRow(0)
    window.library.find_btn.click()


def test_the_duplicates_page_forgets_what_names_the_old_places(qapp, window):
    page = window.duplicates
    page.found, page._searching, page.dirty = duplicates.Found([], [], 0), True, False
    stop = page._stop
    page.forget()
    assert stop.is_set() and page.found is None and not page._searching and page.dirty
    assert not any(v.groups for v in page.views) and page.bar.isHidden()


def test_the_safety_backup_tells_prune_which_one_is_new(qapp, window, asked, tmp_path, data_dir, monkeypatch):
    folder = _library(qapp, window, tmp_path)
    _pick(monkeypatch, _move(tmp_path, folder))
    calls = []
    monkeypatch.setattr(backup, "prune", lambda *a, **k: calls.append(k) or [])
    asked.answers = ["Use this folder"]
    _found(window)
    _settle(qapp, window)
    name, = _safety(data_dir)
    kwargs, = calls
    assert kwargs["prefix"] == worker.SAFETY_PREFIX and os.path.basename(kwargs["new"]) == name


def test_the_button_needs_a_folder_to_be_selected(qapp, window, asked, tmp_path):
    _library(qapp, window, tmp_path, n=3)
    window.navigate(window.LIBRARY)
    assert window.library.find_btn.text() == "Find folder…"
    window.library.list.setCurrentItem(None)
    window.library._sel()
    assert not window.library.find_btn.isEnabled()
    window.library.list.setCurrentRow(0)
    assert window.library.find_btn.isEnabled()
    assert window.library.find_btn.focusPolicy() & Qt.TabFocus


def test_a_moved_folder_is_found_and_used(qapp, window, asked, tmp_path, data_dir, monkeypatch):
    folder = _library(qapp, window, tmp_path)
    window.navigate(window.PHOTOS)
    new = _move(tmp_path, folder, leave=3)
    _pick(monkeypatch, new)
    window.duplicates.found = duplicates.Found([], [], 0)  # an answer about the old paths
    scans = []
    monkeypatch.setattr(window.scanner, "scan", lambda: scans.append(window.scanner.thread.job))
    asked.answers = ["Use this folder"]
    _found(window)
    _settle(qapp, window)

    assert asked.titles == ["Find folder"]
    text = asked.seen[0][1]
    assert f"11 of 14 photos found in {new}." in text
    assert "q00.jpg\nq01.jpg\nq02.jpg" in text and "more" not in text
    assert "Photos that weren't found keep their names; RulZ asks before it removes them." in text
    assert _folder(window)["path"] == str(new)
    assert all(p.startswith(str(new) + os.sep) for p in _paths(window)) and len(_paths(window)) == 14
    name, = _safety(data_dir)
    assert name.startswith(worker.SAFETY_PREFIX)
    info = backup.inspect(data_dir / worker.SAFETY_FOLDER / name)
    assert not info.has_faces and info.photos == 14
    assert scans == ["relocate"]  # queued behind the move
    assert window.duplicates.found is None
    _wait(qapp, lambda: str(new) in window.side_status.text(), 10)  # the note beside the library counts
    window.navigate(window.LIBRARY)
    assert window.library.list.item(0).text().startswith(str(new))
    photos, _tile = window.photos._photos_and_tiles()  # the timeline's cache of photos was read again
    assert photos and all(p.path.startswith(str(new)) for p in photos)


def test_many_missing_names_are_cut_short(qapp, data_dir):
    check = relocate.Check(1, "D:\\a", "E:\\a", total=40, found=25, missing=[f"m{i}.jpg" for i in range(15)])
    dlg = dialogs.FoundDialog(None, check, "photos")
    assert dlg.text.text() == "25 of 40 photos found in E:\\a."
    assert dlg.missing.text().split("\n") == [f"m{i}.jpg" for i in range(10)] + ["…and 5 more"]
    buttons = {b.text(): b for b in dlg.findChildren(QPushButton)}
    assert [t for t, b in buttons.items() if b.property("primary")] == ["Use this folder"]
    assert set(buttons) == {"Use this folder", "Cancel"}
    complete = dialogs.FoundDialog(None, relocate.Check(1, "a", "b", total=2, found=2), "photos")
    assert complete.missing is None


def test_cancel_changes_nothing(qapp, window, asked, tmp_path, data_dir, monkeypatch):
    folder = _library(qapp, window, tmp_path)
    new = _move(tmp_path, folder)
    _pick(monkeypatch, new)
    asked.answers = ["Cancel"]
    _found(window)
    _settle(qapp, window)
    assert asked.titles == ["Find folder"] and _folder(window)["path"] == str(folder) and not _safety(data_dir)


def test_a_folder_that_is_refused_says_why(qapp, window, asked, tmp_path, data_dir, monkeypatch):
    folder = _library(qapp, window, tmp_path)
    other = tmp_path / "empty"
    other.mkdir()
    _pick(monkeypatch, other)
    _found(window)
    _settle(qapp, window)
    assert asked.titles == ["Can't use that folder"]
    assert "Only 0 of the 14 photos and videos are there" in asked.seen[0][1]
    assert _folder(window)["path"] == str(folder) and not _safety(data_dir)


def test_without_a_safety_backup_nothing_is_moved(qapp, window, asked, tmp_path, monkeypatch):
    folder = _library(qapp, window, tmp_path)
    new = _move(tmp_path, folder)
    _pick(monkeypatch, new)

    def full(*a, **k):
        raise backup.BackupError("There isn't enough room on the drive.")

    monkeypatch.setattr(backup, "create", full)
    moved = []
    monkeypatch.setattr(relocate, "relocate", lambda *a, **k: moved.append(a))
    asked.answers = ["Use this folder"]
    _found(window)
    _settle(qapp, window)
    assert not moved and _folder(window)["path"] == str(folder)
    assert asked.titles == ["Find folder", "Couldn't move the folder"]
    assert "safety backup first, so nothing was changed. There isn't enough room" in asked.seen[1][1]


def test_only_the_last_safety_backups_stay(qapp, window, asked, tmp_path, data_dir, monkeypatch):
    here = _library(qapp, window, tmp_path)
    for i in range(5):
        here = _move(tmp_path, here, name=f"new{i}")
        _pick(monkeypatch, here)
        asked.answers = ["Use this folder"]
        _found(window)
        _settle(qapp, window)
        assert _folder(window)["path"] == str(here)
    assert len(_safety(data_dir)) == worker.SAFETY_KEEP


def test_a_second_look_for_the_same_folder_is_not_started(qapp, window, asked, tmp_path, monkeypatch):
    _library(qapp, window, tmp_path, n=3)
    folder_id = _folder(window)["id"]

    class Busy:
        job, arg, stop_requested = "check", (folder_id, "x"), False

    window.scanner.thread = Busy()
    picked = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: picked.append(1) or "")
    assert not window.find_folder(folder_id) and not picked
    window.scanner.thread = None


def test_the_look_takes_over_from_a_scan_that_carries_on(qapp, window, tmp_path, monkeypatch):
    class Scan:
        job, arg, stop_requested = "scan", None, False

    scan = window.scanner.thread = Scan()
    window.scanner.check_folder(1, "x")
    assert scan.stop_requested and [job for job, _ in window.scanner.queued] == ["check", "scan"]
    assert window.scanner.finding == {1}
    window.scanner.thread, window.scanner.queued = None, []


@pytest.mark.parametrize("job", ["relocate", "backup", "restore", "check"])
def test_closing_finishes_a_move_and_cancels_the_rest(qapp, window, job):
    class Running:
        arg, stop_requested = None, False

    running = window.scanner.thread = Running()
    running.job = job
    window.scanner.queued = [("relocate", None), ("backup", None), ("remove", 3), ("scan", None)]
    window.scanner.stop()
    assert running.stop_requested == (job != "relocate")
    assert window.scanner.queued == [("remove", 3)]
    window.scanner.thread, window.scanner.queued = None, []


def test_undo_is_blocked_while_a_folder_is_moved(qapp, window):
    class Running:
        job, arg, stop_requested = "relocate", None, False

    window.scanner.thread = Running()
    assert window._undo_blocked() == "Undo is paused while a folder is moved."
    Running.job = "check"
    assert window._undo_blocked() is None
    window.scanner.thread = None
