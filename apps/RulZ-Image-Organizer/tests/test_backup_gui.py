"""Backup and restore in the window (offscreen): the Backup card, Back up now, the weekly backup, Restore from backup,
and the first start after a restore."""
import json
import os
import time
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QPushButton

from rulz import backup, config
from rulz.ui import dialogs, library_page, worker
from test_scan_guard_gui import Dialogs, _library, _settle, _wait, asked, window  # noqa: F401 - fixtures


def _set_folder(window, path):
    path.mkdir(exist_ok=True)
    library_page.save_backup_setting("folder", str(path))
    window.navigate(window.LIBRARY)
    window.library.refresh_backup()
    return path


def _zips(folder):
    return sorted(p.name for p in folder.glob("*.zip"))


class _Running:
    stop_requested = False

    def __init__(self, job, arg=None):
        self.job, self.arg = job, arg


# ---- the card ------------------------------------------------------------------------------------------------------
def test_back_up_now_waits_for_a_folder(qapp, window, tmp_path, monkeypatch):
    window.navigate(window.LIBRARY)
    page = window.library
    assert not page.backup_btn.isEnabled() and page.backup_reason.text() == "Choose a backup folder first."
    assert not page.backup_open_btn.isEnabled() and page.backup_status.text() == "No backup yet"
    assert not page.weekly.isChecked() and page.keep_spin.value() == 5
    assert (page.keep_spin.minimum(), page.keep_spin.maximum()) == (1, 50)
    for w in (page.backup_choose_btn, page.weekly, page.keep_spin, page.restore_btn):
        assert w.focusPolicy() & Qt.TabFocus

    dest = tmp_path / "backups"
    dest.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(dest))
    page.backup_choose_btn.click()
    assert page.backup_path.text() == str(dest)
    assert page.backup_btn.isEnabled() and not page.backup_reason.text() and page.backup_open_btn.isEnabled()
    opened = []
    monkeypatch.setattr(os, "startfile", opened.append, raising=False)
    page.backup_open_btn.click()
    assert opened == [str(dest)]

    page.weekly.setChecked(True)
    page.keep_spin.setValue(2)
    assert library_page.backup_weekly() and library_page.backup_keep() == 2
    assert config.settings().value("backup/folder") == str(dest)  # on this PC, not in the library
    assert window.db.get_setting("backup/folder") is None
    page.refresh()
    assert page.weekly.isChecked() and page.keep_spin.value() == 2


def test_the_backup_card_comes_after_scanning(qapp, window):
    from PySide6.QtWidgets import QLabel

    titles = [w.text() for w in window.library.scroll_area.widget().findChildren(QLabel) if w.objectName() == "H2"]
    assert titles.index("Backup") == titles.index("Scanning") + 1


# ---- back up now ---------------------------------------------------------------------------------------------------
def test_back_up_now(qapp, window, asked, tmp_path):
    _library(qapp, window, tmp_path, n=3)
    dest = _set_folder(window, tmp_path / "backups")
    window.library.backup_btn.click()
    assert window.scanner.cancelable and window.job_cancel_btn.isVisibleTo(window)
    assert not window.library.backup_btn.isEnabled()
    _settle(qapp, window)
    assert len(_zips(dest)) == 1
    assert asked.titles == ["Back up library"]
    assert "Library backed up: 3 photos" in asked.seen[0][1] and f"Saved in {dest}" in asked.seen[0][1]
    assert window.library.backup_status.text().startswith("Last backup: 20")
    assert window.library.backup_btn.isEnabled()


def test_only_the_last_backups_stay(qapp, window, asked, tmp_path):
    _library(qapp, window, tmp_path, n=2)
    dest = _set_folder(window, tmp_path / "backups")
    library_page.save_backup_setting("keep", 2)
    for _ in range(3):
        window.back_up()
        _settle(qapp, window)
    assert len(_zips(dest)) == 2


def test_a_backup_that_fails_says_why(qapp, window, asked, tmp_path):
    dest = _set_folder(window, tmp_path / "backups")
    dest.rmdir()
    window.back_up()
    _settle(qapp, window)
    assert asked.titles == ["Back up library"] and "The backup folder can't be found" in asked.seen[0][1]
    assert window.library.backup_status.text() == "No backup yet"


# ---- every week ----------------------------------------------------------------------------------------------------
def _weekly(window, tmp_path, days_ago=None):
    dest = _set_folder(window, tmp_path / "backups")
    library_page.save_backup_setting("weekly", "true")
    if days_ago is not None:
        library_page.save_backup_setting("last", time.time() - days_ago * 86400)
    return dest


@pytest.mark.parametrize("days_ago, due", [(None, True), (8, True), (6, False), (-30, True)])
def test_when_the_weekly_backup_is_due(qapp, window, asked, tmp_path, days_ago, due):
    _library(qapp, window, tmp_path, n=2)
    dest = _weekly(window, tmp_path, days_ago)
    window.check_weekly_backup()
    _settle(qapp, window)
    assert len(_zips(dest)) == int(due)
    assert not asked.seen  # never a dialog
    if due:
        assert window._note == "Library backed up."
        assert time.time() - library_page.last_backup() < 60


def test_the_weekly_backup_is_off_until_ticked(qapp, window, tmp_path):
    _library(qapp, window, tmp_path, n=2)
    dest = _set_folder(window, tmp_path / "backups")
    window.check_weekly_backup()
    assert not window.scanner.running and not _zips(dest)


def test_a_folder_that_cant_be_reached_is_tried_again_later(qapp, window, asked, tmp_path):
    _library(qapp, window, tmp_path, n=2)
    dest = _weekly(window, tmp_path)
    dest.rmdir()
    window.check_weekly_backup()
    assert not window.scanner.running and not asked.seen
    assert "can't be reached" in window.library.backup_status.text()
    assert "weekly backup didn't work" in window._note
    window._note = ""
    window.check_weekly_backup()
    assert window._note == ""  # not every hour again
    dest.mkdir()
    window.check_weekly_backup()
    _settle(qapp, window)
    assert len(_zips(dest)) == 1 and window.library.backup_status.text().count("\n") == 0


def test_a_weekly_backup_that_fails_only_warns(qapp, window, asked, tmp_path, monkeypatch):
    _library(qapp, window, tmp_path, n=2)
    _weekly(window, tmp_path)

    def fail(*a, **k):
        raise backup.BackupError("There isn't enough room on the drive.")

    monkeypatch.setattr(backup, "create", fail)
    window.check_weekly_backup()
    _settle(qapp, window)
    assert not asked.seen and "weekly backup didn't work" in window._note
    assert window.library.backup_status.text() == (
        "No backup yet\nThe weekly backup didn't work: There isn't enough room on the drive.")


def test_a_cancelled_weekly_backup_waits_for_the_next_start(qapp, window, tmp_path):
    _library(qapp, window, tmp_path, n=2)
    _weekly(window, tmp_path)
    window._backed_up("cancelled", "The backup was cancelled. Nothing was saved.", True)
    window.check_weekly_backup()
    assert not window.scanner.running


def test_the_weekly_backup_is_looked_at_after_the_startup_scan_and_every_hour(qapp, window, tmp_path):
    dest = _weekly(window, tmp_path)
    assert window._backup_timer.isActive() and window._backup_timer.interval() == 3600_000
    _library(qapp, window, tmp_path, n=2)  # its scan is the first job that ends
    _wait(qapp, lambda: _zips(dest) and not window.scanner.running)


def test_no_weekly_backup_while_closing(qapp, window, tmp_path):
    _library(qapp, window, tmp_path, n=2)
    dest = _weekly(window, tmp_path)
    window._closing = True
    window.check_weekly_backup()
    assert not window.scanner.running and not _zips(dest)
    window._closing = False


def test_a_backup_takes_over_from_a_scan_that_carries_on(qapp, window, tmp_path):
    scan = window.scanner.thread = _Running("scan")
    window.scanner.back_up("x", 5)
    assert scan.stop_requested and [job for job, _ in window.scanner.queued] == ["backup", "scan"]
    assert window.scanner.backing_up
    window.scanner.thread, window.scanner.queued = None, []


def test_no_weekly_backup_while_the_library_has_no_photos(qapp, window, asked, tmp_path):
    dest = _weekly(window, tmp_path)
    window.check_weekly_backup()
    _wait_a_while(qapp, 0.3)  # the look at the folder is on a thread
    assert not window.scanner.running and not _zips(dest) and not asked.seen
    assert window.library.backup_status.text() == "No backup yet" and not window._note
    window.back_up()  # asked for by hand it is still made
    _settle(qapp, window)
    assert len(_zips(dest)) == 1


def test_unticking_weekly_drops_the_waiting_warning(qapp, window, asked, tmp_path):
    _library(qapp, window, tmp_path, n=2)
    dest = _weekly(window, tmp_path)
    dest.rmdir()
    window.check_weekly_backup()
    _wait(qapp, lambda: library_page.backup_problem())
    window.library.refresh_backup()
    assert "can't be reached" in window.library.backup_status.text()
    window.library.weekly.setChecked(False)
    assert not library_page.backup_problem() and not library_page.backup_weekly()
    assert window.library.backup_status.text() == "No backup yet"


def test_an_answer_about_the_folder_after_unticking_weekly_is_dropped(qapp, window, tmp_path):
    dest = _weekly(window, tmp_path)
    window.library.refresh_backup()
    window.library.weekly.setChecked(False)
    window._weekly_start(str(dest), False)
    assert not library_page.backup_problem()
    window._weekly_start(str(dest), True)
    assert not window.scanner.running


def _wheel(window, widget, delta):
    """The wheel turned over ``widget``, sent in at the window as a real one is: what a widget ignores moves on."""
    at = QPointF(widget.mapTo(window, widget.rect().center()))
    QTest.wheelEvent(window.windowHandle(), at, QPoint(0, delta))
    QApplication.processEvents()


def test_the_wheel_scrolls_past_the_keep_box(qapp, window, tmp_path):
    _set_folder(window, tmp_path / "backups")
    window.resize(window.minimumSize())
    qapp.processEvents()
    page = window.library
    spin, bar = page.keep_spin, page.scroll_area.verticalScrollBar()
    saved = config.settings().value("backup/keep")
    assert spin.focusPolicy() == Qt.StrongFocus  # not WheelFocus: scrolling past doesn't take the focus
    for focused in (False, True):
        for widget in (spin, spin.lineEdit()):  # the pointer is over the arrows or over the number
            for delta in (-120, 120):
                page.scroll_area.ensureWidgetVisible(spin)
                if focused:
                    spin.setFocus()
                qapp.processEvents()
                at = bar.value()
                _wheel(window, widget, delta)
                assert spin.value() == 5 and config.settings().value("backup/keep") == saved
                assert bar.value() != at  # the page moved instead
                assert focused or not spin.hasFocus()
    spin.stepUp()  # the arrows and the keys still change it
    assert library_page.backup_keep() == 6


@pytest.mark.parametrize("job, tip", [("backup", "Stop. Nothing is saved or changed."),
                                      ("check", "Stop. Nothing is saved or changed."),
                                      ("restore", "Stop. Nothing is saved or changed."),
                                      ("export_family", "Stop after the photo being worked on; what is done stays")])
def test_the_cancel_button_says_what_stopping_keeps(qapp, window, job, tip):
    # the other kind of job first: the text follows the job that starts
    try:
        for running in ("sidecars" if job in ("backup", "check", "restore") else "backup", job):
            window.scanner.thread = _Running(running)
            window._scan_started()
        assert window.job_cancel_btn.toolTip() == tip
    finally:
        window.scanner.thread = None  # a test that fails must not leave the fixture waiting for it


def test_the_backup_job_tells_prune_which_backup_is_new(qapp, window, asked, tmp_path, monkeypatch):
    _library(qapp, window, tmp_path, n=2)
    dest = _set_folder(window, tmp_path / "backups")
    calls = []
    monkeypatch.setattr(backup, "prune", lambda *a, **k: calls.append((a, k)) or [])
    window.back_up()
    _settle(qapp, window)
    (args, kwargs), = calls
    assert args == (str(dest), 5) and [os.path.basename(kwargs["new"])] == _zips(dest)


def test_duplicates_are_not_removed_while_a_restore_runs(qapp, window, asked, monkeypatch):
    page = window.duplicates
    looked = []
    monkeypatch.setattr(page.view, "requests", lambda: looked.append(1) or [])
    window.scanner.thread = _Running("restore", "x.zip")
    try:
        page.remove()
        assert asked.titles == ["A backup is being restored"] and not looked and not window.scanner.queued
    finally:
        window.scanner.thread = None


# ---- restore -------------------------------------------------------------------------------------------------------
def _made_backup(qapp, window, tmp_path, n=3):
    folder = _library(qapp, window, tmp_path, n=n)
    dest = tmp_path / "backups"
    dest.mkdir()
    return folder, dest, backup.create(dest).path


def _pick_file(monkeypatch, path):
    picked = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: picked.append(a) or (str(path), ""))
    return picked


def test_restore_asks_then_closes_to_finish(qapp, window, asked, tmp_path, data_dir, monkeypatch):
    _, dest, path = _made_backup(qapp, window, tmp_path)
    library_page.save_backup_setting("folder", str(dest))
    picked = _pick_file(monkeypatch, path)
    asked.answers = ["Restore"]
    window.navigate(window.LIBRARY)
    window.library.restore_btn.click()
    assert picked[0][2] == str(dest) and picked[0][3] == "RulZ backups (*.zip)"
    text = asked.seen[0][1]
    assert asked.titles == ["Restore this backup?"]
    assert f"Backup from {backup.inspect(path).date_text}: 3 photos, 0 people." in text
    for part in ("Your library as it is now is replaced", "before-restore-…", "never deletes that folder",
                 "Your photos are not touched", "RulZ restarts to finish"):
        assert part in text
    _wait(qapp, lambda: not window.scanner.running and not window.isVisible())
    assert window.restart_requested and not window.isEnabled()
    assert (data_dir / backup.MARKER).is_file()
    window.scanner.scan()  # no other job may start any more
    assert not window.scanner.running and window.scanner.restoring


def test_no_saying_no_to_the_restore(qapp, window, asked, tmp_path, data_dir, monkeypatch):
    _, _, path = _made_backup(qapp, window, tmp_path)
    _pick_file(monkeypatch, path)
    asked.answers = ["Cancel"]
    assert not window.restore_backup()
    assert not window.scanner.running and not (data_dir / backup.MARKER).exists()


def test_a_file_that_is_no_backup(qapp, window, asked, tmp_path, monkeypatch):
    path = tmp_path / "x.zip"
    path.write_bytes(b"not a zip")
    _pick_file(monkeypatch, path)
    assert not window.restore_backup()
    assert asked.seen == [("Restore from backup", "Restore from backup\n" + backup.NOT_OURS)]


@pytest.mark.parametrize("busy", ["job", "queued", "ai"])
def test_restore_is_refused_while_busy(qapp, window, asked, monkeypatch, busy):
    picked = _pick_file(monkeypatch, "x.zip")
    if busy == "job":
        window.scanner.thread = _Running("export_family")
    elif busy == "queued":
        window.scanner.thread, window.scanner.queued = _Running("scan"), [("regroup", None)]
    else:
        window.ai.job = SimpleNamespace(kind="tag")
    assert not window.restore_backup()
    assert asked.titles == ["Can't restore right now"] and not picked
    window.scanner.thread, window.scanner.queued, window.ai.job = None, [], None


def test_a_scan_is_stopped_and_not_started_again(qapp, window):
    scan = window.scanner.thread = _Running("scan")
    window.scanner.restore("x.zip")
    assert scan.stop_requested and window.scanner.queued == [("restore", "x.zip")]
    assert window._undo_blocked() == "Undo is paused while a backup is restored."
    window.scanner.thread, window.scanner.queued = None, []


def test_nothing_else_is_started_while_a_restore_runs(qapp, window, asked, tmp_path, monkeypatch):
    library_page.save_backup_setting("folder", str(tmp_path))
    window.scanner.thread = _Running("restore", "x.zip")
    picked = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: picked.append(1) or "")
    window.library.add_folder()
    assert not window.find_folder(1) and not window.back_up() and not window.write_sidecars()
    assert not window.copy_photos([1]) and not picked and not window.scanner.queued
    assert asked.titles == ["A backup is being restored"] * 5
    window.scanner.thread = None


def test_a_restore_that_fails_or_is_cancelled_says_so(qapp, window, asked, tmp_path, data_dir, monkeypatch):
    _, _, path = _made_backup(qapp, window, tmp_path)
    _pick_file(monkeypatch, path)

    def cancelled(src, progress, should_stop):
        while not should_stop():
            time.sleep(0.01)
        raise backup.Cancelled("The restore was cancelled. Your library wasn't changed.")

    monkeypatch.setattr(backup, "stage_restore", cancelled)
    asked.answers = ["Restore"]
    window.restore_backup()
    assert window.job_cancel_btn.isVisibleTo(window)
    window.job_cancel_btn.click()
    _settle(qapp, window)
    assert asked.seen[-1] == ("Restore from backup",
                              "Restore from backup\nThe restore was cancelled. Your library wasn't changed.")
    assert not window.restart_requested and window.isVisible() and window.isEnabled()
    assert not window.scanner.restoring


# ---- after a restore -----------------------------------------------------------------------------------------------
def _restored(tmp_path, lose=0):
    """A library that was backed up and restored; ``lose`` of its photos are gone. Returns (folder, outcome)."""
    from PIL import Image

    from rulz import scanner
    from rulz.db import Database
    from rulz.faces import FaceEngine

    folder = tmp_path / "pics"
    folder.mkdir()
    for i in range(14):
        Image.new("RGB", (80, 60), (i * 18, 40, 90)).save(folder / f"q{i:02d}.jpg")
    db = Database()
    db.add_folder(str(folder))
    scanner.full_scan(db, FaceEngine, lambda *a: None, lambda: None, lambda: False)
    db.close()
    (tmp_path / "backups").mkdir()
    backup.stage_restore(backup.create(tmp_path / "backups").path)
    outcome = backup.finish_restore()
    assert outcome.status == "done"
    for path in sorted(folder.iterdir())[:lose]:
        path.unlink()
    return folder, outcome


@pytest.fixture
def restarted(qapp, data_dir, monkeypatch):
    """``restarted(outcome)``: a window as app.py makes it, with restore_outcome set after."""
    monkeypatch.setenv("RULZ_THEME", "dark")
    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    windows = []

    def make(outcome=None):
        win = MainWindow()
        win.restore_outcome = outcome
        win.show()
        windows.append(win)
        return win

    yield make
    for win in windows:
        if win.scanner.running:
            win.scanner.stop()
            _wait(qapp, lambda: not win.scanner.running)
        win.close()
        win.db.close()


def _wait_a_while(qapp, seconds=0.6):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)


def test_after_a_restore_nothing_is_scanned_until_asked(qapp, asked, tmp_path, monkeypatch, restarted):
    folder, outcome = _restored(tmp_path, lose=2)
    scans = []
    real = worker.ScanController.scan
    monkeypatch.setattr(worker.ScanController, "scan", lambda self: scans.append(1) or real(self))
    asked.answers = ["Later"]
    win = restarted(outcome)
    _wait(qapp, lambda: asked.seen)
    _wait_a_while(qapp)
    assert not scans and not win.scanner.running
    text = asked.seen[0][1]
    assert asked.titles == ["Your library was restored"] and outcome.message in text
    assert f"{folder}: 12 of 14 photos found" in text
    win.close()

    # a restart before the first scan asks again, although there is no restore to report this time
    asked.answers = ["Scan now"]
    win = restarted(None)
    _wait(qapp, lambda: len(asked.seen) == 2)
    _settle(qapp, win)
    assert "Your library was restored from the backup of 20" in asked.seen[1][1] and len(scans) == 1
    assert win.db.get_setting("restore_scanned") == str(json.loads(win.db.get_setting(backup.RESTORED_KEY))["at"])
    assert all(config.thumb_path(p.id).is_file() for p in win.db.photos())
    win.close()

    # and after that it is an ordinary start
    win = restarted(None)
    _wait(qapp, lambda: len(scans) == 2)
    _settle(qapp, win)
    assert len(asked.seen) == 2


def test_scan_now_makes_the_thumbnails_again(qapp, asked, tmp_path, monkeypatch, restarted):
    _, outcome = _restored(tmp_path)
    asked.answers = [lambda dlg: (_no_find_button(dlg), dlg.scan_btn.click())]
    win = restarted(outcome)
    ids = [p.id for p in win.db.photos()]
    assert not any(config.thumb_path(i).exists() for i in ids)
    _wait(qapp, lambda: asked.seen)
    _settle(qapp, win, 0.5)
    assert all(config.thumb_path(i).is_file() for i in ids)
    assert not win.db.get_setting(backup.REBUILD_KEY)


def _no_find_button(dlg):
    assert not dlg.find_btns and "Find folder…" not in [b.text() for b in dlg.findChildren(QPushButton)]


def test_find_folder_after_a_restore(qapp, asked, tmp_path, monkeypatch, restarted):
    folder, outcome = _restored(tmp_path)
    new = tmp_path / "elsewhere"
    folder.rename(new)
    picks = iter(["", str(new)])  # the first time the picker is closed: the question comes back
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: next(picks))
    asked.answers = ["Find folder…", "Find folder…", "Use this folder"]
    win = restarted(outcome)
    _wait(qapp, lambda: len(asked.seen) == 3)
    _settle(qapp, win)
    assert asked.titles == ["Your library was restored", "Your library was restored", "Find folder"]
    assert f"{folder}: 0 of 14 photos found" in asked.seen[0][1]
    assert win.db.one("SELECT path FROM folders")[0] == str(new)
    assert win.db.get_setting("restore_scanned")  # the move queued a scan
    assert win.db.one("SELECT COUNT(*) FROM photos")[0] == 14


def test_the_restored_dialog_has_one_primary_button_and_scrolls(qapp, data_dir):
    rows = [(i, f"D:\\f{i}", 3, 4) for i in range(10)]
    dlg = dialogs.RestoredDialog(None, "Your library was restored.", rows, "photos")
    primary = [b.text() for b in dlg.findChildren(QPushButton) if b.property("primary")]
    assert primary == ["Scan now"] and dlg.scan_btn.isDefault() and len(dlg.find_btns) == 10
    assert dlg.labels[0].text() == "D:\\f0: 3 of 4 photos found"
    dlg.reject()
    assert dlg.choice == "later" and dlg.result() == QDialog.Rejected
