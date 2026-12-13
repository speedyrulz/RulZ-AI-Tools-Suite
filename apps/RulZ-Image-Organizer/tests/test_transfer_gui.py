"""Copy to folder: the dialog, the Photos page entry points and the background job (offscreen)."""
import os
import time

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QDialog, QFileDialog


def _wait(qapp, cond, timeout=60):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.01)


def _photos(folder, n):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), np.uint8)).save(folder / f"q{i:02d}.jpg")
    return folder


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    if win.scanner.running:
        win.scanner.stop()
        _wait(qapp, lambda: not win.scanner.running)
    win.close()
    win.db.close()


def _loaded(qapp, window, folder):
    window.db.add_folder(str(folder))
    window.scanner.scan()
    _wait(qapp, lambda: not window.scanner.running, 120)
    _wait(qapp, lambda: not window._refresh_timer.isActive())
    window.navigate(window.PHOTOS)
    return [t.key for t in window.photos.grid.flat]


def _auto_accept(monkeypatch, dest, keep=None):
    """Stand-in for the folder dialog and for the Copy to folder dialog's exec(): picks ``dest``."""
    from rulz.ui import dialogs

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(dest))

    def run(self):
        self._browse()
        if keep is not None:
            self.keep.setChecked(keep)
        self.ok.click()
        return QDialog.Accepted

    monkeypatch.setattr(dialogs.TransferDialog, "exec", run)


def test_dialog_button_text_follows_the_tick_box_and_is_remembered(qapp, db, tmp_path, monkeypatch):
    from rulz.ui.dialogs import TransferDialog

    dlg = TransferDialog(None, db, 12)
    assert dlg.windowTitle() == "Copy to folder"
    assert dlg.keep.isChecked() and dlg.ok.text() == "Copy 12 photos"
    assert not dlg.ok.isEnabled()  # no folder chosen yet
    assert dlg.keep.text() == "Keep the originals where they are"
    copy_hint = dlg.hint.text()
    dlg.keep.setChecked(False)
    assert dlg.ok.text() == "Move 12 photos" and dlg.hint.text() != copy_hint
    assert "keep their names and tags" in dlg.hint.text() and "leave RulZ" in dlg.hint.text()
    dlg.keep.setChecked(True)
    assert dlg.ok.text() == "Copy 12 photos" and dlg.hint.text() == copy_hint
    assert TransferDialog(None, db, 1).ok.text() == "Copy 1 photo"

    dest = tmp_path / "dest"
    dest.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(dest))
    dlg.keep.setChecked(False)
    dlg.browse_btn.click()
    assert dlg.ok.isEnabled() and os.path.normcase(dlg.path.text()) == os.path.normcase(str(dest))
    dlg.ok.click()
    assert dlg.result_value == (os.path.normpath(str(dest)), False)

    again = TransferDialog(None, db, 3)  # the last choices come back
    assert not again.keep.isChecked() and again.ok.text() == "Move 3 photos"
    assert os.path.normcase(again.path.text()) == os.path.normcase(str(dest)) and again.ok.isEnabled()
    dest.rmdir()
    assert TransferDialog(None, db, 3).path.text() == ""  # a folder that is gone isn't offered


def test_selection_bar_copies_the_selected_photos(qapp, window, tmp_path, monkeypatch):
    ids = _loaded(qapp, window, _photos(tmp_path / "pics", 4))
    assert len(ids) == 4
    grid = window.photos.grid
    grid.selected = set(ids[:2])
    grid.selectionChanged.emit()
    assert window.photos.sel_bar.isVisibleTo(window.photos)
    names = [b.text() for b in window.photos.sel_bar.findChildren(type(window.photos.filter_btn))]
    assert "Copy to folder…" in names
    out = tmp_path / "out"
    _auto_accept(monkeypatch, out)
    infos = []
    from rulz.ui import dialogs

    monkeypatch.setattr(dialogs, "info", lambda *a: infos.append(a))
    next(b for b in window.photos.sel_bar.findChildren(type(window.photos.filter_btn))
         if b.text() == "Copy to folder…").click()
    assert not grid.selected  # cleared once the job started
    _wait(qapp, lambda: not window.scanner.running)
    _wait(qapp, lambda: not window._refresh_timer.isActive())
    assert len(os.listdir(out)) == 2
    assert window.db.one("SELECT COUNT(*) FROM photos")[0] == 4  # a copy outside the library: nothing changes
    assert all(os.path.exists(p["path"]) for p in window.db.q("SELECT path FROM photos"))
    assert "2 photos copied" in window.side_status.text()
    assert not infos  # nothing to report


def test_right_click_menu_acts_on_the_selection_or_the_one_photo(qapp, window, tmp_path, monkeypatch):
    ids = _loaded(qapp, window, _photos(tmp_path / "pics", 3))
    asked = []
    def fake_copy(picked, paths):
        assert set(paths) == set(picked)  # the paths the user saw go along, so a reused id is caught
        asked.append(sorted(picked))
        return True

    monkeypatch.setattr(window, "copy_photos", fake_copy)
    from PySide6.QtWidgets import QMenu

    from rulz.ui import photos_page

    class AutoMenu(QMenu):  # picks Copy to folder… instead of waiting for a click
        def exec(self, pos=None):
            next(a for a in self.actions() if a.text() == "Copy to folder…").trigger()

    monkeypatch.setattr(photos_page, "QMenu", AutoMenu)
    grid = window.photos.grid
    tiles = {t.key: t for t in grid.flat}
    grid.selected = {ids[0], ids[1]}
    window.photos._menu(tiles[ids[1]], QPoint(0, 0))  # clicked tile is selected: the whole selection
    assert asked[-1] == sorted([ids[0], ids[1]]) and not grid.selected
    grid.selected = {ids[0]}
    window.photos._menu(tiles[ids[2]], QPoint(0, 0))  # not selected: just that photo
    assert asked[-1] == [ids[2]]


def test_move_into_another_library_folder_keeps_names_through_the_real_job(qapp, window, tmp_path, monkeypatch):
    a, b = _photos(tmp_path / "a", 3), tmp_path / "b"
    b.mkdir()
    window.db.add_folder(str(b))
    ids = _loaded(qapp, window, a)
    # name someone on the first photo
    pid = ids[0]
    person = window.db.create_person("Mom")
    from rulz.faces import DetectedFace, FaceAttrs

    emb = np.ones(128, np.float32) / np.sqrt(128)
    fid = window.db.insert_face(pid, DetectedFace((0.1, 0.1, 0.3, 0.3), 0.9, emb, FaceAttrs()))
    window.db.x("UPDATE faces SET person_id=?, assigned_by='user' WHERE id=?", (person, fid))
    name = os.path.basename(window.db.photo(pid).path)
    _auto_accept(monkeypatch, b, keep=False)
    assert window.copy_photos([pid]) is True
    _wait(qapp, lambda: window.scanner.running)
    _wait(qapp, lambda: not window.scanner.running, 120)  # the move, then the scan that follows
    assert (b / name).exists() and not (a / name).exists()
    assert window.db.one("SELECT COUNT(*) FROM photos")[0] == 3
    assert window.db.photo(pid).path == str(b / name)
    assert window.db.one("SELECT person_id FROM faces WHERE id=?", (fid,))[0] == person
    assert window.db.one("SELECT name FROM people WHERE id=?", (person,))[0] == "Mom"


def test_skipped_photos_are_listed_in_a_dialog(qapp, window, tmp_path, monkeypatch):
    a = _photos(tmp_path / "pics", 3)
    ids = _loaded(qapp, window, a)
    gone = window.db.photo(ids[0]).path
    os.remove(gone)
    shown = []
    from rulz.ui import dialogs

    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    out = tmp_path / "out"
    _auto_accept(monkeypatch, out)
    window.copy_photos(ids)
    _wait(qapp, lambda: window.scanner.running or shown)
    _wait(qapp, lambda: not window.scanner.running)
    assert len(shown) == 1
    title, text = shown[0]
    assert "2 photos copied · 1 skipped" in text and os.path.basename(gone) in text and "missing" in text
    assert len(os.listdir(out)) == 2


def test_cancelling_the_dialog_starts_nothing(qapp, window, tmp_path, monkeypatch):
    ids = _loaded(qapp, window, _photos(tmp_path / "pics", 2))
    from rulz.ui.dialogs import TransferDialog

    monkeypatch.setattr(TransferDialog, "exec", lambda self: QDialog.Rejected)
    window.photos.grid.selected = set(ids)
    assert window.copy_photos(ids) is False
    window.photos._transfer(window.photos.grid.selected_tiles())
    assert window.photos.grid.selected == set(ids)  # still selected: nothing started
    assert not window.scanner.running


def test_controller_keeps_a_confirmed_transfer_on_stop_but_drops_scans(qapp, data_dir, tmp_path):
    from rulz.ui.worker import ScanController

    c = ScanController()
    c.queued = [("scan", None), ("regroup", None), ("transfer", ([1], "x", True)), ("remove", 5)]
    c.stop()
    assert [q[0] for q in c.queued] == ["transfer", "remove"]


class _Busy:  # stands in for a running scan thread, so jobs only queue
    job = "scan"
    stop_requested = False


def test_a_copy_outside_the_library_resumes_the_scan_it_interrupted(qapp, data_dir, tmp_path):
    from rulz.ui.worker import ScanController

    c = ScanController()
    c.thread = _Busy()
    c.transfer([1], str(tmp_path / "outside"), True, {1: "p.jpg"})
    assert c.thread.stop_requested
    assert [q[0] for q in c.queued] == ["transfer", "scan"]  # the stopped scan carries on afterwards
    assert c.queued[0][1] == ([1], str(tmp_path / "outside"), True, {1: "p.jpg"})


def test_a_copy_outside_the_library_with_no_scan_going_queues_none(qapp, data_dir, tmp_path):
    from rulz.ui.worker import ScanController

    c = ScanController()
    c.thread = _Busy()
    c.thread.job = "regroup"
    c.transfer([1], str(tmp_path / "outside"), True)
    assert [q[0] for q in c.queued] == ["transfer"]


def test_a_locked_library_still_starts_the_copy_and_a_scan(qapp, data_dir, tmp_path, monkeypatch):
    import sqlite3

    from rulz.ui import worker

    def locked(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(worker, "Database", locked)
    c = worker.ScanController()
    c.thread = _Busy()
    c.thread.job = "regroup"
    c.transfer([1], str(tmp_path / "out"), True)  # must not raise in the button's slot
    assert [q[0] for q in c.queued] == ["transfer", "scan"]


def test_a_transfer_that_cannot_open_the_library_reports_as_a_copy(qapp, data_dir, tmp_path, monkeypatch):
    from rulz.ui import worker

    monkeypatch.setattr(worker, "Database", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("locked")))
    t = worker._Thread("transfer", ([1], str(tmp_path), True, {}))
    got, done = [], []
    t.transferred.connect(lambda msg, problems: got.append(msg))
    t.done.connect(done.append)
    t.run()  # on this thread: the signals arrive directly
    assert got == ["Could not copy the photos: locked"] and done == got
