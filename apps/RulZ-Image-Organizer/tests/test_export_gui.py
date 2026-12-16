"""Export training set, Export for family tree and Write XMP sidecars: menus, dialogs and the background jobs
(offscreen)."""
import os
import time

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QDialog, QFileDialog, QMenu

from rulz import export, xmp
from rulz.faces import DetectedFace, FaceAttrs

EMB = np.ones(128, np.float32) / np.sqrt(128)


def _wait(qapp, cond, timeout=60):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def _delete_left_dialogs(qapp):
    """Dialogs a test made and left open are deleted while the app still runs: left for Python's exit, one can be
    destroyed after the QApplication, and the test process then exits with an error code although every test
    passed."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    before = {id(w) for w in QApplication.topLevelWidgets()}
    yield
    for w in QApplication.topLevelWidgets():
        if id(w) not in before and isinstance(w, QDialog):
            w.close()
            w.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)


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


def _library(window, tmp_path, name="Anna", n=3, named=True):
    """Photos on disk and in the library, each with one face of one person (no scan needed)."""
    db = window.db
    folder = tmp_path / "pics"
    folder.mkdir(parents=True, exist_ok=True)
    db.add_folder(str(folder))
    fid = db.one("SELECT id FROM folders WHERE path=?", (str(folder),))[0]
    person = db.create_person(name if named else None)
    ids = []
    for i in range(n):
        path = folder / f"p{i}.jpg"
        Image.new("RGB", (1600, 1200), (100 + i, 90, 160)).save(path)
        st = path.stat()  # as the scan saw it: the exports and sidecars skip a file that changed since
        pid = db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, width, height, taken_at, faces_done) "
                   "VALUES(?,?,?,?,?,?,?,?,1)",
                   (fid, str(path), st.st_size, st.st_mtime, f"fp{i}", 1600, 1200, 1_600_000_000 + i * 86400)
                   ).lastrowid
        face = db.insert_face(pid, DetectedFace((0.4, 0.3, 0.2, 0.25), 0.9, EMB, FaceAttrs()))
        db.x("UPDATE faces SET person_id=?, assigned_by='user' WHERE id=?", (person, face))
        ids.append(pid)
    window.data_changed()
    return person, ids


class AutoMenu(QMenu):
    """Records its entries instead of waiting for a click; ``pick`` is the text to trigger (or None)."""
    seen: list = []
    pick = None

    def exec(self, pos=None):
        AutoMenu.seen = [(a.text(), a.isEnabled()) for a in self.actions() if a.text()]
        if AutoMenu.pick:
            next(a for a in self.actions() if a.text() == AutoMenu.pick).trigger()


# ---- the dialogs ------------------------------------------------------------------------------------------------
def test_training_dialog_defaults(qapp, window, tmp_path):
    from rulz.ui.dialogs import TrainingExportDialog

    person, _ = _library(window, tmp_path, "Anna Smith", 3)
    base = tmp_path / "exports"
    base.mkdir()
    window.db.set_setting("export_dir", str(base))
    dlg = TrainingExportDialog(None, window.db, window.db.person(person))
    assert dlg.windowTitle() == "Export training set"
    assert os.path.normcase(dlg.path.text()) == os.path.normcase(str(base / "Anna Smith"))  # a new folder named after them
    assert dlg.crop.current() == 0 and dlg.crop.buttons[0].text() == "Face and shoulders"
    assert [b.text() for b in dlg.crop.buttons] == ["Face and shoulders", "Whole photo"]
    assert [b.text() for b in dlg.size.buttons] == ["768", "1024", "1536", "Original"] and dlg.size.current() == 1
    assert not dlg.only_alone.isChecked() and not dlg.only_confirmed.isChecked() and not dlg.write_txt.isChecked()
    assert dlg.trigger.text() == "" and not dlg.trigger.isEnabled()
    assert "Training Captioner" in dlg.help.text()  # captioning stays in the other app
    opts = dlg.options()
    assert opts == export.TrainingOptions(crop="face", size=1024, only_alone=False, only_confirmed=False,
                                          write_txt=False, trigger="")
    assert dlg.ok.isEnabled() and dlg.ok.text() == "Export"
    assert dlg.count.text() == "About 3 images will be made."


def test_training_dialog_options_and_count_follow_the_boxes(qapp, window, tmp_path):
    from rulz.ui.dialogs import TrainingExportDialog

    person, ids = _library(window, tmp_path, "Anna", 3)
    window.db.x("UPDATE faces SET assigned_by='auto' WHERE photo_id=?", (ids[0],))
    dlg = TrainingExportDialog(None, window.db, window.db.person(person))
    dlg.only_confirmed.setChecked(True)
    assert "About 2 images" in dlg.count.text()
    dlg.write_txt.setChecked(True)
    assert dlg.trigger.isEnabled()
    dlg.trigger.setText(" anna_person ")
    dlg.size.set_current(3)
    dlg.crop.set_current(1)
    dlg.only_alone.setChecked(True)
    assert dlg.options() == export.TrainingOptions(crop="photo", size=0, only_alone=True, only_confirmed=True,
                                                   write_txt=True, trigger="anna_person")


def test_training_dialog_remembers_the_parent_folder_for_next_time(qapp, window, tmp_path, monkeypatch):
    from rulz.ui.dialogs import TrainingExportDialog

    person, _ = _library(window, tmp_path, "Anna", 2)
    chosen = tmp_path / "lora" / "anna"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(chosen))
    dlg = TrainingExportDialog(None, window.db, window.db.person(person))
    dlg.browse_btn.click()
    assert os.path.normcase(dlg.path.text()) == os.path.normcase(str(chosen))
    dlg.ok.click()
    assert dlg.result_value[0] == os.path.normpath(str(chosen))
    assert window.db.get_setting("export_dir") == os.path.normpath(str(tmp_path / "lora"))
    (tmp_path / "lora").mkdir()
    again = TrainingExportDialog(None, window.db, window.db.person(person))
    assert os.path.normcase(again.path.text()) == os.path.normcase(str(tmp_path / "lora" / "Anna"))


def test_training_dialog_with_no_matching_faces_cannot_export(qapp, window, tmp_path):
    from rulz.ui.dialogs import TrainingExportDialog

    person, ids = _library(window, tmp_path, "Anna", 2)
    window.db.x("UPDATE faces SET assigned_by='auto'")
    dlg = TrainingExportDialog(None, window.db, window.db.person(person))
    dlg.only_confirmed.setChecked(True)
    assert not dlg.ok.isEnabled() and "About 0 images" in dlg.count.text()


def test_family_dialog_defaults_and_result(qapp, window, tmp_path):
    from rulz.ui.dialogs import FamilyExportDialog

    person, _ = _library(window, tmp_path, "Anna", 2)
    base = tmp_path / "exp"
    base.mkdir()
    window.db.set_setting("export_dir", str(base))
    dlg = FamilyExportDialog(None, window.db, window.db.person(person))
    assert dlg.windowTitle() == "Export for family tree"
    assert os.path.normcase(dlg.path.text()) == os.path.normcase(str(base / "Anna"))
    assert "any family-tree program" in dlg.HELP and "portrait.jpg" in dlg.HELP and "photos.csv" in dlg.HELP
    assert dlg.ok.text() == "Copy 2 photos" and dlg.ok.isEnabled()
    dlg.ok.click()
    assert os.path.normcase(dlg.result_value) == os.path.normcase(str(base / "Anna"))


# ---- the menus --------------------------------------------------------------------------------------------------
def test_people_right_click_menu_offers_both_exports(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import people_page

    person, _ = _library(window, tmp_path, "Anna", 2)
    unnamed, _ = _library(window, tmp_path / "x", None, 2, named=False)
    monkeypatch.setattr(people_page, "QMenu", AutoMenu)
    window.navigate(window.PEOPLE)
    asked = []
    monkeypatch.setattr(window, "export_training", lambda pid: asked.append(("training", pid)) or True)
    monkeypatch.setattr(window, "export_family", lambda pid: asked.append(("family", pid)) or True)
    grid = window.people.overview.grid
    tiles = {t.key: t for t in grid.flat}
    AutoMenu.pick = "Export training set…"
    window.people.overview._menu(tiles[person], QPoint(0, 0))
    seen = dict(AutoMenu.seen)
    assert seen["Export training set…"] is True and seen["Export for family tree…"] is True
    AutoMenu.pick = "Export for family tree…"
    window.people.overview._menu(tiles[person], QPoint(0, 0))
    assert asked == [("training", person), ("family", person)]
    AutoMenu.pick = None
    window.people.overview._menu(tiles[unnamed], QPoint(0, 0))  # a group with no name: training yes, family tree no
    seen = dict(AutoMenu.seen)
    assert seen["Export training set…"] is True and seen["Export for family tree…"] is False


def test_person_page_has_an_export_button_with_both_entries(qapp, window, tmp_path, monkeypatch):
    person, _ = _library(window, tmp_path, "Anna", 2)
    window.open_person(person)
    page = window.people.detail
    assert page.export_btn.text() == "Export"
    acts = {a.text(): a for a in page.export_btn.menu().actions() if a.text()}
    assert set(acts) == {"Export training set…", "Export for family tree…", "Write XMP sidecars"}
    assert acts["Export for family tree…"].isEnabled()
    asked = []
    monkeypatch.setattr(window, "export_training", lambda pid: asked.append(("training", pid)) or True)
    monkeypatch.setattr(window, "export_family", lambda pid: asked.append(("family", pid)) or True)
    acts["Export training set…"].trigger()
    acts["Export for family tree…"].trigger()
    assert asked == [("training", person), ("family", person)]
    unnamed, _ = _library(window, tmp_path / "x", None, 2, named=False)
    window.open_person(unnamed)
    assert not page.family_action.isEnabled() and page.export_btn.menu().actions()[0].isEnabled()


# ---- the jobs ---------------------------------------------------------------------------------------------------
def _accept_dialogs(monkeypatch, dest, **opts):
    from rulz.ui import dialogs

    def run_training(self):
        self.path.setText(str(dest))
        for k, v in opts.items():
            getattr(self, k).setChecked(v) if isinstance(v, bool) else getattr(self, k).setText(v)
        self.ok.click()
        return QDialog.Accepted

    def run_family(self):
        self.path.setText(str(dest))
        self.ok.click()
        return QDialog.Accepted

    monkeypatch.setattr(dialogs.TrainingExportDialog, "exec", run_training)
    monkeypatch.setattr(dialogs.FamilyExportDialog, "exec", run_family)


def test_export_training_set_runs_in_the_background_and_reports(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 3)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    out = tmp_path / "out"
    _accept_dialogs(monkeypatch, out, write_txt=True, trigger="annaperson")
    assert window.export_training(person) is True
    _wait(qapp, lambda: window.scanner.running)
    assert window.job_cancel_btn.isVisibleTo(window)  # the sidebar's Cancel while it runs
    _wait(qapp, lambda: not window.scanner.running and shown)
    assert sorted(os.listdir(out)) == ["Anna_0001.jpg", "Anna_0001.txt", "Anna_0002.jpg", "Anna_0002.txt",
                                       "Anna_0003.jpg", "Anna_0003.txt"]
    assert (out / "Anna_0001.txt").read_text(encoding="utf-8") == "annaperson\n"
    title, text = shown[0]
    assert title == "Export training set" and "3 images written" in text and "Saved in" in text
    assert not window.job_cancel_btn.isVisibleTo(window)
    _wait(qapp, lambda: not window._refresh_timer.isActive())
    assert "3 images written" in window.side_status.text()
    assert window.db.one("SELECT COUNT(*) FROM photos")[0] == 3  # the library is untouched


def test_export_for_family_tree_runs_in_the_background_and_reports(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    out = tmp_path / "tree"
    _accept_dialogs(monkeypatch, out)
    assert window.export_family(person) is True
    _wait(qapp, lambda: not window.scanner.running and shown)
    names = sorted(os.listdir(out))
    assert "photos.csv" in names and "portrait.jpg" in names and len(names) == 4
    assert shown[0][0] == "Export for family tree" and "2 photos copied" in shown[0][1]
    assert all(os.path.exists(p["path"]) for p in window.db.q("SELECT path FROM photos"))  # copied, never moved


def test_cancel_in_the_sidebar_stops_the_export_cleanly(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 3)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    out = tmp_path / "out"
    _accept_dialogs(monkeypatch, out)
    started = []

    def slow(db, person_id, dest, opts, progress=None, should_stop=None):
        res = export.ExportResult(dest=dest)
        started.append(1)
        for i in range(400):  # until Cancel is clicked
            if should_stop():
                res.stopped = True
                break
            time.sleep(0.01)
        return res

    monkeypatch.setattr(export, "export_training_set", slow)
    window.export_training(person)
    _wait(qapp, lambda: started)
    assert window.scanner.cancelable and window.job_cancel_btn.isVisibleTo(window)
    window.job_cancel_btn.click()
    _wait(qapp, lambda: not window.scanner.running and shown)
    assert "stopped early" in shown[0][1]
    assert not window.job_cancel_btn.isVisibleTo(window)


def test_export_cancelled_in_the_dialog_starts_nothing(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    monkeypatch.setattr(dialogs.TrainingExportDialog, "exec", lambda self: QDialog.Rejected)
    monkeypatch.setattr(dialogs.FamilyExportDialog, "exec", lambda self: QDialog.Rejected)
    assert window.export_training(person) is False and window.export_family(person) is False
    assert not window.scanner.running


def test_family_export_refuses_an_unnamed_person(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, None, 2, named=False)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    assert window.export_family(person) is False
    assert shown and "name" in shown[0][1]


# ---- review fixes (1.11.0) ---------------------------------------------------------------------------------------
def test_export_dialogs_refuse_a_folder_inside_the_library_when_export_is_pressed(qapp, window, tmp_path):
    from rulz.ui.dialogs import FamilyExportDialog, TrainingExportDialog

    person, _ = _library(window, tmp_path, "Anna", 2)
    for cls in (TrainingExportDialog, FamilyExportDialog):
        dlg = cls(None, window.db, window.db.person(person))
        dlg.path.setText(str(tmp_path / "pics" / "Anna"))
        assert dlg.path_error.isHidden()      # not looked at while typing or choosing
        dlg.ok.click()
        assert dlg.result_value is None and not dlg.path_error.isHidden()
        assert "part of your library" in dlg.path_error.text()
        dlg.path.setText(str(tmp_path / "elsewhere" / "Anna"))
        assert dlg.path_error.isHidden() and dlg.ok.isEnabled()
        dlg.ok.click()
        assert dlg.result_value is not None


def test_the_folder_is_not_looked_at_when_options_change_only_when_export_is_pressed(qapp, window, tmp_path,
                                                                                     monkeypatch):
    from rulz import transfer
    from rulz.ui import dialogs
    from rulz.ui.dialogs import TrainingExportDialog

    person, _ = _library(window, tmp_path, "Anna", 2)
    real_inside = transfer.inside_library
    calls, bases = [], []
    monkeypatch.setattr(transfer, "inside_library", lambda db, p: calls.append(p) or real_inside(db, p))
    monkeypatch.setattr(dialogs, "_export_base", lambda db: bases.append(1) or str(tmp_path / "exp"))
    dlg = TrainingExportDialog(None, window.db, window.db.person(person))
    for box in (dlg.only_alone, dlg.only_confirmed, dlg.write_txt):
        box.setChecked(True)
        box.setChecked(False)
    dlg.crop.set_current(1)
    dlg.crop.changed.emit(1)
    dlg.trigger.setText("abc")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    dlg.browse_btn.click()
    dlg.browse_btn.click()
    assert calls == [] and bases == [1]   # the default folder is worked out once
    dlg.ok.click()
    assert len(calls) == 1 and dlg.result_value is not None


def test_the_default_export_folder_is_never_inside_the_library(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    _library(window, tmp_path, "Anna", 2)
    (tmp_path / "docs").mkdir()
    window.db.set_setting("export_dir", str(tmp_path / "pics"))            # remembered, but inside the library
    monkeypatch.setattr(os.path, "expanduser",
                        lambda p: str(tmp_path / "pics") if p.endswith("Pictures") else
                        str(tmp_path / "docs") if p.endswith("Documents") else p)   # Pictures too
    base = dialogs._export_base(window.db)
    assert os.path.normcase(base) == os.path.normcase(str(tmp_path / "docs" / "RulZ exports"))


def test_an_export_starts_no_scan(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs, worker

    person, ids = _library(window, tmp_path, "Anna", 2)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append(text))
    jobs = []
    real = worker.ScanController._enqueue
    monkeypatch.setattr(worker.ScanController, "_enqueue", lambda self, job, arg: (jobs.append(job), real(self, job, arg))[1])
    _accept_dialogs(monkeypatch, tmp_path / "out")
    window.export_training(person)
    window.export_family(person)
    _wait(qapp, lambda: not window.scanner.running and len(shown) == 2)
    assert "export_training" in jobs and "export_family" in jobs and "scan" not in jobs


def test_the_training_count_is_a_count_not_a_list_and_says_about(qapp, window, tmp_path, monkeypatch):
    from rulz.ui.dialogs import TrainingExportDialog

    person, _ = _library(window, tmp_path, "Anna", 3)
    monkeypatch.setattr(export, "training_faces", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
    dlg = TrainingExportDialog(None, window.db, window.db.person(person))
    assert dlg.count.text() == "About 3 images will be made."
    dlg.crop.set_current(1)
    dlg.crop.changed.emit(1)
    assert dlg.count.text() == "About 3 images will be made."   # one per photo, three photos


# ---- round 3 -------------------------------------------------------------------------------------------------------
def test_queued_exports_each_report_their_own_folder(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    first, second = tmp_path / "first", tmp_path / "second"
    _accept_dialogs(monkeypatch, first)
    window.export_training(person)
    _accept_dialogs(monkeypatch, second)
    window.export_training(person)   # queued behind the first, same title
    _wait(qapp, lambda: not window.scanner.running and len(shown) == 2)
    assert f"Saved in {first}" in shown[0][1] and f"Saved in {second}" in shown[1][1]


def test_saved_in_is_only_said_when_a_file_was_written(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    for pid in ids:
        os.remove(window.db.one("SELECT path FROM photos WHERE id=?", (pid,))[0])
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    _accept_dialogs(monkeypatch, tmp_path / "out")
    window.export_training(person)
    _wait(qapp, lambda: not window.scanner.running and shown)
    assert "0 images written" in shown[0][1] and "Saved in" not in shown[0][1]


def test_add_folder_refuses_the_folder_an_export_writes_to(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    out = tmp_path / "exports" / "Anna"
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))

    class _Busy:  # a running scan: the export waits in the queue
        job, arg, stop_requested = "regroup", None, False

    window.scanner.thread = _Busy()
    try:
        window.scanner.export_training(person, str(out), export.TrainingOptions())
        assert window.scanner.export_destinations() == [str(out)]
        for chosen in (out, tmp_path / "exports"):          # the folder itself, or one that holds it
            monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, c=chosen, **k: str(c))
            window.library.add_folder()
            assert shown and shown[-1][0] == "An export is writing there"
        assert window.db.one("SELECT COUNT(*) FROM folders")[0] == 1
        other = tmp_path / "other"
        other.mkdir()
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(other))
        n = len(shown)
        monkeypatch.setattr(window.scanner, "scan", lambda: None)
        window.library.add_folder()
        assert len(shown) == n and window.db.one("SELECT COUNT(*) FROM folders")[0] == 2
    finally:
        window.scanner.thread = None
        window.scanner.queued = []


# ---- XMP sidecars, on request -------------------------------------------------------------------------------------
def _sidecar_names(folder):
    return sorted(n for n in os.listdir(folder) if n.lower().endswith(".xmp"))


def test_sidecars_are_never_written_by_themselves(qapp, window, tmp_path):
    window.db.set_setting("xmp_sidecars", "1")   # the old on/off setting of the 1.11.0 test builds: ignored
    person, ids = _library(window, tmp_path, "Anna", 2)
    window.db.rename_person(person, "Anna Smith")
    window.data_changed()
    window.undo()
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.02)
    assert _sidecar_names(tmp_path / "pics") == [] and not window.scanner.running
    assert not hasattr(window.library, "xmp_box")   # no setting any more


def test_library_card_writes_sidecars_for_the_whole_library_as_a_job(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    shown, asked = [], []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    monkeypatch.setattr(dialogs, "confirm", lambda parent, title, text, **k: asked.append((title, k)) or True)
    window.navigate(window.LIBRARY)
    assert window.library.xmp_btn.text() == "Write XMP sidecars…"
    window.library.xmp_btn.click()
    assert asked and asked[0][1].get("ok_text") == "Write sidecars"
    _wait(qapp, lambda: not window.scanner.running and shown)
    assert _sidecar_names(tmp_path / "pics") == ["p0.xmp", "p1.xmp"]
    assert shown[0][0] == "Write XMP sidecars" and "2 sidecars written" in shown[0][1]
    assert "Saved in" not in shown[0][1]


def test_library_card_cancelled_confirm_writes_nothing(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    _library(window, tmp_path, "Anna", 2)
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: False)
    window.library.xmp_btn.click()
    assert not window.scanner.running and _sidecar_names(tmp_path / "pics") == []


def test_photos_selection_bar_and_menu_write_sidecars_for_the_picked_photos(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import photos_page

    person, ids = _library(window, tmp_path, "Anna", 3)
    window.navigate(window.PHOTOS)
    asked = []
    monkeypatch.setattr(window, "write_sidecars", lambda photo_ids=None, person_id=None: asked.append(photo_ids))
    page = window.photos
    page.grid.selected = {ids[0], ids[2]}
    page._sel_changed()
    assert page.xmp_btn.text() == "Write XMP sidecars"
    page.xmp_btn.click()
    assert sorted(asked[-1]) == sorted([ids[0], ids[2]])
    monkeypatch.setattr(photos_page, "QMenu", AutoMenu)
    AutoMenu.pick = "Write XMP sidecars"
    tiles = {t.key: t for t in page.grid.flat}
    page.grid.selected = set()
    page._menu(tiles[ids[1]], QPoint(0, 0))
    AutoMenu.pick = None
    assert asked[-1] == [ids[1]]


def test_person_page_writes_the_sidecars_of_their_photos(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    bob = window.db.create_person("Bob")
    folder = tmp_path / "pics"
    path = folder / "bob.jpg"
    Image.new("RGB", (800, 600), (10, 10, 10)).save(path)
    st = path.stat()
    fid = window.db.one("SELECT id FROM folders")[0]
    pid = window.db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, width, height, faces_done) "
                      "VALUES(?,?,?,?,?,?,?,1)", (fid, str(path), st.st_size, st.st_mtime, "fpb", 800, 600)).lastrowid
    face = window.db.insert_face(pid, DetectedFace((0.4, 0.3, 0.2, 0.25), 0.9, EMB, FaceAttrs()))
    window.db.x("UPDATE faces SET person_id=?, assigned_by='user' WHERE id=?", (bob, face))
    window.data_changed()
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    window.open_person(person)
    acts = {a.text(): a for a in window.people.detail.export_btn.menu().actions() if a.text()}
    acts["Write XMP sidecars"].trigger()
    _wait(qapp, lambda: not window.scanner.running and shown)
    assert _sidecar_names(folder) == ["p0.xmp", "p1.xmp"]   # Anna's photos only, not Bob's


def test_cancel_in_the_sidebar_stops_a_sidecar_job(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    started = []

    def slow(db, scope=None, progress=None, should_stop=None):
        res = xmp.SidecarResult()
        started.append(scope)
        for _ in range(400):
            if should_stop():
                res.stopped = True
                break
            time.sleep(0.01)
        return res

    monkeypatch.setattr(xmp, "write_sidecars", slow)
    window.write_sidecars([ids[0]])
    _wait(qapp, lambda: started)
    assert started == [("photos", [ids[0]])]
    assert window.scanner.cancelable and window.job_cancel_btn.isVisibleTo(window)
    window.job_cancel_btn.click()
    _wait(qapp, lambda: not window.scanner.running and shown)
    assert "stopped early" in shown[0][1]


def test_copy_to_folder_never_takes_a_sidecar_along(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda *a: shown.append(a))
    window.write_sidecars()
    _wait(qapp, lambda: not window.scanner.running and shown)
    assert _sidecar_names(tmp_path / "pics") == ["p0.xmp", "p1.xmp"]
    out = tmp_path / "copied"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(out))

    def run(self):
        self._browse()
        self.ok.click()
        return QDialog.Accepted

    monkeypatch.setattr(dialogs.TransferDialog, "exec", run)
    assert window.copy_photos([ids[0]]) is True
    _wait(qapp, lambda: not window.scanner.running)
    assert sorted(os.listdir(out)) == ["p0.jpg"]
    assert _sidecar_names(tmp_path / "pics") == ["p0.xmp", "p1.xmp"]


# ---- 2.0.1: a network folder that doesn't answer ---------------------------------------------------------------------
class SlowFolder:
    """Stands in for a folder on a drive that doesn't answer until ``answer`` is set."""

    def __init__(self, monkeypatch):
        import threading

        from rulz.ui.dialogs import FolderCheck

        monkeypatch.setattr(FolderCheck, "QUICK", 0.01)
        self.answer, self.asked, self.threads = threading.Event(), 0, set()

    def wait(self):
        import threading

        self.asked += 1
        self.threads.add(threading.current_thread())
        assert self.answer.wait(30)

    def let_go(self, qapp):
        """The drive answers: every look ends and what it sent is delivered."""
        self.answer.set()
        for t in self.threads:
            t.join(30)
        for _ in range(5):
            qapp.processEvents()


@pytest.fixture
def slow(qapp, monkeypatch):
    s = SlowFolder(monkeypatch)
    yield s
    s.let_go(qapp)


def _export_dialogs():
    from rulz.ui.dialogs import FamilyExportDialog, TrainingExportDialog

    return TrainingExportDialog, FamilyExportDialog


@pytest.mark.parametrize("which", [0, 1])
def test_export_window_opens_while_the_last_folder_does_not_answer(qapp, window, tmp_path, monkeypatch, slow, which):
    from rulz.ui import dialogs

    person, _ = _library(window, tmp_path, "Anna", 2)
    monkeypatch.setattr(dialogs, "_export_base", lambda db: slow.wait() or str(tmp_path / "exp"))
    dlg = _export_dialogs()[which](None, window.db, window.db.person(person))   # doesn't wait
    assert dlg.path.text() == "" and dlg.path.placeholderText() == dialogs.LOOKING
    assert not dlg.ok.isEnabled() and dlg.browse_btn.isEnabled()
    slow.let_go(qapp)
    assert os.path.normcase(dlg.path.text()) == os.path.normcase(str(tmp_path / "exp" / "Anna"))
    assert dlg.ok.isEnabled()


def test_a_folder_chosen_meanwhile_is_not_replaced_by_the_late_answer(qapp, window, tmp_path, monkeypatch, slow):
    from rulz.ui import dialogs

    person, _ = _library(window, tmp_path, "Anna", 2)
    monkeypatch.setattr(dialogs, "_export_base", lambda db: slow.wait() or str(tmp_path / "late"))
    starts = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda parent, title, start: starts.append(start) or str(tmp_path / "mine"))
    dlg = _export_dialogs()[0](None, window.db, window.db.person(person))
    dlg.browse_btn.click()
    assert dlg.ok.isEnabled()
    slow.let_go(qapp)
    assert dlg.path.text() == str(tmp_path / "mine") and starts == [os.path.expanduser("~")]
    dlg.ok.click()
    _wait(qapp, lambda: dlg.result_value is not None)
    assert dlg.result_value[0] == str(tmp_path / "mine")


@pytest.mark.parametrize("inside", [False, True])
def test_export_waits_for_the_folder_without_holding_the_window(qapp, window, tmp_path, monkeypatch, slow, inside):
    from rulz import transfer
    from rulz.ui import dialogs

    person, _ = _library(window, tmp_path, "Anna", 2)
    monkeypatch.setattr(dialogs, "_export_base", lambda db: "")   # only the look for Export is slow (and counted)
    for cls in _export_dialogs():
        slow.answer.clear()
        monkeypatch.setattr(transfer, "inside_library", lambda db, p: slow.wait() or inside)
        dlg = cls(None, window.db, window.db.person(person))
        dlg.path.setText(str(tmp_path / "share" / "Anna"))
        asked = slow.asked
        dlg.ok.click()                                             # doesn't wait
        assert not dlg.checking.isHidden() and not dlg.ok.isEnabled() and dlg.result_value is None
        dlg.ok.click()
        dlg._accept()
        if hasattr(dlg, "crop"):
            dlg.crop.set_current(1)                                # an option doesn't wake the button either
            dlg.crop.changed.emit(1)
        assert not dlg.ok.isEnabled()
        _wait(qapp, lambda: slow.asked > asked)
        slow.let_go(qapp)
        assert dlg.checking.isHidden() and slow.asked == asked + 1   # one look for one press
        if inside:
            assert dlg.result_value is None and not dlg.path_error.isHidden() and dlg.ok.isEnabled()
        else:
            assert dlg.result_value is not None


def test_cancel_or_another_folder_while_the_folder_is_checked(qapp, window, tmp_path, monkeypatch, slow):
    from PySide6.QtWidgets import QDialog

    from rulz import transfer

    person, _ = _library(window, tmp_path, "Anna", 2)
    window.db.set_setting("export_dir", "before")
    monkeypatch.setattr(transfer, "inside_library", lambda db, p: slow.wait() or False)
    closed, other = (_export_dialogs()[0](None, window.db, window.db.person(person)) for _ in range(2))
    for dlg in (closed, other):
        dlg.path.setText(str(tmp_path / "share" / "Anna"))
        dlg.ok.click()
    closed.reject()
    other.path.setText(str(tmp_path / "here"))
    assert other.checking.isHidden() and other.ok.isEnabled()      # the new folder can be exported to at once
    slow.let_go(qapp)
    assert closed.result() == QDialog.Rejected and closed.result_value is None
    assert other.result_value is None and window.db.get_setting("export_dir") == "before"


def test_browse_calls_off_an_export_that_waits_for_its_folder(qapp, window, tmp_path, monkeypatch, slow):
    from rulz import transfer

    person, _ = _library(window, tmp_path, "Anna", 2)
    monkeypatch.setattr(transfer, "inside_library", lambda db, p: slow.wait() or False)
    dlg = _export_dialogs()[0](None, window.db, window.db.person(person))
    dlg.path.setText(str(tmp_path / "share" / "Anna"))
    dlg.ok.click()
    # The folder answers while the folder window is open; the user then closes that window without choosing.
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: slow.let_go(qapp) or "")
    dlg.browse_btn.click()
    assert dlg.result_value is None and dlg.checking.isHidden()
    assert dlg.path.text() == str(tmp_path / "share" / "Anna") and dlg.ok.isEnabled()


def test_copy_window_opens_while_the_last_folder_does_not_answer(qapp, window, tmp_path, monkeypatch, slow):
    from rulz.ui import dialogs

    share = str(tmp_path / "share")
    window.db.set_setting("transfer_dir", share)
    real = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda p: (slow.wait() or True) if p == share else real(p))
    dlg, closed = (dialogs.TransferDialog(None, window.db, 2) for _ in range(2))
    assert dlg.path.text() == "" and not dlg.ok.isEnabled() and dlg.browse_btn.isEnabled()
    closed.reject()
    slow.let_go(qapp)
    assert dlg.path.text() == share and dlg.ok.isEnabled()
    assert closed.path.text() == ""


def test_a_folder_look_that_fails_leaves_the_window_usable(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, _ = _library(window, tmp_path, "Anna", 2)

    def broken(db):
        raise OSError("no such drive")

    monkeypatch.setattr(dialogs, "_export_base", broken)
    dlg = _export_dialogs()[1](None, window.db, window.db.person(person))
    assert dlg.path.text() == "" and dlg.path.placeholderText() == "Choose a folder…" and not dlg.ok.isEnabled()
    dlg.path.setText(str(tmp_path / "out"))
    assert dlg.ok.isEnabled()
