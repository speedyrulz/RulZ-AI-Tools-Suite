"""Export training set, Export for family tree and XMP sidecars: menus, dialogs and the background jobs (offscreen)."""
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


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    from rulz.ui import theme, worker
    from rulz.ui.main_window import MainWindow

    monkeypatch.setattr(worker, "DEBOUNCE_MS", 60)
    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    win.scanner.cancel_sidecars()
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
        pid = db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, width, height, taken_at, faces_done) "
                   "VALUES(?,?,?,?,?,?,?,?,1)",
                   (fid, str(path), 1, 1.0, f"fp{i}", 1600, 1200, 1_600_000_000 + i * 86400)).lastrowid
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
    acts = {a.text(): a for a in page.export_btn.menu().actions()}
    assert set(acts) == {"Export training set…", "Export for family tree…"}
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


# ---- sidecars ---------------------------------------------------------------------------------------------------
def _sidecar_names(folder):
    return sorted(n for n in os.listdir(folder) if n.endswith(".xmp"))


def _xmp_names(path):
    import xml.etree.ElementTree as ET

    ns = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "dc": "http://purl.org/dc/elements/1.1/"}
    try:  # the file may be being replaced right now (Windows refuses a read then): not there yet
        return [e.text for e in ET.parse(path).getroot().findall(".//dc:subject/rdf:Bag/rdf:li", ns)]
    except (OSError, ET.ParseError):
        return None


def _bytes(path):
    try:
        return path.read_bytes()
    except OSError:
        return b""


def test_sidecars_are_off_by_default_and_nothing_is_written(qapp, window, tmp_path):
    person, ids = _library(window, tmp_path, "Anna", 2)
    window.library.refresh()
    assert not window.library.xmp_box.isChecked()
    assert window.library.xmp_box.text() == "Write XMP sidecars for other photo programs"
    assert not window.library.xmp_all_btn.isEnabled()
    window.data_changed()
    qapp.processEvents()
    time.sleep(0.2)
    qapp.processEvents()
    assert _sidecar_names(tmp_path / "pics") == [] and not window.scanner.running


def test_turning_sidecars_on_and_writing_all_now(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 3)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: True)  # "Write them now"
    window.library.xmp_box.setChecked(True)
    _wait(qapp, lambda: not window.scanner.running and shown)
    assert _sidecar_names(tmp_path / "pics") == ["p0.xmp", "p1.xmp", "p2.xmp"]
    assert xmp.enabled(window.db) and shown[0][0] == "XMP sidecars" and "3 sidecars written" in shown[0][1]
    assert window.library.xmp_all_btn.isEnabled()


def test_turning_sidecars_on_with_not_now_writes_only_later_changes(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 3)
    monkeypatch.setattr(dialogs, "info", lambda *a: None)
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: False)  # "Not now"
    window.library.xmp_box.setChecked(True)
    _wait(qapp, lambda: not window.scanner.running)
    window.data_changed()
    time.sleep(0.3)
    _wait(qapp, lambda: not window.scanner.running)
    assert _sidecar_names(tmp_path / "pics") == []  # nothing changed since: nothing written
    window.db.rename_person(person, "Anna Smith")  # a change: every photo of hers changed
    window.data_changed()
    _wait(qapp, lambda: len(_sidecar_names(tmp_path / "pics")) == 3)
    assert _xmp_names(tmp_path / "pics" / "p0.xmp") == ["Anna Smith"]


def test_edits_rewrite_the_sidecar_in_the_background_and_undo_does_too(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    monkeypatch.setattr(dialogs, "info", lambda *a: None)
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: True)
    window.library.xmp_box.setChecked(True)
    _wait(qapp, lambda: not window.scanner.running and len(_sidecar_names(tmp_path / "pics")) == 2)
    sc = tmp_path / "pics" / "p0.xmp"
    assert _xmp_names(sc) == ["Anna"]
    with window.db.undoable("Rename Anna"):
        window.db.rename_person(person, "Anne")
    window.data_changed()
    _wait(qapp, lambda: _xmp_names(sc) == ["Anne"])
    window.undo()  # the undo changes the name back: the sidecar follows
    assert window.db.person(person).name == "Anna"
    _wait(qapp, lambda: _xmp_names(sc) == ["Anna"])
    # a favourite adds the rating
    window.toggle_favorites([ids[0]])
    _wait(qapp, lambda: b"<xmp:Rating>5</xmp:Rating>" in _bytes(sc))
    window.undo()
    _wait(qapp, lambda: _bytes(sc) and b"Rating" not in _bytes(sc))


def test_the_sync_never_runs_on_the_ui_thread(qapp, window, tmp_path, monkeypatch):
    import threading

    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    window.db.set_setting(xmp.SETTING, "1")
    threads = []
    real = xmp.sync

    def spy(*a, **k):
        threads.append(threading.current_thread())
        return real(*a, **k)

    monkeypatch.setattr(xmp, "sync", spy)
    window.data_changed()
    _wait(qapp, lambda: threads and not window.scanner.running)
    assert all(t is not threading.main_thread() for t in threads)
    assert len(_sidecar_names(tmp_path / "pics")) == 2


def test_turning_sidecars_off_keeps_them_or_deletes_ours(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    monkeypatch.setattr(dialogs, "info", lambda *a: None)
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: True)
    window.library.xmp_box.setChecked(True)
    _wait(qapp, lambda: not window.scanner.running and len(_sidecar_names(tmp_path / "pics")) == 2)
    (tmp_path / "pics" / "foreign.xmp").write_text("<x:xmpmeta xmlns:x='adobe:ns:meta/'/>", encoding="utf-8")
    monkeypatch.setattr(dialogs, "ask_delete_sidecars", lambda parent: False)  # keep them (the default)
    window.library.xmp_box.setChecked(False)
    assert not xmp.enabled(window.db)
    assert _sidecar_names(tmp_path / "pics") == ["foreign.xmp", "p0.xmp", "p1.xmp"]
    window.db.rename_person(person, "Changed")
    window.data_changed()
    time.sleep(0.3)
    qapp.processEvents()
    assert _xmp_names(tmp_path / "pics" / "p0.xmp") == ["Anna"]  # off: nothing is rewritten
    window.library.xmp_box.setChecked(True)  # on again, "write all now"
    _wait(qapp, lambda: not window.scanner.running)
    assert _xmp_names(tmp_path / "pics" / "p0.xmp") == ["Changed"]
    monkeypatch.setattr(dialogs, "ask_delete_sidecars", lambda parent: True)
    window.library.xmp_box.setChecked(False)
    _wait(qapp, lambda: not window.scanner.running and _sidecar_names(tmp_path / "pics") == ["foreign.xmp"])


def test_delete_sidecars_dialog_defaults_to_keeping_them(qapp, monkeypatch):
    from PySide6.QtWidgets import QPushButton

    from rulz.ui import dialogs

    seen = {}

    def fake_exec(self):
        btns = {b.text(): b for b in self.findChildren(QPushButton)}
        seen["default"] = [t for t, b in btns.items() if b.isDefault()]
        seen["texts"] = sorted(btns)
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", fake_exec)
    assert dialogs.ask_delete_sidecars(None) is False
    assert seen["texts"] == ["Delete them", "Keep them"] and seen["default"] == ["Keep them"]


def test_copy_to_folder_carries_our_sidecar_through_the_real_job(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    window.db.set_setting(xmp.SETTING, "1")
    monkeypatch.setattr(dialogs, "info", lambda *a: None)
    window.scanner.write_all_sidecars()
    _wait(qapp, lambda: not window.scanner.running and len(_sidecar_names(tmp_path / "pics")) == 2)
    out = tmp_path / "copied"

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(out))

    def run(self):
        self._browse()
        self.ok.click()
        return QDialog.Accepted

    monkeypatch.setattr(dialogs.TransferDialog, "exec", run)
    assert window.copy_photos([ids[0]]) is True
    _wait(qapp, lambda: not window.scanner.running)
    assert sorted(os.listdir(out)) == ["p0.jpg", "p0.xmp"]


# ---- review fixes (1.11.0) ---------------------------------------------------------------------------------------
def test_export_dialogs_refuse_a_folder_inside_the_library(qapp, window, tmp_path):
    from rulz.ui.dialogs import FamilyExportDialog, TrainingExportDialog

    person, _ = _library(window, tmp_path, "Anna", 2)
    for cls in (TrainingExportDialog, FamilyExportDialog):
        dlg = cls(None, window.db, window.db.person(person))
        dlg.path.setText(str(tmp_path / "pics" / "Anna"))
        assert not dlg.ok.isEnabled() and not dlg.path_error.isHidden()
        assert "part of your library" in dlg.path_error.text()
        dlg._accept()
        assert dlg.result_value is None   # even a direct accept starts nothing
        dlg.path.setText(str(tmp_path / "elsewhere" / "Anna"))
        assert dlg.ok.isEnabled() and dlg.path_error.isHidden()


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


class _SlowSync:
    """A stand-in for xmp.sync that runs until it is told to stop (or ``limit`` seconds), and records the overlap."""
    def __init__(self, real, limit=8.0):
        self.real, self.limit = real, limit
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.stopped = 0
        self.slow = True

    def __call__(self, db, *a, should_stop=None, **k):
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.slow and self.calls == 1:
                end = time.monotonic() + self.limit
                while time.monotonic() < end:
                    if should_stop():
                        self.stopped += 1
                        break
                    time.sleep(0.01)
            return self.real(db, *a, should_stop=should_stop, **k)
        finally:
            self.active -= 1


def _sidecars_on(window):
    window.db.set_setting(xmp.SETTING, "1")


def test_the_automatic_sync_is_a_normal_job_and_there_is_no_second_sync_thread(qapp, window, tmp_path, monkeypatch):
    import importlib.util

    assert importlib.util.find_spec("rulz.ui.sidecars") is None
    person, ids = _library(window, tmp_path, "Anna", 2)
    _sidecars_on(window)
    seen = []
    monkeypatch.setattr(window.scanner, "started", window.scanner.started, raising=False)
    window.scanner.started.connect(lambda: seen.append(window.scanner.thread.job))
    window.data_changed()
    _wait(qapp, lambda: "sidecars_auto" in seen and not window.scanner.running)
    assert len(_sidecar_names(tmp_path / "pics")) == 2


def test_the_automatic_sync_never_runs_beside_an_export_or_a_transfer(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    _sidecars_on(window)
    slow = _SlowSync(xmp.sync)
    slow.slow = False
    monkeypatch.setattr(xmp, "sync", slow)
    active = {"n": 0, "max": 0}
    real_export = export.export_training_set

    def export_spy(*a, **k):
        active["n"] += 1
        active["max"] = max(active["max"], active["n"] + slow.active)
        try:
            time.sleep(0.4)
            return real_export(*a, **k)
        finally:
            active["n"] -= 1

    monkeypatch.setattr(export, "export_training_set", export_spy)
    monkeypatch.setattr(dialogs, "info", lambda *a: None)
    _accept_dialogs(monkeypatch, tmp_path / "out")
    window.export_training(person)
    window.data_changed()
    time.sleep(0.2)               # the debounce is over while the export is still running
    qapp.processEvents()
    window.scanner.export_family(person, str(tmp_path / "tree"))
    _wait(qapp, lambda: not window.scanner.running and slow.calls >= 1 and (tmp_path / "tree").exists())
    time.sleep(0.2)
    qapp.processEvents()
    _wait(qapp, lambda: not window.scanner.running)
    assert slow.max_active == 1 and active["max"] == 1


def test_another_job_interrupts_the_automatic_sync_which_starts_again_afterwards(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    _sidecars_on(window)
    slow = _SlowSync(xmp.sync)
    monkeypatch.setattr(xmp, "sync", slow)
    monkeypatch.setattr(dialogs, "info", lambda *a: None)
    window.data_changed()
    _wait(qapp, lambda: slow.active == 1)
    window.scanner.transfer([ids[0]], str(tmp_path / "copied"), True)    # a copy needs the room
    _wait(qapp, lambda: not window.scanner.running and slow.calls >= 2)
    assert slow.stopped == 1 and slow.max_active == 1
    assert (tmp_path / "copied" / "p0.jpg").exists()
    assert len(_sidecar_names(tmp_path / "pics")) == 2   # it carried on after the copy


def test_cancel_in_the_sidebar_stops_the_automatic_sync_and_it_is_not_resumed(qapp, window, tmp_path, monkeypatch):
    person, ids = _library(window, tmp_path, "Anna", 2)
    _sidecars_on(window)
    slow = _SlowSync(xmp.sync)
    monkeypatch.setattr(xmp, "sync", slow)
    window.data_changed()
    _wait(qapp, lambda: slow.active == 1)
    assert window.scanner.cancelable and not window.job_cancel_btn.isVisibleTo(window)   # quiet at first
    _wait(qapp, lambda: window.job_cancel_btn.isVisibleTo(window), timeout=10)           # Cancel after about 2 s
    window.job_cancel_btn.click()
    _wait(qapp, lambda: not window.scanner.running)
    time.sleep(0.3)
    qapp.processEvents()
    assert slow.stopped == 1 and slow.calls == 1 and not window.scanner.running   # not started again by itself


def test_a_cancelled_write_all_is_not_finished_by_the_automatic_sync(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 4)
    _sidecars_on(window)
    monkeypatch.setattr(dialogs, "info", lambda *a: None)
    real = xmp.sync

    def cancelling(db, *a, should_stop=None, **k):
        n = [0]

        def stop():
            n[0] += 1
            if n[0] == 2:                      # the user presses Cancel after the first photo
                window.scanner.cancel_job()
            return should_stop()

        return real(db, *a, should_stop=stop, **k)

    monkeypatch.setattr(xmp, "sync", cancelling)
    window.scanner.write_all_sidecars()
    _wait(qapp, lambda: not window.scanner.running)
    assert len(_sidecar_names(tmp_path / "pics")) == 1
    monkeypatch.setattr(xmp, "sync", real)
    window.data_changed()                      # the automatic sync runs: it does not write the rest
    time.sleep(0.3)
    _wait(qapp, lambda: not window.scanner.running)
    assert len(_sidecar_names(tmp_path / "pics")) == 1
    window.scanner.write_all_sidecars()        # the next explicit "Write all" does
    _wait(qapp, lambda: not window.scanner.running and len(_sidecar_names(tmp_path / "pics")) == 4)


def test_turning_sidecars_off_cancels_a_running_sync_before_asking(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs, worker

    person, ids = _library(window, tmp_path, "Anna", 2)
    monkeypatch.setattr(dialogs, "info", lambda *a: None)
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: False)
    window.library.xmp_box.setChecked(True)
    _wait(qapp, lambda: not window.scanner.running)
    slow = _SlowSync(xmp.sync)
    monkeypatch.setattr(xmp, "sync", slow)
    window.data_changed()
    _wait(qapp, lambda: slow.active == 1)
    window.scanner.queued.append(("sidecars_auto", None))      # and one waiting
    state = {}

    def ask(parent):
        t = window.scanner.thread
        state["running"] = t is not None and not t.isFinished()
        state["queued"] = [q for q in window.scanner.queued if q[0] in worker.SIDECAR_JOBS]
        return False

    monkeypatch.setattr(dialogs, "ask_delete_sidecars", ask)
    window.library.xmp_box.setChecked(False)
    assert not window.library.xmp_box.isEnabled() and not state     # nothing blocked: the job is only asked to stop
    _wait(qapp, lambda: bool(state))
    assert state == {"running": False, "queued": []} and slow.stopped == 1
    assert window.library.xmp_box.isEnabled()
    _wait(qapp, lambda: not window.scanner.running)
    assert slow.calls == 1


def test_closing_stops_the_sync_and_nothing_new_starts(qapp, window, tmp_path, monkeypatch):
    person, ids = _library(window, tmp_path, "Anna", 2)
    _sidecars_on(window)
    slow = _SlowSync(xmp.sync)
    monkeypatch.setattr(xmp, "sync", slow)
    window.data_changed()
    _wait(qapp, lambda: slow.active == 1)
    t = window.scanner.thread
    window.scanner.shutdown()
    window.scanner.stop()
    window.scanner.wait(5000)                  # as the scanner is waited for: a running thread is never destroyed
    assert t.isFinished() and slow.stopped == 1
    window.scanner.request_sidecars()
    assert not window.scanner._auto_timer.isActive()


# ---- round 2 -------------------------------------------------------------------------------------------------------
def test_the_automatic_sync_is_quiet_and_does_not_lock_scan_or_regroup(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    _sidecars_on(window)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda *a: shown.append(a))
    slow = _SlowSync(xmp.sync, limit=3.0)
    monkeypatch.setattr(xmp, "sync", slow)
    window.library.refresh()
    window.side_status.setText("before")
    window.data_changed()
    _wait(qapp, lambda: slow.active == 1)
    qapp.processEvents()
    assert not window.side_progress.isVisibleTo(window) and window.side_status.text() != "Working…"
    assert not window.job_cancel_btn.isVisibleTo(window)                      # no Cancel for the first 2 seconds
    assert window.library.scan_btn.isEnabled() and window.library.regroup_btn.isEnabled()
    assert not window.scanner.busy and window.scanner.running
    # starting a scan interrupts it; it is queued again afterwards
    window.library.scan_btn.click()
    _wait(qapp, lambda: slow.stopped == 1)
    _wait(qapp, lambda: not window.scanner.running and slow.calls >= 2)
    assert not shown


def test_a_failing_automatic_sync_shows_no_dialog_only_the_library_status(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    person, ids = _library(window, tmp_path, "Anna", 2)
    _sidecars_on(window)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda *a: shown.append(a))
    monkeypatch.setattr(xmp, "sync", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    window.data_changed()
    _wait(qapp, lambda: "boom" in window.library.xmp_status.text())
    _wait(qapp, lambda: not window.scanner.running)
    assert not shown
