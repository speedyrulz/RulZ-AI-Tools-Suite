"""Regression tests for the second audit (December 2026): the window's controls around a run, undo of a run, the
large preview during a run, and Export dataset. Nothing here contacts a server or opens a real message box."""
import os
import shutil
import stat
import types
from pathlib import Path, PureWindowsPath

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

import rulz_events
from captioner import export, export_dialog, main_window, vast
from captioner.model import BUSY, IDLE, QUEUED, UNDO_STEPS, History


def _image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = QImage(16, 16, QImage.Format_RGB32)
    img.fill(QColor("green"))
    assert img.save(str(path))
    return str(path)


def _fill(win, tmp_path, captions):
    """One image per caption (None: no caption file), listed in this order."""
    paths = []
    for i, caption in enumerate(captions):
        p = _image(tmp_path / "set" / f"{i:02}.png")
        if caption is not None:
            Path(p).with_suffix(".txt").write_text(caption, encoding="utf-8")
        paths.append(p)
    win.model.add_paths(paths)
    QApplication.processEvents()
    return paths


def _statuses(win):
    return [it["status"] for it in win.model.items]


@pytest.fixture
def critical(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda parent, title, text, *a: shown.append(title)))
    return shown


# ------------------------------------------------------------------ undo after a run or a failed start
def test_undo_is_back_after_a_finished_run(win, tmp_path):
    paths = _fill(win, tmp_path, [None, None])
    win._begin_job([0, 1], win.engine, "captioning")
    assert win.a_stop.isEnabled() and not win.a_undo.isEnabled()
    for p in paths:
        win._on_captioned(p, "a cat")
    win._on_finished()
    assert not win.a_stop.isEnabled()
    assert win.a_undo.isEnabled() and win.a_undo.toolTip() != "Not while captioning"
    win.undo()
    assert [it["caption"] for it in win.model.items] == ["", ""]


@pytest.mark.parametrize("end", ["error", "cancel"])
def test_undo_is_back_after_a_server_start_that_failed_or_was_stopped(win, tmp_path, critical, end):
    _fill(win, tmp_path, ["old"])
    win.model.set_caption(0, "typed")
    win._begin_job([0], win.engine, "captioning")
    win.starting, win.pending_job = True, ([], "", "", {})
    win._servers_error("port in use") if end == "error" else win._servers_cancelled()
    assert not win.a_stop.isEnabled() and not win.starting and win.pending_job is None
    assert _statuses(win) == [IDLE] and win.progress.isHidden()
    assert win.a_undo.isEnabled()
    assert critical == (["Server failed to start"] if end == "error" else [])


# ------------------------------------------------------------------ a server start while a job runs elsewhere
@pytest.mark.parametrize("engine", ["vast", "engine"])
@pytest.mark.parametrize("end", ["error", "cancel", "ready"])
def test_a_server_start_leaves_the_controls_of_a_job_running_elsewhere(win, tmp_path, monkeypatch, critical,
                                                                       engine, end):
    _fill(win, tmp_path, [None, None])
    job = getattr(win, engine)
    win._begin_job([0, 1], job, "captioning")
    win.model.set_status(win.model.items[0]["path"], BUSY)
    win.progress.setVisible(True)
    note = win.job_note
    job.active = True
    try:
        win.starting = True
        if end == "ready":
            monkeypatch.setattr(win.servers, "running", lambda: True)
            win._servers_ready([{"url": "http://127.0.0.1:1/v1"}])
        else:
            win._servers_error("no such file") if end == "error" else win._servers_cancelled()
        assert not win.starting
        assert win.a_stop.isEnabled()  # or the job can't be stopped any more
        assert _statuses(win) == [BUSY, QUEUED]
        assert not win.progress.isHidden()
        assert not win.a_undo.isEnabled() and win.job_note is note  # the running job's note is still to come
    finally:
        job.active = False
    win._on_finished()  # the job's own end cleans up
    assert not win.a_stop.isEnabled() and _statuses(win) == [IDLE, IDLE] and win.progress.isHidden()


def test_a_run_that_ends_because_the_servers_do_not_start_leaves_a_failed_note(win, tmp_path, monkeypatch):
    order = []
    monkeypatch.setattr(rulz_events, "post_job_note", lambda app, result, *a, **k: order.append(result))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a: order.append("box")))
    _fill(win, tmp_path, [None])
    win._begin_job([0], win.engine, "captioning")
    win.pending_job = ([], "", "", {})
    win._servers_error("the model did not load")
    assert order == ["failed", "box"]  # before the box: it stays open until somebody is back at the PC
    assert win.job_note is None
    win._servers_error("only the servers were started")  # no job waited for them
    assert order == ["failed", "box", "box"]
    win._begin_job([0], win.engine, "captioning")
    win.pending_job = ([], "", "", {})
    win._servers_cancelled()  # stopped by the user
    assert order == ["failed", "box", "box"] and win.job_note is None


# ------------------------------------------------------------------ typing while captions arrive
def test_edits_during_a_run_do_not_split_its_undo_step(win, tmp_path):
    n = UNDO_STEPS + 5
    paths = _fill(win, tmp_path, [None] * n + ["mine"])
    win._begin_job(list(range(n)), win.engine, "captioning")
    for i, p in enumerate(paths[:n]):
        win._on_captioned(p, f"job {i}")
        if i < 3:
            win.model.set_caption(n, f"edit {i}")
    steps = win.model.history.undo
    assert [(s["label"], len(s["changes"])) for s in steps] == [("captioning", n)] + [("edit", 1)] * 3
    win._on_finished()
    for _ in range(4):
        win.undo()
    assert [it["caption"] for it in win.model.items] == [""] * n + ["mine"]


def test_changes_without_a_group_are_never_merged():
    h = History()
    h.record(None, "a")
    h.record(None, "b")
    assert [s["changes"] for s in h.undo] == [["a"], ["b"]]


def _type_in_preview(win, row, text):
    win.grid.preview_requested.emit(win.proxy.index(row, 0))
    w = win._preview
    w.edit.moveCursor(QTextCursor.End)
    QTest.keyClicks(w.edit, text)
    assert w.edit.document().isModified()
    return w


def test_captions_of_other_images_leave_the_previews_typing_alone(win, tmp_path):
    paths = _fill(win, tmp_path, [None, None, None])
    win._begin_job([0, 1], win.engine, "captioning")
    w = _type_in_preview(win, 2, "abc")
    QTest.keyClick(w.edit, Qt.Key_Return)
    win._on_captioned(paths[0], "a cat")
    QTest.keyClicks(w.edit, "def")
    win._on_captioned(paths[1], "a dog")
    assert w.edit.toPlainText() == "abc\ndef"
    assert [(s["label"], len(s["changes"])) for s in win.model.history.undo] == [("captioning", 2)]
    w.close()
    assert win.model.items[2]["caption"].startswith("abc") and "def" in win.model.items[2]["caption"]


def test_a_preview_text_that_cannot_be_saved_is_not_retried_for_other_images(win, tmp_path, monkeypatch, boxes):
    from captioner import model
    paths = _fill(win, tmp_path, [None] * 4)
    real = model.write_caption

    def write(path, text):
        if path == paths[3]:
            raise PermissionError(13, "locked")
        return real(path, text)

    monkeypatch.setattr(model, "write_caption", write)
    win._begin_job([0, 1, 2, 3], win.engine, "captioning")
    w = _type_in_preview(win, 3, "mine")
    for p in paths[:3]:
        win._on_captioned(p, "a cat")
    assert boxes == []
    win._on_captioned(paths[3], "a cat")  # its own caption: this one matters, once
    assert boxes == ["Save failed"]
    monkeypatch.setattr(model, "write_caption", real)
    w.close()


def test_typing_for_the_other_image_of_a_pair_is_still_saved_first(win, tmp_path):
    png, jpg = _image(tmp_path / "a.png"), _image(tmp_path / "a.jpg")  # both use a.txt
    win.model.add_paths([png, jpg])
    win._begin_job([win.model.index_of[png]], win.engine, "captioning")
    w = _type_in_preview(win, win.model.index_of[jpg], "mine")
    win._on_captioned(png, "from the model")
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "mine"
    w.close()


def test_recovered_captions_leave_the_preview_of_another_image_alone(win, tmp_path, monkeypatch):
    paths = _fill(win, tmp_path, [None, None])
    win._begin_job([], win.vast, "captions from vast.ai")
    monkeypatch.setattr(win.vast, "_hashes", {p: None for p in paths}, raising=False)
    w = _type_in_preview(win, 1, "mine")
    assert win._on_recovered(paths[0], "a cat") and win.model.items[0]["caption"] == "a cat"
    assert w.edit.document().isModified() and win.model.items[1]["caption"] == ""
    assert win._on_recovered(paths[1], "a dog")  # the shown image: the typing counts as its caption
    assert win.model.items[1]["caption"] == "mine"
    assert vast.text_hash("mine") == vast.text_hash((tmp_path / "set" / "01.txt").read_text(encoding="utf-8"))
    w.close()


# ------------------------------------------------------------------ the right-click menu
def _menu(win, monkeypatch, row, meanwhile, action):
    """Right-click `row`, run meanwhile() while the menu is open, then choose `action`."""
    class FakeMenu(QMenu):
        def exec(self, *a):
            meanwhile()
            next(x for x in self.actions() if x.text() == action).trigger()

    monkeypatch.setattr(main_window, "QMenu", FakeMenu)
    win.grid.resize(800, 500)
    win.grid.show()
    QApplication.processEvents()
    win._context_menu(win.grid.visualRect(win.proxy.index(row, 0)).center())


def test_the_grid_menu_keeps_its_image_when_the_rows_move(win, tmp_path, monkeypatch):
    paths = _fill(win, tmp_path, [None, None, None, None])
    ran = []
    monkeypatch.setattr(main_window, "subprocess", types.SimpleNamespace(Popen=ran.append))
    win.proxy.set_filter(mode="missing")
    _menu(win, monkeypatch, 1, lambda: win.model.set_caption(0, "a cat"), "Preview")  # 00.png leaves the grid
    assert win._preview.path == paths[1]
    win._preview.close()
    win._preview = None
    # rows are now 01, 02, 03: the clicked image itself leaves, so no other image may open
    _menu(win, monkeypatch, 0, lambda: win.model.set_caption(1, "a dog"), "Preview")
    assert win._preview is None and "01.png" in win.statusBar().currentMessage()
    _menu(win, monkeypatch, 0, lambda: win.model.set_caption(2, "a fox"), "Show in Explorer")
    assert ran == [f'explorer /select,"{os.path.normpath(paths[2])}"']


def test_explorer_gets_a_path_with_a_comma_in_quotes(win, tmp_path, monkeypatch):
    p = _image(tmp_path / "anna,beach.png")  # no space: a list argument would go out without quotes
    win.model.add_paths([p])
    ran = []
    monkeypatch.setattr(main_window, "subprocess", types.SimpleNamespace(Popen=ran.append))
    _menu(win, monkeypatch, 0, lambda: None, "Show in Explorer")
    monkeypatch.setattr(export_dialog, "subprocess", types.SimpleNamespace(Popen=ran.append))
    export_dialog.show_in_explorer(tmp_path / "a,b" / "set")
    assert ran == [f'explorer /select,"{os.path.normpath(p)}"', f'explorer "{tmp_path / "a,b" / "set"}"']


# ------------------------------------------------------------------ the Export dialog
def _wait(dlg):
    for _ in range(1500):
        if dlg.worker is None:
            break
        QTest.qWait(10)
    assert dlg.worker is None


def _exported(folder):
    return {p.name: p.read_text(encoding="utf-8") for p in Path(folder).rglob("*.txt")}


def test_choosing_export_again_shows_the_list_as_it_is_now(win, tmp_path):
    _fill(win, tmp_path, ["one", None, None])
    win.s["export"] = {"parent": str(tmp_path / "out")}
    win.export_dataset()
    dlg = win._export_dlg
    dlg.name_box.setText("my set")
    assert dlg.plan.count == 1 and not dlg.r_selected.isEnabled()
    win.model.set_caption(1, "two")
    win.grid.setCurrentIndex(win.proxy.index(1, 0))
    win.export_dataset(True)
    assert win._export_dlg is dlg and dlg.dataset_name() == "my set"
    assert dlg.r_selected.isEnabled() and dlg.r_selected.isChecked() and dlg.plan.count == 1
    assert dlg.plan.files[0][2] == "two" and "1 selected" in dlg.r_selected.text()
    win.grid.clearSelection()
    win.export_dataset()  # nothing selected any more: back to all
    assert dlg.r_all.isChecked() and not dlg.r_selected.isEnabled() and dlg.plan.count == 2
    dlg.start()
    _wait(dlg)
    assert _exported(tmp_path / "out" / "my set") == {"00.txt": "one", "01.txt": "two"}
    win.export_dataset()  # a finished dialog can't export again: a new one
    assert win._export_dlg is not dlg and win._export_dlg.finished_path is None
    assert not dlg.isVisible() and win._export_dlg.isVisible()
    win._export_dlg.close()


def test_a_running_export_is_only_raised(win, tmp_path):
    _fill(win, tmp_path, ["one"])
    win.s["export"] = {"parent": str(tmp_path / "out")}
    win.export_dataset()
    dlg = win._export_dlg
    before = dlg.items
    dlg.worker = types.SimpleNamespace(isRunning=lambda: True)
    win.model.set_caption(0, "changed")
    win.export_dataset()
    assert win._export_dlg is dlg and dlg.items is before
    dlg.worker = None
    dlg.close()


def test_export_uses_the_captions_as_they_are_when_it_is_pressed(win, tmp_path):
    _fill(win, tmp_path, ["one", None])
    win.s["export"] = {"parent": str(tmp_path / "out")}
    win.export_dataset()
    dlg = win._export_dlg
    win.model.set_caption(0, "one fixed")
    win.model.set_caption(1, "two")
    dlg.start()
    _wait(dlg)
    assert _exported(dlg.finished_path) == {"00.txt": "one fixed", "01.txt": "two"}
    dlg.close()


def test_export_with_nothing_left_to_export_says_so_and_does_not_start(win, tmp_path):
    _fill(win, tmp_path, ["one"])
    win.s["export"] = {"parent": str(tmp_path / "out")}
    win.export_dataset()
    dlg = win._export_dlg
    win.model.clear()
    dlg.start()
    assert dlg.worker is None and "nothing to export" in dlg.error.text() and not dlg.export_btn.isEnabled()
    dlg.close()


def test_the_images_column_follows_the_scope_and_the_flags(tmp_path):
    items = [(_image(tmp_path / "s" / f"{i}.png"), "a cat", i > 0) for i in range(3)]
    dlg = export_dialog.ExportDialog(items, {items[0][0], items[1][0]}, "", {"parent": str(tmp_path / "out")},
                                     app_dir=tmp_path)
    assert dlg.table.item(0, 1).text() == "3"
    dlg.r_selected.setChecked(True)
    assert dlg.table.item(0, 1).text() == "2"
    dlg.flagged_box.setChecked(True)
    assert dlg.table.item(0, 1).text() == "1" == str(dlg.plan.count)


def test_a_remembered_folder_that_cannot_be_opened_does_not_block_the_dialog(win, tmp_path, monkeypatch):
    """A share that refuses the login or a locked drive: Path.exists() raises there on Python 3.10 to 3.13."""
    _fill(win, tmp_path, ["one"])
    bad = str(tmp_path / "share")

    def refusing(real):
        def check(self, *a, **k):
            if str(self).startswith(bad):
                raise OSError(22, "Logon failure")
            return real(self, *a, **k)
        return check

    monkeypatch.setattr(Path, "exists", refusing(Path.exists))
    win.s["export"] = {"parent": bad}
    with monkeypatch.context() as m:
        m.setattr(Path, "is_file", refusing(Path.is_file))
        win.export_dataset()
    dlg = win._export_dlg
    assert "Logon failure" in dlg.error.text() and not dlg.export_btn.isEnabled()
    dlg.parent_box.setText(str(tmp_path / "out"))
    assert dlg.error.text() == "" and dlg.export_btn.isEnabled()
    dlg.parent_box.setText(bad)  # is_file() answers now, exists() does not
    assert "can't be opened" in dlg.error.text() and not dlg.export_btn.isEnabled()
    with pytest.raises(export.ExportError, match="Logon failure"):
        export.run_export(dlg.plan, bad, "x")
    dlg.close()


# ------------------------------------------------------------------ the copy
def _plan(tmp_path):
    return export.build_plan([(_image(tmp_path / "s" / "1.png"), "a cat", False)])


def _refuse_rename(monkeypatch, times):
    real, tries = os.rename, []

    def rename(a, b):
        tries.append(a)
        if len(tries) <= times:
            raise PermissionError(13, "Access is denied")
        return real(a, b)

    monkeypatch.setattr(export.os, "rename", rename)
    monkeypatch.setattr(export, "RENAME_WAIT", 0, raising=False)
    return tries


def test_a_short_lock_at_the_last_rename_does_not_lose_the_export(tmp_path, monkeypatch):
    tries = _refuse_rename(monkeypatch, 2)
    done = export.run_export(_plan(tmp_path), str(tmp_path / "out"), "x")
    assert _exported(done) == {"1.txt": "a cat"} and len(tries) == 3


def test_a_lock_that_stays_still_fails_and_cancel_ends_the_wait(tmp_path, monkeypatch):
    tries = _refuse_rename(monkeypatch, 10 ** 6)
    with pytest.raises(export.ExportError, match="Access is denied"):
        export.run_export(_plan(tmp_path), str(tmp_path / "out"), "x")
    assert len(tries) == export.RENAME_TRIES and os.listdir(tmp_path / "out") == []
    tries.clear()
    with pytest.raises(export.Cancelled):
        export.run_export(_plan(tmp_path), str(tmp_path / "out"), "x", cancelled=lambda: len(tries) == 2)
    assert len(tries) == 2 and os.listdir(tmp_path / "out") == []


def test_cancel_removes_the_copies_of_read_only_images(tmp_path, monkeypatch):
    plan = _plan(tmp_path)
    src = plan.files[0][0]
    real = shutil.rmtree

    def as_on_windows(path, ignore_errors=False):  # there a read-only file can't be deleted
        if all(p.stat().st_mode & stat.S_IWRITE for p in Path(path).rglob("*") if p.is_file()):
            real(path, ignore_errors=ignore_errors)

    monkeypatch.setattr(export.shutil, "rmtree", as_on_windows)
    os.chmod(src, stat.S_IREAD)
    copied = []
    try:
        with pytest.raises(export.Cancelled):
            export.run_export(plan, str(tmp_path / "out"), "x", progress=lambda *a: copied.append(a),
                              cancelled=lambda: bool(copied))
        assert copied and os.listdir(tmp_path / "out") == []
        assert not os.stat(src).st_mode & stat.S_IWRITE  # the user's own file is not touched
    finally:
        os.chmod(src, stat.S_IREAD | stat.S_IWRITE)


@pytest.mark.parametrize("shown,name", [("\\\\nas\\dataset\\", "dataset"), ("D:\\", "D"), ("\\\\?\\C:\\", "C"),
                                        ("D:\\sets\\anna", "anna")])
def test_a_volume_root_exports_under_one_folder_name(monkeypatch, shown, name):
    monkeypatch.setattr(export, "Path", PureWindowsPath)
    assert export._volume_name(shown) == name
    assert export.layout({"k": shown}) == {"k": (name,)}
