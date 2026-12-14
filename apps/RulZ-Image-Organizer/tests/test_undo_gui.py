"""Undo in the window (offscreen): Ctrl+Z, a text field keeping its own Ctrl+Z, the sidebar button and its menu,
the toast's Undo, and the message when an undo is refused."""
import time
from datetime import datetime

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu


def _wait(qapp, cond, timeout=10):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.01)


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    from PySide6.QtCore import QTimer

    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    win.activateWindow()
    yield win
    win.scanner.thread = None
    win.close()
    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()


def _library(window, tmp_path, n=4):
    from PIL import Image

    db = window.db
    folder = tmp_path / "pics"
    folder.mkdir(exist_ok=True)
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,?,0)", (str(folder),))
    rng = np.random.default_rng(2)
    for i in range(n):
        path = folder / f"p{i}.jpg"
        Image.new("RGB", (32, 24), (i * 30, 20, 90)).save(path)
        db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done) "
             "VALUES(?,1,?,1,1,?,32,24,?,1)",
             (i + 1, str(path), str(i), datetime(2021, 5, 1 + i, 12).timestamp()))
    mom = db.create_person("Mom")
    for i in range(n):
        db.x("INSERT INTO faces(photo_id,x,y,w,h,score,embedding,person_id,assigned_by) VALUES(?,.1,.1,.2,.2,.9,?,?,'auto')",
             (i + 1, rng.normal(size=128).astype(np.float32).tobytes(), mom))
    db.cleanup_people()
    window.data_changed()
    return mom


def _ctrl_z(widget):
    """Ctrl+Z as the user presses it: shortcuts only reach the active window."""
    from PySide6.QtWidgets import QApplication

    widget.window().activateWindow()
    _wait(QApplication.instance(), widget.window().isActiveWindow)
    QTest.keyClick(widget, Qt.Key_Z, Qt.ControlModifier)


def test_ctrl_z_undoes_the_latest_step(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    window.toggle_favorites([1, 2])
    assert window.db.favorite_ids() == {1, 2}
    assert window.undo_btn.isEnabled() and window.undo_btn.text().strip().startswith("Undo: ")
    assert window.undo_btn.toolTip() == "Undo “Add 2 photos to favourites” (Ctrl+Z)"
    window.photos.grid.setFocus()
    _ctrl_z(window.photos.grid)
    assert window.db.favorite_ids() == set()
    assert not window.undo_btn.isEnabled() and window.undo_btn.text().strip() == "Undo"
    _ctrl_z(window.photos.grid)  # nothing to undo: nothing happens


def test_ctrl_z_in_a_text_field_undoes_the_text(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    window.toggle_favorites([3])
    box = window.photos.search
    box.setFocus()
    _wait(qapp, box.hasFocus)
    QTest.keyClicks(box, "abc")
    assert box.text() == "abc"
    _ctrl_z(box)
    assert box.text() == ""              # the field's own undo took the typing back
    assert window.db.favorite_ids() == {3}
    assert len(window.db.undo_steps()) == 1


def test_sidebar_menu_undoes_several_steps(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import main_window

    mom = _library(window, tmp_path)
    window.navigate(window.PEOPLE)
    db = window.db
    with db.undoable("Rename “Mom” to “Mother”"):
        db.rename_person(mom, "Mother")
    window.toggle_favorites([1])
    with db.undoable("Hide Mother"):
        db.set_hidden(mom, True)
    window._update_undo_button()
    assert window.undo_btn.toolTip() == "Undo “Hide Mother” (Ctrl+Z)"
    shown = []

    class Menu(QMenu):
        def exec(self, pos=None):
            shown.append([a.text() for a in self.actions()])
            self.actions()[-1].trigger()          # the oldest: undoes all three, newest first
    monkeypatch.setattr(main_window, "QMenu", Menu)
    window.undo_menu_btn.click()
    assert shown[0][0] == "Hide Mother" and shown[0][2].startswith("Rename “Mom” to “Mother”")
    assert db.person(mom).name == "Mom" and not db.person(mom).hidden and db.favorite_ids() == set()
    assert db.undo_steps() == []
    assert not window.undo_btn.isEnabled()


def test_toast_after_an_edit_and_its_undo(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    mom = _library(window, tmp_path)
    window.open_person(mom)
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: True)
    window.people.detail._ungroup()
    assert window.db.person(mom) is None
    assert window.toast.isVisible() and window.toast.undo_btn.isVisible()
    assert window.toast.text.text() == "Ungrouped Mom"
    window.toast.undo_btn.click()
    assert window.db.person(mom).name == "Mom"
    assert window.toast.isVisible() and not window.toast.undo_btn.isVisible()
    assert window.toast.text.text() == "Undone: Ungroup Mom"


def test_person_page_stays_open_when_its_person_comes_back(qapp, window, tmp_path):
    mom = _library(window, tmp_path)
    db = window.db
    other = db.create_person("Other")
    db.assign_faces([4], other)
    window.open_person(other)
    with db.undoable("Merge"):
        db.merge_people([other], mom)
    window.data_changed()
    assert window.people.currentWidget() is window.people.overview  # Other is gone
    window.open_person(mom)
    window.undo()
    assert window.people.currentWidget() is window.people.detail and window.people.detail.person_id == mom


def test_a_refused_undo_says_why(qapp, window, tmp_path, monkeypatch):
    from rulz.db import Database
    from rulz.ui import dialogs

    mom = _library(window, tmp_path)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    window.toggle_favorites([4])                            # an older step
    with window.db.undoable("Take a face away from Mom"):
        window.db.unassign_faces([1])
    other = Database()
    other.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=1", (mom,))
    other.close()
    window.photos.grid.setFocus()
    _ctrl_z(window.photos.grid)
    assert shown and shown[0][0] == "Couldn't undo"
    assert shown[0][1].startswith("Couldn't undo “Take a face away from Mom”: the library changed since then (")
    assert shown[0][1].endswith("Older steps were cleared too.")
    assert window.db.undo_steps() == [] and window.db.favorite_ids() == {4}
    assert not window.undo_btn.isEnabled()


def test_the_viewer_shows_an_undone_favourite(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.open_viewer([1, 2], 0)
    v = window.viewer
    _wait(qapp, lambda: not v._loading)
    v._toggle_favorite()
    assert v.fav_btn.isChecked()
    v.setFocus()
    _ctrl_z(v)
    assert not v.fav_btn.isChecked() and window.db.favorite_ids() == set()


# ---- review fixes (1.10.0) ---------------------------------------------------------------------------------
@pytest.mark.parametrize("job, words", [("regroup", "regrouped"), ("remove", "folder is removed")])
def test_undo_is_paused_while_a_regroup_or_folder_removal_runs(qapp, window, tmp_path, job, words):
    from types import SimpleNamespace

    _library(window, tmp_path)
    window.toggle_favorites([2])
    window.scanner.thread = SimpleNamespace(job=job)  # the job is running on the scan thread
    window._scan_started()
    assert not window.undo_btn.isEnabled() and words in window.undo_btn.toolTip()
    window.photos.grid.setFocus()
    _ctrl_z(window.photos.grid)
    assert window.db.favorite_ids() == {2}  # nothing undone
    assert words in window.toast.text.toolTip()
    window.scanner.thread = None
    window._update_undo_button()
    assert window.undo_btn.isEnabled()


def test_a_multi_step_undo_that_stops_says_what_was_undone(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs
    from rulz.undo import UndoResult

    _library(window, tmp_path)
    window.toggle_favorites([1])
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    for last, title in ((UndoResult("busy", "Older"), "Library is busy"),
                        (UndoResult("files", "Older"), "Couldn't undo")):
        shown.clear()
        monkeypatch.setattr(window.db, "undo_to", lambda step_id, last=last: [
            UndoResult("done", "Newest"), UndoResult("done", "Middle"), last])
        window.undo(1)
        assert shown[0][0] == title
        text = shown[0][1]
        assert text.startswith("2 steps were undone, back to “Middle”.")
        assert "the older steps weren't undone" in text and "nothing was undone" not in text
    shown.clear()
    monkeypatch.setattr(window.db, "undo_to", lambda step_id: [UndoResult("busy", "Newest")])
    window.undo(1)
    assert "so nothing was undone" in shown[0][1]


def test_suggestions_are_worked_out_again_after_an_undo_during_a_scan(qapp, data_dir, monkeypatch):
    from types import SimpleNamespace

    from rulz.db import Database
    from rulz.ui import people_page
    from rulz.ui.people_page import PersonPage

    db = Database()
    calls = []
    monkeypatch.setattr(people_page.clustering, "suggestions", lambda d, pid: calls.append(pid) or [(7, 0.9)])
    ctx = SimpleNamespace(db=db, data_version=1, undo_seq=0, scanner=SimpleNamespace(running=True))
    page = PersonPage(ctx, SimpleNamespace(back=lambda: None))
    page.person_id = 5
    page._show_suggestions()
    ctx.data_version = 2  # the scan changed something: kept
    page._show_suggestions()
    assert len(calls) == 1
    ctx.data_version, ctx.undo_seq = 3, 1  # an undo: worked out again, scan or not
    page._show_suggestions()
    assert len(calls) == 2
    ctx.data_version = 4
    page._show_suggestions()
    assert len(calls) == 2
    db.close()


def test_drawn_faces_are_named_one_at_a_time(qapp):
    """A second box read while the first one's "Who is this?" is open waits for it (no nested dialog, no shared
    step); one read while another edit's dialog is open waits for that."""
    from types import SimpleNamespace

    from rulz.ui.viewer import ViewerPage as Viewer

    db = SimpleNamespace(_undo_depth=0)
    v = SimpleNamespace(ctx=SimpleNamespace(db=db), _tag_queue=[], _tagging=False, _embeds=2, order=[],
                        _tag_timer=SimpleNamespace(start=lambda: v.order.append("timer")))
    v._next_tag = lambda: Viewer._next_tag(v)

    def tag(gen, found, err):
        v.order.append(("open", found))
        if found == "first":  # the second box is read while this dialog is open
            Viewer._face_embedded(v, gen, "second", "")
            assert v._tag_queue == [(gen, "second", "")]
        v.order.append(("close", found))
    v._tag_face = tag
    Viewer._face_embedded(v, 1, "first", "")
    assert v.order == [("open", "first"), ("close", "first"), "timer"]
    v._next_tag()
    assert v.order[-2:] == [("open", "second"), ("close", "second")] and v._tag_queue == []
    db._undo_depth = 1  # another edit's dialog is open
    v.order.clear()
    Viewer._face_embedded(v, 1, "third", "")
    assert v.order == ["timer"] and v._tag_queue
    db._undo_depth = 0
    v._next_tag()
    assert v.order[-2:] == [("open", "third"), ("close", "third")]
