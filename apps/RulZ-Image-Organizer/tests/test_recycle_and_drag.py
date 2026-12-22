"""Move to Recycle Bin for picked photos (rulz/remove.py), selecting on a person's page, and dragging photos out."""
import os

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QDrag, QMouseEvent
from PySide6.QtWidgets import QApplication

from rulz import recycle, remove
from test_duplicates_find import Lib, add_face
from test_duplicates_gui import _delete_windows, said  # noqa: F401 - fixtures
from test_transfer_gui import _wait, window  # noqa: F401 - a fixture


# ---- the job -----------------------------------------------------------------------------------------------------
@pytest.fixture
def lib(db, tmp_path):
    return Lib(db, tmp_path / "photos")


def _remove(db, lib, *ids, **kw):
    return remove.remove_photos(db, remove.requests(db, {i: lib.path(i) for i in ids}), **kw)


def test_picked_photos_go_to_the_bin_with_their_rows(db, lib, fake_bin):
    a, b, c = lib.add("a.jpg"), lib.add("b.jpg"), lib.add("v.mp4", kind=1, faces_done=0)
    db.add_to_album(db.create_album("Best"), [a, b])
    face = add_face(db, a, (.1, .1, .2, .2), db.create_person("Mom"), "user")
    res = _remove(db, lib, a, c)
    assert (res.removed, res.skipped, res.stopped, res.problems) == (2, 0, False, [])
    assert lib.ids() == {b} and os.listdir(lib.folder) == ["b.jpg"] and len(fake_bin.files()) == 2
    assert res.deleted_faces == [face] and not db.people(True) and not db.q("SELECT * FROM recycle_guards")


def test_what_cant_go_safely_stays(db, lib, fake_bin):
    a, b, c, d = (lib.add(f"{n}.jpg") for n in "abcd")
    doomed = remove.requests(db, {i: lib.path(i) for i in (a, b, c, d)} | {999: "gone.jpg"})
    assert len(doomed) == 4
    st = os.stat(lib.path(a))
    with open(lib.path(a), "r+b") as f:        # another picture, with the same size and date
        f.write(b"X")
    os.utime(lib.path(a), (st.st_atime, st.st_mtime))
    db.x("UPDATE photos SET path=? WHERE id=?", (str(lib.folder / "moved.jpg"), b))
    os.unlink(lib.path(c))
    res = remove.remove_photos(db, doomed)
    assert res.removed == 1 and res.skipped == 3 and lib.ids() == {a, b, c} and len(fake_bin.asked) == 1
    said = {os.path.basename(p): why for p, why in res.problems}
    assert "scan first" in said["a.jpg"] and "changed in your library" in said["b.jpg"] and "c.jpg" in said


def test_a_photo_windows_deletes_for_good_comes_back(db, lib, fake_bin):
    a, b = lib.add("a.jpg"), lib.add("b.jpg")
    fake_bin.mode = "permanent"
    res = _remove(db, lib, a, b)
    assert res.stopped and res.removed == 0 and lib.ids() == {a, b}
    assert sorted(os.listdir(lib.folder)) == ["a.jpg", "b.jpg"]


# ---- the window --------------------------------------------------------------------------------------------------
@pytest.fixture
def wlib(qapp, window, tmp_path):  # noqa: F811
    lib = Lib(window.db, tmp_path / "photos")
    lib.photos = [lib.add(f"{n}.jpg", taken=1.6e9 + n) for n in range(5)]
    lib.mom, lib.dad = window.db.create_person("Mom"), window.db.create_person("Dad")
    for i in lib.photos[:4]:
        add_face(window.db, i, (.1, .1, .2, .2), lib.mom, "user")
    for i in lib.photos[2:4]:
        add_face(window.db, i, (.5, .1, .2, .2), lib.dad, "user")
    window.data_changed()
    return lib


def _send(grid, kind, pos, buttons, mods=Qt.NoModifier):
    button = Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton
    QApplication.sendEvent(grid.viewport(), QMouseEvent(
        kind, QPointF(pos), QPointF(grid.viewport().mapToGlobal(pos)), button, buttons, mods))


def _click(grid, key, mods=Qt.NoModifier):
    pos = grid._rect_of(grid.index_of[key]).center()
    _send(grid, QEvent.MouseButtonPress, pos, Qt.LeftButton, mods)
    _send(grid, QEvent.MouseButtonRelease, pos, Qt.NoButton, mods)


def _drag(grid, key):
    pos = grid._rect_of(grid.index_of[key]).center()
    _send(grid, QEvent.MouseButtonPress, pos, Qt.LeftButton)
    _send(grid, QEvent.MouseMove, pos + QPoint(2, 0), Qt.LeftButton)
    _send(grid, QEvent.MouseMove, pos + QPoint(40, 0), Qt.LeftButton)
    _send(grid, QEvent.MouseButtonRelease, pos + QPoint(40, 0), Qt.NoButton)


@pytest.fixture
def drags(monkeypatch):
    """Every drag that would have started: the names of the files."""
    out = []

    def run(self, actions, default):
        assert actions == default == Qt.CopyAction  # never a move
        out.append([os.path.basename(u.toLocalFile()) for u in self.mimeData().urls()])
        assert not self.pixmap().isNull()
        return Qt.CopyAction

    monkeypatch.setattr(QDrag, "exec", run)
    return out


def _person(window, person):  # noqa: F811
    window.open_person(person)
    return window.people.detail


@pytest.mark.parametrize("tab", [0, 3])
def test_delete_several_photos_on_a_persons_page(qapp, window, wlib, said, fake_bin, tab):  # noqa: F811
    page = _person(window, wlib.mom)
    page.tabs.buttons[tab].click()
    grid = page.stack.currentWidget()
    p = wlib.photos
    assert page.photo_bar.isHidden()
    _click(grid, p[0], Qt.ControlModifier)
    _click(grid, p[1])
    assert grid.selected == {p[0], p[1]} and not page.photo_bar.isHidden() and "2" in page.photo_bar.text.text()
    said.answer = False
    page.recycle_btn.click()
    assert not window.scanner.running and grid.selected and not fake_bin.asked
    said.answer = True
    page.recycle_btn.click()
    _wait(qapp, lambda: not window.scanner.running and not window._refresh_timer.isActive())
    assert "Move 2 photos" in said[0][1] and "2 photos moved to the Recycle Bin" in said[-1][1]
    assert wlib.ids() == set(p[2:]) and {t.key for t in grid.flat} == {p[2], p[3]} and page.photo_bar.isHidden()
    assert not window.db.undo_steps()


def test_deleting_everything_of_a_person_goes_back_to_people(qapp, window, wlib, said):  # noqa: F811
    page = _person(window, wlib.dad)
    page.photos.select_all()
    page.recycle_btn.click()
    _wait(qapp, lambda: not window.scanner.running and not window._refresh_timer.isActive())
    assert window.people.currentWidget() is window.people.overview


def test_the_selection_doesnt_follow_to_another_person_or_tab(window, wlib):  # noqa: F811
    page = _person(window, wlib.mom)
    page.photos.select_all()
    page.tabs.buttons[page.TAB_FACES].click()
    assert page.photo_bar.isHidden() and not page.photos.selected
    page.tabs.buttons[page.TAB_PHOTOS].click()
    page.photos.select_all()
    _person(window, wlib.dad)
    assert not page.photos.selected and page.photo_bar.isHidden()


def test_favourite_from_a_persons_page(window, wlib):  # noqa: F811
    page = _person(window, wlib.dad)
    page.photos.select_all()
    page.fav_btn.click()
    assert window.db.favorite_ids() == set(wlib.photos[2:4]) and page.fav_btn.text() == "Remove favourite"


def test_delete_from_the_photos_page(qapp, window, wlib, said, monkeypatch):  # noqa: F811
    window.navigate(window.PHOTOS)
    ph = window.photos
    _click(ph.grid, wlib.photos[4], Qt.ControlModifier)
    with monkeypatch.context() as m:
        m.setattr(recycle, "available", lambda: recycle.NO_BIN)
        ph.recycle_btn.click()
    assert said[-1][1] == recycle.NO_BIN and not window.scanner.running
    ph.recycle_btn.click()
    _wait(qapp, lambda: not window.scanner.running)
    assert wlib.ids() == set(wlib.photos[:4])


def test_drag_photos_out(window, wlib, drags, monkeypatch):  # noqa: F811
    window.navigate(window.PHOTOS)
    grid, p, opened = window.photos.grid, wlib.photos, []
    monkeypatch.setattr(window, "open_viewer", lambda *a, **k: opened.append(a))
    _drag(grid, p[1])  # nothing selected: that photo alone, and it doesn't open
    assert drags == [["1.jpg"]] and not opened and not grid.selected
    _click(grid, p[0], Qt.ControlModifier)
    _click(grid, p[2])
    _drag(grid, p[0])  # a selected one: all of them, and they stay selected
    assert sorted(drags[-1]) == ["0.jpg", "2.jpg"] and grid.selected == {p[0], p[2]}
    _drag(grid, p[3])  # not selected yet: it joins them
    assert sorted(drags[-1]) == ["0.jpg", "2.jpg", "3.jpg"]
    _click(grid, p[0])  # a plain click still deselects
    assert grid.selected == {p[2], p[3]} and len(drags) == 3 and not opened
    grid.clear_selection()
    _click(grid, p[0])
    assert len(opened) == 1
    page = _person(window, wlib.mom)
    _drag(page.photos, p[0])
    assert drags[-1] == ["0.jpg"]


def test_drag_out_of_the_viewer(qapp, window, wlib, drags):  # noqa: F811
    from PIL import Image

    path = wlib.path(wlib.photos[4])
    Image.new("RGB", (400, 300), "teal").save(path)
    window.open_viewer([wlib.photos[4]], 0)
    v = window.viewer
    _wait(qapp, lambda: not v._loading and not v.canvas.image.isNull())
    start = v.canvas.image_rect().center()

    def send(kind, pos, buttons):
        button = Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton
        QApplication.sendEvent(v.canvas, QMouseEvent(kind, pos, pos, button, buttons, Qt.NoModifier))

    send(QEvent.MouseButtonPress, start, Qt.LeftButton)
    send(QEvent.MouseMove, start + QPointF(60, 0), Qt.LeftButton)
    send(QEvent.MouseButtonRelease, start + QPointF(60, 0), Qt.NoButton)
    assert drags == [["4.jpg"]]
