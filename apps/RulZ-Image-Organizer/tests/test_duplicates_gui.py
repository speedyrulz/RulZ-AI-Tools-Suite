"""The Duplicates page, its tick grid and the background job (offscreen)."""
import os
import threading

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QDialog, QMainWindow, QPushButton

from rulz import duplicates, recycle
from rulz.duplicates import ALIKE, IDENTICAL
from test_duplicates_find import SAME, Lib, add_face
from test_transfer_gui import _wait, window  # noqa: F401 - a fixture


@pytest.fixture(autouse=True)
def _delete_windows(qapp):
    """The window of a finished test goes: each one left makes every later change of theme slower."""
    yield
    for w in qapp.topLevelWidgets():
        if isinstance(w, (QDialog, QMainWindow)):
            w.deleteLater()
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture
def lib(window, tmp_path):  # noqa: F811
    return Lib(window.db, tmp_path / "photos")


@pytest.fixture
def said(monkeypatch):
    """Every dialog that would have opened, as (title, text); confirmations are answered with ``said.answer``."""
    from rulz.ui import dialogs

    class Said(list):
        answer = True

    out = Said()
    monkeypatch.setattr(dialogs, "confirm", lambda parent, title, text, **k: out.append((title, text)) or out.answer)
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: out.append((title, text)))
    return out


def _open(qapp, window, kind=0):  # noqa: F811
    page = window.duplicates
    window.library.dup_btn.click()
    assert window.pages.currentWidget() is page
    _wait(qapp, lambda: page.found is not None and not page._searching)
    page.kinds.buttons[kind].click()
    return page


def _again(qapp, window):  # noqa: F811
    window.data_changed()
    _wait(qapp, lambda: not window.duplicates._searching)


def _job_done(qapp, window):  # noqa: F811
    page = window.duplicates
    _wait(qapp, lambda: not window.scanner.running and not page._again and not page._searching)


def _click(grid, key, button=Qt.LeftButton, double=False, mods=Qt.NoModifier):
    i = grid.index_of[key]
    grid._scroll_to(i)
    pos = QPointF(grid._rect_of(i).center())
    glob = QPointF(grid.viewport().mapToGlobal(pos.toPoint()))

    def send(kind, buttons):
        QApplication.sendEvent(grid.viewport(), QMouseEvent(kind, pos, glob, button, buttons, mods))

    send(QEvent.MouseButtonPress, button)
    send(QEvent.MouseButtonRelease, Qt.NoButton)
    if double:
        send(QEvent.MouseButtonDblClick, button)
        send(QEvent.MouseButtonRelease, Qt.NoButton)


def _key(grid, key, mods=Qt.NoModifier):
    QApplication.sendEvent(grid, QKeyEvent(QEvent.KeyPress, key, mods))


def _badges(view):
    return {t.key for t in view.grid.flat if t.badge == "Keep"}


# ---- the page ----------------------------------------------------------------------------------------------------
def test_opening_the_page_from_the_library(qapp, window, lib):  # noqa: F811
    a, b, c = (lib.add(f"trip/{n}.jpg", SAME, mtime=m) for n, m in (("a", 1), ("b", 2), ("c", 3)))
    page = _open(qapp, window)
    assert window.nav_buttons[window.LIBRARY].isChecked()
    view = page.view
    assert view.kind == IDENTICAL and view.ticked == {b, c} and _badges(view) == {a}
    assert page.kinds.buttons[0].text() == "Identical files (1)" and page.kinds.buttons[1].text() == "Look alike"
    tile = view.grid.flat[0]
    assert (tile.caption, tile.subcaption) == ("trip", f"400 × 300 · {duplicates.size_text(len(SAME))}")
    assert tile.tip.startswith(lib.path(a)) and view.grid.sections[0].title == "a.jpg"
    assert page.count.text() == f"2 photos, {duplicates.size_text(2 * len(SAME))}" and page.remove_btn.isEnabled()
    assert not [x for x in page.findChildren(QPushButton) if x.property("primary")]
    page.kinds.buttons[1].click()
    assert page.view.kind == ALIKE and not page.bar.isVisible()
    assert page.view.grid.empty_title == "No photos that look alike"
    page.back_btn.click()
    assert window.pages.currentWidget() is window.library


def test_nothing_is_ticked_among_look_alikes(qapp, window, lib):  # noqa: F811
    a, b = lib.add("a.jpg", size=(800, 600)), lib.add("b.jpg")
    page = _open(qapp, window, 1)
    assert page.view.ticked == set() and _badges(page.view) == {a}
    assert page.count.text() == "No photos ticked" and not page.remove_btn.isEnabled()
    _click(page.view.grid, b)
    assert page.view.ticked == {b} and page.remove_btn.isEnabled()


def test_one_photo_of_each_group_always_stays(qapp, window, lib):  # noqa: F811
    from rulz.ui.duplicates_page import KEEP_ONE

    a, b, c = (lib.add(f"{n}.jpg", SAME, mtime=m) for n, m in (("a", 1), ("b", 2), ("c", 3)))
    page = _open(qapp, window)
    view = page.view
    _click(view.grid, a)
    assert view.ticked == {b, c} and window.toast.text.toolTip() == KEEP_ONE
    _click(view.grid, b)                      # b stays too: now a can go
    _click(view.grid, a)
    assert view.ticked == {a, c} and _badges(view) == {b}   # the best one that isn't ticked
    assert [(r.photo_id, r.keeper_id, r.kind) for r in view.requests()] == [(a, b, IDENTICAL), (c, b, IDENTICAL)]
    _click(view.grid, a)
    assert view.ticked == {c} and _badges(view) == {a}


def test_keep_this_one_instead(qapp, window, lib):  # noqa: F811
    a, b, c = (lib.add(f"{n}.jpg", SAME, mtime=m) for n, m in (("a", 1), ("b", 2), ("c", 3)))
    page = _open(qapp, window)
    view = page.view
    view.keep_instead(c)
    assert view.ticked == {a, b} and _badges(view) == {c}
    assert {(r.photo_id, r.keeper_id) for r in view.requests()} == {(a, c), (b, c)}
    _again(qapp, window)                      # a new search keeps the choice
    assert view.ticked == {a, b} and _badges(view) == {c}
    d = lib.add("d.jpg", SAME, mtime=4)
    _again(qapp, window)
    assert view.ticked == {a, b, d} and _badges(view) == {c}
    window.db.delete_photos([c])
    _again(qapp, window)
    assert len(view.ticked) == 2 and _badges(view) == {a, b, d} - view.ticked


def test_photos_that_cant_go_are_shown_but_cant_be_ticked(qapp, window, lib, monkeypatch):  # noqa: F811
    a, b, c = (lib.add(f"{n}.jpg", SAME, mtime=m) for n, m in (("a", 1), ("b", 2), ("c", 3)))
    os.chmod(lib.path(b), 0o444)
    page = _open(qapp, window)
    view = page.view
    tile = view.grid.flat[1]
    assert tile.key == b and tile.locked and tile.subcaption == "Stays: it is read-only" and "read-only" in tile.tip
    assert view.ticked == {c}
    _click(view.grid, b)
    assert view.ticked == {c} and "read-only" in window.toast.text.toolTip()
    view.keep_instead(b)                      # b stays anyway: a isn't ticked for it
    assert view.ticked == {c} and _badges(view) == {b}
    os.chmod(lib.path(b), 0o666)


def test_without_the_recycle_bin_the_page_says_so(qapp, window, lib, monkeypatch):  # noqa: F811
    lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    monkeypatch.setattr(recycle, "_load_com", lambda: False)
    page = _open(qapp, window)
    assert page.view.ticked == set() and not page.remove_btn.isEnabled() and page.state.text() == recycle.NO_BIN


def test_searching_and_waiting_texts(qapp, window, lib, monkeypatch):  # noqa: F811
    lib.add("a.jpg"), lib.add("b.jpg", phash=-1)
    go = threading.Event()
    real = duplicates.find
    monkeypatch.setattr(duplicates, "find", lambda db, stop: go.wait(20) and real(db, stop))
    page = window.duplicates
    window.navigate(window.DUPLICATES)
    assert page.view.grid.empty_title == "Looking for duplicates…" and not page.bar.isVisible()
    go.set()
    _wait(qapp, lambda: page.found is not None)
    assert page.view.grid.empty_title == "No identical files"
    window.db.x("UPDATE photos SET meta_done=0")
    page.kinds.buttons[1].click()
    assert page.view.grid.empty_title == "No photos that look alike yet" and "2 photos" in page.view.grid.empty_text


def test_a_busy_library_is_tried_again(qapp, window, lib, monkeypatch):  # noqa: F811
    lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    page = window.duplicates
    page._retry.setInterval(10)
    tries = []
    real = duplicates.find

    def find(db, stop):
        tries.append(1)
        if len(tries) == 1:
            raise RuntimeError("database is locked")
        return real(db, stop)

    monkeypatch.setattr(duplicates, "find", find)
    _open(qapp, window)
    assert len(tries) == 2 and len(page.view.groups) == 1


def test_a_scan_doesnt_start_search_after_search(qapp, window, lib, monkeypatch):  # noqa: F811
    lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    page = _open(qapp, window)
    monkeypatch.setattr(type(window.scanner), "running", property(lambda self: True))
    window.data_changed()
    assert not page._searching and len(page.view.groups) == 1
    monkeypatch.setattr(type(window.scanner), "running", property(lambda self: False))
    window.data_changed()
    assert page._searching
    _wait(qapp, lambda: not page._searching)


def test_a_change_during_a_search_starts_another(qapp, window, lib, monkeypatch):  # noqa: F811
    lib.add("a.jpg", SAME)
    page = window.duplicates
    go, inside, real, searches = threading.Event(), threading.Event(), duplicates.find, []

    def find(db, stop):
        found = real(db, stop)
        searches.append(1)
        inside.set()
        go.wait(20)
        return found

    monkeypatch.setattr(duplicates, "find", find)
    window.navigate(window.DUPLICATES)
    _wait(qapp, inside.is_set)
    lib.add("b.jpg", SAME)
    window.data_changed()
    go.set()
    _wait(qapp, lambda: len(searches) == 2 and not page._searching)
    assert len(page.view.groups) == 1
    for _ in range(5):
        qapp.processEvents()
    assert len(searches) == 2


def test_closing_ends_a_search(qapp, window, lib, monkeypatch):  # noqa: F811
    stopped = threading.Event()

    def find(db, should_stop):
        while not should_stop():
            threading.Event().wait(0.01)
        stopped.set()
        raise duplicates.Cancelled

    monkeypatch.setattr(duplicates, "find", find)
    window.navigate(window.DUPLICATES)
    window.close()
    assert stopped.wait(10)


# ---- the grid with ticks -----------------------------------------------------------------------------------------
def test_mouse_and_keys_in_the_tick_grid(qapp, window, lib, monkeypatch):  # noqa: F811
    a, b, c = (lib.add(f"{n}.jpg", mtime=m) for n, m in (("a", 1), ("bb", 2), ("ccc", 3)))
    page = _open(qapp, window, 1)
    view, grid = page.view, page.view.grid
    order = [t.key for t in grid.flat]
    menus, opened = [], []
    monkeypatch.setattr(view, "menu", lambda *x: menus.append(x))
    grid.contextMenuRequested.disconnect()
    grid.contextMenuRequested.connect(lambda t, p: menus.append(t.key))
    monkeypatch.setattr(window, "open_viewer", lambda ids, i, *x: opened.append((ids, i)))
    _click(grid, order[1], Qt.RightButton)
    assert view.ticked == set() and menus == [order[1]]
    _click(grid, order[1], double=True)
    assert view.ticked == set() and opened == [(order, 1)]
    _click(grid, order[1])
    _click(grid, order[1], double=True)       # it was ticked, and it still is
    assert view.ticked == {order[1]} and len(opened) == 2
    grid.setFocus()
    grid.current = 0
    _key(grid, Qt.Key_A, Qt.ControlModifier)
    _key(grid, Qt.Key_Right, Qt.ShiftModifier)
    _key(grid, Qt.Key_Right)
    _key(grid, Qt.Key_Escape)
    assert view.ticked == {order[1]} and grid.current == 2
    _key(grid, Qt.Key_Space)
    assert view.ticked == {order[1], order[2]}
    _key(grid, Qt.Key_Return)
    assert opened[-1] == (order, 2)
    _click(grid, order[0], mods=Qt.ShiftModifier)  # would leave none
    assert view.ticked == {order[1], order[2]}


def test_opening_a_group_in_the_viewer_and_back(qapp, window, lib):  # noqa: F811
    a, b = lib.add("a.jpg", SAME, mtime=1), lib.add("b.jpg", SAME, mtime=2)
    page = _open(qapp, window)
    _click(page.view.grid, b, double=True)
    assert window.root.currentWidget() is window.viewer and window.viewer.ids == [a, b]
    window.viewer.close_viewer()
    assert window.pages.currentWidget() is page and page.view.ticked == {b}


# ---- actions -----------------------------------------------------------------------------------------------------
def test_not_duplicates(qapp, window, lib):  # noqa: F811
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    c, d = lib.add("c.jpg", b"c" * 99, phash=-1), lib.add("d.jpg", b"c" * 99, phash=-1)
    page = _open(qapp, window)
    page.dismiss(page.view, a)
    _wait(qapp, lambda: len(page.view.groups) == 1 and not page._searching)
    assert set(page.view.group_of) == {c, d}
    assert [tuple(r) for r in window.db.q("SELECT a, b FROM dup_dismissed")] == [(a, b)]


def test_removing_ends_with_a_report_and_a_new_search(qapp, window, lib, said, fake_bin):  # noqa: F811
    a, b, c = (lib.add(f"{n}.jpg", SAME, mtime=m) for n, m in (("a", 1), ("b", 2), ("c", 3)))
    face = add_face(window.db, b, (.1, .1, .2, .2))
    mom = window.db.create_person("Mom")
    window.db.add_to_album(window.db.create_album("Best"), [a])
    window.db.set_favorite([a])               # more work on a: it is the one to keep
    with window.db.undoable("Name a face"):
        window.db.assign_faces([face], mom)
    assert window.db.undo_steps()
    gone = []
    window.scanner.rewritten.connect(lambda p, f: gone.append((p, f)))
    fake_bin.mode = lambda p: "locked" if p.endswith("c.jpg") else "ok"
    page = _open(qapp, window)
    page.remove_btn.click()
    assert window.scanner.removing_duplicates and not page.remove_btn.isEnabled()
    _job_done(qapp, window)
    title, text = said[0]
    assert title == "Move to the Recycle Bin" and "Move 2 photos" in text and "Undo in RulZ doesn't cover this" in text
    assert "names you gave to faces" in text
    title, text = said[1]
    assert title == "Remove duplicates" and "1 photo moved to the Recycle Bin · 1 skipped" in text
    assert "c.jpg: Windows didn't move it" in text
    assert lib.ids() == {a, c} and gone == [([b], [])]          # the face moved: its crop is still good
    assert window.db.one("SELECT photo_id FROM faces WHERE id=?", (face,))[0] == a
    assert not window.db.undo_steps() and not window.undo_btn.isEnabled()
    assert set(page.view.group_of) == {a, c} and page.view.ticked == {c} and page.remove_btn.isEnabled()


def test_saying_no_removes_nothing(qapp, window, lib, said, fake_bin):  # noqa: F811
    lib.add("a.jpg"), lib.add("b.jpg")
    page = _open(qapp, window, 1)
    _click(page.view.grid, page.view.grid.flat[1].key)
    said.answer = False
    page.remove_btn.click()
    assert not window.scanner.running and not fake_bin.asked and len(lib.ids()) == 2
    assert "goes with it" in said[0][1]


def test_undo_and_cancel_while_duplicates_are_removed(qapp, window, lib, said, fake_bin):  # noqa: F811
    ids = [lib.add(f"{n}.jpg", SAME, mtime=n + 1) for n in range(4)]
    inside, go = threading.Event(), threading.Event()
    fake_bin.before = lambda p: (inside.set(), go.wait(20))
    page = _open(qapp, window)
    page.remove_btn.click()
    _wait(qapp, inside.is_set)
    assert window.job_cancel_btn.isVisibleTo(window) and "duplicates" in window._undo_blocked()
    window.job_cancel_btn.click()
    go.set()
    _job_done(qapp, window)
    assert len(lib.ids()) == 3 and "stopped early" in said[1][1]       # the photo it was on is finished
    assert window._undo_blocked() is None and len(os.listdir(lib.folder)) == 3 and ids[0] in lib.ids()


def test_the_job_takes_over_from_a_scan_which_carries_on(qapp, window, lib, said, monkeypatch):  # noqa: F811
    from rulz import scanner

    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    page = _open(qapp, window)
    scans = []

    def full_scan(db, engine, progress, changed, should_stop, rewritten):
        scans.append(1)
        while len(scans) == 1 and not should_stop():
            threading.Event().wait(0.01)
        if should_stop():
            raise scanner.Cancelled
        return "done"

    monkeypatch.setattr(scanner, "full_scan", full_scan)
    window.scanner.scan()
    _wait(qapp, lambda: scans)
    page.remove_btn.click()
    _job_done(qapp, window)
    assert len(scans) == 2 and len(lib.ids()) == 1


def test_a_queued_removal_is_dropped_when_rulz_closes(window, lib):  # noqa: F811
    from rulz.ui.worker import ScanController

    c = ScanController()
    c.queued = [("remove", 1), ("duplicates", ()), ("scan", None), ("transfer", ())]
    c.stop()
    assert [q[0] for q in c.queued] == ["remove", "transfer"]


def test_a_failing_job_is_reported(qapp, window, lib, said, monkeypatch):  # noqa: F811
    lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    page = _open(qapp, window)
    monkeypatch.setattr(duplicates, "remove_duplicates", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    page.remove_btn.click()
    _job_done(qapp, window)
    assert said[1] == ("Remove duplicates", "Could not finish: disk full") and len(lib.ids()) == 2


def test_the_theme_can_change_on_the_page(qapp, window, lib):  # noqa: F811
    lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    page = _open(qapp, window)
    window.set_theme(False)
    assert page.grab(page.rect()).width() and len(page.view.ticked) == 1
    tip = QPoint(page.view.grid._rect_of(0).center())
    assert page.view.grid._hit(tip) == 0
    window.set_theme(True)
