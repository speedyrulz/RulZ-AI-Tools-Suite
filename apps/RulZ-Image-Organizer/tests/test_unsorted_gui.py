"""The Unsorted faces page in the window (offscreen): look-alikes together, naming and "not a face" many at a time,
the "Not faces" view, and when the faces are worked out again (2.9.0)."""
import threading
import time

import pytest
from PySide6.QtCore import QPoint, Qt, QThreadPool
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu

from rulz import clustering
from rulz.ui import dialogs, unsorted_page
from rulz.ui.unsorted_page import BUSY, CHANGED, NOT_FACES, UNSORTED, UnsortedPage
from test_people_cleanup import Look, add, group, person_of


def _wait(qapp, cond, timeout=15):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.01)


def _settle(qapp):
    """Every background query has run and its answer has arrived."""
    for _ in range(3):
        assert QThreadPool.globalInstance().waitForDone(15000)
        qapp.processEvents()


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    from PySide6.QtCore import QTimer

    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    _settle(qapp)
    win.scanner.thread = None
    win.close()
    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()


class _Owner:
    backs = 0

    def back(self):
        self.backs += 1


@pytest.fixture
def library(window):
    """Two sets of look-alikes (5 and 3), two faces like no other, a small one, one in a video, one marked "not a face"
    and a named person's."""
    db, look = window.db, Look(3)
    anna, ben = look.who(), look.who()
    lib = {"five": [add(db, v) for v in look.faces(anna, 5)], "three": [add(db, v) for v in look.faces(ben, 3)],
           "singles": [add(db, look.who(), score=.95), add(db, look.who(), score=.5)],
           "small": add(db, look.who(), box=(.1, .1, .02, .02)), "video": add(db, look.who(), when=(0, 2000)),
           "marked": add(db, look.who()), "look": look}
    db.x("UPDATE faces SET ignored=1 WHERE id=?", (lib["marked"],))
    lib["carla"] = group(db, look.faces(look.who(), 2), "Carla", "user")
    return lib


@pytest.fixture
def calls(monkeypatch):
    """One entry for every time the faces are grouped."""
    made = []
    real = clustering.unsorted_faces

    def counted(db, videos=False, small=False, should_stop=None):
        made.append((videos, small))
        return real(db, videos, small, should_stop)

    monkeypatch.setattr(clustering, "unsorted_faces", counted)
    return made


def _page(window, qapp, wait=True):
    page = UnsortedPage(window, _Owner())
    page.dirty = False  # as the People page, whose stack it is part of
    window.pages.addWidget(page)
    window.pages.setCurrentWidget(page)
    page.open()
    if wait:
        _settle(qapp)
    return page


def _keys(page):
    return [t.key for t in page.grid.flat]


def _titles(page):
    return [s.title for s in page.grid.sections]


def _tick(page, face_id):
    """Click the tick in a tile's corner."""
    g = page.grid
    index = g.index_of[face_id]
    g._scroll_to(index)
    QTest.mouseClick(g.viewport(), Qt.LeftButton, pos=g._check_rect(g._rect_of(index)).center())


class _Menu(QMenu):
    shown: list = []
    pick = None

    def exec(self, pos=None):
        type(self).shown.append({a.text(): a.isEnabled() for a in self.actions() if a.text()})
        if type(self).pick:
            next(a for a in self.actions() if a.text() == type(self).pick).trigger()


def _right_click(monkeypatch, page, face_id, pick=None):
    _Menu.shown, _Menu.pick = [], pick
    monkeypatch.setattr(unsorted_page, "QMenu", _Menu)
    g = page.grid
    g._scroll_to(g.index_of[face_id])
    QTest.mouseClick(g.viewport(), Qt.RightButton, pos=g._rect_of(g.index_of[face_id]).center())
    return _Menu.shown[-1]


def _type_name(monkeypatch, name):
    """The real person picker: type a name, press Enter."""
    def run(dlg):
        dlg.search.setText(name)
        dlg._enter()
        dlg.deleteLater()
        return True

    monkeypatch.setattr(dialogs, "run", run)


# ---- what the page shows ---------------------------------------------------------------------------------------------
def test_look_alikes_come_together_and_then_the_rest(qapp, window, library):
    page = _page(window, qapp)
    assert _titles(page) == ["5 faces that look alike", "3 faces that look alike", "One of a kind"]
    assert sorted(_keys(page)[:5]) == library["five"] and sorted(_keys(page)[5:8]) == library["three"]
    assert _keys(page)[8:] == library["singles"]  # the best first
    assert page.grid.sections[-1].subtitle == "2 faces"
    assert page.count.text() == "10 faces"
    assert page.views.buttons[NOT_FACES].text() == "Not faces (1)"
    assert not page.videos.isChecked() and not page.small.isChecked()
    assert page.notice.isHidden() and page.sel_bar.isHidden()


def test_videos_and_small_faces_are_shown_when_asked_for(qapp, window, library, calls):
    page = _page(window, qapp)
    page.videos.click()
    _settle(qapp)
    assert library["video"] in _keys(page) and library["small"] not in _keys(page)
    assert [t.key for t in page.grid.flat if t.video] == [library["video"]]
    page.small.click()
    _settle(qapp)
    assert library["small"] in _keys(page) and page.count.text() == "12 faces"
    assert calls == [(False, False), (True, False), (True, True)]


def test_it_works_as_a_page_of_the_people_page(qapp, window, library, calls):
    window.navigate(window.PEOPLE)
    window.people.open_unsorted()
    page = window.people.unsorted
    assert window.people.currentWidget() is page
    _settle(qapp)
    _tick(page, library["singles"][0])
    page.not_btn.click()
    _settle(qapp)
    assert len(_keys(page)) == 9 and len(calls) == 1
    window.undo()  # the window refreshes the People page, which refreshes this one
    _settle(qapp)
    assert len(_keys(page)) == 10 and len(calls) == 2
    page.back_btn.click()
    assert window.people.currentWidget() is window.people.overview


def test_back_goes_to_the_owner(qapp, window, library):
    page = _page(window, qapp)
    page.back_btn.click()
    assert page.owner.backs == 1


def test_empty_texts(qapp, window):
    page = _page(window, qapp)
    assert page.grid.empty_title == "No unsorted faces"
    add(window.db, Look(1).who(), box=(.1, .1, .02, .02))
    window.data_changed()
    _settle(qapp)
    assert not _keys(page) and page.grid.empty_title == "No unsorted faces to show"
    page.views.buttons[NOT_FACES].click()
    _settle(qapp)
    assert page.grid.empty_title == "Nothing is marked as not a face"


def test_a_library_that_cannot_be_read_says_so_and_can_be_tried_again(qapp, window, library, monkeypatch):
    real = clustering.unsorted_faces

    def broken(*args):
        raise OSError("gone")

    monkeypatch.setattr(clustering, "unsorted_faces", broken)
    page = _page(window, qapp)
    assert page.grid.empty_title == "Could not read your library" and not page.notice.isHidden()
    monkeypatch.setattr(clustering, "unsorted_faces", real)
    page.refresh_btn.click()
    assert page.grid.empty_title == BUSY
    _settle(qapp)
    assert len(_keys(page)) == 10 and page.notice.isHidden()


# ---- selecting -------------------------------------------------------------------------------------------------------
def test_a_whole_batch_is_selected_with_the_button(qapp, window, library):
    page = _page(window, qapp)
    _tick(page, library["five"][2])
    assert page.grid.selected == {library["five"][2]} and page.sel_bar.text.text() == "1 face selected"
    assert page.batch_btn.isEnabled() and page.face_btn.isHidden()
    page.batch_btn.click()
    assert page.grid.selected == set(library["five"]) and page.sel_bar.text.text() == "5 faces selected"
    assert not page.batch_btn.isEnabled()  # it is all there
    page.sel_bar.close_btn.click()
    _tick(page, library["singles"][0])
    assert not page.batch_btn.isEnabled()  # one of a kind: no batch


def test_a_whole_batch_is_selected_from_the_menu(qapp, window, library, monkeypatch):
    page = _page(window, qapp)
    menu = _right_click(monkeypatch, page, library["three"][1], pick="Select batch")
    assert list(menu) == ["Open photo", "Select batch", "Name or move…", "Not a face"]
    assert page.grid.selected == set(library["three"])
    menu = _right_click(monkeypatch, page, library["singles"][0])
    assert list(menu) == ["Open photo", "Name or move…", "Not a face"]


def test_a_click_opens_the_photo_with_the_face_marked(qapp, window, library, calls):
    page = _page(window, qapp)
    face = library["three"][0]
    g = page.grid
    g._scroll_to(g.index_of[face])
    QTest.mouseClick(g.viewport(), Qt.LeftButton, pos=g._rect_of(g.index_of[face]).center() + QPoint(10, 10))
    assert window.root.currentWidget() is window.viewer
    assert window.viewer.canvas.highlight == face
    assert window.viewer.ids == [window.db.face(face).photo_id]
    window.viewer.close_viewer()
    _settle(qapp)
    assert len(_keys(page)) == 10 and len(calls) == 1  # nothing changed there: nothing is worked out again


# ---- naming and "not a face" -----------------------------------------------------------------------------------------
def test_naming_a_batch_takes_only_those_faces_and_is_one_undo_step(qapp, window, library, calls, monkeypatch):
    page = _page(window, qapp)
    db = window.db
    _type_name(monkeypatch, "Anna")
    _tick(page, library["five"][0])
    page.batch_btn.click()
    page.move_btn.click()
    assert _titles(page) == ["3 faces that look alike", "One of a kind"] and not page.grid.selected
    assert page.count.text() == "5 faces"
    anna = db.person_by_name("Anna")
    assert {person_of(db, f) for f in library["five"]} == {anna.id}
    _settle(qapp)
    assert len(calls) == 1 and page.notice.isHidden()  # without working the rest out again
    assert db.undo_steps(1)[0][1] == "Move 5 faces to Anna"

    window.undo()
    _settle(qapp)
    assert db.person_by_name("Anna") is None  # the new person went in the same step
    assert len(calls) == 2 and _titles(page)[0] == "5 faces that look alike"


def test_faces_are_moved_to_someone_who_is_there(qapp, window, library, monkeypatch):
    page = _page(window, qapp)
    carla = library["carla"][0]
    monkeypatch.setattr(dialogs, "pick_person", lambda parent, db, **kw: carla)
    _tick(page, library["singles"][1])
    page.move_btn.click()
    assert person_of(window.db, library["singles"][1]) == carla
    assert library["singles"][1] not in _keys(page) and len(_keys(page)) == 9


def test_a_cancelled_picker_changes_nothing(qapp, window, library, monkeypatch):
    page = _page(window, qapp)
    monkeypatch.setattr(dialogs, "run", lambda dlg: dlg.deleteLater() or False)
    before = window.db.undo_steps(5)
    _tick(page, library["singles"][0])
    page.move_btn.click()
    assert page.grid.selected == {library["singles"][0]} and len(_keys(page)) == 10
    assert window.db.undo_steps(5) == before


def test_not_a_face_and_back_again(qapp, window, library, calls, monkeypatch):
    page = _page(window, qapp)
    db = window.db
    _tick(page, library["singles"][0])
    _tick(page, library["singles"][1])
    page.not_btn.click()
    assert len(_keys(page)) == 8 and page.views.buttons[NOT_FACES].text() == "Not faces (3)"
    _settle(qapp)
    assert len(calls) == 1
    assert db.undo_steps(1)[0][1] == "Mark 2 faces as not a face"

    page.views.buttons[NOT_FACES].click()
    _settle(qapp)
    gone = [library["marked"], *library["singles"]]
    assert sorted(_keys(page)) == sorted(gone) and page.count.text() == "3 faces"
    assert page.videos.isHidden() and page.small.isHidden()
    menu = _right_click(monkeypatch, page, gone[0])
    assert list(menu) == ["Open photo", "This is a face"]
    assert not page.face_btn.isHidden() and page.move_btn.isHidden() and page.not_btn.isHidden() \
        and page.batch_btn.isHidden()
    page.face_btn.click()
    assert sorted(_keys(page)) == sorted(library["singles"])
    assert page.views.buttons[NOT_FACES].text() == "Not faces (2)"
    assert db.one("SELECT ignored FROM faces WHERE id=?", (gone[0],))[0] == 0
    assert db.undo_steps(1)[0][1] == "Mark 1 face as a face again"

    page.views.buttons[UNSORTED].click()
    _settle(qapp)
    assert len(calls) == 2 and gone[0] in _keys(page)


def test_faces_sorted_meanwhile_are_left_alone(qapp, window, library):
    page = _page(window, qapp)
    db, carla = window.db, library["carla"][0]
    first = library["five"][0]
    _tick(page, first)
    page.batch_btn.click()
    db.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?", (carla, first))  # by a scan, say
    page.not_btn.click()
    assert person_of(db, first) == carla and not db.one("SELECT ignored FROM faces WHERE id=?", (first,))[0]
    assert db.undo_steps(1)[0][1] == "Mark 4 faces as not a face"
    assert not set(library["five"]) & set(_keys(page))


# ---- changes made elsewhere ------------------------------------------------------------------------------------------
def test_faces_that_went_elsewhere_only_go_and_new_ones_are_worked_out(qapp, window, library, calls):
    page = _page(window, qapp)
    db = window.db
    db.assign_faces(library["three"], library["carla"][0])
    window.data_changed()
    _settle(qapp)
    assert _titles(page) == ["5 faces that look alike", "One of a kind"] and len(calls) == 1

    new = add(db, library["look"].who())
    window.data_changed()
    _settle(qapp)
    assert new in _keys(page) and len(calls) == 2


def test_while_a_scan_runs_it_only_says_that_faces_changed(qapp, window, library, calls, monkeypatch):
    page = _page(window, qapp)
    db = window.db
    monkeypatch.setattr(type(window.scanner), "running", property(lambda self: True))
    before = _keys(page)
    new = add(db, library["look"].who())
    for _ in range(3):
        window.data_changed()
        _settle(qapp)
    assert not page.notice.isHidden() and page.notice_text.text() == CHANGED and not page.refresh_btn.isHidden()
    assert _keys(page) == before and len(calls) == 1

    page.views.buttons[NOT_FACES].click()
    _settle(qapp)
    page.views.buttons[UNSORTED].click()
    _settle(qapp)
    assert page.notice_text.text() == CHANGED and len(calls) == 1

    page.refresh_btn.click()
    assert page.notice_text.text() == BUSY and _keys(page) == before  # what is shown stays meanwhile
    _settle(qapp)
    assert new in _keys(page) and page.notice.isHidden() and len(calls) == 2


def test_an_undo_is_shown_at_once_even_during_a_scan(qapp, window, library, calls, monkeypatch):
    page = _page(window, qapp)
    _tick(page, library["singles"][0])
    page.not_btn.click()
    _settle(qapp)
    monkeypatch.setattr(type(window.scanner), "running", property(lambda self: True))
    window.undo()
    _settle(qapp)
    assert library["singles"][0] in _keys(page) and len(calls) == 2 and page.notice.isHidden()


def test_an_undo_that_only_takes_faces_away_counts_once(qapp, window, library, calls, monkeypatch):
    page = _page(window, qapp)
    page.views.buttons[NOT_FACES].click()
    _settle(qapp)
    _tick(page, library["marked"])
    page.face_btn.click()
    page.views.buttons[UNSORTED].click()
    _settle(qapp)
    monkeypatch.setattr(type(window.scanner), "running", property(lambda self: True))
    window.undo()  # the face is "not a face" again: it only has to go
    _settle(qapp)
    assert library["marked"] not in _keys(page) and len(calls) == 2
    add(window.db, library["look"].who())
    window.data_changed()
    _settle(qapp)
    assert page.notice_text.text() == CHANGED and len(calls) == 2


# ---- the background work ---------------------------------------------------------------------------------------------
@pytest.fixture
def held(monkeypatch):
    """The grouping waits until ``go`` is set; ``log`` says how each run ended."""
    go, log = threading.Event(), []
    real = clustering.unsorted_faces

    def slow(db, videos=False, small=False, should_stop=None):
        log.append("started")
        end = time.monotonic() + 15
        while not go.is_set() and time.monotonic() < end:
            if should_stop():
                log.append("stopped")
                raise clustering.Cancelled
            time.sleep(0.01)
        result = real(db, videos, small, should_stop)
        log.append("done")
        return result

    monkeypatch.setattr(clustering, "unsorted_faces", slow)
    yield go, log
    go.set()


def test_leaving_stops_the_work_and_coming_back_takes_it_up(qapp, window, library, held):
    go, log = held
    page = _page(window, qapp, wait=False)
    assert page.grid.empty_title == BUSY and not _keys(page)
    _wait(qapp, lambda: log == ["started"])
    window.pages.setCurrentWidget(window.photos)
    _wait(qapp, lambda: log == ["started", "stopped"])
    go.set()
    window.pages.setCurrentWidget(page)
    _settle(qapp)
    assert log == ["started", "stopped", "started", "done"] and len(_keys(page)) == 10


def test_closing_the_window_stops_the_work(qapp, window, library, held):
    _, log = held
    _page(window, qapp, wait=False)
    _wait(qapp, lambda: log == ["started"])
    window.close()
    _wait(qapp, lambda: log == ["started", "stopped"])


def test_another_switch_stops_the_work_for_the_old_one(qapp, window, library, held):
    go, log = held
    page = _page(window, qapp, wait=False)
    _wait(qapp, lambda: log == ["started"])
    page.small.click()
    _wait(qapp, lambda: log.count("stopped") == 1 and log.count("started") == 2)
    go.set()
    _settle(qapp)
    assert library["small"] in _keys(page)


def test_a_change_while_working_does_not_start_over(qapp, window, library, held):
    go, log = held
    page = _page(window, qapp, wait=False)
    _wait(qapp, lambda: log == ["started"])
    for _ in range(3):
        window.data_changed()
    assert log == ["started"]
    go.set()
    _settle(qapp)
    assert log == ["started", "done"] and len(_keys(page)) == 10


@pytest.fixture
def late(monkeypatch):
    """The grouping reads the library at once; its answer arrives when ``go`` is set."""
    go, runs = threading.Event(), []
    real = clustering.unsorted_faces
    go.set()

    def slow(db, videos=False, small=False, should_stop=None):
        result = real(db, videos, small, should_stop)
        runs.append(result)
        go.wait(15)
        return result

    monkeypatch.setattr(clustering, "unsorted_faces", slow)
    yield go, runs
    go.set()


def test_faces_handled_while_working_do_not_come_back(qapp, window, library, late, monkeypatch):
    go, runs = late
    page = _page(window, qapp)
    monkeypatch.setattr(type(window.scanner), "running", property(lambda self: True))
    go.clear()
    page._say(CHANGED)
    page.refresh_btn.click()
    _wait(qapp, lambda: len(runs) == 2)  # read with the face still unsorted
    face = library["singles"][0]
    _tick(page, face)
    page.not_btn.click()
    go.set()
    _settle(qapp)
    assert face not in _keys(page) and page.count.text() == "9 faces" and page.notice.isHidden()


def test_a_face_that_arrives_while_working_is_picked_up(qapp, window, library, late):
    go, runs = late
    go.clear()
    page = _page(window, qapp, wait=False)
    _wait(qapp, lambda: runs)
    new = add(window.db, library["look"].who())
    window.data_changed()
    go.set()
    _wait(qapp, lambda: new in _keys(page))
    assert len(runs) == 2
