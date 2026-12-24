"""Birthdays on the People page (offscreen, 2.10.0): the person page's birthday and its dialog, ages on the timeline,
the line about photos dated before someone was born, "Change date…", and every way to merge people with two
birthdays."""
import sys
import threading
import types

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QLabel, QListWidget

from rulz.db import Database
from rulz.ui import dialogs, people_page
from rulz.ui.birthday import BirthdayDialog
from test_people_cleanup import Look, add, group
from test_people_cleanup_gui import _click, _people_page, _settle, _steps
from test_people_cleanup_gui import window as _window

window = _window  # the fixture: the real main window


def _date(db, face, when):
    """The photo of this face has this date: the user's text, or unix seconds as the file's own date (None: neither,
    only the date of the file on disk)."""
    pid = db.one("SELECT photo_id FROM faces WHERE id=?", (face,))[0]
    if isinstance(when, str):
        db.set_dates([pid], when)
    elif when is not None:
        db.x("UPDATE photos SET taken_at=?1, date_file=?1, date_fp=fp WHERE id=?2", (when, pid))
    return pid


def _person(db, look, dates, name="Emma", born=None, who=None):
    """Someone with one photo for each of these dates: (person id, photo ids)."""
    pid, faces = group(db, look.faces(look.who() if who is None else who, len(dates)), name)
    photos = [_date(db, f, d) for f, d in zip(faces, dates)]
    if born:
        db.set_born(pid, born)
    return pid, photos


def _open(qapp, window, pid):
    _people_page(qapp, window)
    window.open_person(pid)
    _settle(qapp)
    return window.people.detail


def _tab(qapp, page, i):
    page.tabs.buttons[i].click()
    _settle(qapp)


def _born(db, pid):
    return db.person(pid).born


def _answering(monkeypatch, act):
    """Every dialog is handed to ``act`` instead of being run; returns the titles seen."""
    seen = []

    def run(dlg):
        seen.append(dlg.windowTitle())
        act(dlg)
        return dlg.result() == QDialog.Accepted

    monkeypatch.setattr(dialogs, "run", run)
    return seen


def _fill(dlg, year, month=0, day=0):
    dlg.day.setCurrentIndex(day)
    dlg.month.setCurrentIndex(month)
    dlg.year.setText(year)


def _keys(grid):
    return [t.key for t in grid.flat]


# ---- the person page and its dialog ----------------------------------------------------------------------------------
def test_the_birthday_stands_beside_the_photo_count(qapp, window):
    db, look = window.db, Look(1)
    emma, _ = _person(db, look, ["2019", "2020"])
    page = _open(qapp, window, emma)
    assert page.sub.text() == "2 photos · 2 faces"
    for born, shown in (("1990-05-14", "Born May 14, 1990"), ("1990-05", "Born May 1990"), ("1990", "Born 1990")):
        db.set_born(emma, born)
        window.data_changed()
        assert page.sub.text().replace("\u00a0", " ") == f"2 photos · 2 faces · {shown}"


def test_birthday_is_only_for_someone_with_a_name(qapp, window):
    db, look = window.db, Look(2)
    nobody, _ = _person(db, look, ["2019", "2020"], name=None)
    page = _open(qapp, window, nobody)
    assert page.born_action.text() == "Birthday…" and not page.born_action.isEnabled()
    assert page.born_action.toolTip() == "Name this person first" and page.born_action.parent().toolTipsVisible()
    db.rename_person(nobody, "Emma")
    window.data_changed()
    assert page.born_action.isEnabled() and "birthday" in page.born_action.toolTip()


def test_set_change_and_remove_as_one_step_each(qapp, window, monkeypatch):
    db, look = window.db, Look(3)
    emma, _ = _person(db, look, ["2019", "2020"])
    page = _open(qapp, window, emma)

    def save(dlg):
        assert not dlg.remove_btn.isVisibleTo(dlg) and dlg.year.text() == ""
        _fill(dlg, "1990", 5, 14)
        dlg.save_btn.click()

    seen = _answering(monkeypatch, save)
    page.born_action.trigger()
    assert seen == ["Birthday"] and _born(db, emma) == "1990-05-14" and _steps(db) == ["Set the birthday of Emma"]
    assert "Born" in page.sub.text()

    def again(dlg):
        assert (dlg.day.currentIndex(), dlg.month.currentText(), dlg.year.text()) == (14, "May", "1990")
        assert dlg.remove_btn.isVisibleTo(dlg) and dlg.save_btn.isDefault()
        dlg.save_btn.click()

    _answering(monkeypatch, again)
    page.born_action.trigger()
    assert _steps(db) == ["Set the birthday of Emma"]  # the same birthday again: nothing to undo

    _answering(monkeypatch, lambda dlg: (_fill(dlg, "1991"), dlg.save_btn.click()))  # day and month unknown
    page.born_action.trigger()
    assert _born(db, emma) == "1991" and _steps(db)[0] == "Change the birthday of Emma"
    _answering(monkeypatch, lambda dlg: (_fill(dlg, "1991", 3), dlg.save_btn.click()))  # the day unknown
    page.born_action.trigger()
    assert _born(db, emma) == "1991-03"

    _answering(monkeypatch, lambda dlg: (_fill(dlg, "1800"), dlg.cancel_btn.click()))
    page.born_action.trigger()
    assert _born(db, emma) == "1991-03" and len(_steps(db)) == 3

    _answering(monkeypatch, lambda dlg: dlg.remove_btn.click())
    page.born_action.trigger()
    assert _born(db, emma) is None and _steps(db)[0] == "Remove the birthday of Emma" and "Born" not in page.sub.text()
    window.undo()
    _settle(qapp)
    assert _born(db, emma) == "1991-03" and "Born" in page.sub.text()


@pytest.mark.parametrize("year, month, day, says", [
    ("", 0, 0, "four digits"), ("90", 5, 14, "four digits"), ("1990", 0, 14, "Choose the month"),
    ("1990", 2, 30, "There is no February 30, 1990."), ("2999", 0, 0, "in the future"),
    ("1799", 0, 0, "1800 or later")])
def test_a_wrong_birthday_is_explained_and_the_dialog_stays(qapp, window, year, month, day, says):
    dlg = BirthdayDialog(window, "Emma", None)
    dlg.show()
    _fill(dlg, year, month, day)
    dlg.save_btn.click()
    assert dlg.isVisible() and dlg.result() != QDialog.Accepted and dlg.result_value is None
    assert dlg.error.isVisible() and says in dlg.error.text()
    assert dlg.height() >= dlg.lay.totalHeightForWidth(dlg.width())  # nothing cut off
    dlg.close()


def test_the_dialog_by_keyboard(qapp, window):
    dlg = BirthdayDialog(window, "Emma", None)
    dlg.show()
    assert [f.accessibleName() for f in (dlg.day, dlg.month, dlg.year)] == ["Day", "Month", "Year"]
    assert all(f.focusPolicy() & Qt.TabFocus for f in (dlg.day, dlg.month, dlg.year, dlg.save_btn))
    QTest.keyClicks(dlg.year, "19x901")  # digits only, four of them
    assert dlg.year.text() == "1990"
    QTest.keyClick(dlg.year, Qt.Key_Return)
    assert dlg.result() == QDialog.Accepted and dlg.result_value == "1990"


def test_clearing_a_name_says_that_the_birthday_goes_too(qapp, window, monkeypatch):
    db, look = window.db, Look(4)
    emma, _ = _person(db, look, ["2019"])
    texts = []
    _answering(monkeypatch, lambda dlg: texts.append(" ".join(lb.text() for lb in dlg.findChildren(QLabel))))
    dialogs.rename_person(window, db, emma)
    db.set_born(emma, "1990")
    dialogs.rename_person(window, db, emma)
    assert "birthday" not in texts[0] and "the birthday is removed too" in texts[1]


# ---- the timeline ------------------------------------------------------------------------------------------------
def test_each_year_of_the_timeline_says_the_age(qapp, window):
    db, look = window.db, Look(5)
    # 2019 and 1990: dated; 2001: only the file's date on disk; 1980: before the birthday
    emma, _ = _person(db, look, ["2019-07-01", "2019", "2000", None, "1990-09", "1980"], born="1990-05-14")
    db.x("UPDATE photos SET taken_at=? WHERE date_user IS NULL", (1e9,))  # September 2001
    page = _open(qapp, window, emma)
    _tab(qapp, page, page.TAB_TIMELINE)
    got = {s.title[:4]: s.subtitle for s in page.timeline.sections}
    assert got == {"2019": "age 28 or 29 · 2 photos", "2001": "1 photo", "2000": "age 9 or 10 · 1 photo",
                   "1990": "age under 1 · 1 photo", "1980": "1 photo"}
    db.set_born(emma, None)
    window.data_changed()
    _settle(qapp)
    assert not any("age" in s.subtitle for s in page.timeline.sections)


# ---- dated before the birthday -----------------------------------------------------------------------------------
def test_the_line_shows_the_photos_from_before_the_birthday_and_goes_back(qapp, window, monkeypatch):
    db, look = window.db, Look(6)
    threads, real = [], Database.before_born

    def before_born(self, pid):
        threads.append(threading.current_thread())
        return real(self, pid)

    monkeypatch.setattr(Database, "before_born", before_born)
    emma, photos = _person(db, look, ["2019", "2018", "1980", "1985-02", None], born="1990")
    db.x("UPDATE photos SET taken_at=1 WHERE id=?", (photos[4],))  # 1970, but that is only the file's date on disk
    page = _open(qapp, window, emma)
    line = page.born_line
    assert threads and all(t is not threading.main_thread() for t in threads)
    assert line.isVisible() and line.text.text() == "2 photos are dated before Emma was born."
    assert line.button.text() == "Show" and not line.button.property("primary")
    assert line.button.accessibleName() == "Show the photos dated before Emma was born"
    all_photos = _keys(page.photos)
    assert len(all_photos) == 5

    _tab(qapp, page, page.TAB_TIMELINE)
    _click(line.button)
    assert page.stack.currentIndex() == page.TAB_PHOTOS and page.tabs.current() == page.TAB_PHOTOS
    assert _keys(page.photos) == [photos[3], photos[2]]
    assert line.text.text() == "Showing only 2 photos dated before Emma was born." and line.button.text() == "Show all"
    opened = []
    monkeypatch.setattr(window, "open_viewer", lambda ids, i, **k: opened.append((ids, i)))
    page._open_photo(page.photos.flat[1])
    assert opened == [([photos[3], photos[2]], 1)]
    _click(line.button)
    assert _keys(page.photos) == all_photos and line.button.text() == "Show"

    _click(line.button)
    window.data_changed()  # a refresh keeps the narrowing
    _settle(qapp)
    assert len(page.photos.flat) == 2
    _tab(qapp, page, page.TAB_FACES)  # leaving the tab ends it
    assert line.text.text().startswith("2 photos are dated") and line.isVisible()
    _tab(qapp, page, page.TAB_PHOTOS)
    assert _keys(page.photos) == all_photos


def test_the_line_follows_corrections(qapp, window):
    db, look = window.db, Look(7)
    emma, photos = _person(db, look, ["2019", "1980", "1985"], born="1990")
    page = _open(qapp, window, emma)
    line = page.born_line
    _click(line.button)
    db.set_dates([photos[1]], "2001")
    window.data_changed()
    _settle(qapp)
    assert line.text.text() == "Showing only 1 photo dated before Emma was born."
    assert _keys(page.photos) == [photos[2]]
    db.set_dates([photos[2]], "2002")  # none left: all photos again, and no line
    window.data_changed()
    _settle(qapp)
    assert not line.isVisible() and not line.narrowed and len(page.photos.flat) == 3

    db.set_dates([photos[2]], "1970")
    window.data_changed()
    _settle(qapp)
    assert line.text.text() == "1 photo is dated before Emma was born."
    db.set_born(emma, None)
    window.data_changed()
    assert not line.isVisible()  # at once: that was another birthday
    _settle(qapp)
    assert not line.isVisible()


def test_the_line_is_never_about_another_person(qapp, window):
    db, look = window.db, Look(8)
    emma, _ = _person(db, look, ["1980", "2019"], born="1990")
    bob, _ = _person(db, look, ["1980", "2019"], name="Bob")
    page = _open(qapp, window, emma)
    _click(page.born_line.button)
    window.open_person(bob)  # before any answer can arrive
    assert not page.born_line.isVisible() and len(page.photos.flat) == 2
    _settle(qapp)
    assert not page.born_line.isVisible()
    window.open_person(emma)
    _settle(qapp)
    assert page.born_line.isVisible() and not page.born_line.narrowed and len(page.photos.flat) == 2


# ---- Change date… ------------------------------------------------------------------------------------------------
def test_change_date_for_the_selected_photos(qapp, window, monkeypatch):
    db, look = window.db, Look(9)
    emma, photos = _person(db, look, ["2019", "2018", "2017"])
    asked, answer = [], [False]
    stub = types.ModuleType("rulz.ui.date_dialog")  # the dialog has tests of its own
    stub.change_date = lambda parent, ctx, ids: asked.append((ctx, list(ids))) or answer[0]
    monkeypatch.setitem(sys.modules, "rulz.ui.date_dialog", stub)
    page = _open(qapp, window, emma)
    for tab, grid in ((page.TAB_PHOTOS, page.photos), (page.TAB_TIMELINE, page.timeline)):
        _tab(qapp, page, tab)
        grid.selected = set(photos[:2])
        page._photos_sel()
        answer[0] = False
        _click(page.date_btn)
        assert asked[-1] == (window, photos[:2]) and grid.selected == set(photos[:2])  # cancelled
        answer[0] = True
        _click(page.date_btn)
        assert asked[-1] == (window, photos[:2]) and not grid.selected

        def menu(m, pos):
            next(a for a in m.actions() if a.text() == "Change date…").trigger()

        monkeypatch.setattr(people_page, "show_menu", menu)
        page._photo_menu(grid.flat[2], None)  # nothing selected: the one that was clicked
        assert asked[-1] == (window, [photos[2]])


def test_a_corrected_date_updates_the_page(qapp, window, monkeypatch):
    db, look = window.db, Look(19)
    emma, photos = _person(db, look, ["2019", "1980"], born="1990")
    page = _open(qapp, window, emma)
    _click(page.born_line.button)
    page.photos.selected = {photos[1]}
    page._photos_sel()

    def year(dlg):  # the real Change date dialog
        dlg.year.setText("2001")
        dlg.ok.click()

    _answering(monkeypatch, year)
    _click(page.date_btn)
    _settle(qapp)
    assert db.photo(photos[1]).date_user == "2001" and _steps(db)[0].startswith("Change the date of 1 ")
    assert not page.born_line.isVisible() and _keys(page.photos) == photos and not page.photos.selected


def test_the_page_fits_a_small_window(qapp, window):
    db, look = window.db, Look(10)
    emma, photos = _person(db, look, ["2019", "1980"], name="Bartholomew " * 3 + "Anna", born="1990-09-30")
    window.resize(980, 640)
    page = _open(qapp, window, emma)
    page.photos.selected = set(photos)
    page._photos_sel()
    _settle(qapp)
    assert page.born_line.isVisible() and page.photo_bar.isVisible()
    for w in (page.born_line, page.photo_bar):
        assert w.minimumSizeHint().width() <= page.width()
    # The long name is as it was; the buttons make room for it with their icons, and everything on the bar fits.
    assert window.width() == 980 and page.date_btn.text() == "Change date…"
    assert (page.copy_btn.text(), page.album_btn.text(), page.fav_btn.text()) == ("Copy…", "Album…", "")
    assert page.fav_btn.accessibleName() == "Favourite" and page.fav_btn.toolTip()
    assert (page.rename_btn.text(), page.rename_btn.toolTip(), page.merge_btn.accessibleName()) == \
        ("", "Rename", "Merge with…")
    window.resize(1400, 800)
    _settle(qapp)
    assert (page.copy_btn.text(), page.album_btn.text(), page.fav_btn.text()) == \
        ("Copy to folder…", "Add to album…", "Favourite")
    assert (page.rename_btn.text(), page.merge_btn.text(), page.hide_btn.text()) == ("Rename", "Merge with…", "Hide")


def test_an_ordinary_name_fits_beside_the_buttons_in_a_small_window(qapp, window):
    db, look = window.db, Look(18)
    emma, _ = _person(db, look, ["2019", "1980"], born="1990-09-30")
    window.resize(980, 640)
    page = _open(qapp, window, emma)
    assert window.width() == 980 and page.minimumSizeHint().width() <= page.width()
    assert page.sub.height() >= page.sub.heightForWidth(page.sub.width())  # the birthday isn't cut off


# ---- merges ------------------------------------------------------------------------------------------------------
WAYS = ("selection", "merge with", "rename", "card")


def _two(db, look, born=("1990-05-14", "1991"), names=("Anna", "Anne")):
    """Two who are really one, the first with more photos."""
    who = look.who()
    a, _ = _person(db, look, [None] * 4, name=names[0], born=born[0], who=who)
    b, _ = _person(db, look, [None] * 3, name=names[1], born=born[1], who=who)
    return a, b


def _merge(qapp, window, monkeypatch, way, a, b, birthday=None, cancel=False, keep=None):
    """Merge b into a the given way. ``birthday``: the row chosen when asked. ``keep``: the name's row. Returns the
    birthdays offered (None when it wasn't asked)."""
    db, offered = window.db, []

    def act(dlg):
        title = dlg.windowTitle()
        if title == "Which birthday is right?":
            lst = dlg.findChild(QListWidget)
            offered.append([lst.item(i).text() for i in range(lst.count())])
            assert lst.accessibleName() and lst.currentRow() == 0
            assert dlg.height() >= dlg.lay.totalHeightForWidth(dlg.width())
            lst.setCurrentRow(birthday or 0)
            dlg.reject() if cancel else dlg.accept()
        elif title == "Rename":
            dlg.findChild(dialogs.QLineEdit).setText(db.person(a).name)
            dlg.accept()
        else:
            if keep is not None:
                dlg.findChild(QListWidget).setCurrentRow(keep)
            dlg.accept()

    _answering(monkeypatch, act)
    page = _people_page(qapp, window)
    if way == "selection":
        page.overview.grid.select_all()
        _click(page.overview.merge_btn)
    elif way == "merge with":
        monkeypatch.setattr(dialogs, "pick_person", lambda *a_, **k: a)
        window.open_person(b)
        _click(page.detail.merge_btn)
    elif way == "rename":
        window.open_person(b)
        _click(page.detail.rename_btn)
    else:
        _click(page.overview.same.yes_btn)
    _settle(qapp)
    return offered[0] if offered else None


def _people(db):
    return {p.id: (p.name, p.born) for p in db.people(True)}


@pytest.mark.parametrize("way", WAYS)
def test_two_birthdays_are_asked_about_and_cancel_changes_nothing(qapp, window, monkeypatch, way):
    db, look = window.db, Look(11)
    a, b = _two(db, look)
    before, steps = _people(db), _steps(db)
    offered = _merge(qapp, window, monkeypatch, way, a, b, cancel=True)
    assert offered == ["May 14, 1990", "1991", "No birthday"]
    assert _people(db) == before and _steps(db) == steps
    if way == "card":
        assert window.people.overview.same.isVisible()  # still a question


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("row, born", [(0, "1990-05-14"), (1, "1991"), (2, None)])
def test_the_chosen_birthday_is_kept_in_one_step(qapp, window, monkeypatch, way, row, born):
    db, look = window.db, Look(12)
    a, b = _two(db, look)
    before, steps = _people(db), _steps(db)
    _merge(qapp, window, monkeypatch, way, a, b, birthday=row)
    assert _people(db) == {a: ("Anna", born)} and len(_steps(db)) == len(steps) + 1
    window.undo()
    _settle(qapp)
    assert _people(db) == before


def test_the_kept_persons_birthday_comes_first(qapp, window, monkeypatch):
    db, look = window.db, Look(13)
    a, b = _two(db, look)
    offered = _merge(qapp, window, monkeypatch, "selection", a, b, keep=1)  # keep "Anne"
    assert offered == ["1991", "May 14, 1990", "No birthday"] and _people(db) == {b: ("Anne", "1991")}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("born", [("1990", "1990-05-14"), (None, "1990-05-14"), ("1990-05-14", None)])
def test_birthdays_that_fit_are_not_asked_about(qapp, window, monkeypatch, way, born):
    db, look = window.db, Look(14)
    a, b = _two(db, look, born=born)
    assert _merge(qapp, window, monkeypatch, way, a, b) is None
    assert _people(db) == {a: ("Anna", "1990-05-14")}


def test_the_card_asks_too_for_two_of_the_same_name(qapp, window, monkeypatch):
    db, look = window.db, Look(15)
    a, b = _two(db, look, names=("Anna", "Anna"))
    assert _merge(qapp, window, monkeypatch, "card", a, b, cancel=True) is not None
    assert len(_people(db)) == 2
    assert _merge(qapp, window, monkeypatch, "card", a, b, birthday=1) is not None
    assert list(_people(db).values()) == [("Anna", "1991")]


def test_a_named_person_keeps_their_birthday_when_merged_into_an_unnamed_group(qapp, window, monkeypatch):
    db, look = window.db, Look(16)
    a, b = _two(db, look, born=(None, "1991"), names=(None, "Anne"))
    assert _merge(qapp, window, monkeypatch, "merge with", a, b) is None
    assert _people(db) == {b: ("Anne", "1991")}


def test_moving_faces_asks_nothing(qapp, window, monkeypatch):
    db, look = window.db, Look(17)
    a, b = _two(db, look)
    face = add(db, look.faces(look.who(), 1)[0], a)
    page = _open(qapp, window, a)
    _tab(qapp, page, page.TAB_FACES)
    page.faces.selected = {face}
    seen = _answering(monkeypatch, lambda dlg: None)
    monkeypatch.setattr(dialogs, "pick_person", lambda *a_, **k: b)
    page._move_faces()
    assert not seen and _born(db, a) == "1990-05-14" and _born(db, b) == "1991"


# ---- with the viewer -------------------------------------------------------------------------------------------------
def test_a_date_changed_on_the_person_page_and_in_the_viewer_moves_the_ages(qapp, window, monkeypatch):
    db, look = window.db, Look(20)
    emma, photos = _person(db, look, ["2019-07-01", "1995-07-01"], born="1990-05-14")
    page = _open(qapp, window, emma)
    viewer = window.viewer
    year = []

    def change(dlg):  # the real Change date dialog
        dlg.year.setText(year.pop())
        dlg.ok.click()

    _answering(monkeypatch, change)

    def ages():
        for _ in range(500):  # the rows come when the photo is read
            _settle(qapp)
            if not viewer._loading:
                break
            QTest.qWait(10)
        return [viewer.rows.itemAt(i).widget().age.text() for i in range(viewer.rows.count() - 1)]

    def subtitles():
        _tab(qapp, page, page.TAB_TIMELINE)
        return [(s.title, s.subtitle) for s in page.timeline.sections]

    page.photos.selected = {photos[0]}
    page._photos_sel()
    year.append("2001")
    _click(page.date_btn)
    _settle(qapp)
    assert subtitles() == [("2001", "age 10 or 11 · 1 photo"), ("1995", "age 4 or 5 · 1 photo")]
    _tab(qapp, page, page.TAB_PHOTOS)
    page._open_photo(page.photos.flat[0])
    assert viewer.ids == photos and ages() == ["Age 11"]
    year.append("1980")  # and once more, in the viewer
    viewer.date_btn.click()
    assert ages() == ["Before their birthday"]
    viewer.close_viewer()
    _settle(qapp)
    assert page.born_line.text.text() == "1 photo is dated before Emma was born."
    assert _keys(page.photos) == photos[::-1]
    assert subtitles() == [("1995", "age 4 or 5 · 1 photo"), ("1980", "1 photo")]
    _tab(qapp, page, page.TAB_PHOTOS)
    page._open_photo(page.photos.flat[0])
    assert ages() == ["Age 5"]
