"""Offscreen tests of the dates in the window: the Change date dialog, where it opens from, the "month unknown"
sections, and the viewer's date and ages."""
import time
from datetime import datetime

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from rulz import imaging
from rulz.db import Photo
from rulz.faces import DetectedFace, FaceAttrs


def _wait(qapp, cond, timeout=60):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.01)


def _ts(*when):
    return imaging.local_timestamp(datetime(*when))


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    win.close()
    win.db.close()


def _add(db, folder, i, taken=None, *, dated=True, date_user=None, place=None):
    """Photo ``i`` with a file. ``taken``: the date in the file; ``dated=False``: it is only the file's date on disk."""
    path = folder / f"p{i:03d}.jpg"
    if not path.exists():
        Image.fromarray(np.full((90, 120, 3), 40 + i % 200, np.uint8)).save(path)
    at = _ts(*taken) if taken else 0
    db.x("INSERT INTO photos(id, folder_id, path, size, mtime, taken_at, width, height, fp, faces_done, date_file, "
         "date_fp, lat, lon) VALUES(?,1,?,1,?,?,120,90,?,1,?,?,?,?)",
         (i, str(path), at, at, f"fp{i}", at if dated and taken else None, f"fp{i}",
          place[0] if place else None, place[1] if place else None))
    if date_user:
        db.set_dates([i], date_user)


@pytest.fixture
def folder(window, tmp_path):
    d = tmp_path / "pics"
    d.mkdir()
    window.db.x("INSERT INTO folders(id, path) VALUES(1, ?)", (str(d),))
    return d


def _person(db, name, born, *photo_ids):
    pid = db.create_person(name)
    for i in photo_ids:
        face = db.insert_face(i, DetectedFace((0.1, 0.1, 0.3, 0.3), 0.9, np.ones(128, np.float32), FaceAttrs()))
        db.assign_faces([face], pid)
    if born:
        db.set_born(pid, born)
    return pid


def _col(db, i, col="date_user"):
    return db.one(f"SELECT {col} FROM photos WHERE id=?", (i,))[0]


def _steps(db):
    return [label for _, label, *_ in db.undo_steps(20)]


def _button(widget, text):
    return next(b for b in widget.findChildren(QPushButton) if b.text() == text)


def _click(widget):
    QTest.mouseClick(widget, Qt.LeftButton)


class Answer:
    """Stands in for ``dialogs.run``: fills the Change date dialog with ``fill(dlg)``, presses its button, and says
    whether it closed. ``seen`` collects what the dialog said."""

    def __init__(self, fill=lambda dlg: None):
        self.fill, self.dialogs, self.seen = fill, [], []

    def __call__(self, dlg):
        from rulz.ui.date_dialog import DateDialog

        if not isinstance(dlg, DateDialog):  # a message box: just note what it says
            from PySide6.QtWidgets import QLabel

            self.seen.append(" | ".join(w.text() for w in dlg.findChildren(QLabel)))
            dlg.accept()
            return True
        self.dialogs.append(dlg)
        dlg.show()
        self.fill(dlg)
        _click(dlg.ok)
        closed = not dlg.isVisible()
        if not closed:
            dlg.reject()
        return dlg.result() == dlg.DialogCode.Accepted


@pytest.fixture
def answer(monkeypatch):
    from rulz.ui import dialogs

    def use(fill=lambda dlg: None):
        a = Answer(fill)
        monkeypatch.setattr(dialogs, "run", a)
        return a

    return use


def _pick(dlg, choice, **values):
    """Press a choice of the dialog, then type into its fields."""
    _click(dlg.choice.buttons[choice])
    for name, value in values.items():
        field = getattr(dlg, name)
        if name in ("month", "direction"):
            field.setCurrentIndex(value)
        elif name in ("days", "hours", "minutes"):
            field.setValue(value)
        else:
            field.setText(value)


def _change(window, ids):
    from rulz.ui.date_dialog import change_date

    return change_date(window, window, ids)


# ---- sections ------------------------------------------------------------------------------------------------------
def _ph(i, taken, date_user=None):
    return Photo(i, str(i), taken, 1, 1, 1, date_user=date_user, dated=True)


def test_year_only_photos_get_their_own_section_after_that_years_months():
    from rulz.ui.common import month_sections, only_tiles, photo_tile, year_sections

    # Newest first, as the database gives them: on January 1 00:00 a year-only photo, a January one and a photo
    # taken in that very second share the moment, ordered by id.
    jan = _ts(1987, 1, 1)
    photos = [_ph(9, _ts(1988, 5, 5)), _ph(8, _ts(1987, 6, 14, 12), "1987-06-14"), _ph(7, jan, "1987"),
              _ph(6, jan, "1987-01"), _ph(5, jan, "1987"), _ph(4, jan), _ph(3, _ts(1986, 3, 1), "1986"),
              _ph(2, 0)]
    months = month_sections(photos, photo_tile)
    assert [s.title for s in months] == ["May 1988", "June 1987", "January 1987", "1987, month unknown",
                                        "1986, month unknown", "Unknown date"]
    assert [[t.key for t in s.tiles] for s in months] == [[9], [8], [6, 4], [7, 5], [3], [2]]
    assert months[3].subtitle == "2 photos"
    years = year_sections(photos, photo_tile)
    assert [(s.title, [t.key for t in s.tiles]) for s in years] == [
        ("1988", [9]), ("1987", [8, 7, 6, 5, 4]), ("1986", [3]), ("Unknown date", [2])]
    # A search shows some of the tiles: the same as sections made of just those photos.
    wanted = {8, 7, 4}
    assert [(s.title, [t.key for t in s.tiles]) for s in only_tiles(months, wanted)] == [
        (s.title, [t.key for t in s.tiles]) for s in month_sections([p for p in photos if p.id in wanted], photo_tile)]


def test_the_grid_and_the_viewer_browse_in_the_same_order(qapp, window, folder):
    _add(window.db, folder, 1, (1987, 6, 14, 12, 0))
    _add(window.db, folder, 2, (2020, 1, 1, 9, 0), date_user="1987")
    _add(window.db, folder, 3, (1987, 1, 1, 0, 0))
    _add(window.db, folder, 4, (1987, 3, 2, 10, 0))
    page = window.photos
    window.data_changed()
    window.navigate(window.PHOTOS)
    assert [s.title for s in page.grid.sections] == ["June 1987", "March 1987", "January 1987", "1987, month unknown"]
    assert page._photo_ids() == [1, 4, 3, 2]
    page._open(page.grid.flat[2])
    assert window.viewer.ids == [1, 4, 3, 2] and window.viewer.index == 2


# ---- the dialog ----------------------------------------------------------------------------------------------------
def test_a_day_with_a_time_for_one_photo(qapp, window, folder, answer):
    from rulz.ui import date_dialog as dd

    _add(window.db, folder, 1, (2019, 6, 14, 15, 30, 45))
    said = []

    def fill(d):
        said.append((d.choice.current(), d.day.text(), d.month.currentText(), d.year.text(), d.time.text(),
                     d.time_box.isVisible(), d.now.text(), d.becomes.text()))
        _pick(d, dd.DAY, day="2", month=4, year="1987", time="3:05 pm")
        said.append(d.becomes.text())

    answer(fill)
    assert _change(window, [1])
    assert said[0] == (dd.DAY, "14", "June", "2019", "15:30:45", True,
                       "Now: Friday, June 14, 2019 · 03:30 PM",
                       "Becomes: Friday, June 14, 2019 · 03:30 PM (corrected)")
    assert said[1] == "Becomes: Saturday, May 02, 1987 · 03:05 PM (corrected)"
    assert _col(window.db, 1) == "1987-05-02T15:05:00"
    assert _steps(window.db) == ["Change the date of 1 photo"]
    window.undo()
    assert _col(window.db, 1) is None and _col(window.db, 1, "taken_at") == _ts(2019, 6, 14, 15, 30, 45)


def test_an_empty_time_stores_the_day_only(qapp, window, folder, answer):
    from rulz.ui import date_dialog as dd

    _add(window.db, folder, 1, (2019, 6, 14, 15, 30))
    answer(lambda d: _pick(d, dd.DAY, time=""))
    assert _change(window, [1]) and _col(window.db, 1) == "2019-06-14"


def test_the_time_of_a_file_date_is_not_offered(qapp, window, folder, answer):
    _add(window.db, folder, 1, (2019, 6, 14, 15, 30), dated=False)
    seen = []
    answer(lambda d: seen.append((d.time.text(), d.now.text())))
    assert _change(window, [1])
    assert seen == [("", "Now: Friday, June 14, 2019 · 03:30 PM (file date)")]
    assert _col(window.db, 1) == "2019-06-14"


def test_several_photos_keep_their_own_time(qapp, window, folder, answer):
    from rulz.ui import date_dialog as dd

    _add(window.db, folder, 1, (2019, 6, 14, 15, 30))
    _add(window.db, folder, 2, (2019, 6, 14, 8, 0))
    _add(window.db, folder, 3, (2019, 6, 14, 9, 0), dated=False)
    seen = []

    def fill(d):
        _pick(d, dd.DAY, day="3", month=0, year="2001")
        seen.append((d.windowTitle(), d.time_box.isVisible(), d.becomes.text(), d.hint.text()))

    answer(fill)
    assert _change(window, [1, 2, 3])
    title, has_time, becomes, hint = seen[0]
    assert title == "Change the date of 3 photos" and not has_time
    assert becomes == "Becomes: Wednesday, January 03, 2001 · 03:30 PM (corrected)"
    assert hint == "Each photo keeps its own time of day, if it has one."
    assert [_col(window.db, i) for i in (1, 2, 3)] == ["2001-01-03T15:30:00", "2001-01-03T08:00:00", "2001-01-03"]
    assert _steps(window.db) == ["Change the date of 3 photos"]


def test_the_dialog_says_when_a_file_date_is_not_read_yet(qapp, window, folder, answer):
    from rulz.ui import date_dialog as dd

    _add(window.db, folder, 1, (2019, 6, 14, 15, 30))
    _add(window.db, folder, 2, (2019, 6, 14, 8, 0))
    window.db.x("UPDATE photos SET date_fp=NULL, date_file=NULL WHERE id=2")
    seen = []
    answer(lambda d: (_pick(d, dd.DAY), seen.append(d.hint.text())))
    _change(window, [1, 2])
    assert "1 photo yet, so it gets the day without a time." in seen[0]


@pytest.mark.parametrize("choice, fields, stored, said", [
    (1, {"month": 5, "year": "1987"}, "1987-06", "June 1987"),
    (2, {"year": "1987"}, "1987", "1987"),
])
def test_a_month_or_a_year(qapp, window, folder, answer, choice, fields, stored, said):
    _add(window.db, folder, 1, (2019, 6, 14, 15, 30))
    seen = []
    answer(lambda d: (_pick(d, choice, **fields),
                      seen.append((d.day_box.isVisible(), d.month_box.isVisible(), d.becomes.text()))))
    assert _change(window, [1])
    assert seen == [(False, choice == 1, f"Becomes: {said} (corrected)")]
    assert _col(window.db, 1) == stored


@pytest.mark.parametrize("date_user, choice", [("1987", 2), ("1987-06", 1), ("1987-06-14", 0)])
def test_the_dialog_starts_from_what_the_first_photo_says(qapp, window, folder, answer, date_user, choice):
    _add(window.db, folder, 1, (2019, 6, 14, 15, 30), date_user=date_user)
    seen = []
    answer(lambda d: seen.append((d.choice.current(), d.year.text(), d.month.currentIndex(), d.day.text())))
    _change(window, [1])
    assert seen == [(choice, "1987", 5 if choice < 2 else -1, "14" if choice == 0 else "")]


def test_shift_moves_what_it_can_and_says_why_not_the_rest(qapp, window, folder, answer):
    from rulz.ui import date_dialog as dd

    _add(window.db, folder, 1, (2019, 6, 14, 15, 30))
    _add(window.db, folder, 2, (2019, 6, 14, 8, 0), date_user="1987")
    _add(window.db, folder, 3, (2019, 6, 14, 9, 0), date_user="1987-06-14")
    _add(window.db, folder, 4)  # no date at all
    seen = []

    def fill(d):
        _pick(d, dd.SHIFT, days=1, hours=2, direction=1)
        seen.append(d.becomes.text())

    a = answer(fill)
    assert _change(window, [1, 2, 3, 4])
    assert seen == ["Becomes: Thursday, June 13, 2019 · 01:30 PM (corrected)"]
    assert _col(window.db, 1) == "2019-06-13T13:30:00"
    assert [_col(window.db, i) for i in (2, 3, 4)] == ["1987", "1987-06-14", None]
    assert _steps(window.db)[0] == "Change the date of 1 photo"
    message = a.seen[0]
    assert "3 photos were left as before" in message
    for why in ("1: only its month or year is known", "1: only its day is known, so it moves by whole days only",
                "1: it has no date"):
        assert why in message


def test_shift_of_whole_days_moves_a_day(qapp, window, folder, answer):
    from rulz.ui import date_dialog as dd

    _add(window.db, folder, 1, (2019, 6, 14, 9, 0), date_user="1987-06-14")
    a = answer(lambda d: _pick(d, dd.SHIFT, days=3))
    assert _change(window, [1]) and _col(window.db, 1) == "1987-06-17"
    assert not a.seen  # nothing was skipped


def test_use_the_files_date(qapp, window, folder, answer):
    from rulz.ui import date_dialog as dd

    _add(window.db, folder, 1, (2019, 6, 14, 15, 30), date_user="1987")
    _add(window.db, folder, 2, (2020, 2, 2, 8, 0))
    seen = []
    answer(lambda d: (_pick(d, dd.FILE), seen.append((d.becomes.text(), d.fields.isVisible()))))
    assert _change(window, [1, 2])
    assert seen == [("Becomes: Friday, June 14, 2019 · 03:30 PM", False)]
    assert _col(window.db, 1) is None and _col(window.db, 1, "taken_at") == _ts(2019, 6, 14, 15, 30)
    assert _steps(window.db)[0] == "Change the date of 1 photo"


@pytest.mark.parametrize("fill, problem", [
    (lambda d: _pick(d, 0, day="30", month=1, year="1987"), "There is no February 30, 1987."),
    (lambda d: _pick(d, 0, day=""), "Enter the day."),
    (lambda d: _pick(d, 0, day="x"), "The day must be a number."),
    (lambda d: _pick(d, 0, month=-1), "Choose a month."),
    (lambda d: _pick(d, 0, time="25:00"), "Enter the time as 15:30 or 3:30 PM, or leave it empty."),
    (lambda d: _pick(d, 2, year=""), "Enter the year."),
    (lambda d: _pick(d, 2, year="1700"), "The year must be 1800 or later."),
    (lambda d: _pick(d, 2, year="0000"), "The year must be 1800 or later."),
    (lambda d: _pick(d, 2, year="9999"), "This date is in the future."),
    (lambda d: _pick(d, 3), "Enter how far to move the date."),
    (lambda d: _pick(d, 3, days=100000), "This photo can't be moved: its new date would be before 1800 or in the "
                                          "future."),
    (lambda d: _pick(d, 4), "This photo has no date from you, so there is nothing to take away."),
])
def test_invalid_input_is_explained_and_keeps_the_dialog(qapp, window, folder, fill, problem):
    from rulz.ui.date_dialog import DateDialog

    _add(window.db, folder, 1, (2019, 6, 14, 15, 30))
    d = DateDialog(window, window, [1], window.db.photo(1))
    d.show()
    fill(d)
    _click(d.ok)
    assert d.isVisible() and d.error.isVisible() and d.error.text() == problem
    assert _col(window.db, 1) is None and _steps(window.db) == []
    _pick(d, 2, year="1990")  # typing again takes the message away
    assert not d.error.isVisible()
    d.reject()


def test_enter_and_cancel(qapp, window, folder):
    from rulz.ui.date_dialog import DateDialog

    _add(window.db, folder, 1, (2019, 6, 14, 15, 30))
    d = DateDialog(window, window, [1], window.db.photo(1))
    d.show()
    d.choice.buttons[2].setFocus()
    QTest.keyClick(d.choice.buttons[2], Qt.Key_Space)  # the choice by keyboard
    assert d.choice.current() == 2
    d.year.setFocus()
    d.year.setText("1987")
    QTest.keyClick(d.year, Qt.Key_Return)
    assert not d.isVisible() and _col(window.db, 1) == "1987"
    d = DateDialog(window, window, [1], window.db.photo(1))
    d.show()
    d.year.setText("1999")
    _click(_button(d, "Cancel"))
    assert not d.isVisible() and _col(window.db, 1) == "1987" and len(_steps(window.db)) == 1
    d.deleteLater()


@pytest.mark.parametrize("ids", [[1], [1, 2]])
def test_nothing_in_the_dialog_is_cut_off(qapp, window, folder, ids):
    from rulz.ui.date_dialog import DateDialog

    _add(window.db, folder, 1, (2019, 6, 14, 15, 30))
    _add(window.db, folder, 2, (2019, 6, 14, 15, 30))
    d = DateDialog(window, window, ids, window.db.photo(1))
    d.show()
    for choice in (3, 4, 0, 1, 2, 3):
        _click(d.choice.buttons[choice])
        if choice == 3:
            _click(d.ok)  # with nothing to move by: the message needs room too
        qapp.processEvents()
        for w in (d.hint, d.becomes, d.error, d.choice):
            if w.isVisible():
                assert w.height() >= (w.heightForWidth(w.width()) if w.hasHeightForWidth() else
                                      w.minimumSizeHint().height()), (choice, w)
        if d.fields.isVisible():
            assert d.fields.height() >= d.fields.currentWidget().minimumSizeHint().height(), choice
    d.reject()


def test_the_clock_texts(qapp):
    from rulz.ui.date_dialog import parse_clock

    assert parse_clock("15:30") == "15:30:00" and parse_clock("3:30 PM") == "15:30:00"
    assert parse_clock("12:05 am") == "00:05:00" and parse_clock(" 12:00p ") == "12:00:00"
    assert parse_clock("15:30:59") == "15:30:59" and parse_clock("7.15") == "07:15:00"
    for bad in ("24:00", "12:60", "13:00 pm", "0:00 am", "noon", "1530", ""):
        assert parse_clock(bad) is None, bad


def test_no_change_and_a_photo_that_is_gone(qapp, window, folder, answer):
    _add(window.db, folder, 1, (2019, 6, 14, 15, 30), date_user="1987")
    version = window.data_version
    answer()
    assert not _change(window, [1])  # the same date again
    assert _steps(window.db) == [] and window.data_version == version
    a = answer()
    assert not _change(window, [99]) and "no longer in your library" in a.seen[0]


def test_a_busy_library_keeps_the_dialog(qapp, window, folder, monkeypatch):
    import sqlite3

    from rulz.ui.date_dialog import DateDialog

    _add(window.db, folder, 1, (2019, 6, 14, 15, 30))

    def busy(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(window.db, "set_dates", busy)
    d = DateDialog(window, window, [1], window.db.photo(1))
    d.show()
    _click(d.ok)
    assert d.isVisible() and "busy" in d.error.text() and qapp.overrideCursor() is None
    d.reject()


# ---- where it opens from -------------------------------------------------------------------------------------------
def _menu_of(monkeypatch, module, pick="Change date…"):
    """The page's menu, run at once: ``pick`` is triggered."""
    seen = []

    def run(menu, pos):
        seen.append([a.text() for a in menu.actions() if a.text()])
        next(a for a in menu.actions() if a.text() == pick).trigger()

    monkeypatch.setattr(module, "show_menu", run)
    return seen


def _fill_grid(window, folder, n=60):
    for i in range(1, n + 1):
        _add(window.db, folder, i, (2019, 1 + (i - 1) % 6, 1 + (i - 1) % 27, 12, 0))
    window.data_changed()


def test_from_the_photos_page_keeping_the_scroll_position(qapp, window, folder, monkeypatch, answer):
    from rulz.ui import date_dialog as dd
    from rulz.ui import photos_page

    window.resize(980, 640)
    _fill_grid(window, folder)
    window.navigate(window.PHOTOS)
    page = window.photos
    grid = page.grid
    ids = page._photo_ids()
    grid.selected = set(ids[:2])
    grid.selectionChanged.emit()
    qapp.processEvents()
    bar = grid.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    at = bar.value()
    assert at > 0
    answer(lambda d: _pick(d, dd.YEAR, year="2000"))
    _click(page.date_btn)
    assert [_col(window.db, i) for i in ids[:2]] == ["2000", "2000"] and not grid.selected
    assert bar.value() == at
    assert grid.sections[-1].title == "2000, month unknown"  # the page is up to date
    assert page._photo_ids()[-2:] == sorted(ids[:2], reverse=True)

    seen = _menu_of(monkeypatch, photos_page)
    answer(lambda d: _pick(d, dd.YEAR, year="2001"))
    tile = next(t for t in grid.flat if t.key == ids[5])
    page._menu(tile, QPoint())  # nothing selected: the one that was clicked
    assert "Change date…" in seen[0] and _col(window.db, ids[5]) == "2001"


def test_cancel_keeps_the_selection(qapp, window, folder, monkeypatch):
    from rulz.ui import dialogs

    _fill_grid(window, folder, 3)
    window.navigate(window.PHOTOS)
    page = window.photos
    page.grid.select_all()
    monkeypatch.setattr(dialogs, "run", lambda d: False)
    _click(page.date_btn)
    assert len(page.grid.selected) == 3 and _col(window.db, 1) is None


def test_from_an_album(qapp, window, folder, monkeypatch, answer):
    from rulz.ui import albums_page
    from rulz.ui import date_dialog as dd

    _fill_grid(window, folder, 3)
    album = window.db.create_album("Trip")
    window.db.add_to_album(album, [1, 2, 3])
    window.open_album(album)
    page = window.albums.detail
    page.grid.selected = {1, 2}
    page.grid.selectionChanged.emit()
    answer(lambda d: _pick(d, dd.YEAR, year="2000"))
    _click(page.date_btn)
    assert [_col(window.db, i) for i in (1, 2, 3)] == ["2000", "2000", None] and not page.grid.selected
    assert [s.title for s in page.grid.sections] == ["March 2019", "2000, month unknown"]
    _menu_of(monkeypatch, albums_page)
    answer(lambda d: _pick(d, dd.YEAR, year="2001"))
    page._menu(next(t for t in page.grid.flat if t.key == 3), QPoint())
    assert _col(window.db, 3) == "2001" and page.grid.sections[0].title == "2001, month unknown"


def test_from_a_place(qapp, window, folder, monkeypatch, answer):
    from rulz import places
    from rulz.ui import date_dialog as dd
    from rulz.ui import places_page

    paris = (48.8566, 2.3522)
    for i in (1, 2):
        _add(window.db, folder, i, (2019, i, 3, 12, 0), place=paris)
    window.data_changed()
    window.open_place(places.place_at(*paris))
    page = window.places.detail
    _wait(qapp, lambda: len(page.grid.flat) == 2)
    page.grid.selected = {1}
    page.grid.selectionChanged.emit()
    answer(lambda d: _pick(d, dd.YEAR, year="2000"))
    _click(page.date_btn)
    _wait(qapp, lambda: page.grid.sections[-1].title == "2000, month unknown")
    assert _col(window.db, 1) == "2000" and not page.grid.selected
    _menu_of(monkeypatch, places_page)
    answer(lambda d: _pick(d, dd.YEAR, year="2001"))
    page._menu(next(t for t in page.grid.flat if t.key == 2), QPoint())
    assert _col(window.db, 2) == "2001"


def test_every_button_of_the_selection_bar_is_whole_in_a_small_window(qapp, window, folder):
    _fill_grid(window, folder, 3)
    window.resize(980, 640)
    window.navigate(window.PHOTOS)
    page = window.photos
    page.grid.select_all()
    page.send_btn.setVisible(True)
    qapp.processEvents()
    bar = page.sel_bar
    buttons = [b for b in bar.findChildren(QPushButton) if b.isVisible()]
    assert "Change date…" in [b.text() for b in buttons] and window.width() == 980
    for b in buttons:
        assert b.width() >= b.sizeHint().width(), b.text()
        assert bar.rect().contains(b.geometry()), b.text()
    for a in buttons:
        assert not any(a.geometry().intersects(b.geometry()) for b in buttons if b is not a)
    window.resize(2200, 700)  # one row again where there is room
    qapp.processEvents()
    assert len({b.y() for b in buttons}) <= 2 and bar.height() < 70


# ---- the viewer ----------------------------------------------------------------------------------------------------
def _view(qapp, window, ids, index=0):
    window.open_viewer(ids, index)
    v = window.viewer
    _wait(qapp, lambda: not v._loading)
    return v


def _rows(v):
    return [v.rows.itemAt(i).widget() for i in range(v.rows.count() - 1)]


def test_the_viewer_shows_only_what_is_known_and_marks_it(qapp, window, folder):
    _add(window.db, folder, 1, (2019, 6, 14, 15, 30))
    _add(window.db, folder, 2, (2019, 6, 14, 15, 30), date_user="1987")
    _add(window.db, folder, 3, (2019, 6, 14, 15, 30), date_user="1987-06")
    _add(window.db, folder, 4, (2019, 6, 14, 15, 30), dated=False)
    _add(window.db, folder, 5)
    v = _view(qapp, window, [1, 2, 3, 4, 5])

    def first_line():
        from PySide6.QtGui import QTextDocument

        doc = QTextDocument()
        doc.setHtml(v.details.text())
        return doc.toPlainText().split("\n")[0]

    assert first_line() == "Friday, June 14, 2019 · 03:30 PM"
    for said in ("1987 (corrected)", "June 1987 (corrected)", "Friday, June 14, 2019 · 03:30 PM (file date)",
                 "Unknown"):
        v.step(1)
        assert first_line() == said
    assert v.date_btn.isVisible() and v.date_btn.accessibleName() == "Change date"


def test_the_viewer_says_how_old_each_named_person_is(qapp, window, folder):
    db = window.db
    _add(db, folder, 1, (1990, 6, 1, 12, 0))
    _add(db, folder, 2, (1987, 1, 1, 12, 0))
    _add(db, folder, 3, (1990, 6, 1, 12, 0), dated=False)
    _person(db, "Emma", "1987-05-14", 1, 2, 3)
    _person(db, "Baby", "1990-01-01", 1)
    _person(db, "Tim", None, 1)

    def said(v):
        return {r.name.text(): r.age.text() for r in _rows(v)}

    v = _view(qapp, window, [1, 2, 3])
    assert said(v) == {"Emma": "Age 3", "Baby": "5 months old", "Tim": ""}
    v.step(1)
    _wait(qapp, lambda: not v._loading)
    assert said(v) == {"Emma": "Before their birthday"}
    v.step(1)
    _wait(qapp, lambda: not v._loading)
    assert said(v) == {"Emma": ""}  # the date of the file on disk says nothing about an age


def test_ages_of_videos_and_from_a_year(qapp, window, folder):
    from rulz.ui.viewer import _age_line

    for born, date_user, said in (("1987", "1987", "Age under 1"), ("1987-05-14", "1990", "Age 2 or 3"),
                                  ("1987-05-14", "1987-05-14", "Newborn"),
                                  ("1987-05-14", "1987-06", "Under 2 months old"),
                                  ("1987-05-14", "1980", "Before their birthday"), (None, "1990", "")):
        photo = Photo(1, "x", 1.0, 1, 1, 1, date_user=date_user, dated=True)
        assert _age_line(born, photo) == said, (born, date_user)


def test_change_date_in_the_viewer(qapp, window, folder, answer):
    from rulz.ui import date_dialog as dd

    db = window.db
    _add(db, folder, 1, (1990, 6, 1, 12, 0))
    _add(db, folder, 2, (1990, 5, 1, 12, 0))
    _person(db, "Emma", "1987-05-14", 2)
    window.data_changed()
    window.navigate(window.PHOTOS)
    ids = window.photos._photo_ids()
    v = _view(qapp, window, ids, 1)
    assert [r.age.text() for r in _rows(v)] == ["Age 2"]
    answer(lambda d: _pick(d, dd.YEAR, year="1995"))
    _click(v.date_btn)
    assert _col(db, 2) == "1995" and v.ids == ids and v.index == 1  # the same photo, the same order
    assert "<b>1995</b>" in v.details.text() and "(corrected)" in v.details.text()
    assert [r.age.text() for r in _rows(v)] == ["Age 7 or 8"]
    assert window.root.currentWidget() is v and window.photos.dirty
    window.undo()
    assert "(corrected)" not in v.details.text() and [r.age.text() for r in _rows(v)] == ["Age 2"]
    answer(lambda d: _pick(d, dd.YEAR, year="1995"))
    _click(v.date_btn)
    v.close_viewer()  # the page behind is up to date
    assert window.photos.grid.sections[0].title == "1995, month unknown"


def test_the_viewers_menu(qapp, window, folder, monkeypatch, answer):
    from rulz.ui import date_dialog as dd
    from rulz.ui import viewer

    _add(window.db, folder, 1, (1990, 6, 1, 12, 0))
    v = _view(qapp, window, [1])
    seen = _menu_of(monkeypatch, viewer)
    answer(lambda d: _pick(d, dd.YEAR, year="1995"))
    QTest.keyClick(v, Qt.Key_Menu)
    assert _col(window.db, 1) == "1995"
    answer(lambda d: _pick(d, dd.YEAR, year="1996"))
    v.canvas.customContextMenuRequested.emit(QPoint(5, 5))  # a right-click on the photo
    assert _col(window.db, 1) == "1996"
    assert seen[0] == ["Change date…", "Show in folder", "Open with default app"]


def test_the_search_tooltip_gives_ages_as_an_example(qapp, window):
    assert "Mom age 3" in window.photos.search.toolTip()


# ---- the preview is what gets saved ---------------------------------------------------------------------------------
def _not_read(db, i, mtime):
    """Photo ``i`` as after an update: its file's date isn't read yet, and the file on disk has this date."""
    db.x("UPDATE photos SET date_fp=NULL, date_file=NULL, mtime=? WHERE id=?", (mtime, i))


@pytest.mark.parametrize("replaced", [False, True])
def test_the_files_date_shown_is_the_one_that_comes_back(qapp, window, folder, answer, replaced):
    from rulz.ui import date_dialog as dd

    db = window.db
    _add(db, folder, 1, (2019, 6, 14, 15, 30), dated=False, date_user="1987")
    # Copied or touched since: the file on disk has another date. Replaced: the date read was the old file's.
    db.x("UPDATE photos SET mtime=? WHERE id=1", (_ts(2024, 1, 1, 12),))
    if replaced:
        db.x("UPDATE photos SET date_file=?, date_fp='old' WHERE id=1", (_ts(2001, 2, 3, 4, 5),))
    seen = []
    answer(lambda d: (_pick(d, dd.FILE), seen.append(d.becomes.text())))
    assert _change(window, [1])
    assert seen == ["Becomes: Friday, June 14, 2019 · 03:30 PM (file date)"]
    assert _col(db, 1, "taken_at") == _ts(2019, 6, 14, 15, 30)


def test_a_time_that_is_known_before_the_file_date_is_read(qapp, window, folder, answer):
    from rulz.ui import date_dialog as dd

    db = window.db
    _add(db, folder, 1, (2019, 6, 14, 15, 30))
    _add(db, folder, 2, (2019, 6, 14, 8, 0))
    for i in (1, 2):
        _not_read(db, i, _ts(2024, 1, 1, 12))
    seen = []

    def fill(d):
        _pick(d, dd.DAY, day="3", month=0, year="2001")
        seen.append((d.becomes.text(), d.hint.text()))

    answer(fill)
    assert _change(window, [1, 2])
    assert seen == [("Becomes: Wednesday, January 03, 2001 · 03:30 PM (corrected)",
                     "Each photo keeps its own time of day, if it has one.")]
    assert [_col(db, i) for i in (1, 2)] == ["2001-01-03T15:30:00", "2001-01-03T08:00:00"]


def test_one_photo_keeps_a_time_that_is_known_before_the_file_date_is_read(qapp, window, folder, answer):
    from rulz.ui import date_dialog as dd

    db = window.db
    _add(db, folder, 1, (2019, 6, 14, 15, 30))
    _not_read(db, 1, _ts(2024, 1, 1, 12))
    seen = []
    answer(lambda d: (seen.append(d.time.text()), _pick(d, dd.DAY, day="3", month=0, year="2001")))
    assert _change(window, [1])
    assert seen == ["15:30"] and _col(db, 1) == "2001-01-03T15:30:00"


def test_a_long_name_is_shown_whole_in_the_viewers_people_list(qapp, window, folder):
    db = window.db
    _add(db, folder, 1, (1990, 6, 1, 12, 0))
    _person(db, "Alexandra Katherine Montgomery-Smithson of the Upper Valley", "1987-05-14", 1)
    window.resize(980, 640)
    v = _view(qapp, window, [1])
    _wait(qapp, lambda: not v._loading)
    qapp.processEvents()
    (row,) = _rows(v)
    need = row.name.fontMetrics().boundingRect(0, 0, row.name.width(), 1000, Qt.TextWordWrap, row.name.text())
    assert need.width() <= row.name.width() and need.height() <= row.name.height()  # wrapped, not cut off
    assert row.age.text() == "Age 3" and row.age.geometry().top() >= row.name.geometry().bottom()
