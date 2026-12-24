"""Import names (2.11.0), the windows: the button on the Library page, the job, the list of names and the import.

The names are read by the real worker from files the tests make (see test_import_names.py); the windows are the real
ones, only not run modally (``dialogs.run``)."""
import gc
import sqlite3
import threading
import time
import weakref
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QPushButton

from rulz import checks, config, scanner, xmp
from rulz import import_names as core
from rulz.ui import dialogs, import_names, library_page, worker
from rulz.ui.import_names import DetailsDialog, NamesDialog, NothingDialog
from test_import_names import A, B, C, Lib, mwg, packet
from test_undo import dump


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
    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    if win.scanner.running:
        win.scanner.queued = []
        win.scanner.stop()
        _wait(qapp, lambda: not win.scanner.running)
    win.close()
    win.db.close()


@pytest.fixture
def lib(window, tmp_path):
    return Lib(window.db, tmp_path / "pics")


class Shown:
    """Stands in for running a window: the windows RulZ shows are kept, and ``script`` works on them."""

    def __init__(self):
        self.windows: list = []
        self.messages: list[tuple[str, str]] = []
        self.script = lambda dlg: dlg.reject()

    def run(self, dlg):
        self.windows.append(dlg)
        dlg.show()
        self.script(dlg)
        accepted = dlg.result() == QDialog.Accepted
        dlg.hide()
        dlg.deleteLater()  # as the real one does
        return accepted


@pytest.fixture
def shown(monkeypatch):
    s = Shown()
    monkeypatch.setattr(dialogs, "run", s.run)
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **kw: s.messages.append((title, text)))
    return s


def face_picture(fid):
    path = config.face_crop_file(fid)
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 80), (200, 150, 120)).save(path, format="JPEG")


def named_photos(lib):
    """Two photos with the names of two people: Anna twice, Bob once. Returns the face ids."""
    _, (a, b) = lib.photo("a.jpg", (A, B), embed=packet(mwg([("Anna", A), ("Bob", B)])))
    _, (c,) = lib.photo("b.jpg", (C,), embed=packet(mwg([("Anna", C)])))
    for fid in (a, b, c):
        face_picture(fid)
    return a, b, c


def person(name="Anna", person_id=None, problem=None, new=1, other=0, already=0, kept=0, unmatched=0, unsure=0):
    return core.FoundName(name, person_id, problem, new, other, already, kept, unmatched, unsure, photos=new)


def found_of(*people, **about):
    about.setdefault("sources", Counter({core.EMBEDDED: 3}))
    about.setdefault("photos", 3)
    return core.Found(people=list(people), **about)


@pytest.fixture
def dialog(qapp):
    """Make a NamesDialog that is shown; ``asked`` gets what it imports."""
    made = []

    def make(found, answer="done"):
        asked = []

        def do_import(names, include_other):
            asked.append((names, include_other))
            return answer

        dlg = NamesDialog(None, found, do_import)
        dlg.show()
        qapp.processEvents()
        made.append(dlg)
        return dlg, asked

    yield make
    for dlg in made:
        dlg.close()
        dlg.deleteLater()


def click_row(dlg, row):
    index = dlg.model.index(row)
    dlg.view.scrollTo(index)
    rect = dlg.view.visualRect(index)
    QTest.mouseClick(dlg.view.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())


def press(dlg, button):
    QTest.mouseClick(button, Qt.LeftButton)


# ---- the card --------------------------------------------------------------------------------------------------------
def test_the_card_offers_both_and_has_no_primary_button_of_its_own(qapp, window):
    window.navigate(window.LIBRARY)
    lib = window.library
    assert lib.names_btn.text() == "Import names…" and lib.names_btn.parentWidget() is lib.xmp_btn.parentWidget()
    assert lib.names_btn.y() == lib.xmp_btn.y() and lib.names_btn.x() > lib.xmp_btn.x()
    text = " ".join(x.text() for x in lib.names_btn.parentWidget().findChildren(type(lib.stats)))
    assert "Import names" in text and "Write XMP sidecars" in text
    primary = [b.text() for b in lib.findChildren(QPushButton) if b.property("primary") and b.isVisible()]
    assert primary == ["Add folder…"]
    assert not lib.names_state.isVisible() and not lib.names_cancel_btn.isVisible()
    assert lib.names_btn.focusPolicy() & Qt.TabFocus


def test_the_card_fits_a_small_window(qapp, window):
    window.resize(980, 640)
    window.navigate(window.LIBRARY)
    qapp.processEvents()
    lib = window.library
    card = lib.names_btn.parentWidget()
    assert lib.names_btn.geometry().right() <= card.width()
    assert card.width() <= lib.scroll_area.viewport().width()


@pytest.mark.parametrize("n", [1, 60])
def test_a_long_library_path_doesnt_widen_the_page(qapp, window, monkeypatch, n):
    path = "C:\\" + "A folder\\" * n + "library"
    with monkeypatch.context() as m:
        m.setattr(config, "data_dir", lambda: Path(path))
        page = library_page.LibraryPage(window)
    try:
        page.resize(740, 600)
        page.show()
        qapp.processEvents()
        assert page.data_path.width() < page.scroll_area.viewport().width() <= 740
        whole = f"Library data: {path}"
        assert page.data_path.accessibleName() == whole
        if n == 1:
            assert page.data_path.text() == whole and not page.data_path.toolTip()
        else:
            assert "…" in page.data_path.text() and path in page.data_path.toolTip()
    finally:
        page.close()
        page.deleteLater()


# ---- from the button to the library ----------------------------------------------------------------------------------
def test_the_button_reads_shows_and_imports_as_one_step(qapp, window, lib, shown):
    a, b, c = named_photos(lib)
    before = dump(window.db)
    window.navigate(window.LIBRARY)
    seen = {}

    def script(dlg):
        assert isinstance(dlg, NamesDialog)
        seen["rows"] = [dlg.model.index(i).data() for i in range(dlg.model.rowCount())]
        seen["button"] = dlg.import_btn.text()
        seen["intro"] = dlg.intro.text()
        seen["faces"] = [p.examples for p in dlg.model.people]
        press(dlg, dlg.import_btn)

    shown.script = script
    version = window.data_version
    press(None, window.library.names_btn)
    _wait(qapp, lambda: shown.messages)
    assert seen["rows"] == ["Anna", "Bob"] and seen["button"] == "Import 2 names"
    assert "found names inside 2 photos" in seen["intro"]
    assert set(seen["faces"][0]) == {a, c} and seen["faces"][1] == [b]
    assert lib.name_of(a) == "Anna" and lib.name_of(b) == "Bob" and lib.name_of(c) == "Anna"
    assert window.data_version > version
    title, text = shown.messages[0]
    assert title == "Import names"
    assert text == "Imported 2 names: 3 faces named. 2 new people. You can undo this with Ctrl+Z."
    assert [label for _, label in window.db.undo_steps()] == ["Import 2 names"]
    assert window.toast.text.text() == "Imported 2 names" and window.undo_btn.isEnabled()
    _wait(qapp, lambda: not window.scanner.running)
    assert window.library.names_btn.isEnabled() and not window.library.names_state.isVisible()
    window.undo()
    assert dump(window.db) == before


def test_what_changed_since_the_reading_is_left_out_and_said(qapp, window, lib, shown):
    a, b, c = named_photos(lib)

    def script(dlg):
        window.db.x("UPDATE faces SET ignored=1 WHERE id=?", (b,))
        press(dlg, dlg.import_btn)

    shown.script = script
    assert window.read_names()
    _wait(qapp, lambda: shown.messages)
    assert "Imported 1 name: 2 faces named." in shown.messages[0][1]
    assert "Left out 1 face: changed since the names were read." in shown.messages[0][1]
    assert lib.name_of(b) is None


def test_cancel_changes_nothing(qapp, window, lib, shown):
    named_photos(lib)
    before = dump(window.db)
    shown.script = lambda dlg: press(dlg, dlg.cancel_btn)
    window.read_names()
    _wait(qapp, lambda: shown.windows)
    _wait(qapp, lambda: not window.scanner.running)
    assert dump(window.db) == before and not window.db.undo_steps() and not shown.messages


def test_a_busy_library_changes_nothing_and_keeps_the_list(qapp, window, lib, shown):
    named_photos(lib)
    before = dump(window.db)
    window.db.conn.execute("PRAGMA busy_timeout=100")
    other = sqlite3.connect(window.db.path, isolation_level=None)
    seen = {}

    def script(dlg):
        other.execute("BEGIN IMMEDIATE")
        try:
            press(dlg, dlg.import_btn)
        finally:
            other.execute("ROLLBACK")
        seen["open"] = dlg.result() != QDialog.Accepted and dlg.isVisible()
        seen["button"] = dlg.import_btn.isEnabled() and dlg.import_btn.text()
        seen["cursor"] = QApplication.overrideCursor()
        assert dump(window.db) == before
        press(dlg, dlg.import_btn)  # free again

    shown.script = script
    window.read_names()
    _wait(qapp, lambda: len(shown.messages) == 2)
    other.close()
    assert seen == {"open": True, "button": "Import 2 names", "cursor": None}
    assert shown.messages[0][0] == "Library is busy" and "nothing was imported" in shown.messages[0][1]
    assert shown.messages[1][1].startswith("Imported 2 names")


def test_without_undo_the_message_says_so(qapp, window, lib, shown):
    named_photos(lib)
    window.db._undo_enabled = False
    window.db.undo_unavailable = "Undo is off."
    shown.script = lambda dlg: press(dlg, dlg.import_btn)
    window.read_names()
    _wait(qapp, lambda: shown.messages)
    assert shown.messages[0][1].endswith("This can't be undone.")


def test_nothing_is_imported_while_a_restore_waits(qapp, window, lib, shown):
    named_photos(lib)
    before = dump(window.db)
    found = core.find_names(window.db)
    window.scanner.locked = True
    assert import_names.import_found(window, window, found, ["Anna"], False) is None
    assert not window.read_names()
    assert dump(window.db) == before and shown.messages[0][0] == "A backup is being restored"
    window.scanner.locked = False


def test_a_long_import_says_that_it_is_busy(qapp, dialog, monkeypatch):
    monkeypatch.setattr(import_names, "LONG_IMPORT", 3)
    dlg, asked = dialog(found_of(person(new=3)))
    seen = []
    dlg._import = lambda names, other: seen.append((dlg.busy.isVisible(), dlg.busy.text())) or "done"
    press(dlg, dlg.import_btn)
    assert seen == [(True, "Importing 3 faces. This can take a while…")] and not dlg.busy.isVisible()


def test_the_matches_are_let_go_when_the_window_is_closed(qapp, window, shown):
    found = found_of(person())
    ref = weakref.ref(found)
    shown.script = lambda dlg: dlg.reject()
    import_names.show(window, found)
    del found
    shown.windows.clear()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    qapp.processEvents()
    gc.collect()
    assert ref() is None


# ---- nothing to show -------------------------------------------------------------------------------------------------
def test_nothing_found_says_where_rulz_looked(qapp, window, lib, shown):
    lib.photo("a.jpg")
    seen = {}

    def script(dlg):
        assert isinstance(dlg, NothingDialog)
        seen["text"] = dlg.text.text()
        seen["extras"] = dlg.details_btn.isVisible(), dlg.left.isVisible()
        seen["primary"] = [b.text() for b in dlg.findChildren(QPushButton) if b.property("primary")]
        press(dlg, dlg.ok_btn)

    shown.script = script
    window.read_names()
    _wait(qapp, lambda: shown.windows)
    for kind in (".xmp", "JPEG", ".picasa.ini"):
        assert kind in seen["text"]
    assert seen["extras"] == (False, False) and seen["primary"] == ["OK"]
    assert not shown.messages


def test_nothing_found_still_says_what_was_left_out(qapp, window, lib, shown):
    path, _ = lib.photo("a.jpg", embed=packet(mwg([("Anna", A)])))
    path.write_bytes(path.read_bytes() + b"x")  # changed since the scan
    seen = {}

    def script(dlg):
        seen["left"] = dlg.left.text()
        press(dlg, dlg.details_btn)

    def details(dlg):
        seen["rows"] = [dlg.view.model().index(i).data() for i in range(dlg.view.model().rowCount())]
        seen["tip"] = dlg.view.model().index(0).data(Qt.ToolTipRole)
        press(dlg, dlg.close_btn)

    shown.script = lambda dlg: (details if isinstance(dlg, DetailsDialog) else script)(dlg)
    window.read_names()
    _wait(qapp, lambda: shown.windows)
    assert seen["left"] == "Left out: 1 photo that changed since the last scan or isn't read yet."
    assert seen["rows"] == [f"{path}\nit changed since the last scan: scan first"] and str(path) in seen["tip"]


@pytest.mark.parametrize("reason", [core.AWAY, core.OUTSIDE, core.BROKEN, checks.MISSING, checks.CHANGED,
                                    checks.UNREADABLE, xmp.SHARED, xmp.UNLISTED, xmp.PHOTO_LINK])
def test_nothing_found_does_not_speak_for_what_was_not_read(qapp, reason):
    dlg = NothingDialog(None, found_of(sources=Counter(), skipped=Counter({reason: 1})))
    text = dlg.text.text()
    assert "found none" not in text and "found no face names in what it could read" in text
    for kind in (".xmp", "JPEG", ".picasa.ini"):  # where it looks is still said
        assert kind in text
    dlg.deleteLater()


def test_nothing_found_says_found_none_when_everything_was_read(qapp):
    dlg = NothingDialog(None, found_of(sources=Counter(), skipped=Counter({core.NO_NAME: 2})))
    assert "found none" in dlg.text.text()
    dlg.deleteLater()


def test_the_details_over_the_small_window_use_the_room_rulz_has(qapp, window, shown):
    window.resize(1200, 800)
    qapp.processEvents()
    found = found_of(skipped=Counter({checks.CHANGED: 30}), details=[(f"photo {i}.jpg", "why") for i in range(30)])
    seen = {}

    def details(dlg):
        qapp.processEvents()
        seen["height"] = dlg.height()
        dlg.reject()

    def script(dlg):
        if isinstance(dlg, DetailsDialog):
            return details(dlg)
        seen["over"] = dlg.height()
        press(dlg, dlg.details_btn)
        dlg.reject()

    shown.script = script
    import_names.show(window, found)
    assert seen["over"] < 400 < seen["height"] <= window.height()  # not squeezed into the message's height


def test_every_reason_is_worded_for_one_and_for_several():
    reasons = [core.AWAY, core.OUTSIDE, core.BROKEN, core.RESHAPED, core.NOT_SURE, core.CONFLICT, core.NO_FACE,
               core.UNCLEAR, core.NO_NAME, core.BAD_BOX, checks.MISSING, checks.CHANGED, checks.UNREADABLE,
               xmp.SHARED, xmp.UNLISTED, xmp.PHOTO_LINK]
    for reason in reasons:
        one, many = import_names._LEFT_OUT[reason]
        assert import_names.left_out_text(Counter({reason: 1})) == f"Left out: 1 {one}."
        assert import_names.left_out_text(Counter({reason: 1200})) == f"Left out: 1,200 {many}."
    assert import_names.left_out_text(Counter()) == "" == import_names.left_out_text(Counter({core.BROKEN: 0}))


def test_where_the_names_were():
    found = found_of(sources=Counter({core.SIDECAR: 1, core.EMBEDDED: 2, core.PICASA: 3}), photos=1000)
    assert import_names.sources_text(found) == (
        "RulZ looked at 1,000 photos and found names in 1 XMP sidecar, inside 2 photos and in 3 Picasa files.")


# ---- the list --------------------------------------------------------------------------------------------------------
def test_ticks_and_the_button_that_follows_them(qapp, dialog):
    dlg, asked = dialog(found_of(person("Anna", person_id=4, new=12, unmatched=3), person("Bob", new=1),
                                 person("Cleo", new=0, already=2), person("Dan", new=5, problem="Two have it.")))
    assert dlg.model.ticked == [True, True, False, False]
    assert dlg.import_btn.text() == "Import 2 names" and dlg.import_btn.isEnabled()
    text = dlg.model.index(0).data(Qt.AccessibleTextRole)
    assert text == "Anna, Existing person, 12 faces, 3 without a matching face"
    assert dlg.model.index(1).data(Qt.AccessibleTextRole) == "Bob, New person, 1 face"
    assert dlg.model.index(2).data(Qt.AccessibleTextRole) == "Cleo, Nothing to import, 2 already named"
    assert dlg.model.index(3).data(Qt.AccessibleTextRole).endswith("Two have it.")
    click_row(dlg, 0)
    assert dlg.import_btn.text() == "Import 1 name"
    click_row(dlg, 1)
    assert dlg.import_btn.text() == "Import 0 names" and not dlg.import_btn.isEnabled()
    for off in (2, 3):  # no tick to give
        assert not dlg.model.flags(dlg.model.index(off)) & Qt.ItemIsUserCheckable
        click_row(dlg, off)
    assert dlg.model.ticked == [False] * 4
    press(dlg, dlg.all_btn)
    assert dlg.model.ticked == [True, True, False, False] and dlg.import_btn.text() == "Import 2 names"
    press(dlg, dlg.none_btn)
    assert dlg.model.ticked == [False] * 4 and not dlg.import_btn.isEnabled()
    press(dlg, dlg.import_btn)
    assert not asked


def test_only_the_ticked_names_are_imported(qapp, dialog):
    dlg, asked = dialog(found_of(person("Anna"), person("Bob"), person("Cleo")))
    click_row(dlg, 1)
    press(dlg, dlg.import_btn)
    assert asked == [(["Anna", "Cleo"], False)] and dlg.result() == QDialog.Accepted


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_a_click_on_the_tick_itself_ticks_once(qapp, dialog, monkeypatch, theme_name):
    from rulz.ui import theme

    monkeypatch.setenv("RULZ_THEME", theme_name)
    theme.apply(qapp)
    dlg, _ = dialog(found_of(person("Anna")))
    rect = dlg.view.visualRect(dlg.model.index(0))
    for x in (5, 12, 14, 20, 28):  # the tick is painted from 11 to 29, with room before it
        was = dlg.model.ticked[0]
        QTest.mouseClick(dlg.view.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(rect.left() + x, rect.center().y()))
        assert dlg.model.ticked[0] is not was, x
        QTest.qWait(QApplication.doubleClickInterval() + 20)  # the next one is a click of its own


def test_a_refused_import_keeps_the_window(qapp, dialog):
    dlg, asked = dialog(found_of(person("Anna")), answer=None)
    press(dlg, dlg.import_btn)
    assert asked and dlg.isVisible() and dlg.result() != QDialog.Accepted and dlg.import_btn.isEnabled()


def test_the_extra_option_for_faces_rulz_put_with_someone_else(qapp, dialog):
    dlg, asked = dialog(found_of(person("Anna", new=2, other=3), person("Bob", new=0, other=1), person("Cleo")))
    assert dlg.move_box.isVisible() and not dlg.move_box.isChecked()
    assert dlg.move_box.text() == "Also move 4 faces that RulZ put with someone else"
    assert dlg.import_btn.text() == "Import 2 names"  # Bob would get nothing without the option
    dlg.move_box.setChecked(True)
    assert dlg.import_btn.text() == "Import 3 names"
    click_row(dlg, 0)
    assert dlg.move_box.text() == "Also move 1 face that RulZ put with someone else"
    press(dlg, dlg.import_btn)
    assert asked == [(["Bob", "Cleo"], True)]


def test_no_option_without_such_faces_and_none_when_their_names_are_unticked(qapp, dialog):
    dlg, _ = dialog(found_of(person("Anna"), person("Dan", new=0, other=2, problem="Two have it.")))
    assert not dlg.move_box.isVisible()
    dlg, asked = dialog(found_of(person("Anna", other=2), person("Bob")))
    dlg.move_box.setChecked(True)
    click_row(dlg, 0)
    assert not dlg.move_box.isEnabled()
    press(dlg, dlg.import_btn)
    assert asked == [(["Bob"], False)]


def test_nothing_to_import_and_names_that_cant_be_are_said(qapp, dialog):
    dlg, _ = dialog(found_of(person("Anna", new=0, already=3), person("Dan", new=2, problem="Two have it.")))
    assert "nothing to import" in dlg.note.text() and "1 name can't be imported" in dlg.note.text()
    assert not dlg.import_btn.isEnabled()
    dlg, _ = dialog(found_of(person("Anna")))
    assert not dlg.note.isVisible()


def test_the_keyboard(qapp, dialog):
    dlg, asked = dialog(found_of(person("Anna"), person("Bob")))
    dlg.activateWindow()
    _wait(qapp, lambda: dlg.view.hasFocus())
    assert dlg.view.currentIndex().row() == 0 and dlg.view.accessibleName() == "Names found"
    QTest.keyClick(dlg.view, Qt.Key_Down)
    QTest.keyClick(dlg.view, Qt.Key_Space)
    assert dlg.model.ticked == [True, False]
    for key in (Qt.Key_Return, Qt.Key_Enter):  # the window may open while the user types: Enter must not import
        QTest.keyClick(dlg.view, key)
    assert not asked and dlg.isVisible()
    order = []
    for _ in range(5):
        QTest.keyClick(QApplication.focusWidget(), Qt.Key_Tab)
        order.append(QApplication.focusWidget())
    assert order == [dlg.all_btn, dlg.none_btn, dlg.cancel_btn, dlg.import_btn, dlg.view]
    dlg.import_btn.setFocus()
    QTest.keyClick(dlg.import_btn, Qt.Key_Return)  # a button that has the focus takes it
    assert asked == [(["Anna"], False)]


def test_escape_closes(qapp, dialog):
    dlg, asked = dialog(found_of(person()))
    QTest.keyClick(dlg.view, Qt.Key_Escape)
    assert not dlg.isVisible() and not asked


def test_one_primary_button_and_no_formatting_from_names(qapp, dialog):
    bad = '<img src="x"> & "Tom"'
    dlg, _ = dialog(found_of(person(bad)))
    assert [b.text() for b in dlg.findChildren(QPushButton) if b.property("primary")] == ["Import 1 name"]
    assert dlg.model.index(0).data() == bad
    tip = dlg.model.index(0).data(Qt.ToolTipRole)
    assert "<img" not in tip and "&lt;img" in tip


def test_thousands_of_names_open_quickly(qapp, dialog):
    people = [person(f"Person {i:05d} " + "with a long name " * 4) for i in range(5000)]
    began = time.monotonic()
    dlg, asked = dialog(found_of(*people))
    dlg.view.viewport().repaint()
    assert time.monotonic() - began < 2.0
    assert dlg.import_btn.text() == "Import 5,000 names"
    dlg.view.verticalScrollBar().setValue(dlg.view.verticalScrollBar().maximum())
    dlg.view.viewport().repaint()
    assert dlg.view.visualRect(dlg.model.index(4999)).intersects(dlg.view.viewport().rect())
    began = time.monotonic()
    press(dlg, dlg.none_btn)
    press(dlg, dlg.all_btn)
    assert time.monotonic() - began < 2.0


def test_the_window_fits_a_small_screen(qapp, window, shown):
    window.resize(980, 640)
    qapp.processEvents()
    many = found_of(*(person(f"Name {i}", other=1) for i in range(30)), person("Long " * 40, problem="Two have it."),
                    skipped=Counter({r: 3 for r in import_names._LEFT_OUT}), details=[("p", "why")])
    seen = {}

    def script(dlg):
        qapp.processEvents()
        seen["size"] = dlg.width(), dlg.height()
        for w in (dlg.import_btn, dlg.cancel_btn, dlg.details_btn, dlg.move_box, dlg.view):
            assert dlg.rect().contains(w.geometry().topLeft()) and dlg.rect().contains(w.geometry().bottomRight())
        assert dlg.view.height() >= 160 and not dlg.view.horizontalScrollBar().isVisible()
        dlg.reject()

    shown.script = script
    import_names.show(window, many)
    assert seen["size"][0] <= 980 and seen["size"][1] <= 640


def test_a_face_picture_that_arrives_is_painted(qapp, dialog, data_dir):
    face_picture(7)
    found = found_of(person())
    found.people[0].examples = [7, 8]  # the second one's file is gone
    dlg, _ = dialog(found)
    dlg.view.viewport().grab()
    from rulz.ui.thumbs import ThumbLoader

    loader = ThumbLoader.instance()
    _wait(qapp, lambda: not loader.pending)
    assert config.face_crop_file(7) in loader.cache
    at = dlg.view.visualRect(dlg.model.index(0))
    colour = dlg.view.viewport().grab().toImage()
    ratio = colour.devicePixelRatio()
    spot = colour.pixelColor(QPoint(int((at.left() + 61) * ratio), int(at.center().y() * ratio)))
    assert abs(spot.red() - 200) < 20 and abs(spot.green() - 150) < 20


# ---- the job ---------------------------------------------------------------------------------------------------------
class SlowScan:
    """A scan that runs until it is let go or stopped."""

    def __init__(self, monkeypatch):
        self.go = threading.Event()
        self.runs = 0

        def full_scan(db, engine, progress, changed, should_stop, rewritten):
            self.runs += 1
            while not self.go.wait(0.01):
                if should_stop():
                    raise scanner.Cancelled()
            return "Up to date."

        monkeypatch.setattr(worker.scanner, "full_scan", full_scan)


def jobs(window):
    started = []
    window.scanner.started.connect(lambda: started.append(window.scanner.thread.job))
    return started


def test_the_reading_waits_for_the_scan_that_runs(qapp, window, lib, shown, monkeypatch):
    named_photos(lib)
    scan = SlowScan(monkeypatch)
    started = jobs(window)
    window.navigate(window.LIBRARY)
    window.scanner.scan()
    lib_page = window.library
    press(None, lib_page.names_btn)
    assert window.scanner.names_waiting and not window.scanner.names_running
    assert not lib_page.names_btn.isEnabled() and lib_page.names_cancel_btn.isVisible()
    assert lib_page.names_state.text() == "RulZ reads the names when it has finished what it is doing now."
    assert not window.read_names()  # asked already
    scan.go.set()
    _wait(qapp, lambda: shown.windows)
    _wait(qapp, lambda: not window.scanner.running)
    assert started == ["scan", "names"]
    assert lib_page.names_btn.isEnabled() and not lib_page.names_state.isVisible()


def test_a_reading_that_waits_can_be_called_off(qapp, window, lib, shown, monkeypatch):
    named_photos(lib)
    scan = SlowScan(monkeypatch)
    started = jobs(window)
    window.navigate(window.LIBRARY)
    window.scanner.scan()
    press(None, window.library.names_btn)
    press(None, window.library.names_cancel_btn)
    assert not window.scanner.names_waiting and window.library.names_btn.isEnabled()
    assert not window.library.names_cancel_btn.isVisible()
    scan.go.set()
    _wait(qapp, lambda: not window.scanner.running)
    assert started == ["scan"] and not shown.windows


def test_the_reading_comes_after_a_scan_that_another_job_put_back(qapp, window, lib, shown, monkeypatch):
    """A sidecar job stops the running scan and queues it again: the names must still be read after it."""
    named_photos(lib)
    scan = SlowScan(monkeypatch)
    started = jobs(window)
    window.scanner.scan()
    window.read_names()
    window.write_sidecars()
    _wait(qapp, lambda: scan.runs == 2)
    scan.go.set()
    _wait(qapp, lambda: any(isinstance(w, NamesDialog) for w in shown.windows))
    _wait(qapp, lambda: not window.scanner.running)
    assert started == ["scan", "sidecars", "scan", "names"]


def test_photos_nobody_scans_are_scanned_first_if_the_user_agrees(qapp, window, lib, shown, monkeypatch):
    named_photos(lib)
    window.db.x("UPDATE photos SET faces_done=0 WHERE path LIKE '%b.jpg'")
    scan = SlowScan(monkeypatch)
    scan.go.set()
    asked = []
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: asked.append((a, k)) or False)
    assert not window.read_names() and not window.scanner.running
    assert "1 photo" in asked[0][0][2] and asked[0][1]["ok_text"] == "Scan, then read names"
    started = jobs(window)
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: True)
    assert window.read_names()
    _wait(qapp, lambda: not window.scanner.running)
    assert started == ["scan", "names"]


def test_reading_can_be_cancelled_and_says_that_nothing_changed(qapp, window, shown, monkeypatch):
    def find_names(db, progress, should_stop):
        progress(5, 10, "Reading names… 5 of 10 photos")
        while not should_stop():
            time.sleep(0.01)
        return core.Found(stopped=True)

    monkeypatch.setattr(core, "find_names", find_names)
    window.navigate(window.LIBRARY)
    window.read_names()
    window.library._names_state()
    _wait(qapp, lambda: window.side_status.text() == "Reading names… 5 of 10 photos")
    assert window.side_progress.value() == 5 and window.library.status.text() == "Reading names… 5 of 10 photos"
    assert window.job_cancel_btn.isVisible() and window.job_cancel_btn.toolTip() == "Stop. Nothing is saved or changed."
    assert not window.library.names_btn.isEnabled() and window.library.names_state.text() == "Reading the names…"
    assert window._undo_blocked() is None  # it changes nothing
    press(None, window.job_cancel_btn)
    _wait(qapp, lambda: not window.scanner.running)
    _wait(qapp, lambda: "Stopped reading names. Nothing was changed." in window.side_status.text())
    assert not shown.windows and not shown.messages and window.library.names_btn.isEnabled()


def test_cancel_pressed_late_in_the_reading_opens_nothing(qapp, window, shown, monkeypatch):
    def find_names(db, progress, should_stop):
        while not should_stop():  # past the last place where the real one asks
            time.sleep(0.01)
        return found_of(person())

    monkeypatch.setattr(core, "find_names", find_names)
    window.navigate(window.LIBRARY)
    window.read_names()
    window.library._names_state()
    press(None, window.library.names_cancel_btn)
    _wait(qapp, lambda: not window.scanner.running)
    _wait(qapp, lambda: "Stopped reading names. Nothing was changed." in window.side_status.text())
    end = time.monotonic() + 0.2
    while time.monotonic() < end:
        qapp.processEvents()
    assert not shown.windows and window._names is None


def test_a_reading_that_fails_says_why(qapp, window, shown, monkeypatch):
    def find_names(db, progress, should_stop):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(core, "find_names", find_names)
    window.read_names()
    _wait(qapp, lambda: shown.messages)
    assert shown.messages == [("Import names", "RulZ couldn't read the names: disk I/O error")]


def test_closing_rulz_stops_the_reading_without_a_window(qapp, window, shown, monkeypatch):
    def find_names(db, progress, should_stop):
        while not should_stop():
            time.sleep(0.01)
        return core.Found(stopped=True)

    monkeypatch.setattr(core, "find_names", find_names)
    window.read_names()
    window.close()
    _wait(qapp, lambda: not window.isVisible())
    assert not shown.windows and not shown.messages


def test_the_list_does_not_open_over_another_window(qapp, window, shown, monkeypatch):
    window._names_timer.setInterval(20)
    other = dialogs._Base(window, "Something else")
    other.setModal(True)
    other.show()
    _wait(qapp, lambda: QApplication.activeModalWidget() is other)
    window.scanner.names_found.emit(found_of(person()))
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        qapp.processEvents()
    assert not shown.windows
    other.close()
    _wait(qapp, lambda: shown.windows)
    assert isinstance(shown.windows[0], NamesDialog)
    other.deleteLater()


def test_the_list_waits_for_the_viewer_to_close(qapp, window, lib, shown):
    named_photos(lib)
    window._names_timer.setInterval(20)
    pid = window.db.one("SELECT id FROM photos")[0]
    window.navigate(window.PHOTOS)
    window.open_viewer([pid], 0)
    _wait(qapp, lambda: not window.viewer._loading)
    window.read_names()
    _wait(qapp, lambda: window._names is not None and not window.scanner.running)
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        qapp.processEvents()
    assert not shown.windows
    assert window.toast.text.toolTip() == "The names are read. Their list opens when you close the viewer."
    window.viewer.close_viewer()
    _wait(qapp, lambda: shown.windows)
    assert window._names is None
