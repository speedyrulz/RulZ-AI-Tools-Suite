"""The second UI audit of 2026-12-30: focus after a page change, names for screen readers, text that was cut off,
Esc on the detail pages, and plainer messages."""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QAccessible, QColor, QImage, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QAbstractButton, QApplication, QPushButton, QSlider, QStyleOptionViewItem,
                               QToolButton)

from rulz.db import Face
from rulz.ui import thumbs
from rulz.ui import dialogs, theme
from rulz.ui.viewer import _breakable, _unbroken
from test_duplicates_find import SAME, Lib
from test_undo_gui import _library, _wait, window  # noqa: F401 - the fixture

LONG = "Alexandra Maximiliane von Longname-Testfamily of the Far Northern Valleys"


def spoken(widget) -> str:
    return QAccessible.queryAccessibleInterface(widget).text(QAccessible.Name)


def focus():
    return QApplication.focusWidget()


def _person_page(qapp, window, tmp_path, name="Mom", size=(1360, 860)):
    """Mom (renamed to ``name``) with a second person in every photo, and her page open."""
    mom = _library(window, tmp_path)
    db = window.db
    if name != "Mom":
        db.rename_person(mom, name)
    dad = db.create_person("Dad")
    rng = np.random.default_rng(5)
    for i in range(4):
        db.x("INSERT INTO faces(photo_id,x,y,w,h,score,embedding,person_id,assigned_by) "
             "VALUES(?,.5,.1,.2,.2,.9,?,?,'auto')", (i + 1, rng.normal(size=128).astype(np.float32).tobytes(), dad))
    window.resize(*size)
    window.data_changed()
    window.open_person(mom)
    page = window.people.detail
    _wait(qapp, lambda: bool(page.often.cards))
    qapp.processEvents()
    return mom, page


# ---- S1, M2: going to a page puts the focus on its grid ------------------------------------------------------------
def test_the_grid_has_the_focus_on_people_albums_and_photos(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.db.create_album("Trip")
    window.data_changed()
    for index, grid in ((window.PEOPLE, lambda: window.people.overview.grid),
                        (window.ALBUMS, lambda: window.albums.overview.grid),
                        (window.PHOTOS, lambda: window.photos.grid)):
        window.nav_buttons[index].setFocus()
        window.navigate(index)
        qapp.processEvents()
        assert focus() is grid(), index


# ---- S2, S3, R1, M3: names for screen readers ----------------------------------------------------------------------
def test_the_viewer_buttons_and_face_rows_have_names(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.open_viewer([1, 2], 0)
    v = window.viewer
    _wait(qapp, lambda: not v._loading)
    assert spoken(v.canvas.prev_btn) == "Previous" and spoken(v.canvas.next_btn) == "Next"
    tools = [b for b in v.findChildren(QToolButton)]
    assert [b.toolTip() for b in tools if not spoken(b)] == []
    assert spoken(v.add_btn) == "Tag face" and spoken(v.play_btn) == "Play" and spoken(v.mute_btn) == "Mute"
    assert spoken(v.fav_btn) == "Add to favourites"
    v._toggle_favorite()
    assert spoken(v.fav_btn) == "Remove from favourites"
    row = v.rows.itemAt(0).widget()
    assert spoken(row).startswith("Mom")
    row.set_age("Age 3")
    assert "Age 3" in spoken(row)


def test_back_arrows_cards_thumbnails_and_the_slider_have_names(qapp, window, tmp_path):
    mom, page = _person_page(qapp, window, tmp_path)
    assert spoken(page.back_btn) == "Back to People"
    assert spoken(page.often.cards[0]) == "Dad, 4 photos"
    assert spoken(window.library.slider) == "Face grouping strictness"
    for owner, name in ((window.albums.detail, "Back to Albums"), (window.places.detail, "Back to Places")):
        assert name in [spoken(b) for b in owner.findChildren(QPushButton)]
    row = window.photos.otd
    row.set_groups([(2020, [(1, str(tmp_path / "pics" / "p0.jpg"))])], date(2026, 5, 1))
    from rulz.ui.onthisday import Thumb

    assert [spoken(t) for t in row.findChildren(Thumb)] == ["Open p0.jpg, 6 years ago · 2020"]
    assert spoken(row.close_btn) == "Hide until tomorrow"


# ---- S4, S8: dialogs are as high as their text needs ---------------------------------------------------------------
def _fits(dlg) -> bool:
    dlg.lay.activate()
    return dlg.height() >= dlg.lay.totalHeightForWidth(dlg.width())


def test_the_export_dialog_shows_all_its_text(qapp, window, tmp_path):
    mom = _library(window, tmp_path)
    for dlg in (dialogs.TrainingExportDialog(window, window.db, window.db.person(mom)),
                dialogs.FamilyExportDialog(window, window.db, window.db.person(mom))):
        dlg.show()
        qapp.processEvents()
        assert _fits(dlg)
        dlg._checked(str(tmp_path), "That folder is inside your library. " * 4)
        qapp.processEvents()
        assert _fits(dlg)
        dlg.close()


def test_the_pickers_are_as_high_as_they_need(qapp, window, tmp_path):
    mom = _library(window, tmp_path)
    hint = f"Pick the person that “{LONG}” should be combined with."
    for dlg in (dialogs.PersonPicker(window, window.db, title="Merge with…", exclude={mom}, allow_new=False, hint=hint),
                dialogs.AlbumPicker(window, window.db, 3)):
        dlg.show()
        qapp.processEvents()
        assert _fits(dlg)
        dlg.close()


# ---- S9: a long name in a picker keeps the number of photos --------------------------------------------------------
def test_a_long_name_in_a_picker_is_shortened_not_the_count(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.db.create_album(LONG)
    pid = window.db.create_person(LONG)
    window.db.x("UPDATE faces SET person_id=? WHERE photo_id=1", (pid,))
    window.data_changed()
    for dlg in (dialogs.PersonPicker(window, window.db), dialogs.AlbumPicker(window, window.db, 1)):
        dlg.show()
        qapp.processEvents()
        rows = [dlg.list.item(i) for i in range(dlg.list.count())]
        item = next(r for r in rows if r.text().startswith(LONG))
        option = QStyleOptionViewItem()
        option.rect = dlg.list.visualItemRect(item)
        dlg.list.itemDelegate().initStyleOption(option, dlg.list.indexFromItem(item))
        assert "…" in option.text and "photo" in option.text
        assert option.fontMetrics.horizontalAdvance(option.text) <= dlg.list.viewport().width() - 40
        assert dlg.list.horizontalScrollBar().maximum() == 0 and LONG in item.toolTip()
        dlg.close()


# ---- S6, S10, S11: the name at the top of a page -------------------------------------------------------------------
def _brightest(widget) -> int:
    image = widget.grab().toImage()
    return max(image.pixelColor(x, y).red() for x in range(0, image.width(), 1) for y in range(image.height()))


def test_a_long_person_name_is_shortened_on_screen_only(qapp, window, tmp_path):
    _, page = _person_page(qapp, window, tmp_path, name=LONG, size=(980, 640))
    assert page.name.text() == LONG
    assert page.name.geometry().right() < page.width() and page.minimumSizeHint().width() <= page.width()
    assert LONG in page.name.toolTip() and "rename" in page.name.toolTip().lower()
    assert _brightest(page.name) > 220  # the text colour, not the muted one


def test_an_album_title_is_not_clipped(qapp, window, tmp_path):
    _library(window, tmp_path)
    album = window.db.create_album("Summer by the lake")
    window.data_changed()
    window.open_album(album)
    qapp.processEvents()
    name = window.albums.detail.name
    assert name.height() >= name.fontMetrics().height() and name.height() >= 32
    assert _brightest(name) > 220
    assert name._shown() == "Summer by the lake"  # a name with room for it is not shortened


# ---- S12: Esc and Alt+Left go back from a detail page --------------------------------------------------------------
def test_esc_and_alt_left_go_back_from_a_person(qapp, window, tmp_path):
    mom, page = _person_page(qapp, window, tmp_path)
    for key, mods in ((Qt.Key_Escape, Qt.NoModifier), (Qt.Key_Left, Qt.AltModifier)):
        window.open_person(mom)
        QTest.keyClick(focus(), key, mods)
        assert window.people.currentWidget() is window.people.overview, key


def test_esc_clears_a_selection_before_it_goes_back(qapp, window, tmp_path):
    _, page = _person_page(qapp, window, tmp_path)
    page.photos.setFocus()
    QTest.keyClick(page.photos, Qt.Key_A, Qt.ControlModifier)
    assert page.photos.selected
    window.activateWindow()
    QTest.keyClick(page.photos, Qt.Key_Escape)
    assert not page.photos.selected and window.people.currentWidget() is page
    QTest.keyClick(page.photos, Qt.Key_Escape)
    assert window.people.currentWidget() is window.people.overview


def test_esc_goes_back_from_an_album_and_unsorted_faces(qapp, window, tmp_path):
    _library(window, tmp_path)
    album = window.db.create_album("Trip")
    window.data_changed()
    window.open_album(album)
    QTest.keyClick(window.albums.detail, Qt.Key_Escape)
    assert window.albums.currentWidget() is window.albums.overview
    window.navigate(window.PEOPLE)
    window.people.open_unsorted()
    qapp.processEvents()
    QTest.keyClick(window.people.unsorted, Qt.Key_Escape)
    assert window.people.currentWidget() is window.people.overview


def test_esc_goes_back_from_duplicates_and_a_place(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.navigate(window.DUPLICATES)
    qapp.processEvents()
    QTest.keyClick(focus(), Qt.Key_Escape)
    assert window.pages.currentWidget() is window.library
    window.navigate(window.PLACES)
    window.places.setCurrentWidget(window.places.detail)
    QTest.keyClick(window.places.detail, Qt.Key_Escape)
    assert window.places.currentWidget() is window.places.overview


def test_the_ticks_on_duplicates_are_still_there_after_esc(qapp, window, tmp_path, monkeypatch):
    monkeypatch.setattr(thumbs, "_read", lambda path, fallback, max_side: QImage())
    lib = Lib(window.db, tmp_path / "photos")
    a, b, c = (lib.add(f"{n}.jpg", SAME, mtime=m) for n, m in (("a", 1), ("b", 2), ("c", 3)))
    window.data_changed()
    page = window.duplicates
    window.navigate(window.DUPLICATES)
    _wait(qapp, lambda: page.found is not None and not page._searching)
    view = page.view
    view.grid.selected = {c}  # the user's own choice, not the one made for them
    QTest.keyClick(focus(), Qt.Key_Escape)
    assert window.pages.currentWidget() is window.library
    window.navigate(window.DUPLICATES)
    _wait(qapp, lambda: not page._searching)
    assert page.view.ticked == {c}


# ---- S13: Tab goes down the person page as it is drawn -------------------------------------------------------------
def test_tab_reaches_often_with_before_the_tabs_and_the_grid(qapp, window, tmp_path):
    _, page = _person_page(qapp, window, tmp_path)
    page.back_btn.setFocus()
    seen = [focus()]
    for _ in range(30):
        QTest.keyClick(focus(), Qt.Key_Tab)
        seen.append(focus())
        if focus() is page.photos:
            break
    card = page.often.cards[0]
    assert card in seen and seen.index(card) < seen.index(page.tabs.buttons[0]) < seen.index(page.photos)


# ---- S14, S15: words on the screen ---------------------------------------------------------------------------------
def test_the_suggestion_number_is_explained(qapp, window, tmp_path):
    mom, page = _person_page(qapp, window, tmp_path)
    page.tabs.set_current(page.TAB_SUGGEST)
    page._tab_changed(page.TAB_SUGGEST)
    assert "how alike" in page.tab_hint.text()
    data = page._data(mom)
    page._suggested(mom, data, [(1, 0.37)])
    assert "how alike" in data.suggestion_tiles[0].tip


def test_the_search_hint_fits_the_smallest_window(qapp, window, tmp_path):
    _library(window, tmp_path)  # the header's buttons take their room only when there are photos
    window.resize(980, 640)
    window.navigate(window.PHOTOS)
    qapp.processEvents()
    search = window.photos.search
    room = search.width() - 28 - 22 - 22  # the padding, the magnifier and the clear button
    assert search.fontMetrics().horizontalAdvance(search.placeholderText()) <= room


# ---- S5: the folder in the Info panel ------------------------------------------------------------------------------
def test_the_info_panel_wraps_a_long_path_and_copies_the_real_one(qapp, window, tmp_path):
    _library(window, tmp_path)
    deep = tmp_path / ("Pictures_of_the_whole_family_" * 2) / "Summer_holiday_by_the_lake_2024_the_good_ones"
    window.db.x("UPDATE photos SET path=? WHERE id=1", (str(deep / "p0.jpg"),))
    window.data_changed()
    window.open_viewer([1], 0)
    v = window.viewer
    _wait(qapp, lambda: not v._loading)
    qapp.processEvents()
    assert v.details.minimumSizeHint().width() <= v.details.width()
    assert str(deep) in v.details.text() and "\u200b" not in v.details.text()
    QTest.keyClick(v.details, Qt.Key_A, Qt.ControlModifier)
    QTest.keyClick(v.details, Qt.Key_C, Qt.ControlModifier)
    copied = QApplication.clipboard().text()
    assert str(deep) in copied and "\u200b" not in copied


def test_a_zero_width_space_in_a_name_is_copied_with_it():
    zw = chr(0x200B)
    for name in (f"a{zw}b.jpg", f"dir_{zw}x", zw + "x" * 45 + zw, f"{zw}{zw}", "C:/plain/" + "y" * 50 + ".jpg"):
        assert _unbroken(_breakable(name)) == name


# ---- M1: a photo that can't be opened ------------------------------------------------------------------------------
def test_a_missing_file_is_said_in_words(qapp, window, tmp_path):
    _library(window, tmp_path)
    (tmp_path / "pics" / "p0.jpg").unlink()
    window.open_viewer([1], 0)
    v = window.viewer
    _wait(qapp, lambda: not v._loading)
    message = v.canvas.message
    assert "Errno" not in message and "missing" in message and str(tmp_path / "pics" / "p0.jpg") in message


# ---- S16: a name label near the edge stays inside the picture area -------------------------------------------------
def test_a_long_name_label_is_not_cut_at_the_edge(qapp):
    from rulz.ui.viewer import ImageCanvas

    theme.apply(qapp)
    canvas = ImageCanvas()
    canvas.resize(600, 400)
    white = QPixmap(1200, 800)
    white.fill(QColor("white"))
    canvas.set_image(white)
    canvas.faces = [Face(**{**{f: None for f in Face.__dataclass_fields__}, "id": 1, "photo_id": 1, "x": 0.0,
                            "y": 0.3, "w": 0.1, "h": 0.2, "person_id": 1, "person_name": LONG})]
    canvas.show()
    qapp.processEvents()
    image = canvas.grab().toImage()
    r = canvas.face_rect(canvas.faces[0])
    y = int(r.bottom() + 6 + 3)  # the label's top padding: no lettering there
    assert image.pixelColor(QPoint(1, y)).name() == "#0a0a0b"  # beside the picture: no label reaches the edge
    canvas.close()


# ---- S7: red words use the text token ------------------------------------------------------------------------------
def test_red_words_in_the_info_panel_use_the_text_token(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.db.x("UPDATE photos SET lat=48.8566, lon=2.3522 WHERE id=1")
    window.data_changed()
    from rulz import places

    places._get()
    window.open_viewer([1], 0)
    v = window.viewer
    _wait(qapp, lambda: not v._loading)
    assert f"color:{theme.C['accent_text']}" in v.details.text()


def test_the_captioner_note_uses_the_text_token(qapp, window):
    from PySide6.QtWidgets import QLabel

    from rulz.ui import ai_panel

    notes = [w for w in window.library.findChildren(QLabel) if w.text() == ai_panel.CAPTIONER_NOTE]
    assert notes and f"color: {theme.C['accent_text']};" in notes[0].styleSheet()
