"""Favourites and albums in the window (offscreen): the Albums page, the Photos page's bar and menu, the viewer."""
import sys
import time
from datetime import datetime

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QLabel, QMenu, QPushButton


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
    yield win
    win.scanner.thread = None
    win.close()
    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()


def _library(window, tmp_path, n=6):
    """n real files, a day apart, in one library folder; returns the photo ids, newest first."""
    from PIL import Image

    db = window.db
    folder = tmp_path / "pics"
    folder.mkdir(exist_ok=True)
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,?,0)", (str(folder),))
    for i in range(n):
        path = folder / f"p{i}.jpg"
        Image.new("RGB", (32, 24), (i * 30, 20, 90)).save(path)
        db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done) "
             "VALUES(?,1,?,1,1,?,32,24,?,1)",
             (i + 1, str(path), str(i), datetime(2021, 5, 1 + i, 12).timestamp()))
    window.data_changed()
    return [r[0] for r in db.q("SELECT id FROM photos ORDER BY taken_at DESC, id DESC")]


def _button(widget, text):
    return next(b for b in widget.findChildren(QPushButton) if b.text() == text)


def _select(window, ids):
    grid = window.photos.grid
    grid.selected = set(ids)
    grid.selectionChanged.emit()
    grid.viewport().update()


class _Menu(QMenu):
    """Stands in for QMenu: records the entries, and triggers the one named in `pick` instead of waiting."""

    shown: list = []
    pick = None

    def exec(self, pos=None):
        type(self).shown.append([a.text() for a in self.actions() if a.text()])
        if type(self).pick:
            next(a for a in self.actions() if a.text() == type(self).pick).trigger()


def _menu_into(monkeypatch, module, pick=None):
    _Menu.shown, _Menu.pick = [], pick
    monkeypatch.setattr(module, "QMenu", _Menu)
    return _Menu


# ---- the Albums page ------------------------------------------------------------------------------------
def test_albums_sit_between_people_and_places(qapp, window):
    assert [b.text().strip() for b in window.nav_buttons] == ["Photos", "People", "Albums", "Places", "Library"]
    assert (window.PHOTOS, window.PEOPLE, window.ALBUMS, window.PLACES, window.LIBRARY) == (0, 1, 2, 3, 4)
    assert [window.pages.widget(i) for i in range(5)] == [window.photos, window.people, window.albums, window.places,
                                                          window.library]
    assert all(not b.icon().isNull() for b in window.nav_buttons)
    window.navigate(window.ALBUMS)
    assert window.pages.currentWidget() is window.albums and window.nav_buttons[2].isChecked()
    window.navigate(window.LIBRARY)
    assert window.pages.currentWidget() is window.library


def test_an_empty_albums_page_explains_itself(qapp, window):
    window.navigate(window.ALBUMS)
    grid = window.albums.overview.grid
    assert grid.flat == [] and grid.empty_title == "No albums yet" and "Add to album" in grid.empty_text
    assert window.albums.overview.new_btn.property("primary")  # the one red button of the view


def test_new_album_button_makes_an_album_and_a_taken_name_is_refused(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    _library(window, tmp_path)
    window.navigate(window.ALBUMS)
    names = iter(["  Summer  trip ", None])
    monkeypatch.setattr(dialogs, "ask_text", lambda parent, title, prompt, text="", ok_text="Save",
                        placeholder="": next(names))
    ov = window.albums.overview
    ov.new_btn.click()
    assert [a.name for a in window.db.albums()] == ["Summer trip"]
    assert [t.caption for t in ov.grid.flat] == ["Summer trip"] and ov.grid.flat[0].subcaption == "No photos yet"
    ov.new_btn.click()  # cancelled: nothing more
    assert len(window.db.albums()) == 1
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append(text))
    again = iter(["summer TRIP", "Another"])
    monkeypatch.setattr(dialogs, "ask_text", lambda *a, **k: next(again))
    ov.new_btn.click()  # asked again after the message
    assert [a.name for a in window.db.albums()] == ["Another", "Summer trip"]
    assert shown and "already have an album called “Summer trip”" in shown[0]


def test_album_cards_show_cover_name_and_count(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    album = window.db.create_album("Trip")
    window.db.add_to_album(album, ids[:3])
    window.data_changed()
    window.navigate(window.ALBUMS)
    tile = window.albums.overview.grid.flat[0]
    assert (tile.caption, tile.subcaption, tile.key) == ("Trip", "3 photos", album)
    assert tile.image.endswith(f"{ids[0]}.jpg") and tile.fallback.endswith("p5.jpg")  # the newest photo
    window.albums.overview.grid.grab()  # paints without trouble
    window.db.set_album_cover(album, ids[2])
    window.data_changed()
    assert window.albums.overview.grid.flat[0].image.endswith(f"{ids[2]}.jpg")


def test_opening_an_album_shows_its_photos_by_month(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    album = window.db.create_album("Trip")
    window.db.add_to_album(album, ids[1:4])
    window.navigate(window.ALBUMS)
    window.albums.overview.grid.activated.emit(window.albums.overview.grid.flat[0])
    page = window.albums.detail
    assert window.albums.currentWidget() is page and page.name.text() == "Trip" and page.sub.text() == "3 photos"
    assert [t.key for t in page.grid.flat] == ids[1:4]
    assert [(s.title, s.subtitle) for s in page.grid.sections] == [("May 2021", "3 photos")]
    page.grid.activated.emit(page.grid.flat[1])
    assert window.root.currentWidget() is window.viewer and window.viewer.ids == ids[1:4] and window.viewer.index == 1


def test_remove_from_album_and_use_as_cover(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    album = window.db.create_album("Trip")
    window.db.add_to_album(album, ids[:4])
    window.open_album(album)
    page = window.albums.detail
    page.grid.selected = {ids[1]}
    page.grid.selectionChanged.emit()
    assert page.cover_btn.isEnabled() and page.sel_bar.text.text() == "1 selected"
    page.cover_btn.click()
    assert window.db.album(album).cover_photo_id == ids[1] and not page.grid.selected
    page.grid.selected = {ids[1], ids[2]}
    page.grid.selectionChanged.emit()
    assert not page.cover_btn.isEnabled()  # a cover is one photo
    page.remove_btn.click()
    assert window.db.album_photo_ids(album) == {ids[0], ids[3]}
    assert [t.key for t in page.grid.flat] == [ids[0], ids[3]]
    assert all(window.db.photo(i) is not None for i in ids)  # still in the library
    assert window.db.album(album).cover_photo_id == ids[0]  # the cover went with its photo: newest now


def test_rename_an_album_from_its_page(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    one, two = window.db.create_album("One"), window.db.create_album("Two")
    window.db.add_to_album(one, ids[:1])
    window.open_album(one)
    page = window.albums.detail
    seen = []

    def ask(parent, title, prompt, text="", ok_text="Save", placeholder=""):
        seen.append(text)
        return ["two", "Uno"][len(seen) - 1]

    shown = []
    monkeypatch.setattr(dialogs, "ask_text", ask)
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append(text))
    page.rename_btn.click()
    assert seen == ["One", "two"] and "“Two”" in shown[0]  # "two" is taken: asked again, with what was typed
    assert window.db.album(one).name == "Uno" and page.name.text() == "Uno"
    assert [t.caption for t in (window.albums.overview.grid.flat or [])] in ([], ["Two", "Uno"])


def test_deleting_an_album_says_the_photos_stay_and_leaves_them(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    album, keep = window.db.create_album("Trip"), window.db.create_album("Keep")
    window.db.add_to_album(album, ids[:3])
    window.db.add_to_album(keep, ids[:1])
    window.open_album(album)
    asked = []
    answers = iter([False, True])
    monkeypatch.setattr(dialogs, "confirm", lambda parent, title, text, **k: asked.append((title, text, k)) or next(answers))
    page = window.albums.detail
    page.delete_btn.click()  # no
    assert window.db.album(album) is not None
    page.delete_btn.click()  # yes
    title, text, kw = asked[-1]
    assert title == "Delete album" and "stay on your PC and in your library" in text and "“Trip”" in text
    assert kw.get("danger") is True and kw.get("ok_text") == "Delete album"
    assert window.db.album(album) is None and window.db.album_photo_ids(keep) == {ids[0]}
    assert len(window.db.photos()) == 6 and all(__import__("os").path.exists(p.path) for p in window.db.photos())
    assert window.albums.currentWidget() is window.albums.overview
    assert [t.caption for t in window.albums.overview.grid.flat] == ["Keep"]


def test_an_album_deleted_while_open_goes_back_to_the_overview(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    album = window.db.create_album("Trip")
    window.db.add_to_album(album, ids[:2])
    window.open_album(album)
    window.db.delete_album(album)
    window.data_changed()
    assert window.albums.currentWidget() is window.albums.overview
    window.albums.open_album(album)  # a stale card
    assert window.albums.currentWidget() is window.albums.overview


def test_clicking_albums_again_returns_to_the_overview(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    album = window.db.create_album("Trip")
    window.open_album(album)
    assert window.albums.currentWidget() is window.albums.detail
    window.navigate(window.ALBUMS)
    assert window.albums.currentWidget() is window.albums.overview


def test_the_album_right_click_menu(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import albums_page

    ids = _library(window, tmp_path)
    album = window.db.create_album("Trip")
    window.db.add_to_album(album, ids[:2])
    window.navigate(window.ALBUMS)
    menu = _menu_into(monkeypatch, albums_page)
    window.albums.overview._menu(window.albums.overview.grid.flat[0], QPoint(0, 0))
    assert menu.shown[-1] == ["Open", "Rename…", "Delete album…"]
    window.albums.open_album(album)
    page = window.albums.detail
    page.grid.selected = {ids[0]}
    page._menu(page.grid.flat[0], QPoint(0, 0))
    assert menu.shown[-1] == ["Open", "Add to favourites", "Change date…", "Use as album cover", "Remove from album"]
    menu.pick = "Add to favourites"
    page._menu(page.grid.flat[0], QPoint(0, 0))
    assert window.db.favorite_ids() == {ids[0]}
    menu.pick = None
    page._menu(page.grid.flat[0], QPoint(0, 0))
    assert menu.shown[-1][1] == "Remove from favourites"


# ---- adding photos to an album ------------------------------------------------------------------------------
def test_add_to_album_from_the_selection_bar(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    album = window.db.create_album("Trip")
    window.db.add_to_album(album, ids[:1])
    window.navigate(window.PHOTOS)
    picked = []
    monkeypatch.setattr(dialogs, "pick_album", lambda parent, db, count: picked.append(count) or album)
    _select(window, ids[:3])
    _button(window.photos.sel_bar, "Add to album…").click()
    assert picked == [3] and window.db.album_photo_ids(album) == set(ids[:3])
    assert window.photos.grid.selected == set()  # done: the selection is cleared
    assert "Added 2 photos to “Trip”; 1 already in it." in window.side_status.text()
    _select(window, ids[:2])
    _button(window.photos.sel_bar, "Add to album…").click()  # a no-op, and it says so
    assert window.db.album_photo_ids(album) == set(ids[:3])
    assert "2 photos already in “Trip”" in window.side_status.text()
    _select(window, ids[3:4])
    _button(window.photos.sel_bar, "Add to album…").click()
    assert "Added 1 photo to “Trip”." in window.side_status.text()


def test_cancelling_the_album_picker_changes_nothing(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    monkeypatch.setattr(dialogs, "pick_album", lambda *a: None)
    _select(window, ids[:2])
    _button(window.photos.sel_bar, "Add to album…").click()
    assert window.db.albums() == [] and window.photos.grid.selected == set(ids[:2])  # the selection stays


def test_adding_to_an_album_that_was_deleted_meanwhile_says_so(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    album = window.db.create_album("Trip")
    shown = []
    monkeypatch.setattr(dialogs, "pick_album", lambda *a: (window.db.delete_album(album), album)[1])
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append((title, text)))
    assert window.add_to_album(ids[:2]) is False
    assert shown and shown[0][0] == "Add to album" and "deleted" in shown[0][1]


def test_an_album_that_vanishes_during_the_add_is_a_message_not_a_traceback(qapp, window, tmp_path, monkeypatch):
    from rulz import app
    from rulz.db import AlbumGone
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: shown.append(title))
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    app._install_busy_handler()
    version = window.data_version
    with pytest.raises(AlbumGone):
        window.db.add_to_album(999, ids[:1])
    try:
        window.db.add_to_album(999, ids[:1])
    except AlbumGone:
        sys.excepthook(*sys.exc_info())
    assert shown == ["Library changed"] and window.data_version > version


def test_the_album_picker_lists_filters_and_makes_new_albums(qapp, window, tmp_path):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    wedding = window.db.create_album("Wedding")
    window.db.create_album("Weekend")
    window.db.add_to_album(wedding, ids[:2])
    dlg = dialogs.AlbumPicker(window, window.db, 3)
    texts = lambda: [dlg.list.item(i).text() for i in range(dlg.list.count())]
    assert dlg.windowTitle() == "Add to album" and texts() == ["Wedding   ·   2 photos", "Weekend   ·   0 photos"]
    dlg.search.setText("wee")
    assert texts()[0] == "New album “wee”" and texts()[1:] == ["Weekend   ·   0 photos"]
    dlg.search.setText("WEDDING")  # an album called that exists: no "new" entry
    assert texts() == ["Wedding   ·   2 photos"]
    dlg._enter()
    assert dlg.result_value == ("album", wedding)
    dlg2 = dialogs.AlbumPicker(window, window.db, 1)
    dlg2.search.setText("  Brand   new ")
    dlg2._enter()  # Enter takes the first entry: making it
    assert dlg2.result_value == ("new", "Brand new")


def test_pick_album_makes_the_album_when_a_new_name_was_typed(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    _library(window, tmp_path)

    def fake_exec(self):
        self.search.setText("Holiday")
        self._enter()
        return QDialog.Accepted

    monkeypatch.setattr(dialogs.AlbumPicker, "exec", fake_exec)
    album_id = dialogs.pick_album(window, window.db, 2)
    assert window.db.album(album_id).name == "Holiday"
    monkeypatch.setattr(dialogs.AlbumPicker, "exec", lambda self: QDialog.Rejected)
    assert dialogs.pick_album(window, window.db, 2) is None
    taken = []
    monkeypatch.setattr(dialogs.AlbumPicker, "exec", fake_exec)
    window.db.create_album = lambda name: (_ for _ in ()).throw(__import__("rulz.db", fromlist=["x"]).AlbumNameTaken(name))
    assert dialogs.pick_album(window, window.db, 2) == album_id  # made by someone else meanwhile: use theirs
    assert taken == []


def test_an_empty_picker_says_how_to_start(qapp, window):
    from rulz.ui import dialogs

    dlg = dialogs.AlbumPicker(window, window.db, 1)
    assert dlg.list.count() == 1 and "No albums yet" in dlg.list.item(0).text()
    assert not dlg.list.item(0).flags() & Qt.ItemIsEnabled
    dlg._enter()
    assert dlg.result_value is None


# ---- favourites ------------------------------------------------------------------------------------------------
def test_favourite_button_on_the_selection_bar(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    fav = window.photos.fav_btn
    _select(window, ids[:2])
    assert fav.text() == "Favourite"
    fav.click()
    assert window.db.favorite_ids() == set(ids[:2])
    tiles = {t.key: t for t in window.photos.grid.flat}
    assert tiles[ids[0]].fav and tiles[ids[1]].fav and not tiles[ids[2]].fav
    assert window.photos.grid.selected == set(ids[:2]) and fav.text() == "Remove favourite"
    _select(window, ids[:3])  # one more, not yet a favourite: Favourite makes all three
    assert fav.text() == "Favourite"
    fav.click()
    assert window.db.favorite_ids() == set(ids[:3])
    fav.click()  # all selected already are: they go off
    assert window.db.favorite_ids() == set()
    assert not any(t.fav for t in window.photos.grid.flat)


def test_favourite_in_the_right_click_menu(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import photos_page

    ids = _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    menu = _menu_into(monkeypatch, photos_page)
    grid = window.photos.grid
    tile = lambda i: next(t for t in grid.flat if t.key == i)
    window.photos._menu(tile(ids[0]), QPoint(0, 0))
    entries = menu.shown[-1]
    assert "Add to favourites" in entries and "Add to album…" in entries and "Copy to folder…" in entries
    menu.pick = "Add to favourites"
    window.photos._menu(tile(ids[0]), QPoint(0, 0))
    assert window.db.favorite_ids() == {ids[0]}
    menu.pick = None
    window.photos._menu(tile(ids[0]), QPoint(0, 0))
    assert "Remove from favourites" in menu.shown[-1] and "Add to favourites" not in menu.shown[-1]
    grid.selected = {ids[0], ids[1]}  # a selection of mixed photos offers to add
    window.photos._menu(tile(ids[1]), QPoint(0, 0))
    assert "Add to favourites" in menu.shown[-1]
    menu.pick = "Add to favourites"
    window.photos._menu(tile(ids[1]), QPoint(0, 0))
    assert window.db.favorite_ids() == {ids[0], ids[1]}


def test_favourite_tiles_wear_a_heart(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    window.db.set_favorite([ids[0]])
    window.data_changed()
    grid = window.photos.grid
    img = grid.viewport().grab().toImage()
    first, second = grid._rect_of(0), grid._rect_of(1)
    area = lambda r: [img.pixelColor(r.right() - 28 + dx, r.top() + 6 + dy).red() for dx in range(22) for dy in range(22)]
    assert area(first) != area(second) and max(area(second)) < 100  # only the favourite wears one
    chip = [img.pixelColor(first.right() - 28 + dx, first.top() + 6 + dy).red() for dx in range(22) for dy in range(22)]
    assert max(chip) > 100  # a light heart is drawn inside the dark chip


def test_search_favourites_in_the_photos_box(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    window.db.set_favorite([ids[1], ids[3]])
    window.show_search("favourites")
    assert [t.key for t in window.photos.grid.flat] == [ids[1], ids[3]]
    window.show_search("favorites, 2021")
    assert [t.key for t in window.photos.grid.flat] == [ids[1], ids[3]]
    window.db.set_favorite(ids[1:2], False)
    window.data_changed()
    assert [t.key for t in window.photos.grid.flat] == [ids[3]]


def test_search_an_album_in_the_photos_box_and_the_page_follows_changes(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    album = window.db.create_album("Grandma's 90th")
    window.db.add_to_album(album, ids[:2])
    window.show_search('album:"Grandma\'s 90th"')
    assert [t.key for t in window.photos.grid.flat] == ids[:2]
    window.db.add_to_album(album, ids[2:3])
    window.data_changed()
    assert [t.key for t in window.photos.grid.flat] == ids[:3]
    window.show_search("album:Nope")
    assert window.photos.grid.flat == [] and "Nope" in window.photos.grid.empty_text
    window.show_search("2030")
    assert window.photos.grid.empty_title == "No matching photos" and "dates" in window.photos.grid.empty_text


def test_the_search_box_offers_albums_and_favourites(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    window.db.create_album("Wedding")
    window.db.create_album("Mom's 90th")
    window.photos.refresh()
    offered = window.photos.names.stringList()
    assert "favourites" in offered and "album:Wedding" in offered and 'album:"Mom\'s 90th"' in offered
    assert "on this day" in offered


def test_the_viewer_heart_button_and_the_h_key(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    window.open_viewer(ids, 1)
    v = window.viewer
    assert v.ids == ids and not v.fav_btn.isChecked() and v.fav_btn.isEnabled()
    assert "Add to favourites" in v.fav_btn.toolTip()
    QTest.keyClick(v, Qt.Key_H)
    assert window.db.favorite_ids() == {ids[1]} and v.fav_btn.isChecked() and v.changed
    assert "Remove from favourites" in v.fav_btn.toolTip()
    v.step(1)  # another photo: its own state
    assert not v.fav_btn.isChecked()
    v.step(-1)
    assert v.fav_btn.isChecked()
    v.fav_btn.click()
    assert window.db.favorite_ids() == set() and not v.fav_btn.isChecked()
    v.fav_btn.click()
    assert window.db.favorite_ids() == {ids[1]}
    assert window.photos.dirty  # the pages catch up when the viewer closes
    v.close_viewer()
    assert next(t for t in window.photos.grid.flat if t.key == ids[1]).fav


def test_the_viewer_adds_to_an_album(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    album = window.db.create_album("Trip")
    monkeypatch.setattr(dialogs, "pick_album", lambda parent, db, count: album if count == 1 else None)
    window.open_viewer(ids, 2)
    window.viewer.album_btn.click()
    assert window.db.album_photo_ids(album) == {ids[2]}
    assert window.root.currentWidget() is window.viewer  # still looking at the photo
    assert "Added 1 photo to “Trip”." in window.side_status.text()


def test_the_viewer_buttons_are_off_for_a_photo_that_is_gone(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    window.open_viewer(ids, 0)
    window.db.delete_photos([ids[0]])
    window.viewer._load()
    assert not window.viewer.fav_btn.isEnabled() and not window.viewer.album_btn.isEnabled()
    QTest.keyClick(window.viewer, Qt.Key_H)  # nothing to favourite: no error
    assert window.db.favorite_ids() == set()


def test_h_is_not_taken_by_anything_else_in_the_viewer(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    window.open_viewer(ids, 0)
    v = window.viewer
    before = (v.faces_btn.isChecked(), v.info_btn.isChecked(), v.index)
    QTest.keyClick(v, Qt.Key_H)
    assert (v.faces_btn.isChecked(), v.info_btn.isChecked(), v.index) == before
    QTest.keyClick(v, Qt.Key_F)
    QTest.keyClick(v, Qt.Key_I)
    assert (v.faces_btn.isChecked(), v.info_btn.isChecked()) == (not before[0], not before[1])


def test_the_viewer_still_closes_with_escape(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    window.open_viewer(ids, 0)
    QTest.keyClick(window.viewer, Qt.Key_Escape)
    assert window.root.currentWidget() is not window.viewer


# ---- On this day ----------------------------------------------------------------------------------------------
TODAY = datetime(2026, 12, 14).date()


@pytest.fixture
def today(monkeypatch):
    from rulz import search

    monkeypatch.setattr(search, "current_date", lambda: TODAY)
    return TODAY


def _dated_library(window, tmp_path, when):
    """One real photo per (y, m, d); returns the ids in the order given."""
    from PIL import Image

    db = window.db
    folder = tmp_path / "pics"
    folder.mkdir(exist_ok=True)
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,?,0)", (str(folder),))
    ids = []
    for i, (y, m, d) in enumerate(when):
        path = folder / f"p{i}.jpg"
        Image.new("RGB", (32, 24), (i * 20, 20, 90)).save(path)
        ids.append(db.x("INSERT INTO photos(folder_id,path,size,mtime,fp,width,height,taken_at,faces_done) "
                        "VALUES(1,?,1,1,?,32,24,?,1)",
                        (str(path), str(i), datetime(y, m, d, 12).timestamp())).lastrowid)
    window.data_changed()
    return ids


def _otd_shown(qapp, window, expected=True):
    _wait(qapp, lambda: window.photos.otd_box.isVisibleTo(window.photos) == expected)


def test_on_this_day_row_shows_earlier_years_with_an_empty_search(qapp, window, tmp_path, today):
    ids = _dated_library(window, tmp_path, [(2024, 12, 14), (2023, 12, 14), (2023, 12, 14), (2026, 12, 14), (2024, 6, 1)])
    window.navigate(window.PHOTOS)
    _otd_shown(qapp, window)
    row = window.photos.otd
    assert row.ids == [ids[0], ids[2], ids[1]]  # latest year first, newest first inside a year
    assert row.count.text() == "3 photos"
    labels = [lb.text() for lb in row.findChildren(type(row.count)) if "ago" in lb.text()]
    assert [t.split(" ")[:3] for t in labels] == [["2", "years", "ago"], ["3", "years", "ago"]]


def test_on_this_day_row_is_not_there_without_matches_or_while_searching(qapp, window, tmp_path, today):
    _dated_library(window, tmp_path, [(2024, 6, 1), (2026, 12, 14)])
    window.navigate(window.PHOTOS)
    qapp.processEvents()
    time.sleep(0.2)
    qapp.processEvents()
    assert not window.photos.otd_box.isVisibleTo(window.photos)
    window.db.x("UPDATE photos SET taken_at=? WHERE id=1", (datetime(2020, 12, 14, 9).timestamp(),))
    window.data_changed()
    _otd_shown(qapp, window)
    window.show_search("2020")  # any search hides it
    assert not window.photos.otd_box.isVisibleTo(window.photos)
    window.show_search("")
    _otd_shown(qapp, window)


def test_on_this_day_close_hides_it_until_tomorrow(qapp, window, tmp_path, today, monkeypatch):
    from rulz import search

    _dated_library(window, tmp_path, [(2024, 12, 14)])
    window.navigate(window.PHOTOS)
    _otd_shown(qapp, window)
    window.photos.otd.close_btn.click()
    assert not window.photos.otd_box.isVisibleTo(window.photos)
    assert window.db.get_setting("otd_hidden_on") == "2026-12-14"
    window.data_changed()  # a refresh does not bring it back
    window.photos.refresh()
    qapp.processEvents()
    assert not window.photos.otd_box.isVisibleTo(window.photos)
    window.photos._otd_closed = None  # as after a restart: remembered in the library
    window.photos.refresh()
    assert not window.photos.otd_box.isVisibleTo(window.photos)
    monkeypatch.setattr(search, "current_date", lambda: datetime(2026, 12, 15).date())
    window.db.x("UPDATE photos SET taken_at=? WHERE id=1", (datetime(2024, 12, 15, 9).timestamp(),))
    window.data_changed()
    window.photos.refresh()
    _otd_shown(qapp, window)


def test_on_this_day_see_all_and_photo_click(qapp, window, tmp_path, today):
    ids = _dated_library(window, tmp_path, [(2024, 12, 14), (2023, 12, 14)])
    window.navigate(window.PHOTOS)
    _otd_shown(qapp, window)
    window.photos.otd.opened.emit(list(window.photos.otd.ids), 1)
    assert window.root.currentWidget() is window.viewer and window.viewer.ids == ids and window.viewer.index == 1
    window.viewer.close_viewer()
    window.photos.otd.see_btn.click()
    assert window.photos.search.text() == "on this day"
    assert [t.key for t in window.photos.grid.flat] == ids
    assert not window.photos.otd_box.isVisibleTo(window.photos)


def test_on_this_day_is_read_off_the_ui_thread(qapp, window, tmp_path, today, monkeypatch):
    import threading

    from rulz.db import Database

    started, release = threading.Event(), threading.Event()
    real = Database.on_this_day
    threads = []

    def gated(self, day):
        threads.append(threading.current_thread())
        started.set()
        assert release.wait(20)
        return real(self, day)

    monkeypatch.setattr(Database, "on_this_day", gated)
    ids = _dated_library(window, tmp_path, [(2024, 12, 14), (2022, 6, 1)])
    window.navigate(window.PHOTOS)  # returns while the query is held
    _wait(qapp, started.is_set)
    assert threads[0] is not threading.main_thread()
    assert len(window.photos.grid.flat) == 2  # the grid is up while the row waits
    assert not window.photos.otd_box.isVisibleTo(window.photos)
    window.photos.search.setText("")  # the page still answers
    release.set()
    _otd_shown(qapp, window)


def test_a_search_typed_while_on_this_day_is_read_never_shows_the_row(qapp, window, tmp_path, today, monkeypatch):
    import threading

    from rulz.db import Database

    started, release = threading.Event(), threading.Event()
    real = Database.on_this_day

    def gated(self, day):
        started.set()
        assert release.wait(20)
        return real(self, day)

    monkeypatch.setattr(Database, "on_this_day", gated)
    _dated_library(window, tmp_path, [(2024, 12, 14)])
    window.navigate(window.PHOTOS)
    _wait(qapp, started.is_set)
    window.show_search("2024")  # the user searched before the answer came
    release.set()
    for _ in range(40):
        qapp.processEvents()
        time.sleep(0.01)
    assert not window.photos.otd_box.isVisibleTo(window.photos)


# ---- the person page: Often with and Timeline --------------------------------------------------------------------
def _people_world(window, tmp_path):
    ids = _dated_library(window, tmp_path, [(2019, 6, 1), (2019, 7, 1), (2021, 1, 5), (2021, 2, 5), (2022, 3, 3)])
    db = window.db
    mom = db.x("INSERT INTO people(name, created_at) VALUES('Mom', 0)").lastrowid
    dad = db.x("INSERT INTO people(name, created_at) VALUES('Dad', 0)").lastrowid
    stranger = db.x("INSERT INTO people(created_at) VALUES(0)").lastrowid
    faces = {}
    for i, photo in enumerate(ids):
        faces[(photo, mom)] = db.x("INSERT INTO faces(photo_id, person_id, x, y, w, h, attrs_done, body_done, score) "
                                   "VALUES(?,?,.1,.1,.3,.3,1,1,.9)", (photo, mom)).lastrowid
    for photo in ids[:3]:
        faces[(photo, dad)] = db.x("INSERT INTO faces(photo_id, person_id, x, y, w, h, attrs_done, body_done, score) "
                                   "VALUES(?,?,.5,.5,.3,.3,1,1,.9)", (photo, dad)).lastrowid
    db.x("INSERT INTO faces(photo_id, person_id, x, y, w, h, attrs_done, body_done, score) VALUES(?,?,.6,.1,.2,.2,1,1,.9)",
         (ids[0], stranger))
    db.set_cover(mom, faces[(ids[0], mom)])
    db.set_cover(dad, faces[(ids[0], dad)])
    window.data_changed()
    return ids, mom, dad, stranger


def test_often_with_strip_shows_named_companions_and_searches_both(qapp, window, tmp_path):
    ids, mom, dad, stranger = _people_world(window, tmp_path)
    window.open_person(mom)
    page = window.people.detail
    _wait(qapp, lambda: page.often.isVisibleTo(page))
    assert [c.name for c in page.often.cards] == ["Dad"]
    assert any(lb.text() == "3 photos" for lb in page.often.cards[0].findChildren(QLabel))
    page.often.chosen.emit("Dad")
    assert window.photos.search.text() == "Mom, Dad"
    assert window.pages.currentWidget() is window.photos
    assert [t.key for t in window.photos.grid.flat] == ids[:3][::-1]


def test_often_with_is_hidden_for_unnamed_people_and_when_alone(qapp, window, tmp_path):
    ids, mom, dad, stranger = _people_world(window, tmp_path)
    window.open_person(stranger)
    qapp.processEvents()
    assert not window.people.detail.often.isVisibleTo(window.people.detail)
    window.db.x("DELETE FROM faces WHERE person_id=?", (dad,))
    window.data_changed()
    window.open_person(mom)
    for _ in range(30):
        qapp.processEvents()
        time.sleep(0.01)
    assert not window.people.detail.often.isVisibleTo(window.people.detail)


def test_often_with_is_read_off_the_ui_thread(qapp, window, tmp_path, monkeypatch):
    import threading

    from rulz.db import Database

    started, release = threading.Event(), threading.Event()
    real = Database.companions
    seen = []

    def gated(self, person_id, limit=12):
        seen.append(threading.current_thread())
        started.set()
        assert release.wait(20)
        return real(self, person_id, limit)

    monkeypatch.setattr(Database, "companions", gated)
    ids, mom, dad, stranger = _people_world(window, tmp_path)
    window.open_person(mom)  # returns while the strip's query is held
    _wait(qapp, started.is_set)
    page = window.people.detail
    assert seen[0] is not threading.main_thread() and not page.often.isVisibleTo(page)
    release.set()
    _wait(qapp, lambda: page.often.isVisibleTo(page))


def test_often_with_ignores_an_answer_for_a_person_you_left(qapp, window, tmp_path, monkeypatch):
    import threading

    from rulz.db import Database

    started, release = threading.Event(), threading.Event()
    real = Database.companions

    def gated(self, person_id, limit=12):
        if person_id == mom:
            started.set()
            assert release.wait(20)
        return real(self, person_id, limit)

    ids, mom, dad, stranger = _people_world(window, tmp_path)
    monkeypatch.setattr(Database, "companions", gated)
    window.open_person(mom)
    _wait(qapp, started.is_set)
    window.people.back()
    window.open_person(dad)
    release.set()
    page = window.people.detail
    _wait(qapp, lambda: page.often.isVisibleTo(page))
    assert [c.name for c in page.often.cards] == ["Mom"]  # Dad's strip, not Mom's late answer


def test_timeline_tab_groups_a_persons_photos_by_year(qapp, window, tmp_path):
    ids, mom, dad, stranger = _people_world(window, tmp_path)
    window.people.open_person(mom, tab=3)
    page = window.people.detail
    assert page.tabs.current() == page.TAB_TIMELINE
    assert [(s.title, s.subtitle) for s in page.timeline.sections] == [("2022", "1 photo"), ("2021", "2 photos"),
                                                                          ("2019", "2 photos")]
    assert [t.key for t in page.timeline.flat] == ids[::-1]
    window.people.open_person(dad, tab=3)
    assert [(s.title, s.subtitle) for s in page.timeline.sections] == [("2021", "1 photo"), ("2019", "2 photos")]


def test_a_timeline_photo_opens_the_viewer_with_their_face_marked(qapp, window, tmp_path):
    ids, mom, dad, stranger = _people_world(window, tmp_path)
    window.people.open_person(mom, tab=3)
    page = window.people.detail
    page.timeline.activated.emit(page.timeline.flat[1])
    v = window.viewer
    assert window.root.currentWidget() is v and v.ids == ids[::-1] and v.index == 1
    assert v._hl_person == mom
    v.close_viewer()
    window.open_viewer(ids, 0)  # opened any other way: nobody is marked
    assert window.viewer._hl_person is None


# ---- review fixes: On this day reload and midnight -------------------------------------------------------------------
def test_on_this_day_reads_again_after_a_cancelled_or_failed_query(qapp, window, tmp_path, today, monkeypatch):
    import threading

    from rulz.db import Database

    _dated_library(window, tmp_path, [(2024, 12, 14)])
    window.navigate(window.PHOTOS)
    _otd_shown(qapp, window)
    page = window.photos
    # cancelled: a search typed (and cleared) while the read was running, no data change in between
    started, release = threading.Event(), threading.Event()
    real = Database.on_this_day

    def gated(self, day):
        started.set()
        assert release.wait(20)
        return real(self, day)

    page._otd_key = None
    page._otd_groups = []
    page.otd_box.hide()
    monkeypatch.setattr(Database, "on_this_day", gated)
    page._update_on_this_day(True)
    _wait(qapp, started.is_set)
    page._update_on_this_day(False)  # typed: cancelled
    release.set()
    assert page._otd_key is None
    page._update_on_this_day(True)  # cleared again: reads again and shows
    _otd_shown(qapp, window)
    # failed: the pool thread raises (a busy library)
    monkeypatch.setattr(Database, "on_this_day", lambda self, day: (_ for _ in ()).throw(RuntimeError("busy")))
    page._otd_key = None
    page._update_on_this_day(True)
    _wait(qapp, lambda: page._otd_key is None)
    monkeypatch.setattr(Database, "on_this_day", real)
    page._update_on_this_day(True)
    assert page._otd_key is not None


def test_on_this_day_follows_midnight(qapp, window, tmp_path, monkeypatch):
    from rulz import search

    ids = _dated_library(window, tmp_path, [(2024, 12, 14), (2023, 12, 15)])
    monkeypatch.setattr(search, "current_date", lambda: datetime(2026, 12, 14).date())
    window.navigate(window.PHOTOS)
    _otd_shown(qapp, window)
    assert window.photos.otd.ids == [ids[0]] and window.photos._midnight.isActive()
    window.photos.otd.close_btn.click()  # dismissed for the 14th
    assert not window.photos.otd_box.isVisibleTo(window.photos)
    monkeypatch.setattr(search, "current_date", lambda: datetime(2026, 12, 15).date())
    window.photos._midnight.stop()
    window.photos._new_day()  # the timer's slot, just after midnight: no waiting
    _otd_shown(qapp, window)
    assert window.photos.otd.ids == [ids[1]]  # yesterday's dismissal and photos are gone
    assert window.photos._midnight.isActive()  # re-armed for the next night


# ---- Send to Image Preparer ---------------------------------------------------------------------------------
def test_send_to_image_preparer_button_sits_after_copy_to_folder_and_needs_the_launcher(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    _select(window, ids[:2])
    bar = window.photos.sel_bar
    texts = [b.text() for b in bar.findChildren(QPushButton)]
    assert texts.index("Send to Image Preparer") == texts.index("Copy to folder\u2026") + 1
    assert "Add to album\u2026" in texts and "Favourite" in texts  # the others are all still there
    send = _button(bar, "Send to Image Preparer")
    assert send.isHidden()  # RULZ_SEND_DIR is blank in the tests: no launcher, no button
    assert not send.property("primary")  # a secondary button, never the primary one
