"""Audit fixes in the pages and dialogs: merge names, the AI card and its dialogs, search completion, selections that
stayed too long, stale buttons and menus, thumbnails that changed while they were read."""
import time

import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu

from rulz.ai import settings as ai_settings
from rulz.ui import dialogs


def _wait(qapp, cond, timeout=10):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def no_slot_errors(monkeypatch):
    """An exception in a Qt slot only prints a traceback; make it fail the test instead."""
    import sys

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda t, e, tb: errors.append(e))
    yield
    assert not errors, errors


@pytest.fixture
def window(qapp, data_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    monkeypatch.setenv("RULZ_CAPTIONER_DIR", str(tmp_path / "no-captioner"))
    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    win.close()
    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()


def _library(window, tmp_path, n=8, videos=0):
    """Photos 1..n a day apart (the last ``videos`` of them videos), Mom on 1, 3, 5..., Dad on 1, 4, 7..."""
    db = window.db
    folder = tmp_path / "pics"
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,?,0)", (str(folder),))
    db.conn.executemany(
        "INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done,kind) "
        "VALUES(?,1,?,1,1,?,100,100,?,1,?)",
        [(i, str(folder / f"p{i}.jpg"), str(i), 1.6e9 + i * 86400, int(i > n - videos)) for i in range(1, n + 1)])
    db.x("INSERT INTO people(id,name,created_at) VALUES(1,'Mom',0),(2,'Dad',0)")
    for pid, step in ((1, 2), (2, 3)):
        for i in range(1, n + 1, step):
            db.x("INSERT INTO faces(photo_id,person_id,attrs_done,body_done,score) VALUES(?,?,1,1,0.9)", (i, pid))
    db.conn.commit()
    window.data_changed()


def _select(grid, keys):
    grid.selected = set(keys)
    grid.selectionChanged.emit()


# ---- merging, pickers -----------------------------------------------------------------------------------
@pytest.mark.parametrize("name, other, kept", [("Ann", "Bob", "Bob"), ("Ann", None, "Ann"), (None, "Bob", "Bob")])
def test_merge_with_names_the_person_that_is_kept(db, monkeypatch, name, other, kept):
    a, b = db.create_person(name), db.create_person(other)
    asked = []
    monkeypatch.setattr(dialogs, "pick_person", lambda *_, **k: b)
    monkeypatch.setattr(dialogs, "confirm", lambda parent, title, text, **k: asked.append(text) or True)
    left = dialogs.merge_into(None, db, a)
    assert db.person(left).name == kept and db.one("SELECT COUNT(*) FROM people")[0] == 1
    assert f"one person named “{kept}”" in asked[0]


def test_enter_with_nothing_to_choose_keeps_the_pickers_open(qapp, db):
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,'pics',0)")
    db.x("INSERT INTO photos(id,folder_id,path) VALUES(1,1,'a.jpg')")
    db.x("INSERT INTO faces(photo_id,person_id) VALUES(1,?)", (db.create_person("Ann"),))
    people = dialogs.PersonPicker(None, db, allow_new=False)
    albums = dialogs.AlbumPicker(None, db, 1)
    for dlg, text in ((people, "zz"), (albums, "")):
        dlg.show()
        QTest.keyClicks(dlg.search, text)
        QTest.keyClick(dlg.search, Qt.Key_Return)
        assert dlg.isVisible()
    people.search.clear()
    QTest.keyClicks(people.search, "ann")
    QTest.keyClick(people.search, Qt.Key_Return)
    assert people.result() == dialogs.QDialog.Accepted and people.result_value[0] == "person"
    albums.reject()


# ---- the AI card ------------------------------------------------------------------------------------------
def _own_card(window, urls="", model=""):
    s = ai_settings.load()
    s.update(mode="own", urls=urls or s["urls"], model=model)
    ai_settings.save(s)
    window.navigate(window.LIBRARY)
    card = window.library.ai_card
    card.load()
    return card


def test_ai_card_saves_as_you_type(qapp, window):
    card = _own_card(window)
    for box, text in ((card.urls, "http://127.0.0.1:1234/v1"), (card.model.lineEdit(), "my-model"), (card.key, "k1")):
        box.selectAll()
        QTest.keyClicks(box, text)
    _wait(qapp, lambda: ai_settings.load()["api_key"] == "k1", 5)  # by itself: no flush() here
    s = ai_settings.load()
    assert (s["urls"], s["model"]) == ("http://127.0.0.1:1234/v1", "my-model")
    assert card.test_btn.isEnabled() and card.status.text().startswith("Ready")


def test_ai_card_keeps_an_edit_that_could_not_be_saved(qapp, window, monkeypatch):
    card = _own_card(window, model="old")
    tests = []
    monkeypatch.setattr(window, "run_ai", lambda job: tests.append(job) or True)

    def full(s):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(ai_settings, "save", full)
        card.model.setEditText("new")
        card.flush()
        card.refresh()  # the page is shown again
        assert card.model.currentText() == "new" and "No space left" in card.status.text()
        card._test()
        assert not tests  # it would have asked the old model
    card.refresh()
    assert ai_settings.load()["model"] == "new" and "No space left" not in card.status.text()


def test_load_models_says_why_it_failed_before_a_model_is_chosen(qapp, window):
    card = _own_card(window)
    assert "Choose a model" in card.status.text()
    card._models_loaded(None, "Nothing answered there.")
    assert card.status.text() == "Nothing answered there." and not card.test_btn.isEnabled()
    card._edited()
    card.flush()
    assert "Choose a model" in card.status.text()


def test_no_remote_warning_while_the_settings_have_a_problem(qapp, window):
    card = _own_card(window, "http://192.168.7.7:1234/v1")
    assert "Choose a model" in card.status.text() and not card.remote_warn.isVisibleTo(card)
    card.model.setEditText("m")
    card.flush()
    assert card.remote_warn.isVisibleTo(card)


# ---- the Look for / Tag dialog ----------------------------------------------------------------------------
def test_look_for_enter_right_after_typing_uses_the_new_text(qapp, window, tmp_path):
    from rulz.ui.ai_panel import AIJobDialog

    _library(window, tmp_path, 3)
    sid = window.db.ai_search_id("red hat", create=True)
    window.db.ai_save_answers(sid, [(i, str(i), True, "m") for i in (1, 2, 3)])
    dlg = AIJobDialog(window, window, "look", query="red hat")
    dlg.show()
    assert dlg.nothing_to_do
    dlg.text.selectAll()
    QTest.keyClicks(dlg.text, "blue hat")
    QTest.keyClick(dlg.text, Qt.Key_Return)
    assert dlg.result() == 1 and dlg.queries() == ["blue hat"] and not dlg.nothing_to_do

    dlg = AIJobDialog(window, window, "look")  # from an empty box
    dlg.show()
    QTest.keyClicks(dlg.text, "blue hat")
    QTest.keyClick(dlg.text, Qt.Key_Return)
    assert dlg.result() == 1

    dlg = AIJobDialog(window, window, "look", query="red hat")  # to an empty box
    dlg.show()
    dlg.text.clear()
    QTest.keyClick(dlg.text, Qt.Key_Return)
    assert dlg.result() == 0 and dlg.isVisible()
    dlg.reject()


def test_ai_dialog_counts_pictures_not_videos(qapp, window, tmp_path):
    from rulz.ui.ai_panel import AIJobDialog

    _library(window, tmp_path, 10, videos=4)  # 7, 8, 9 and 10 are videos

    def options(**kw):
        dlg = AIJobDialog(window, window, "tag", **kw)
        return dlg, [rb.text() for rb, _ in dlg.scopes]

    shown = [4, 5, 6, 7, 8, 9, 10]
    dlg, texts = options(shown=shown)
    assert texts == ["Photos shown (3)", "All photos (6)"]
    assert dlg.job().photo_ids == shown  # as given: the Photos page recognises them
    assert options(selected=[6, 7], shown=list(range(1, 11)))[1] == ["Selected photos (1)", "All photos (6)"]
    assert options(shown=[])[1] == ["All photos (6)"]
    dlg, texts = options(shown=[7, 8])  # only videos: not all photos instead
    assert texts == ["Photos shown (0)", "All photos (6)"]
    assert dlg.job().photo_ids == [7, 8] and not dlg.ok.isEnabled()


# ---- the Photos search --------------------------------------------------------------------------------------
@pytest.mark.parametrize("typed, wanted", [("rom", 'album:"Rome, May"'), ("Mom, rom", 'Mom, album:"Rome, May"')])
def test_completing_a_name_with_a_comma(qapp, window, tmp_path, typed, wanted):
    _library(window, tmp_path)
    window.db.add_to_album(window.db.create_album("Rome, May"), [1, 2])
    window.data_changed()
    window.navigate(window.PHOTOS)
    box = window.photos.search
    popup = box.completer().popup()
    window.activateWindow()
    box.setFocus()
    _wait(qapp, box.hasFocus)
    for how in ("mouse", "keyboard"):
        box.clear()
        QTest.keyClicks(box, typed)
        _wait(qapp, popup.isVisible)
        if how == "mouse":
            at = popup.visualRect(box.completer().completionModel().index(0, 0)).center()
            QTest.mouseClick(popup.viewport(), Qt.LeftButton, Qt.NoModifier, at)
        else:
            QTest.keyClick(popup, Qt.Key_Down)
            QTest.keyClick(popup, Qt.Key_Return)
        assert box.text() == wanted, how
    window.photos.refresh()
    assert {t.key for t in window.photos.grid.flat} == ({1} if "Mom" in typed else {1, 2})


@pytest.mark.parametrize("name", ['The "big" trip', '"Best"', "“Best”", "The “big” trip", "Wedding", "Grandma's 90th"])
def test_suggested_album_term_finds_the_album(db, name):
    from rulz.search import search
    from rulz.ui.photos_page import _album_term

    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,'pics',0)")
    db.x("INSERT INTO photos(id,folder_id,path) VALUES(1,1,'a.jpg'),(2,1,'b.jpg')")
    db.add_to_album(db.create_album(name), [1])
    assert search(db, _album_term(name)).photo_ids == {1}


# ---- buttons and menus that went stale ------------------------------------------------------------------------
def test_photos_favourite_button_follows_undo_and_the_viewer(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    page = window.photos
    _select(page.grid, {3})
    page.fav_btn.click()
    assert page.fav_btn.text() == "Remove favourite"
    window.undo()
    page.refresh()
    assert page.grid.selected == {3} and page.fav_btn.text() == "Favourite"
    window.toggle_favorites([3], quiet=True)  # as the viewer's H does
    page.refresh()
    assert page.fav_btn.text() == "Remove favourite"


def test_people_hide_button_follows_the_context_menu(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.navigate(window.PEOPLE)
    page = window.people.overview
    page.show_hidden.setChecked(True)
    _select(page.grid, {1})
    page._set_hidden_one(window.db.person(1))
    page.refresh()
    assert page.grid.selected == {1} and page.hide_btn.text() == "Unhide"
    page.hide_btn.click()
    assert not window.db.person(1).hidden


@pytest.mark.parametrize("where", ["photos", "album"])
def test_menu_open_after_the_photo_left_the_grid(qapp, window, tmp_path, monkeypatch, where):
    from rulz.ui import albums_page, photos_page

    _library(window, tmp_path)
    album = window.db.create_album("Trip")
    window.db.add_to_album(album, [1, 2, 3])
    window.data_changed()
    if where == "photos":
        window.navigate(window.PHOTOS)
        page = window.photos
    else:
        window.navigate(window.ALBUMS)
        window.albums.open_album(album)
        page = window.albums.detail
    tile = page.grid.flat[0]
    opened = []
    monkeypatch.setattr(window, "open_viewer", lambda ids, i, **k: opened.append(ids[i]))

    class Menu(QMenu):
        remove = False

        def exec(self, pos):
            if self.remove:  # a scan finds the file gone while the menu is open
                window.db.delete_photos([tile.key])
                window.data_changed()
                page.refresh()
            next(a for a in self.actions() if a.text() == "Open").trigger()

    monkeypatch.setattr(photos_page if where == "photos" else albums_page, "QMenu", Menu)
    page._menu(tile, QPoint(0, 0))
    assert opened == [tile.key]
    Menu.remove = True
    page._menu(tile, QPoint(0, 0))
    assert opened == [tile.key] and tile.key not in page.grid.index_of


# ---- selections that stayed too long ------------------------------------------------------------------------------
def test_another_album_opens_without_a_selection(qapp, window, tmp_path):
    _library(window, tmp_path)
    db = window.db
    a, b = db.create_album("A"), db.create_album("B")
    db.add_to_album(a, [1, 2, 3])
    db.add_to_album(b, [2, 3, 4])
    window.data_changed()
    window.navigate(window.ALBUMS)
    page = window.albums.detail
    window.albums.open_album(a)
    _select(page.grid, {1, 2})
    window.data_changed()
    page.refresh()
    assert page.grid.selected == {1, 2}  # a refresh during a scan keeps it
    window.albums.back()
    window.albums.open_album(b)
    assert not page.grid.selected and not page.sel_bar.isVisible()


def test_another_persons_suggestions_open_without_a_selection(qapp, window, tmp_path, monkeypatch):
    from rulz import clustering

    _library(window, tmp_path)
    window.db.x("INSERT INTO faces(id,photo_id,attrs_done,body_done,score) VALUES(902,2,1,1,0.9)")
    window.data_changed()
    monkeypatch.setattr(clustering, "suggestions", lambda db, person: [(902, 0.5)])
    window.navigate(window.PEOPLE)
    people, detail = window.people, window.people.detail
    people.open_person(1, detail.TAB_SUGGEST)
    _wait(qapp, lambda: detail.suggest.flat)  # (they are worked out on a pool thread)
    _select(detail.suggest, {902})
    window.data_changed()
    people.refresh()
    _wait(qapp, lambda: detail._sug_asked is None)
    assert detail.suggest.selected == {902}  # a refresh keeps it
    people.back()
    people.open_person(2, detail.TAB_SUGGEST)
    _wait(qapp, lambda: detail._sug_asked is None)
    assert [t.key for t in detail.suggest.flat] == [902]
    assert not detail.suggest.selected and not detail.sug_bar.isVisible()


# ---- the grid and its thumbnails --------------------------------------------------------------------------------------
def test_a_refresh_between_press_and_release_opens_no_other_photo(qapp):
    from rulz.ui.tilegrid import Section, Tile, TileGrid

    grid = TileGrid()
    grid.resize(700, 400)
    grid.show()
    opened = []
    grid.activated.connect(lambda t: opened.append(t.key))

    def fill(keys):
        grid.set_sections([Section(None, [Tile(key=k, image="") for k in keys])])

    fill([1, 2])
    at = grid._rect_of(0).center()
    for keys, expected in (([1, 2], [1]), ([9, 1, 2], [1]), ([], [1])):
        fill([1, 2])
        QTest.mousePress(grid.viewport(), Qt.LeftButton, Qt.NoModifier, at)
        fill(keys)
        QTest.mouseRelease(grid.viewport(), Qt.LeftButton, Qt.NoModifier, at)
        assert opened == expected, keys
    grid.close()


def _picture(path, colour, w=50, h=50):
    im = QImage(w, h, QImage.Format_RGB32)
    im.fill(colour)
    assert im.save(path)


def test_thumbnail_rewritten_while_it_was_read_is_read_again(qapp, tmp_path):
    from rulz.ui.thumbs import ThumbLoader

    loader, path = ThumbLoader(), str(tmp_path / "t.png")
    _picture(path, Qt.red)
    loader.get(path)
    assert loader.pool.waitForDone(10000)  # read; the result is still on its way to this thread
    _picture(path, Qt.blue)
    loader.invalidate(path)
    _wait(qapp, lambda: path not in loader.pending)
    assert loader.get(path) is None and path not in loader.failed  # not the old picture: asked for again
    _wait(qapp, lambda: path in loader.cache)
    assert loader.get(path).toImage().pixelColor(5, 5).blue() == 255


def test_on_this_day_shares_full_size_thumbnails(qapp, data_dir, monkeypatch):
    from pathlib import Path

    from rulz import config
    from rulz.ui.onthisday import Thumb
    from rulz.ui.thumbs import ThumbLoader

    loader = ThumbLoader()
    monkeypatch.setattr(ThumbLoader, "_instance", loader)
    path = config.thumb_file(7)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _picture(path, Qt.red, 480, 360)
    thumb = Thumb(7, "")
    thumb.grab()
    _wait(qapp, lambda: path in loader.cache)
    assert loader.get(path).width() == 480


@pytest.mark.parametrize("tab", ["TAB_PHOTOS", "TAB_TIMELINE"])
def test_a_persons_photos_follow_undo_and_a_refresh(qapp, window, tmp_path, monkeypatch, tab):
    _library(window, tmp_path)
    p = window.db.people(True)[0]
    window.open_person(p.id)
    page = window.people.detail
    page.tabs.set_current(getattr(page, tab))
    page._tab_changed(getattr(page, tab))
    grid = page.stack.currentWidget()
    tile = grid.flat[0]
    _select(grid, {tile.key})
    page.fav_btn.click()
    page.refresh()
    assert page.fav_btn.text() == "Remove favourite"
    window.undo()
    page.refresh()
    assert grid.selected == {tile.key} and page.fav_btn.text() == "Favourite"
    opened = []
    monkeypatch.setattr(window, "open_viewer", lambda ids, i, **k: opened.append(ids[i]))
    opener = page._open_photo if tab == "TAB_PHOTOS" else page._open_timeline
    opener(tile)
    grid.set_sections([])  # gone while its menu was open
    opener(tile)
    assert opened == [tile.key]
