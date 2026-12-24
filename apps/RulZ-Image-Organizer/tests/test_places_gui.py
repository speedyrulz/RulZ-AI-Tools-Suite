"""The Places page in the window (offscreen): the overview, one place, the viewer's place line, the search box."""
import threading
import time
from datetime import datetime

import pytest
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QMenu, QPushButton

from rulz import places

PARIS_FR, PARIS_TX = (48.8584, 2.2945), (33.6609, -95.5555)
VERSAILLES, FAR, GRAND_CANYON = (48.8049, 2.1204), (30, -40), (36.1069, -112.1129)
SARAJEVO, FLORENCE, NICE = (43.8563, 18.4131), (43.7792, 11.2463), (43.7031, 7.2661)


def _wait(qapp, cond, timeout=15):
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

    places.reset()
    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    win.scanner.thread = None
    win.close()
    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()
    places.reset()


def _library(window, tmp_path, spots, meta_done=1):
    """One real file per spot ((lat, lon) or None), a day apart; returns the photo ids, newest first."""
    from PIL import Image

    db = window.db
    folder = tmp_path / "pics"
    folder.mkdir(exist_ok=True)
    db.x("INSERT OR IGNORE INTO folders(id,path,added_at) VALUES(1,?,0)", (str(folder),))
    for i, spot in enumerate(spots):
        path = folder / f"p{i}.jpg"
        Image.new("RGB", (32, 24), (i * 30 % 255, 20, 90)).save(path)
        lat, lon = spot if spot else (None, None)
        db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done,lat,lon,meta_done) "
             "VALUES(?,1,?,1,1,?,32,24,?,1,?,?,?)",
             (i + 1, str(path), str(i), datetime(2021, 5, 1 + i, 12).timestamp(), lat, lon, meta_done))
    window.data_changed()
    return [r[0] for r in db.q("SELECT id FROM photos ORDER BY taken_at DESC, id DESC")]


def _show_places(window, qapp, ready=lambda g: bool(g.flat)):
    window.navigate(window.PLACES)
    grid = window.places.overview.grid
    _wait(qapp, lambda: ready(grid))
    return grid


class _Menu(QMenu):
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


# ---- the sidebar ------------------------------------------------------------------------------------------------------
def test_places_sit_between_albums_and_library(qapp, window):
    assert [b.text().strip() for b in window.nav_buttons] == ["Photos", "People", "Albums", "Places", "Library"]
    assert (window.PHOTOS, window.PEOPLE, window.ALBUMS, window.PLACES, window.LIBRARY, window.DUPLICATES) \
        == (0, 1, 2, 3, 4, 5)
    assert window.all_pages == (window.photos, window.people, window.albums, window.places, window.library,
                                window.duplicates)
    assert [window.pages.widget(i) for i in range(6)] == list(window.all_pages)
    assert all(not b.icon().isNull() for b in window.nav_buttons)
    window.nav_buttons[window.PLACES].click()
    assert window.pages.currentWidget() is window.places and window.nav_buttons[3].isChecked()


def test_ctrl_4_is_places_and_ctrl_5_is_library(qapp, window):
    keys = {s.key().toString(): s for s in window.findChildren(QShortcut)}
    keys["Ctrl+4"].activated.emit()
    assert window.pages.currentWidget() is window.places
    keys["Ctrl+5"].activated.emit()
    assert window.pages.currentWidget() is window.library
    keys["Ctrl+3"].activated.emit()
    assert window.pages.currentWidget() is window.albums


def test_duplicates_is_still_opened_from_library_and_belongs_to_its_button(qapp, window):
    window.navigate(window.DUPLICATES)
    assert window.pages.currentWidget() is window.duplicates
    assert window.nav_buttons[window.LIBRARY].isChecked() and not window.nav_buttons[window.PLACES].isChecked()
    window.duplicates.back_btn.click()
    assert window.pages.currentWidget() is window.library


# ---- the overview -----------------------------------------------------------------------------------------------------
def test_the_overview_shows_countries_and_towns(qapp, window, tmp_path):
    _library(window, tmp_path, [PARIS_FR, VERSAILLES, PARIS_FR, PARIS_TX, GRAND_CANYON, FAR, None, SARAJEVO])
    grid = _show_places(window, qapp)
    page = window.places.overview
    assert [s.title for s in grid.sections] == ["Bosnia and Herzegovina", "France", "United States", "Far from any town"]
    fr = next(s for s in grid.sections if s.title == "France")
    assert [(t.caption, t.subcaption) for t in fr.tiles] == [("Paris", "2 photos"), ("Versailles", "1 photo")]
    assert fr.subtitle == "3 photos"
    us = next(s for s in grid.sections if s.title == "United States")
    assert [t.caption for t in us.tiles] == ["Paris", "Away from towns"]   # away from towns is last in its country
    assert grid.sections[-1].tiles[0].caption == "Far from any town"
    # the cover is the newest photo of the town
    paris = fr.tiles[0]
    assert paris.key == places.place_at(*PARIS_FR) and paris.fallback.endswith("p2.jpg")
    assert page.count.text() == "6 places"
    assert "1 photo without a location" in page.status.text() and page.status.isVisibleTo(page)


def test_the_credit_line_is_on_the_page(qapp, window, tmp_path):
    from PySide6.QtWidgets import QLabel

    _library(window, tmp_path, [PARIS_FR])
    _show_places(window, qapp)
    assert places.CREDIT in [lb.text() for lb in window.places.overview.findChildren(QLabel)]


def test_a_town_name_that_repeats_in_a_country_gets_its_state(qapp, window, tmp_path):
    _library(window, tmp_path, [(39.78, -89.65), (42.1, -72.59), PARIS_TX])
    grid = _show_places(window, qapp)
    us = next(s for s in grid.sections if s.title == "United States")
    assert sorted(t.caption for t in us.tiles) == ["Paris", "Springfield, Illinois", "Springfield, Massachusetts"]


def test_the_page_reads_on_a_pool_thread_and_keeps_what_it_shows(qapp, window, tmp_path, monkeypatch):
    _library(window, tmp_path, [PARIS_FR])
    grid = _show_places(window, qapp)
    gate, calls = threading.Event(), []
    real = places.overview

    def slow(db, stop=None):
        calls.append(1)
        gate.wait(10)
        return real(db, stop)

    monkeypatch.setattr(places, "overview", slow)
    window.data_changed()
    assert grid.flat  # the old answer stays up while the new one is read
    assert [t.caption for t in grid.flat] == ["Paris"]
    gate.set()
    _wait(qapp, lambda: calls)


def test_an_older_answer_never_replaces_a_newer_one(qapp, window, tmp_path, monkeypatch):
    _library(window, tmp_path, [PARIS_FR])
    grid = _show_places(window, qapp)
    gate, started = threading.Event(), []
    real = places.overview

    def staggered(db, stop=None):
        started.append(1)
        gate.wait(10)          # both reads wait; the older one (its stop flag is set by the newer) answers wrongly
        if stop.is_set():
            return places.Overview(groups=[places.Group("FR", "France", [places.Tile(
                places.place_at(*PARIS_FR), "OLD", "", 1, 1, "")])], total=1, located=1)
        return real(db, stop)

    monkeypatch.setattr(places, "overview", staggered)
    window.data_changed()          # starts the first read
    window.data_changed()          # starts a newer one
    _wait(qapp, lambda: len(started) == 2)
    gate.set()
    _wait(qapp, lambda: [t.caption for t in grid.flat] == ["Paris"])
    for _ in range(30):            # whenever the older answer arrives, it is dropped
        qapp.processEvents()
        time.sleep(0.01)
    assert [t.caption for t in grid.flat] == ["Paris"]


def test_a_failed_read_is_tried_again_at_the_next_refresh(qapp, window, tmp_path, monkeypatch):
    _library(window, tmp_path, [PARIS_FR])
    window.navigate(window.PLACES)
    real = places.overview
    state = {"n": 0}

    def flaky(db, stop=None):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("library busy")
        return real(db, stop)

    monkeypatch.setattr(places, "overview", flaky)
    window.data_changed()
    _wait(qapp, lambda: state["n"] >= 1)
    for _ in range(30):   # the first read of the changed data failed
        qapp.processEvents()
        time.sleep(0.01)
    window.data_changed()  # the next refresh reads again (a failed read is not remembered as done)
    _wait(qapp, lambda: state["n"] >= 2 and [t.caption for t in window.places.overview.grid.flat] == ["Paris"])


def test_an_empty_overview_says_why(qapp, window, tmp_path):
    grid = _show_places(window, qapp, lambda g: g.empty_title != "Looking at your photos…")
    assert grid.empty_title == "No photo has a location" and "location is on for the camera" in grid.empty_text
    assert "messaging apps" in grid.empty_text and window.places.overview.count.text() == ""
    _library(window, tmp_path, [None, None], meta_done=0)
    _wait(qapp, lambda: grid.empty_title == "Still reading your photos")
    assert "2 photos" in grid.empty_text and "scan" in grid.empty_text
    window.db.x("UPDATE photos SET meta_done=1")
    window.data_changed()
    _wait(qapp, lambda: grid.empty_title == "No photo has a location")


def test_the_unread_photos_are_counted_beside_the_places(qapp, window, tmp_path):
    _library(window, tmp_path, [PARIS_FR, None, None])
    window.db.x("UPDATE photos SET meta_done=0 WHERE id=3")
    window.data_changed()
    grid = _show_places(window, qapp)
    page = window.places.overview
    _wait(qapp, lambda: "not read yet" in page.status.text())
    assert page.status.text() == "1 photo without a location · 1 photo not read yet (a scan reads them)"
    assert grid.flat


@pytest.mark.parametrize("damage", ["missing", "damaged"])
def test_a_missing_or_damaged_place_list_is_said_and_nothing_crashes(qapp, window, tmp_path, monkeypatch, damage):
    f = tmp_path / "places.tsv.gz"
    if damage == "damaged":
        f.write_bytes(b"this is not a gzip file")
    monkeypatch.setattr(places, "_data_path", lambda: f)
    places.reset()
    _library(window, tmp_path, [PARIS_FR])
    grid = _show_places(window, qapp, lambda g: g.empty_title != "Looking at your photos…")
    assert grid.empty_title == f"The place list is {damage}" and "Reinstall" in grid.empty_text
    assert not grid.flat
    window.photos.search.setText("Paris")
    window.photos.refresh()  # the search box still works
    window.open_viewer([1], 0)
    assert "Paris" not in window.viewer.details.text()


# ---- one place -----------------------------------------------------------------------------------------------------
def test_a_tile_opens_the_place_with_its_photos_by_month(qapp, window, tmp_path, monkeypatch):
    ids = _library(window, tmp_path, [PARIS_FR, VERSAILLES, PARIS_FR])
    grid = _show_places(window, qapp)
    fr = next(s for s in grid.sections if s.title == "France")
    grid.activated.emit(fr.tiles[0])
    page = window.places
    assert page.currentWidget() is page.detail
    d = page.detail
    _wait(qapp, lambda: bool(d.grid.flat))
    assert d.name.text() == "Paris" and d.sub.text() == "Île-de-France, France · 2 photos"
    assert [t.key for t in d.grid.flat] == [ids[0], ids[2]]
    assert [s.title for s in d.grid.sections] == ["May 2021"]
    opened = []
    monkeypatch.setattr(window, "open_viewer", lambda ids_, i, *a, **k: opened.append((ids_, i)))
    d.grid.activated.emit(d.grid.flat[1])
    assert opened == [([ids[0], ids[2]], 1)]


def test_clicking_places_again_goes_back_to_the_overview(qapp, window, tmp_path):
    _library(window, tmp_path, [PARIS_FR])
    grid = _show_places(window, qapp)
    window.places.open_place(places.place_at(*PARIS_FR))
    assert window.places.currentWidget() is window.places.detail
    window.nav_buttons[window.PLACES].click()
    assert window.places.currentWidget() is window.places.overview
    window.places.open_place(places.place_at(*PARIS_FR))
    next(b for b in window.places.detail.findChildren(QPushButton) if b.toolTip() == "Back to Places").click()
    assert window.places.currentWidget() is window.places.overview and grid.flat


def test_the_selection_bar_and_the_menu_have_favourite_album_and_copy(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import places_page

    ids = _library(window, tmp_path, [PARIS_FR, PARIS_FR, FAR])
    window.places.open_place(places.place_at(*PARIS_FR))
    window.navigate(window.PLACES, refresh=False)
    d = window.places.detail
    _wait(qapp, lambda: len(d.grid.flat) == 2)
    d.grid.selected = {ids[1], ids[2]} & {t.key for t in d.grid.flat} or {d.grid.flat[0].key}
    d.grid.selectionChanged.emit()
    bar = [b.text() for b in d.sel_bar.findChildren(QPushButton) if b.text()]
    assert bar == ["Favourite", "Add to album…", "Copy to folder…", "Change date…"]
    d.fav_btn.click()
    assert window.db.favorite_ids() >= set(d.grid.selected)
    _wait(qapp, lambda: all(t.fav for t in d.grid.selected_tiles()) or not d.grid.selected)
    # right-click menu, same calls as the Photos page
    menu = _menu_into(monkeypatch, places_page)
    d._menu(d.grid.flat[0], None)
    assert menu.shown[-1] == ["Open", "Remove from favourites" if d.grid.flat[0].fav else "Add to favourites",
                              "Add to album…", "Copy to folder…", "Change date…"]
    albums, copies = [], []
    monkeypatch.setattr(window, "add_to_album", lambda ids_: albums.append(ids_) or True)
    monkeypatch.setattr(window, "copy_photos", lambda ids_, paths=None: copies.append((ids_, paths)) or True)
    d._add_to_album([d.grid.flat[0]])
    d._transfer([d.grid.flat[0]])
    assert albums == [[d.grid.flat[0].key]] and copies[0][0] == [d.grid.flat[0].key]
    assert copies[0][1] == {d.grid.flat[0].key: d.grid.flat[0].data.path}


def test_a_place_that_has_no_photos_any_more_goes_back_to_the_overview(qapp, window, tmp_path):
    _library(window, tmp_path, [PARIS_FR, FAR])
    window.places.open_place(places.place_at(*PARIS_FR))
    window.navigate(window.PLACES, refresh=False)
    _wait(qapp, lambda: window.places.detail.grid.flat)
    window.db.x("UPDATE photos SET lat=NULL, lon=NULL WHERE id=1")  # the photo's position went away
    window.data_changed()
    _wait(qapp, lambda: window.places.currentWidget() is window.places.overview)
    grid = window.places.overview.grid
    _wait(qapp, lambda: [t.caption for t in grid.flat] == ["Far from any town"])


def test_the_far_and_away_places_open_too(qapp, window, tmp_path):
    _library(window, tmp_path, [GRAND_CANYON, FAR])
    window.open_place(places.place_at(*GRAND_CANYON))
    d = window.places.detail
    assert window.pages.currentWidget() is window.places and d.name.text() == "Away from towns"
    _wait(qapp, lambda: d.grid.flat)
    assert d.sub.text() == "United States · 1 photo"
    window.open_place(places.FAR)
    _wait(qapp, lambda: d.name.text() == "Far from any town" and d.sub.text() == "1 photo")


# ---- the viewer --------------------------------------------------------------------------------------------------------
def test_the_viewer_names_the_place_and_the_link_opens_it(qapp, window, tmp_path):
    _library(window, tmp_path, [PARIS_FR, GRAND_CANYON, None, SARAJEVO, FAR])
    places._get()  # the window loads them in the background; here they are in
    window.open_viewer([1], 0)
    text = window.viewer.details.text()
    assert "Paris, Île-de-France, France" in text and "href='place:t:2988507'" in text
    window.open_viewer([2], 0)
    assert "Away from towns, United States" in window.viewer.details.text()
    window.open_viewer([3], 0)
    t3 = window.viewer.details.text()
    assert "href" not in t3 and "Away from" not in t3 and "Far from" not in t3 and "France" not in t3
    window.open_viewer([4], 0)
    assert "Sarajevo, Federation of B&amp;H, Bosnia and Herzegovina" in window.viewer.details.text()  # escaped
    window.open_viewer([5], 0)
    assert "Far from any town" in window.viewer.details.text()
    window.open_viewer([1], 0)
    window.viewer.details.linkActivated.emit("place:t:2988507")
    assert window.root.currentWidget() is not window.viewer and window.pages.currentWidget() is window.places
    assert window.places.currentWidget() is window.places.detail and window.places.detail.place.town == 2988507
    _wait(qapp, lambda: window.places.detail.grid.flat)
    assert window.places.detail.name.text() == "Paris"


def test_the_viewer_waits_for_the_place_list_instead_of_loading_it(qapp, window, tmp_path):
    _library(window, tmp_path, [PARIS_FR])
    places.reset()
    assert not places.loaded()
    window.open_viewer([1], 0)
    assert "France" not in window.viewer.details.text()      # nothing loaded on the window's thread
    places.prepare()
    window._places_warm([])                                    # what the background work does when it is done
    assert "Paris, Île-de-France, France" in window.viewer.details.text()


# ---- the Photos page -----------------------------------------------------------------------------------------------------
def test_a_name_taken_as_a_person_is_said_under_the_title(qapp, window, tmp_path):
    a, b = _library(window, tmp_path, [FLORENCE, PARIS_FR])[::-1]
    person = window.db.x("INSERT INTO people(name, created_at) VALUES('Florence Smith',0)").lastrowid
    window.db.x("INSERT INTO faces(photo_id, person_id, expression, expr_conf, attrs_done, body_done, score) "
                "VALUES(?,?,'neutral',0.9,1,1,0.9)", (b, person))
    window.data_changed()
    page = window.photos
    page.search.setText("Florence")
    page.refresh()
    assert page.note.isVisibleTo(page) and "“Florence” is taken as a person" in page.note.text()
    assert "place:Florence" in page.note.text() and [t.key for t in page.grid.flat] == [b]
    page.search.setText("place:Florence")
    page.refresh()
    assert not page.note.isVisibleTo(page) and [t.key for t in page.grid.flat] == [a]
    page.search.setText("Mom")
    page.refresh()
    assert not page.note.isVisibleTo(page)


def test_a_search_without_a_match_says_what_places_come_from(qapp, window, tmp_path):
    _library(window, tmp_path, [PARIS_FR])
    page = window.photos
    page.search.setText("place:Texas")
    page.refresh()
    assert page.grid.empty_title == "No matching photos"
    assert "You have no photos from “Texas”." in page.grid.empty_text and "GPS position" in page.grid.empty_text


def test_the_search_box_offers_the_places_the_library_has_photos_from(qapp, window, tmp_path):
    _library(window, tmp_path, [PARIS_FR, PARIS_TX, NICE])
    for i, name in enumerate(("Nice", "Anna Texas"), 1):  # people the library lists have a face
        pid = window.db.x("INSERT INTO people(name, created_at) VALUES(?,0)", (name,)).lastrowid
        window.db.x("INSERT INTO faces(photo_id, person_id, expression, expr_conf, attrs_done, body_done, score) "
                    "VALUES(?,?,'neutral',0.9,1,1,0.9)", (i, pid))
    window.db.create_album("France")
    window._warm_places()
    _wait(qapp, lambda: "Paris" in window.place_names)
    names = window.photos.names.stringList()
    assert {"Paris", "Texas", "United States", "France", "Nice"} <= set(window.place_names)
    assert "Paris" in names and "Provence-Alpes-Côte d'Azur" in names and "Germany" not in names
    assert "place:Nice" in names and "Nice" in names             # a person has the name: the place form is offered
    assert "place:Texas" in names and "Texas" not in names       # a word in a person's name
    assert "place:France" in names and "France" not in names     # an album called like the country
    assert "album:France" in names


def test_a_scan_that_ends_fills_the_places_again(qapp, window, tmp_path, monkeypatch):
    _library(window, tmp_path, [PARIS_FR])
    calls = []
    monkeypatch.setattr(places, "warm", lambda db, stop=None: calls.append(1) or ["Paris"])
    window._scan_finished("done")
    _wait(qapp, lambda: calls)
    _wait(qapp, lambda: window.place_names == ["Paris"])


def test_closing_the_window_stops_the_background_work(qapp, window, tmp_path):
    _library(window, tmp_path, [PARIS_FR])
    window._warm_places()
    stop = window._place_stop
    window.close()
    assert stop.is_set() and window._place_stop.is_set()


# ---- the look ------------------------------------------------------------------------------------------------------------
def test_the_page_follows_a_switch_between_dark_and_light(qapp, window, tmp_path):
    _library(window, tmp_path, [PARIS_FR, FAR])
    grid = _show_places(window, qapp)
    n = len(grid.flat)
    window.set_theme(False)
    _wait(qapp, lambda: len(window.places.overview.grid.flat) == n)
    window.set_theme(True)
    _wait(qapp, lambda: len(window.places.overview.grid.flat) == n)
    window.places.open_place(places.place_at(*PARIS_FR))
    window.set_theme(False)
    _wait(qapp, lambda: window.places.detail.grid.flat)
