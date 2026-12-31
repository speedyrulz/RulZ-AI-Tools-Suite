"""Places: your photos by where they were taken, and the photos of one place.

The places come from the GPS position stored in the photos (rulz/places.py), worked out on this PC. Both views are
read on a pool thread: a library of 100,000 photos takes a moment, and the window must not wait for it.
"""
from __future__ import annotations

import threading

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QMenu, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from .. import config, places
from . import theme
from .bgquery import BackgroundQuery
from .common import (SelectionBar, alt_left_goes_back, back_key, button, button_text, ctx_items, label, menu_action,
                     month_sections, plural, show_menu)
from .date_dialog import change_date
from .slideshow import ids_to_play, play_button
from .tilegrid import Section, Tile, TileGrid

MISSING = ("RulZ can't tell where a photo was taken without its place list (assets/places.tsv.gz in the app folder). "
           "Reinstall RulZ Image Organizer to get it back.")


UNREADABLE = ("Could not read your library", "RulZ could not read your library just now. Press F5 to try again.")


class PlacesPage(QStackedWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.dirty = True
        self.overview = PlacesOverview(ctx, self)
        self.detail = PlaceDetail(ctx, self)
        self.addWidget(self.overview)
        self.addWidget(self.detail)

    def refresh(self):
        self.dirty = False
        if self.currentWidget() is self.detail:
            self.detail.refresh()
        else:
            self.overview.refresh()

    def open_place(self, place: places.Place):
        self.detail.place = place
        self.setCurrentWidget(self.detail)
        self.detail.refresh(reset_scroll=True)

    def back(self):
        self.detail.stop()  # a place that is not shown needs no answer
        self.setCurrentWidget(self.overview)
        self.overview.refresh()

    def stop(self):
        """The window closes: drop the answers that are on their way."""
        self.overview.stop()
        self.detail.stop()


class PlacesOverview(QWidget):
    def __init__(self, ctx, owner: PlacesPage):
        super().__init__()
        self.ctx, self.owner = ctx, owner
        self.setObjectName("Page")
        self._key = None                     # the library data the grid shows, or is being read for
        self._stop = threading.Event()       # ends a read that is still going when a newer one starts
        self._query = BackgroundQuery(self, lambda: self.ctx.db.path)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(28, 22, 28, 4)
        top.setSpacing(12)
        top.addWidget(label("Places", "PageTitle"))
        self.count = label("", "Muted")
        top.addWidget(self.count, 0, Qt.AlignBottom)
        top.addStretch(1)
        lay.addLayout(top)
        hint = label("Your photos by where they were taken. RulZ works the places out on this PC from the GPS "
                     "position stored in each photo; nothing is sent anywhere.", "Muted", wrap=True)
        hint.setContentsMargins(30, 0, 30, 4)
        lay.addWidget(hint)
        self.status = label("", "Muted", wrap=True)
        self.status.setContentsMargins(30, 0, 30, 8)
        lay.addWidget(self.status)
        self.grid = TileGrid(tile_size=200, spacing=18, captions=True, selectable=False, zoomable=False)
        self.grid.activated.connect(lambda t: owner.open_place(t.key))
        self.grid.contextMenuRequested.connect(self._menu)
        self.grid.set_empty("Looking at your photos…", "")
        lay.addWidget(self.grid, 1)
        credit = label(places.CREDIT, "Muted")
        credit.setContentsMargins(30, 6, 30, 10)
        credit.setStyleSheet("font-size: 12px;")
        lay.addWidget(credit)

    def stop(self):
        self._stop.set()
        self._query.cancel()

    def refresh(self):
        key = self.ctx.data_version
        if key == self._key:
            return  # shown (or being read) already for this library data
        self._key = key
        self._stop.set()  # a read of older data that is still going has nobody to tell
        stop = self._stop = threading.Event()
        # Until the new answer is in, the grid stays as it is: no flicker on each refresh during a scan.
        self._query.start(lambda db: places.overview(db, stop.is_set), self._loaded, on_error=self._failed)

    def _failed(self):
        self._key = None  # a busy library: the next refresh reads it again
        self.grid.set_empty(*UNREADABLE)  # only seen when the grid is empty: what is shown stays

    def _loaded(self, ov: places.Overview):
        sections = []
        for g in ov.groups:
            tiles = [Tile(key=t.place, image=config.thumb_file(t.cover_id), fallback=t.cover_path,
                          caption=f"{t.name}, {t.where}" if t.where else t.name, subcaption=ctx_items(self.ctx, t.count))
                     for t in g.tiles]
            sections.append(Section(g.name, tiles, ctx_items(self.ctx, g.count)))
        self.grid.set_sections(sections)
        self.count.setText(plural(ov.places, "place") if ov.places else "")
        left = []
        if ov.no_location and ov.groups:
            left.append(f"{plural(ov.no_location, 'photo')} without a location")
        if ov.unread:
            left.append(f"{plural(ov.unread, 'photo')} not read yet (a scan reads {'it' if ov.unread == 1 else 'them'})")
        self.status.setText(" · ".join(left))
        self.status.setVisible(bool(left))
        if ov.status != "ok":
            self.grid.set_empty("The place list is missing" if ov.status == "missing" else "The place list is damaged",
                                MISSING)
        elif ov.unread and not ov.groups:
            none = f"{plural(ov.no_location, 'photo')} without a location. " if ov.no_location else ""
            self.grid.set_empty("Still reading your photos",
                                f"{none}RulZ has not read where {plural(ov.unread, 'photo')} "
                                f"{'was' if ov.unread == 1 else 'were'} taken yet. A scan reads that: it starts with the "
                                "app, or press F5.")
        else:
            how_many = f"{plural(ov.no_location, 'photo')} without a location. " if ov.no_location else ""
            self.grid.set_empty("No photo has a location",
                                f"{how_many}Phones save where a photo was taken only while location is on for the "
                                "camera, and messaging apps usually remove it. Photos with a position show up here.")

    def _menu(self, tile, pos):
        m = QMenu(self)
        menu_action(m, "show", "Open", lambda: self.owner.open_place(tile.key))
        show_menu(m, pos)


class PlaceDetail(QWidget):
    def __init__(self, ctx, owner: PlacesPage):
        super().__init__()
        self.ctx, self.owner = ctx, owner
        self.place: places.Place | None = None
        self._shown = None                   # (place, data version) the grid shows, or is being read for
        self._query = BackgroundQuery(self, lambda: self.ctx.db.path)
        self._stop = threading.Event()       # ends the read that is going: another place, back, closing the window
        self.setObjectName("Page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        head = QHBoxLayout()
        head.setContentsMargins(16, 16, 28, 8)
        head.setSpacing(14)
        back = QPushButton()
        theme.set_icon(back, "back", "text", 18)
        back.setProperty("flat", True)
        back.setToolTip("Back to Places")
        back.setAccessibleName("Back to Places")
        back.setCursor(Qt.PointingHandCursor)
        back.clicked.connect(owner.back)
        alt_left_goes_back(self, owner.back)
        head.addWidget(back, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.name = label("", "PageTitle")
        self.name.setContentsMargins(8, 0, 0, 0)
        col.addWidget(self.name)
        self.sub = label("", "Muted")
        self.sub.setContentsMargins(8, 0, 0, 0)
        col.addWidget(self.sub)
        head.addLayout(col, 1)
        self.play_btn = play_button()
        self.play_btn.clicked.connect(lambda: self.ctx.open_slideshow(ids_to_play(self.grid)))
        head.addWidget(self.play_btn)
        lay.addLayout(head)

        self.sel_bar = SelectionBar()
        self.fav_btn = self.sel_bar.add(button("Favourite", "heart",
                                               tooltip="Mark these photos as favourites (or take them off again)"))
        self.fav_btn.clicked.connect(lambda: self._favorite(self.grid.selected_tiles()))
        self.sel_bar.add(button("Add to album…", "album", tooltip="Put these photos in an album")
                         ).clicked.connect(lambda: self._add_to_album(self.grid.selected_tiles()))
        self.sel_bar.add(button("Copy to folder…", "open_folder",
                                tooltip="Copy or move these photos to a folder on this PC")
                         ).clicked.connect(lambda: self._transfer(self.grid.selected_tiles()))
        self.date_btn = self.sel_bar.add(button("Change date…", "edit",
                                                tooltip="Say when these photos were really taken"))
        self.date_btn.clicked.connect(lambda: self._change_date(self.grid.selected_tiles()))
        wrap = QHBoxLayout()
        wrap.setContentsMargins(24, 0, 24, 6)
        wrap.addWidget(self.sel_bar)
        lay.addLayout(wrap)

        self.grid = TileGrid(tile_size=190, spacing=4)
        self.grid.drag_path = lambda t: t.data.path
        self.grid.activated.connect(self._open)
        self.grid.contextMenuRequested.connect(self._menu)
        self.grid.selectionChanged.connect(self._sel_changed)
        self.sel_bar.cleared.connect(self.grid.clear_selection)
        self.grid.set_empty("Looking at your photos…", "")
        lay.addWidget(self.grid, 1)

    def keyPressEvent(self, e):
        if not back_key(self, e, self.owner.back):
            super().keyPressEvent(e)

    def stop(self):
        self._stop.set()
        self._query.cancel()
        self._shown = None  # what was being read is not on the grid: the next visit reads again

    # ---- data -----------------------------------------------------------------
    def refresh(self, reset_scroll: bool = False):
        place = self.place
        if place is None:
            self.owner.back()
            return
        self.name.setText(button_text(places.place_name(place)))
        key = (place, self.ctx.data_version)
        if self._shown == key and not reset_scroll:
            return
        if reset_scroll:  # another place: what was shown is not this place's
            self.sub.setText(places.place_where(place))
            self.grid.set_empty("Looking at your photos…", "")
            self.grid.set_sections([])
            self.grid.clear_selection()
            self.play_btn.setEnabled(False)
        self._shown = key
        self._stop.set()  # a read of another place, or of older data, that is still going has nobody to tell
        stop = self._stop = threading.Event()
        self._query.start(lambda db: places.place_photos(db, place, stop.is_set),
                          lambda photos: self._loaded(place, photos, reset_scroll), on_error=self._failed)

    def _failed(self):
        self._shown = None  # a busy library: the next refresh reads it again
        self.grid.set_empty(*UNREADABLE)

    def _loaded(self, place: places.Place, photos: list, reset_scroll: bool):
        if place != self.place:
            return
        if not photos:  # no photo is there any more: nothing stays on the grid for an open menu to act on
            self.grid.set_sections([])
            self.grid.clear_selection()
            self.play_btn.setEnabled(False)
            self.owner.back()
            return
        where = places.place_where(place)
        self.sub.setText(f"{where} · {ctx_items(self.ctx, len(photos))}" if where else ctx_items(self.ctx, len(photos)))
        self.grid.set_sections(month_sections(photos), keep_scroll=not reset_scroll)
        self.play_btn.setEnabled(True)
        self._sel_changed()

    # ---- actions ----------------------------------------------------------------
    def _sel_changed(self):
        tiles = self.grid.selected_tiles()
        self.sel_bar.update_count(len(tiles))
        self.fav_btn.setText("Remove favourite" if tiles and all(t.fav for t in tiles) else "Favourite")

    def _live(self, tiles: list) -> list:
        """The tiles that are still on the grid: a scan may take a photo away while a menu is open."""
        keys = {t.key for t in self.grid.flat}
        return [t for t in tiles if t.key in keys]

    def _favorite(self, tiles: list):
        ids = [t.key for t in self._live(tiles)]
        if ids:
            self.ctx.toggle_favorites(ids)
            self._sel_changed()

    def _add_to_album(self, tiles: list):
        ids = [t.key for t in self._live(tiles)]
        if ids and self.ctx.add_to_album(ids):
            self.grid.clear_selection()

    def _transfer(self, tiles: list):
        tiles = self._live(tiles)
        ids = [t.key for t in tiles]
        if ids and self.ctx.copy_photos(ids, {t.key: t.data.path for t in tiles}):
            self.grid.clear_selection()

    def _change_date(self, tiles: list):
        ids = [t.key for t in self._live(tiles)]
        if ids and change_date(self, self.ctx, ids):
            self.grid.clear_selection()

    def _open(self, tile):
        ids = [t.key for t in self.grid.flat]
        if tile.key in ids:
            self.ctx.open_viewer(ids, ids.index(tile.key))

    def _menu(self, tile, pos):
        if not self._live([tile]):
            return
        picked = self._live(self.grid.selected_tiles() if tile.key in self.grid.selected else [tile])
        all_fav = all(t.fav for t in picked)
        m = QMenu(self)
        menu_action(m, "show", "Open", lambda: self._open(tile))
        m.addSeparator()
        menu_action(m, "heart_fill" if all_fav else "heart", "Remove from favourites" if all_fav else "Add to favourites",
                    lambda: self._favorite(picked))
        menu_action(m, "album", "Add to album…", lambda: self._add_to_album(picked))
        menu_action(m, "open_folder", "Copy to folder…", lambda: self._transfer(picked))
        menu_action(m, "edit", "Change date…", lambda: self._change_date(picked))
        show_menu(m, pos)
