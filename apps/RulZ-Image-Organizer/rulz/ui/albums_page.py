"""Albums: the overview of your albums, and the photos of one album."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QMenu, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from .. import config
from ..db import AlbumNameTaken
from . import dialogs, theme
from .common import (SelectionBar, TitleButton, alt_left_goes_back, back_key, button, ctx_items, label, menu_action,
                     month_sections, plural, show_menu)
from .date_dialog import change_date
from .slideshow import ids_to_play, play_button
from .tilegrid import Section, Tile, TileGrid


class AlbumsPage(QStackedWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.dirty = True
        self.overview = AlbumsOverview(ctx, self)
        self.detail = AlbumPage(ctx, self)
        self.addWidget(self.overview)
        self.addWidget(self.detail)

    def refresh(self):
        self.dirty = False
        if self.currentWidget() is self.detail:
            if not self.detail.refresh():
                self.setCurrentWidget(self.overview)  # the album was deleted meanwhile
                self.overview.refresh()
        else:
            self.overview.refresh()

    def open_album(self, album_id: int):
        self.detail.album_id = album_id
        self.setCurrentWidget(self.detail)
        if not self.detail.refresh(reset_scroll=True):
            self.back()

    def back(self):
        self.setCurrentWidget(self.overview)
        self.overview.refresh()
        self.overview.grid.setFocus()


class AlbumsOverview(QWidget):
    def __init__(self, ctx, owner: AlbumsPage):
        super().__init__()
        self.ctx, self.owner = ctx, owner
        self._shown = None  # the data version currently in the grid
        self.setObjectName("Page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(28, 22, 28, 4)
        top.setSpacing(12)
        top.addWidget(label("Albums", "PageTitle"))
        self.count = label("", "Muted")
        top.addWidget(self.count, 0, Qt.AlignBottom)
        top.addStretch(1)
        self.new_btn = button("New album", "add", primary=True)
        self.new_btn.clicked.connect(self.new_album)
        top.addWidget(self.new_btn)
        lay.addLayout(top)
        hint = label("Albums are your own collections. A photo can be in several albums, and deleting an album "
                     "never deletes its photos.", "Muted", wrap=True)
        hint.setContentsMargins(30, 0, 30, 8)
        lay.addWidget(hint)
        self.grid = TileGrid(tile_size=200, spacing=18, captions=True, selectable=False, zoomable=False)
        self.grid.activated.connect(lambda t: owner.open_album(t.key))
        self.grid.contextMenuRequested.connect(self._menu)
        lay.addWidget(self.grid, 1)

    def refresh(self):
        version = self.ctx.data_version
        if version == self._shown:
            return
        albums = self.ctx.db.albums()
        self.grid.set_sections([Section(None, [
            Tile(key=a.id, image=config.thumb_file(a.cover_photo_id) if a.cover_photo_id else "",
                 fallback=a.cover_path, caption=a.name,
                 subcaption=ctx_items(self.ctx, a.photo_count) if a.photo_count else "No photos yet")
            for a in albums])])
        self.count.setText(plural(len(albums), "album") if albums else "")
        self.grid.set_empty("No albums yet",
                            "Click New album, or select photos on the Photos page and choose Add to album.")
        self._shown = version

    def new_album(self):
        db = self.ctx.db
        name = dialogs.ask_album_name(self, db, "New album", "Create album")
        if name is None:
            return
        try:
            with db.undoable(f"Create the album “{name}”"):
                db.create_album(name)
        except AlbumNameTaken:  # made meanwhile
            dialogs.info(self, "New album", f"You already have an album called “{name}”.")
            return
        self.ctx.data_changed(photos=False)

    def _menu(self, tile, pos):
        m = QMenu(self)
        menu_action(m, "show", "Open", lambda: self.owner.open_album(tile.key))
        menu_action(m, "edit", "Rename…", lambda: self.owner.detail.rename(tile.key))
        menu_action(m, "delete", "Delete album…", lambda: self.owner.detail.delete(tile.key))
        show_menu(m, pos)


class AlbumPage(QWidget):
    def __init__(self, ctx, owner: AlbumsPage):
        super().__init__()
        self.ctx, self.owner = ctx, owner
        self.album_id: int | None = None
        self._shown: tuple[int, int] | None = None  # (album, data version) currently in the grid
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
        back.setToolTip("Back to Albums")
        back.setAccessibleName("Back to Albums")
        back.setCursor(Qt.PointingHandCursor)
        back.clicked.connect(owner.back)
        alt_left_goes_back(self, owner.back)
        head.addWidget(back, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(2)
        name_row = QHBoxLayout()
        self.name = TitleButton()
        self.name.clicked.connect(lambda: self.rename(self.album_id))
        name_row.addWidget(self.name)
        name_row.addStretch(1)
        col.addLayout(name_row)
        self.sub = label("", "Muted")
        self.sub.setContentsMargins(8, 0, 0, 0)
        col.addWidget(self.sub)
        head.addLayout(col, 1)
        self.play_btn = play_button()
        self.play_btn.clicked.connect(lambda: self.ctx.open_slideshow(ids_to_play(self.grid)))
        head.addWidget(self.play_btn)
        self.rename_btn = button("Rename", "edit")
        self.rename_btn.clicked.connect(lambda: self.rename(self.album_id))
        self.delete_btn = button("Delete album", "delete", danger=True)
        self.delete_btn.clicked.connect(lambda: self.delete(self.album_id))
        head.addWidget(self.rename_btn)
        head.addWidget(self.delete_btn)
        lay.addLayout(head)

        self.sel_bar = SelectionBar()
        self.remove_btn = self.sel_bar.add(button("Remove from album", "close",
                                                  tooltip="Take these photos out of the album. They stay in your "
                                                          "library."))
        self.remove_btn.clicked.connect(self._remove_selected)
        self.cover_btn = self.sel_bar.add(button("Use as cover", "star", tooltip="Show this photo on the album's card"))
        self.cover_btn.clicked.connect(self._use_as_cover)
        self.fav_btn = self.sel_bar.add(button("Favourite", "heart"))
        self.fav_btn.clicked.connect(lambda: self.ctx.toggle_favorites([t.key for t in self.grid.selected_tiles()]))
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
        lay.addWidget(self.grid, 1)

    def keyPressEvent(self, e):
        if not back_key(self, e, self.owner.back):
            super().keyPressEvent(e)

    # ---- data -----------------------------------------------------------------
    def refresh(self, reset_scroll: bool = False) -> bool:
        a = self.ctx.db.album(self.album_id) if self.album_id else None
        if a is None:
            return False
        self.name.set_title(a.name)
        self.sub.setText(ctx_items(self.ctx, a.photo_count) if a.photo_count else "No photos yet")
        key = (a.id, self.ctx.data_version)
        if self._shown != key or reset_scroll:
            self._shown = key
            if reset_scroll:
                self.grid.clear_selection()  # picked in another album
            self.grid.set_sections(month_sections(self.ctx.db.album_photos(a.id)), keep_scroll=not reset_scroll)
            self._sel_changed()
        self.grid.set_empty("This album is empty",
                            "Select photos on the Photos page and choose Add to album, or open a photo and use "
                            "its Add to album button.")
        self.play_btn.setEnabled(bool(self.grid.flat))
        return True

    # ---- actions ----------------------------------------------------------------
    def rename(self, album_id: int | None):
        db = self.ctx.db
        a = db.album(album_id) if album_id else None
        if a is None:
            return
        name = dialogs.ask_album_name(self, db, "Rename album", "Save", a.name, a.id)
        if name is None or name == a.name:
            return
        try:
            with db.undoable(f"Rename the album “{a.name}” to “{name}”"):
                db.rename_album(a.id, name)
        except AlbumNameTaken:
            dialogs.info(self, "Rename album", f"You already have an album called “{name}”.")
            return
        self.ctx.data_changed(photos=False)

    def delete(self, album_id: int | None):
        db = self.ctx.db
        a = db.album(album_id) if album_id else None
        if a is None:
            return
        if not dialogs.confirm(self, "Delete album",
                               f"Delete the album “{a.name}”? Its {ctx_items(self.ctx, a.photo_count)} "
                               f"{'stays' if a.photo_count == 1 else 'stay'} on your PC "
                               "and in your library. Only the album is removed.", ok_text="Delete album",
                               danger=True):
            return
        with db.undoable(f"Delete the album “{a.name}”"):
            db.delete_album(a.id)
        if self.album_id == a.id:
            self.owner.back()
        self.ctx.data_changed(photos=False)

    def _ids(self) -> list[int]:
        return [t.key for t in self.grid.selected_tiles()]

    def _remove_selected(self):
        ids = self._ids()
        if ids and self.album_id:
            a = self.ctx.db.album(self.album_id)
            with self.ctx.db.undoable(f"Remove {ctx_items(self.ctx, len(ids))} from “{a.name if a else 'the album'}”"):
                self.ctx.db.remove_from_album(self.album_id, ids)
            self.grid.clear_selection()
            self.ctx.data_changed(photos=False)

    def _change_date(self, tiles: list):
        # A scan may take a photo away while a menu is open.
        keys = {t.key for t in self.grid.flat}
        ids = [t.key for t in tiles if t.key in keys]
        if ids and change_date(self, self.ctx, ids):
            self.grid.clear_selection()

    def _use_as_cover(self):
        ids = self._ids()
        if len(ids) == 1 and self.album_id:
            a = self.ctx.db.album(self.album_id)
            with self.ctx.db.undoable(f"Change the cover of “{a.name if a else 'the album'}”"):
                self.ctx.db.set_album_cover(self.album_id, ids[0])
            self.grid.clear_selection()
            self.ctx.data_changed(photos=False)

    def _sel_changed(self):
        tiles = self.grid.selected_tiles()
        self.sel_bar.update_count(len(tiles))
        self.cover_btn.setEnabled(len(tiles) == 1)
        self.fav_btn.setText("Remove favourite" if tiles and all(t.fav for t in tiles) else "Favourite")

    def _open(self, tile):
        ids = [t.key for t in self.grid.flat]
        if tile.key in ids:  # a refresh can have taken it away while its menu was open
            self.ctx.open_viewer(ids, ids.index(tile.key))

    def _menu(self, tile, pos):
        picked = self.grid.selected_tiles() if tile.key in self.grid.selected else [tile]
        m = QMenu(self)
        menu_action(m, "show", "Open", lambda: self._open(tile))
        menu_action(m, "heart_fill" if all(t.fav for t in picked) else "heart",
                    "Remove from favourites" if all(t.fav for t in picked) else "Add to favourites",
                    lambda: self.ctx.toggle_favorites([t.key for t in picked]))
        menu_action(m, "edit", "Change date…", lambda: self._change_date(picked))
        m.addSeparator()
        menu_action(m, "star", "Use as album cover", self._use_as_cover).setEnabled(len(picked) == 1)
        menu_action(m, "close", "Remove from album", self._remove_selected)
        show_menu(m, pos)
