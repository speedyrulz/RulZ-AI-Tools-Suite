"""People overview and the per-person page with face corrections."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontMetrics, QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import clustering, dates
from ..db import Companion, Database
from ..scanner import unparked
from . import dialogs, theme
from .bgquery import BackgroundQuery
from .birthday import BornLine, add_ages, edit_birthday
from .common import (SelectionBar, Segmented, TitleButton, alt_left_goes_back, back_key, button, button_text,
                     circle_pixmap, ctx_items, face_image, h_scroll, label, menu_action, month_sections, only_tiles,
                     open_default, photo_tile, plural,
                     show_in_explorer, show_menu, year_sections)
from .merge_card import MergeCard
from .slideshow import ids_to_play, play_button
from .split_view import SplitPage
from .tilegrid import Section, Tile, TileGrid


ALIKE = "The number on each face shows how alike it looks."


class PeoplePage(QStackedWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.dirty = True
        self.overview = PeopleOverview(ctx, self)
        self.detail = PersonPage(ctx, self)
        self.split = SplitPage(ctx, self)
        self.unsorted = None  # the Unsorted faces page, made when it is first opened
        self.addWidget(self.overview)
        self.addWidget(self.detail)
        self.addWidget(self.split)

    def refresh(self):
        self.dirty = False
        page = self.currentWidget()
        if page is self.detail or page is self.split:
            if not page.refresh():  # the person is gone
                self.back()
        elif page is self.unsorted:
            page.refresh()
        else:
            self.overview.refresh()

    def open_person(self, person_id: int, tab: int = 0):
        self.detail.person_id = person_id
        self.detail.tabs.set_current(tab)
        self.detail.stack.setCurrentIndex(tab)
        self.setCurrentWidget(self.detail)
        if not self.detail.refresh(reset_scroll=True):
            # Gone since the tile or face was shown (a regroup, merge or rescan): don't leave the previous
            # person's page up under this id.
            self.back()

    def back(self):
        self.setCurrentWidget(self.overview)
        self.overview.refresh()
        self.overview.grid.setFocus()

    def show_person(self):
        """From the split view back to the person it was opened from."""
        self.setCurrentWidget(self.detail)
        if not self.detail.refresh():
            self.back()

    def open_split(self, person_id: int):
        self.setCurrentWidget(self.split)
        self.split.open(person_id)

    def open_unsorted(self):
        if self.unsorted is None:
            from .unsorted_page import UnsortedPage  # only when it is asked for

            self.unsorted = UnsortedPage(self.ctx, self)
            self.addWidget(self.unsorted)
        self.setCurrentWidget(self.unsorted)
        self.unsorted.open()


def _unsorted_numbers(db: Database) -> tuple[int, bool]:
    """(unsorted faces the page shows at first, is there anything on that page at all: also small ones, ones in videos
    and the ones marked "not a face", which have no person either). On a pool thread: counting 100,000 faces takes a
    moment."""
    n = db.unsorted_count()
    return n, bool(n) or db.one("SELECT 1 FROM faces WHERE person_id IS NULL LIMIT 1") is not None


class PeopleOverview(QWidget):
    def __init__(self, ctx, owner: PeoplePage):
        super().__init__()
        self.ctx, self.owner = ctx, owner
        self._shown = None  # (data version, with hidden people) currently in the grid
        self._counted: int | None = None  # the data version the unsorted faces were last counted for
        self._count_query = BackgroundQuery(self, lambda: self.ctx.db.path)
        self.setObjectName("Page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(28, 22, 28, 4)
        top.setSpacing(12)
        top.addWidget(label("People", "PageTitle"))
        self.count = label("", "Muted")
        top.addWidget(self.count, 0, Qt.AlignBottom)
        top.addStretch(1)
        self.unsorted_btn = button("Unsorted faces", "face",
                                   tooltip="Faces that aren't in any person yet, and the ones marked “not a face”")
        self.unsorted_btn.clicked.connect(owner.open_unsorted)
        self.unsorted_btn.hide()  # until there is something there
        top.addWidget(self.unsorted_btn)
        self.show_hidden = QCheckBox("Show hidden people")
        self.show_hidden.toggled.connect(self.refresh)
        top.addWidget(self.show_hidden)
        lay.addLayout(top)
        hint = label("RulZ groups similar faces automatically. Click a person to name them, or select "
                     "several groups of the same person and merge them.", "Muted", wrap=True)
        hint.setContentsMargins(30, 0, 30, 8)
        lay.addWidget(hint)

        self.sel_bar = SelectionBar()
        self.merge_btn = self.sel_bar.add(button("Merge", "merge", primary=True,
                                                 tooltip="These are all the same person"))
        self.merge_btn.clicked.connect(self._merge)
        self.hide_btn = self.sel_bar.add(button("Hide", "hide"))
        self.hide_btn.clicked.connect(self._toggle_hidden)
        self.sel_bar.add(button("Ungroup", "block", tooltip="Dissolve these groups – their faces become "
                                "unassigned")).clicked.connect(self._ungroup)
        wrap = QHBoxLayout()
        wrap.setContentsMargins(24, 0, 24, 6)
        wrap.addWidget(self.sel_bar)
        lay.addLayout(wrap)
        self.same = MergeCard(ctx, owner.open_person)
        lay.addWidget(self.same)

        self.grid = TileGrid(tile_size=150, spacing=18, circle=True, captions=True)
        self.grid.activated.connect(lambda t: owner.open_person(t.key))
        self.grid.contextMenuRequested.connect(self._menu)
        self.grid.selectionChanged.connect(self._sel_changed)
        self.sel_bar.cleared.connect(self.grid.clear_selection)
        lay.addWidget(self.grid, 1)

    def refresh(self):
        self.same.refresh()  # both look for themselves whether there is something new to work out
        self._count_unsorted()
        key = (self.ctx.data_version, self.show_hidden.isChecked())
        if key == self._shown:
            return
        db = self.ctx.db
        people = db.people(include_hidden=self.show_hidden.isChecked())
        named = [p for p in people if p.name]
        unnamed = [p for p in people if not p.name]

        def tile(p):
            return Tile(key=p.id, image=face_image(p.cover_face_id),
                        caption=p.name or "Add a name", subcaption=ctx_items(self.ctx, p.photo_count)
                        + (" · hidden" if p.hidden else ""),
                        data=None if p.name else "unnamed")

        sections = []
        if named:
            sections.append(Section("Named", [tile(p) for p in named], plural(len(named), "person")))
        if unnamed:
            sections.append(Section("Unnamed groups", [tile(p) for p in unnamed],
                                    "Click to name, or select duplicates and merge"))
        self.grid.set_sections(sections)
        self._sel_changed()  # someone selected can have been hidden or shown again
        self.count.setText(plural(len(people), "person") if people else "")
        stats = db.stats()
        if stats["photos"] == 0:
            self.grid.set_empty("No people yet", "Add a folder in Library. People appear here once their "
                                "faces have been found in your photos.")
        else:
            self.grid.set_empty("No people found yet",
                                "Faces are grouped once the same person appears in at least two photos.")
        self._shown = key

    def _count_unsorted(self):
        if self.ctx.data_version == self._counted:
            return
        self._counted = self.ctx.data_version
        self._count_query.start(_unsorted_numbers, self._show_unsorted,
                                on_error=lambda: setattr(self, "_counted", None))

    def _show_unsorted(self, numbers: tuple[int, bool]):
        n, any_there = numbers
        self.unsorted_btn.setText(f"Unsorted faces ({n:,})" if n else "Unsorted faces")
        self.unsorted_btn.setVisible(any_there)

    def _ids(self) -> list[int]:
        return [t.key for t in self.grid.selected_tiles()]

    def _sel_changed(self):
        ids = self._ids()
        self.sel_bar.update_count(len(ids))
        self.same.set_primary(not ids)
        self.merge_btn.setEnabled(len(ids) >= 2)
        rows = self.ctx.db.q(f"SELECT hidden FROM people WHERE id IN ({','.join('?' * len(ids))})", ids) if ids else []
        all_hidden = bool(rows) and all(r["hidden"] for r in rows)
        self.hide_btn.setText("Unhide" if all_hidden else "Hide")

    def _merge(self):
        if dialogs.merge_people(self, self.ctx.db, self._ids()) is not None:
            self.grid.clear_selection()
            self.ctx.data_changed(photos=False)

    def _toggle_hidden(self):
        ids = self._ids()
        hide = self.hide_btn.text() == "Hide"
        with self.ctx.db.undoable(f"{'Hide' if hide else 'Unhide'} {plural(len(ids), 'person')}"), \
                self.ctx.db.transaction():  # all or nothing if the library is busy
            for i in ids:
                self.ctx.db.set_hidden(i, hide)
        self.grid.clear_selection()
        self.ctx.data_changed(photos=False)

    def _set_hidden_one(self, p):
        with self.ctx.db.undoable(f"{'Unhide' if p.hidden else 'Hide'} {p.display_name}"):
            self.ctx.db.set_hidden(p.id, not p.hidden)
        self.ctx.data_changed(photos=False)

    def _ungroup(self):
        ids = self._ids()
        if dialogs.confirm(self, "Ungroup", f"Dissolve {plural(len(ids), 'group')}? "
                           f"{'Its' if len(ids) == 1 else 'Their'} faces become "
                           "unassigned and won't be grouped together automatically again. Names are removed."
                           + dialogs.undo_hint(self),
                           ok_text="Ungroup", danger=True):
            with self.ctx.db.undoable(f"Ungroup {plural(len(ids), 'group')}"), self.ctx.db.transaction():
                for i in ids:
                    self.ctx.db.ungroup_person(i)
            self.grid.clear_selection()
            self.ctx.data_changed(photos=False)

    def _menu(self, tile, pos):
        db = self.ctx.db
        p = db.person(tile.key)
        if p is None:
            return
        ids = self._ids()
        m = QMenu(self)
        if len(ids) > 1:
            m.addAction(theme.icon("merge"), f"Merge {len(ids)} people", self._merge)
            m.addAction(theme.icon("hide"), "Hide / unhide", self._toggle_hidden)
            show_menu(m, pos)
            return
        m.addAction(theme.icon("show"), "Open", lambda: self.owner.open_person(p.id))
        m.addAction(theme.icon("edit"), "Rename…" if p.name else "Add a name…",
                    lambda: dialogs.rename_person(self, db, p.id) and self.ctx.data_changed(photos=False))
        m.addAction(theme.icon("merge"), "Merge with…",
                    lambda: dialogs.merge_into(self, db, p.id) is not None and self.ctx.data_changed(photos=False))
        m.addAction(theme.icon("photos"), "Show photos in timeline", lambda: self.ctx.search_photos(p.name)) \
            .setEnabled(bool(p.name))
        m.addSeparator()
        m.addAction(theme.icon("open_folder"), "Export training set…", lambda: self.ctx.export_training(p.id))
        m.addAction(theme.icon("open_folder"), "Export for family tree…", lambda: self.ctx.export_family(p.id)) \
            .setEnabled(bool(p.name))
        m.addSeparator()
        m.addAction(theme.icon("show" if p.hidden else "hide"), "Unhide" if p.hidden else "Hide",
                    lambda: self._set_hidden_one(p))
        m.addAction(theme.icon("block"), "Ungroup…", self._ungroup)
        show_menu(m, pos)


@dataclass
class _PersonData:
    version: int
    photo_sections: list[Section]
    face_tiles: list[Tile] | None = None  # read when the faces tab is first shown
    suggestion_tiles: list[Tile] | None = None  # computed when the suggestions tab is first shown
    photos: list | None = None                  # the person's photos, newest first (the timeline groups them)
    make_tile: object = None                    # photo id -> its tile, shared by the month and year grids
    timeline_sections: list[Section] | None = None  # computed when the timeline tab is first shown
    undo_seq: int = 0                           # the window's undo count when this was worked out


class _CompanionCard(QFrame):
    """Someone who often appears with this person: their face, name, and how many photos they share."""

    clicked = Signal(str)   # the companion's name

    WIDTH = 96

    def __init__(self, c: Companion, who: str):
        super().__init__()
        self.name = c.name
        self.setObjectName("FaceRow")  # the hover and focus look of the other clickable rows
        self.setAttribute(Qt.WA_StyledBackground, True)
        theme.set_style(self, "#FaceRow:focus { border: 2px solid %(accent)s; }")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setFixedWidth(self.WIDTH)
        self.setToolTip(f"Show the photos with {who} and {c.name}")
        self.setAccessibleName(f"{c.name}, {plural(c.shared, 'photo')}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(2)
        av = QLabel()
        av.setPixmap(circle_pixmap(face_image(c.cover_face_id), 56))
        av.setAlignment(Qt.AlignHCenter)
        lay.addWidget(av)
        fm = QFontMetrics(self.font())
        nm = QLabel(fm.elidedText(c.name, Qt.ElideRight, self.WIDTH - 12))
        nm.setTextFormat(Qt.PlainText)
        nm.setAlignment(Qt.AlignHCenter)
        nm.setStyleSheet("font-weight: 600;")
        lay.addWidget(nm)
        cnt = label(plural(c.shared, "photo"), "Muted")
        cnt.setAlignment(Qt.AlignHCenter)
        cnt.setStyleSheet("font-size: 12px;")
        lay.addWidget(cnt)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit(self.name)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space) and not e.modifiers():
            self.clicked.emit(self.name)
            return
        super().keyPressEvent(e)


class OftenWith(QWidget):
    """A strip of the people who share the most photos with this person (see db.companions)."""

    chosen = Signal(str)

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 2, 28, 4)
        lay.setSpacing(2)
        lay.addWidget(label("Often with", "H2"))
        self.host = QWidget()
        self.row = QHBoxLayout(self.host)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(6)
        self.row.addStretch(1)
        strip = h_scroll(self.host, 112 + 12)
        strip.setFocusPolicy(Qt.NoFocus)  # Tab goes to the cards, not to the strip around them
        lay.addWidget(strip)
        self.cards: list[_CompanionCard] = []

    def set_companions(self, companions: list[Companion], who: str) -> None:
        for card in self.cards:
            card.setParent(None)
            card.deleteLater()
        self.cards = []
        for c in companions:
            card = _CompanionCard(c, who)
            card.clicked.connect(self.chosen.emit)
            self.row.insertWidget(self.row.count() - 1, card)
            self.cards.append(card)


class PersonPage(QWidget):
    TAB_PHOTOS, TAB_FACES, TAB_SUGGEST, TAB_TIMELINE = range(4)
    CACHE_SIZE = 8  # recently opened people kept in memory

    def __init__(self, ctx, owner: PeoplePage):
        super().__init__()
        self.ctx, self.owner = ctx, owner
        self.person_id: int | None = None
        self._cache: OrderedDict[int, _PersonData] = OrderedDict()
        # (person, version, the only photos shown or None) currently in the Photos grid
        self._shown: tuple | None = None
        self._shown_sug: tuple[int, int] | None = None  # same, for the suggestions grid
        self._shown_faces: tuple[int, int] | None = None  # same, for the faces grid
        self._shown_tl: tuple[int, int] | None = None  # same, for the timeline grid
        self._with_person: int | None = None  # whose "Often with" strip is up
        self._with_key: tuple[int, int] | None = None  # (person, version) it was last read for
        self._with_query = BackgroundQuery(self, lambda: self.ctx.db.path)
        # (person, tiles) left after a Yes/No: reused instead of recomputing every suggestion on each click.
        self._carry_sug: tuple[int, list[Tile]] | None = None
        self._sug_asked: _PersonData | None = None  # whose suggestions are being worked out
        self._sug_query = BackgroundQuery(self, lambda: self.ctx.db.path)
        # Least alike first: (person, {face: likeness}, the faces there were then). Kept while no face is new, so that
        # the faces stay where they are while the wrong ones are taken out.
        self._like: tuple[int, dict[int, float], frozenset] | None = None
        self._like_asked: tuple[int, frozenset] | None = None  # what is being worked out
        self._like_count = 0  # goes up with every answer
        self._like_failed = False
        self._like_query = BackgroundQuery(self, lambda: self.ctx.db.path)
        self.setObjectName("Page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        head = QHBoxLayout()
        head.setContentsMargins(16, 16, 28, 8)
        head.setSpacing(14)
        self.back_btn = back = QPushButton()
        theme.set_icon(back, "back", "text", 18)
        back.setProperty("flat", True)
        back.setToolTip("Back to People")
        back.setAccessibleName("Back to People")
        back.setCursor(Qt.PointingHandCursor)
        back.clicked.connect(owner.back)
        alt_left_goes_back(self, owner.back)
        head.addWidget(back, 0, Qt.AlignTop)
        self.avatar = QLabel()
        self.avatar.setFixedSize(76, 76)
        head.addWidget(self.avatar)
        col = QVBoxLayout()
        col.setSpacing(2)
        name_row = QHBoxLayout()
        self.name = TitleButton()
        self.name.clicked.connect(self._rename)
        name_row.addWidget(self.name)
        name_row.addStretch(1)
        col.addLayout(name_row)
        self.sub = label("", "Muted", wrap=True)  # a birthday makes it too long for a narrow window
        self.sub.setContentsMargins(8, 0, 0, 0)
        col.addWidget(self.sub)
        head.addLayout(col, 1)
        self.rename_btn = button("Rename", "edit")
        self.rename_btn.clicked.connect(self._rename)
        self.merge_btn = button("Merge with…", "merge")
        self.merge_btn.clicked.connect(self._merge)
        self.hide_btn = button("Hide", "hide")
        self.hide_btn.clicked.connect(self._toggle_hidden)
        more = button("", "more", tooltip="More")
        more.setAccessibleName("More")
        mm = QMenu(more)
        menu_action(mm, "photos", "Show in timeline", lambda: self.ctx.search_photos(self._p().name)
                    if self._p() and self._p().name else None)
        self.born_action = menu_action(mm, "edit", "Birthday…", self._birthday)
        mm.setToolTipsVisible(True)  # says why Birthday… is off
        self.split_action = menu_action(mm, "people", "Split…", self._split)
        menu_action(mm, "block", "Ungroup this person…", self._ungroup)
        more.setMenu(mm)
        self.export_btn = button("Export", "open_folder", tooltip="Export this person's photos")
        em = QMenu(self.export_btn)
        menu_action(em, "open_folder", "Export training set…", lambda: self.ctx.export_training(self.person_id))
        self.family_action = menu_action(em, "open_folder", "Export for family tree…",
                                         lambda: self.ctx.export_family(self.person_id))
        em.addSeparator()
        menu_action(em, "tag", "Write XMP sidecars", lambda: self.ctx.write_sidecars(person_id=self.person_id))
        self.export_btn.setMenu(em)
        self.head_btns = (self.rename_btn, self.merge_btn, self.hide_btn, self.export_btn, more)
        for b in self.head_btns:
            head.addWidget(b)
        self._hidden = False  # the person on the page is hidden from People
        lay.addLayout(head)
        self.born_line = BornLine(ctx)
        self.born_line.changed.connect(self._born_narrowed)
        lay.addWidget(self.born_line)

        self.often = OftenWith()
        self.often.chosen.connect(self._show_together)
        self.often.hide()
        lay.addWidget(self.often)

        tabs_row = QHBoxLayout()
        tabs_row.setContentsMargins(28, 6, 28, 8)
        self.tabs = Segmented(["Photos", "Faces", "Review suggestions", "Timeline"])
        self.tabs.changed.connect(self._tab_changed)
        tabs_row.addWidget(self.tabs)
        tabs_row.addStretch(1)
        self.play_btn = play_button()  # here, not in the header: that row is full in a narrow window
        self.play_btn.clicked.connect(self._slideshow)
        tabs_row.addWidget(self.play_btn)
        lay.addLayout(tabs_row)
        self.tab_hint = label("", "Muted", wrap=True)  # a line of its own: beside the button it had no room
        self.tab_hint.setContentsMargins(30, 0, 30, 8)
        lay.addWidget(self.tab_hint)

        self.face_tools = QWidget()  # the Faces tab only
        tools = QHBoxLayout(self.face_tools)
        tools.setContentsMargins(28, 0, 28, 8)
        tools.setSpacing(10)
        self.face_order = Segmented(["Newest first", "Least alike first"])
        self.face_order.setAccessibleName("Order of the faces")
        self.face_order.changed.connect(self._order_changed)
        tools.addWidget(self.face_order)
        self.comparing = label("", "Muted")
        tools.addWidget(self.comparing)
        tools.addStretch(1)
        self.split_btn = button("Split…", "people", tooltip="Look for different people among these faces")
        self.split_btn.clicked.connect(self._split)
        tools.addWidget(self.split_btn)
        self.face_tools.hide()
        lay.addWidget(self.face_tools)

        # selection bars
        self.photo_bar = SelectionBar()  # for the Photos and Timeline tabs
        self.copy_btn = self.photo_bar.add(button("Copy to folder…", "open_folder", tooltip="Copy or move these photos "
                                                                                            "to a folder on this PC"))
        self.copy_btn.clicked.connect(lambda: self._transfer(self._picked()))
        self.fav_btn = self.photo_bar.add(button("Favourite", "heart", tooltip="Mark these photos as favourites (or "
                                                                               "take them off again)"))
        self.fav_btn.clicked.connect(lambda: self._favorite(self._picked()))
        self.album_btn = self.photo_bar.add(button("Add to album…", "album", tooltip="Put these photos in an album"))
        self.album_btn.clicked.connect(lambda: self._add_to_album(self._picked()))
        self.date_btn = self.photo_bar.add(button("Change date…", "edit", tooltip="Say when these photos were taken"))
        self.date_btn.clicked.connect(lambda: self._change_date(self._picked()))
        self.recycle_btn = self.photo_bar.add(button("Delete…", "delete", danger=True,
                                                         tooltip="Move these photos to the Recycle Bin"))
        self.recycle_btn.clicked.connect(lambda: self._recycle(self._picked()))
        self.face_bar = SelectionBar()
        self.not_btn = self.face_bar.add(button("Not this person", "block"))
        self.not_btn.clicked.connect(self._not_person)
        self.face_bar.add(button("Move to…", "person")).clicked.connect(self._move_faces)
        self.cover_btn = self.face_bar.add(button("Use as profile photo", "star"))
        self.cover_btn.clicked.connect(self._set_cover)
        self.face_bar.add(button("Not a face", "close", tooltip="Hide this detection everywhere")) \
            .clicked.connect(self._not_a_face)
        self.sug_bar = SelectionBar()
        self.yes_btn = self.sug_bar.add(button("Yes, add", "check", primary=True))
        self.yes_btn.clicked.connect(self._accept_suggestions)
        self.no_btn = self.sug_bar.add(button("No, not them", "close"))
        self.no_btn.clicked.connect(self._reject_suggestions)
        bars = QVBoxLayout()
        bars.setContentsMargins(24, 0, 24, 6)
        bars.addWidget(self.photo_bar)
        bars.addWidget(self.face_bar)
        bars.addWidget(self.sug_bar)
        lay.addLayout(bars)

        self.stack = QStackedWidget()
        self.photos = TileGrid(tile_size=190, spacing=4)
        self.photos.activated.connect(self._open_photo)
        self.faces = TileGrid(tile_size=120, spacing=10)
        self.faces.activated.connect(self._open_face)
        self.faces.contextMenuRequested.connect(self._face_menu)
        self.faces.selectionChanged.connect(self._faces_sel)
        self.face_bar.cleared.connect(self.faces.clear_selection)
        self.suggest = TileGrid(tile_size=120, spacing=10)
        self.suggest.activated.connect(self._open_face)
        self.suggest.selectionChanged.connect(self._sug_sel)
        self.sug_bar.cleared.connect(self.suggest.clear_selection)
        self.timeline = TileGrid(tile_size=190, spacing=4)
        self.timeline.activated.connect(self._open_timeline)
        for g in (self.photos, self.timeline):
            g.drag_path = lambda t: t.data.path
            g.contextMenuRequested.connect(self._photo_menu)
            g.selectionChanged.connect(self._photos_sel)
            self.photo_bar.cleared.connect(g.clear_selection)
        for g in (self.photos, self.faces, self.suggest, self.timeline):
            self.stack.addWidget(g)
        lay.addWidget(self.stack, 1)

    # ---- data -----------------------------------------------------------------
    def keyPressEvent(self, e):
        if not back_key(self, e, self.owner.back):
            super().keyPressEvent(e)

    def _p(self):
        return self.ctx.db.person(self.person_id) if self.person_id else None

    def _data(self, person_id: int) -> "_PersonData":
        """Photo/face/suggestion tiles for a person, cached until the library data changes."""
        version = self.ctx.data_version
        data = self._cache.get(person_id)
        if data is None or data.version != version:
            db = self.ctx.db
            old = data
            photos = db.photos([person_id])
            tiles: dict = {}

            def make_tile(ph, tiles=tiles):
                t = tiles.get(ph.id)
                if t is None:
                    t = tiles[ph.id] = photo_tile(ph)
                return t

            data = _PersonData(
                version,
                month_sections(photos, make_tile),
                photos=photos, make_tile=make_tile)
            if self._carry_sug is not None and self._carry_sug[0] == person_id:
                data.suggestion_tiles = self._carry_sug[1]
            elif (old is not None and old.suggestion_tiles is not None and self.ctx.scanner.running
                  and old.undo_seq == getattr(self.ctx, "undo_seq", 0)):  # not after an undo
                # The scan changes the data every few seconds; working out the suggestions again each time compares
                # every unassigned face again. They are worked out again when the scan has ended.
                data.suggestion_tiles = old.suggestion_tiles
            data.undo_seq = getattr(self.ctx, "undo_seq", 0)
            self._cache[person_id] = data
        self._carry_sug = None
        self._cache.move_to_end(person_id)
        while len(self._cache) > self.CACHE_SIZE:
            self._cache.popitem(last=False)
        return data

    def refresh(self, reset_scroll: bool = False) -> bool:
        p = self._p()
        if p is None or p.face_count == 0:
            return False
        self.name.set_title(p.name or "Add a name", muted=not p.name)
        born = f"Born {dates.text(p.born, weekday=False)}".replace(" ", "\u00a0") if p.born else ""  # kept together
        self.sub.setText(f"{ctx_items(self.ctx, p.photo_count)} · {plural(p.face_count, 'face')}"
                         + (f" · {born}" if born else "") + (" · hidden from People" if p.hidden else ""))
        self.born_action.setEnabled(bool(p.name))
        self.born_action.setToolTip("Add or change their birthday" if p.name else "Name this person first")
        self.avatar.setPixmap(circle_pixmap(face_image(p.cover_face_id), 76))
        self._hidden = bool(p.hidden)
        self._fit_head()
        self.family_action.setEnabled(bool(p.name))  # a family tree needs a name
        self.split_action.setEnabled(p.face_count > 1)
        self.split_btn.setEnabled(p.face_count > 1)
        self.not_btn.setText(f"Not {button_text(p.name)}" if p.name else "Not this person")
        self.yes_btn.setText(f"Yes, it's {button_text(p.name)}" if p.name else "Yes, same person")

        data = self._data(p.id)
        if reset_scroll or self._shown is None or self._shown[0] != p.id:  # nothing stays selected from before
            self._clear_photos()
        if reset_scroll:
            self._like = None  # opened anew: the order is worked out afresh
            self.born_line.widen()
        self.born_line.look(p)
        self._show_photos(data, reset_scroll)
        if self.stack.currentIndex() == self.TAB_SUGGEST:
            self._show_suggestions(reset_scroll)
        else:
            self._update_suggest_tab(data)
        if self.stack.currentIndex() == self.TAB_TIMELINE:
            self._show_timeline(reset_scroll)
        elif self.stack.currentIndex() == self.TAB_FACES:
            self._show_faces(reset_scroll)
        self._photos_sel()  # the same photos can be selected, but no longer be favourites (undo, the viewer)
        self._update_companions(p)
        self._update_hint()
        self.play_btn.setEnabled(bool(self._shown_grid().flat))
        return True

    def _show_photos(self, data: "_PersonData", reset_scroll: bool = False):
        """The Photos tab: all of them, or only those dated before the birthday."""
        only = frozenset(self.born_line.ids) if self.born_line.narrowed else None
        shown = (self.person_id, data.version, only)
        if self._shown != shown or reset_scroll:
            self._shown = shown
            sections = data.photo_sections if only is None else only_tiles(data.photo_sections, only)
            self.photos.set_sections(sections, keep_scroll=not reset_scroll)

    def _born_narrowed(self, pressed: bool):
        if self.person_id is None:
            return
        if pressed:
            self._clear_photos()
            if self.born_line.narrowed and self.stack.currentIndex() != self.TAB_PHOTOS:
                self.tabs.set_current(self.TAB_PHOTOS)
                self._tab_changed(self.TAB_PHOTOS)
        self._show_photos(self._data(self.person_id), reset_scroll=pressed)
        self.play_btn.setEnabled(bool(self._shown_grid().flat))

    # ---- often with --------------------------------------------------------------
    def _update_companions(self, p):
        """The "Often with" strip. Unnamed people have none: a photo search needs both names. It is read on a
        pool thread (a person with thousands of photos), and shows when it is in."""
        if not p.name:
            self._with_query.cancel()
            self._with_person = self._with_key = None
            self.often.hide()
            return
        key = (p.id, self.ctx.data_version)
        if key == self._with_key:
            return
        if self._with_person != p.id:  # another person: not the previous one's strip while this is read
            self.often.hide()
            self.often.set_companions([], p.name)
            self._with_person = p.id
        self._with_key = key
        self._with_query.start(lambda db: db.companions(p.id),
                               lambda found: self._companions_loaded(p.id, p.name, found),
                               on_error=lambda: setattr(self, "_with_key", None))

    def _companions_loaded(self, person_id: int, name: str, found: list):
        if self.person_id != person_id:
            self._with_key = None  # not shown: read again when this person is opened
            return
        self.often.set_companions(found, name)
        self.often.setVisible(bool(found))
        # Cards made now would come after the grid in the Tab order; they are drawn above the tabs.
        before = self.born_line.button
        for card in self.often.cards:
            QWidget.setTabOrder(before, card)
            before = card

    def _show_together(self, other: str):
        p = self._p()
        if p is not None and p.name:
            self.ctx.show_search(f"{p.name}, {other}")  # the same as typing "A, B" in the Photos search

    def _show_faces(self, reset_scroll: bool = False):
        if self.person_id is None:
            return
        data = self._data(self.person_id)
        if data.face_tiles is None:
            data.face_tiles = [Tile(key=f.id, image=face_image(f.id), data=f, video=f.from_ms is not None)
                               for f, _ in self.ctx.db.faces_of_person(self.person_id)]
        scores = None
        if self.face_order.current() == 1:
            scores = self._likeness(self.person_id, frozenset(t.key for t in data.face_tiles))
        self.comparing.setText("" if self.face_order.current() != 1 else "Comparing faces…" if self._like_asked
                               else "Couldn't compare the faces. Choose the order again." if self._like_failed else "")
        shown = (self.person_id, data.version, scores is not None, self._like_count if scores is not None else 0)
        if self._shown_faces != shown or reset_scroll:
            # To the top for another person or another order; an action leaves the faces where they are.
            reset_scroll = (reset_scroll or self._shown_faces is None or self._shown_faces[0] != shown[0]
                            or self._shown_faces[2] != shown[2])
            self._shown_faces = shown
            sections = [Section(None, data.face_tiles)] if scores is None else _by_likeness(data.face_tiles, scores)
            self.faces.set_sections(sections, keep_scroll=not reset_scroll)

    def _likeness(self, person_id: int, faces: frozenset) -> dict[int, float] | None:
        """The likeness of this person's faces if it is known, and asks for it when it isn't or a face is new."""
        have = self._like if self._like is not None and self._like[0] == person_id else None
        if have is None or not faces <= have[2]:
            if self._like_asked != (person_id, faces):
                self._like_asked, self._like_failed = (person_id, faces), False
                self._like_query.start(lambda db: clustering.likeness(db, person_id),
                                       lambda found: self._compared(person_id, faces, found),
                                       on_error=self._not_compared)
        return have[1] if have is not None else None

    def _compared(self, person_id: int, faces: frozenset, scores: dict):
        self._like, self._like_asked = (person_id, scores, faces), None
        self._like_count += 1
        if person_id == self.person_id and self.stack.currentIndex() == self.TAB_FACES:
            self._show_faces()

    def _not_compared(self):
        self._like_asked, self._like_failed = None, True
        self.comparing.setText("Couldn't compare the faces. Choose the order again.")

    def _order_changed(self, order: int):
        self._like = None  # choosing the order again works it out again
        self._show_faces(reset_scroll=True)
        self._update_hint()

    def _split(self):
        if self.person_id is not None:
            self.owner.open_split(self.person_id)

    # ---- timeline ----------------------------------------------------------------
    def _show_timeline(self, reset_scroll: bool = False):
        """The person's photos by year, newest first; grouped when the tab is first looked at."""
        if self.person_id is None:
            return
        data = self._data(self.person_id)
        if data.timeline_sections is None:
            data.timeline_sections = year_sections(data.photos or [], data.make_tile)
            p = self._p()
            add_ages(data.timeline_sections, p.born if p else None)
        if self._shown_tl != (self.person_id, data.version) or reset_scroll:
            reset_scroll = reset_scroll or self._shown_tl is None or self._shown_tl[0] != self.person_id
            self._shown_tl = (self.person_id, data.version)
            self.timeline.set_sections(data.timeline_sections, keep_scroll=not reset_scroll)

    def _open_timeline(self, tile):
        ids = [t.key for t in self.timeline.flat]
        if tile.key in ids:  # a refresh can have taken it away while its menu was open
            self.ctx.open_viewer(ids, ids.index(tile.key), highlight_person=self.person_id)  # their face is marked

    def _show_suggestions(self, reset_scroll: bool = False):
        """Suggestions compare against every unassigned face, so they're only worked out when looked at, and on a pool
        thread. Until they are in, what this person showed before stays."""
        if self.person_id is None:
            return
        data = self._data(self.person_id)
        tiles, key = data.suggestion_tiles, (self.person_id, data.version)
        reset_scroll = reset_scroll or self._shown_sug is None or self._shown_sug[0] != self.person_id
        if tiles is None:
            self.suggest.set_empty("Looking for faces…", f"Comparing the unassigned faces with {self._who()}.")
            self._look_for_faces(self.person_id, data)
            if not reset_scroll:
                return
        else:
            self.suggest.set_empty("Nothing to review",
                                   f"There are no other unassigned faces that look like {self._who()}.")
        if self._shown_sug != key or reset_scroll:
            self._shown_sug = key if tiles is not None else None
            if reset_scroll:
                self.suggest.clear_selection()  # a face can be suggested for several people
            self.suggest.set_sections([Section(None, tiles or [])], keep_scroll=not reset_scroll)
        self._update_suggest_tab(data)

    def _look_for_faces(self, person_id: int, data: "_PersonData"):
        if self._sug_asked is not data:
            self._sug_asked = data
            self._sug_query.start(lambda db: clustering.suggestions(db, person_id),
                                  lambda found: self._suggested(person_id, data, found),
                                  on_error=lambda: self._not_suggested(person_id))

    def _suggested(self, person_id: int, data: "_PersonData", found: list[tuple[int, float]]):
        self._sug_asked = None
        data.suggestion_tiles = [Tile(key=fid, image=face_image(fid), badge=f"{round(score * 100)}%", tip=ALIKE)
                                 for fid, score in found]
        if person_id == self.person_id:
            if self.stack.currentIndex() == self.TAB_SUGGEST:
                self._show_suggestions()  # (looks again if the library changed meanwhile)
            elif self._cache.get(person_id) is data:  # it didn't change: the number on the tab is right
                self._update_suggest_tab(data)

    def _not_suggested(self, person_id: int):
        self._sug_asked = None
        if person_id == self.person_id:
            self.suggest.set_empty("Couldn't look for faces",
                                   "The library was busy. Choose this tab again to try once more.")

    def _update_suggest_tab(self, data: "_PersonData"):
        s_tiles = data.suggestion_tiles
        self.tabs.set_text(self.TAB_SUGGEST, f"Review suggestions ({len(s_tiles)})" if s_tiles else "Review suggestions")

    def _update_hint(self):
        p = self._p()
        who = (p.name if p and p.name else "this person")
        i = self.stack.currentIndex()
        faces = (f"The faces that look least like {who} come first. Select any that aren't {who} and choose “Not "
                 f"{who}” or “Move to…”." if self.face_order.current() == 1 else
                 f"Every face grouped as {who}. Select any that aren't {who} and choose “Not {who}” or “Move to…”.")
        self.tab_hint.setText([
            "",
            faces,
            f"Unassigned faces that might be {who}. Select the right ones and confirm. {ALIKE}",
            f"The photos of {who} by year, newest first. Click one to open it with {who}'s face marked.",
        ][i])
        self.tab_hint.setVisible(bool(self.tab_hint.text()))
        self.face_tools.setVisible(i == self.TAB_FACES)
        self.play_btn.setVisible(i in (self.TAB_PHOTOS, self.TAB_TIMELINE))  # the face tabs show no photos
        self.photo_bar.setVisible(i in (self.TAB_PHOTOS, self.TAB_TIMELINE) and bool(self._picked()))
        self.face_bar.setVisible(i == self.TAB_FACES and bool(self.faces.selected))
        self.sug_bar.setVisible(i == self.TAB_SUGGEST and bool(self.suggest.selected))

    def _tab_changed(self, i: int):
        # What is selected on one tab isn't seen on the other: start afresh.
        self._clear_photos()
        self.stack.setCurrentIndex(i)
        if i != self.TAB_PHOTOS and self.born_line.narrowed:  # leaving the tab ends it
            self.born_line.widen()
            self._show_photos(self._data(self.person_id))
        if i == self.TAB_SUGGEST:
            self._show_suggestions()
        elif i == self.TAB_TIMELINE:
            self._show_timeline()
        elif i == self.TAB_FACES:
            self._show_faces()
        self._update_hint()
        self.play_btn.setEnabled(bool(self._shown_grid().flat))

    # ---- header actions -------------------------------------------------------
    def _rename(self):
        result = dialogs.rename_person(self, self.ctx.db, self.person_id)
        if result is not None:
            self.person_id = result  # differs if it was merged into an existing person
            self.ctx.data_changed(photos=False)

    def _merge(self):
        target = dialogs.merge_into(self, self.ctx.db, self.person_id)
        if target is not None:
            self.person_id = target
            self.ctx.data_changed(photos=False)

    def _birthday(self):
        if edit_birthday(self, self.ctx, self.person_id):
            self.ctx.data_changed(photos=False)

    def _who(self) -> str:
        p = self._p()
        return p.name if p and p.name else "this person"

    def _toggle_hidden(self):
        p = self._p()
        if p:
            with self.ctx.db.undoable(f"{'Unhide' if p.hidden else 'Hide'} {p.display_name}"):
                self.ctx.db.set_hidden(p.id, not p.hidden)
            self.ctx.data_changed(photos=False)

    def _ungroup(self):
        if dialogs.confirm(self, "Ungroup", "Dissolve this group? Its faces become unassigned and the name is "
                           "removed." + dialogs.undo_hint(self), ok_text="Ungroup", danger=True):
            with self.ctx.db.undoable(f"Ungroup {self._who()}"):
                self.ctx.db.ungroup_person(self.person_id)
            self.owner.back()
            self.ctx.data_changed(photos=False)

    # ---- photos / faces -------------------------------------------------------
    def _open_photo(self, tile):
        ids = [t.key for t in self.photos.flat]
        if tile.key in ids:  # a refresh can have taken it away while its menu was open
            self.ctx.open_viewer(ids, ids.index(tile.key))

    def _shown_grid(self) -> TileGrid:
        """The photos a slideshow plays: the Timeline's on that tab, else those of the Photos tab."""
        return self.timeline if self.stack.currentIndex() == self.TAB_TIMELINE else self.photos

    def _slideshow(self):
        self.ctx.open_slideshow(ids_to_play(self._shown_grid()))

    def _picked(self) -> list[Tile]:
        """The photos selected on the Photos or Timeline tab, whichever is shown."""
        return (self.timeline if self.stack.currentIndex() == self.TAB_TIMELINE else self.photos).selected_tiles()

    def _photos_sel(self):
        tiles = self._picked()
        self.photo_bar.update_count(len(tiles))
        self._fit_bar()  # the favourite button says what it would do now
        self._update_hint()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_head()
        self._fit_bar()

    def _fit_head(self):
        """A narrow window has no room for the header's button labels beside a name and a birthday: icons then."""
        texts = (("Rename", self.rename_btn), ("Merge with…", self.merge_btn),
                 ("Unhide" if self._hidden else "Hide", self.hide_btn))
        for text, b in texts:
            b.setText(text)
            b.setAccessibleName(text)
            b.setToolTip("")
        # 240 for the name and what is under it, 44 beside the row and 14 between two things.
        need = sum(w.sizeHint().width() + 14 for w in (self.back_btn, self.avatar, *self.head_btns)) + 240 + 44
        if need > self.width():
            for text, b in texts:
                b.setText("")
                b.setToolTip(text)

    def _fit_bar(self):
        """The photo bar's labels, shorter ones when the full ones don't fit (the tooltips say the same)."""
        tiles = self._picked()
        all_fav = bool(tiles) and all(t.fav for t in tiles)
        fav = "Remove favourite" if all_fav else "Favourite"
        self.copy_btn.setText("Copy to folder…")
        self.album_btn.setText("Add to album…")
        self.fav_btn.setText(fav)
        self.fav_btn.setAccessibleName(fav)
        bar = self.photo_bar
        items = [bar.close_btn, bar.text, *(bar.actions.itemAt(i).widget() for i in range(bar.actions.count()))]
        # From the size hints: the layout counts nothing for a button that hasn't been shown yet. 48 is the space
        # beside the bar, 20 inside it, 6 between two things.
        narrow = sum(w.sizeHint().width() + 6 for w in items) + 20 + 48 > self.width()
        if narrow:
            self.copy_btn.setText("Copy…")
            self.album_btn.setText("Album…")
            self.fav_btn.setText("")
        theme.set_icon(self.fav_btn, "heart_fill" if narrow and all_fav else "heart", "text", 16)

    def _clear_photos(self):
        self.photos.clear_selection()
        self.timeline.clear_selection()

    def _transfer(self, tiles: list):
        if tiles and self.ctx.copy_photos([t.key for t in tiles], {t.key: t.data.path for t in tiles}):
            self._clear_photos()

    def _favorite(self, tiles: list):
        if tiles:
            self.ctx.toggle_favorites([t.key for t in tiles])
            self._photos_sel()  # the button now offers the opposite

    def _add_to_album(self, tiles: list):
        if tiles and self.ctx.add_to_album([t.key for t in tiles]):
            self._clear_photos()

    def _recycle(self, tiles: list):
        if tiles and self.ctx.recycle_photos(tiles):
            self._clear_photos()

    def _change_date(self, tiles: list):
        if not tiles:
            return
        from .date_dialog import change_date  # only when it is asked for

        if change_date(self, self.ctx, [t.key for t in tiles]):
            self._clear_photos()

    def _photo_menu(self, tile, pos):
        picked = self._picked() or [tile]
        all_fav = all(t.fav for t in picked)
        m = QMenu(self)
        menu_action(m, "show", "Open", lambda: (self._open_timeline if self.stack.currentIndex() == self.TAB_TIMELINE
                                                else self._open_photo)(tile))
        menu_action(m, "open_folder", "Show in folder", lambda: show_in_explorer(tile.data.path))
        menu_action(m, "photos", "Open with default app", lambda: open_default(tile.data.path))
        m.addSeparator()
        menu_action(m, "tag", "Copy path" if len(picked) == 1 else "Copy paths",
                    lambda: QGuiApplication.clipboard().setText("\n".join(unparked(t.data.path) for t in picked)))
        menu_action(m, "open_folder", "Copy to folder…", lambda: self._transfer(picked))
        menu_action(m, "heart_fill" if all_fav else "heart", "Remove from favourites" if all_fav else
                    "Add to favourites", lambda: self._favorite(picked))
        menu_action(m, "album", "Add to album…", lambda: self._add_to_album(picked))
        menu_action(m, "edit", "Change date…", lambda: self._change_date(picked))
        m.addSeparator()
        menu_action(m, "delete", "Move to Recycle Bin…", lambda: self._recycle(picked))
        show_menu(m, pos)

    def _open_face(self, tile):
        f = self.ctx.db.face(tile.key)
        if f:
            self.ctx.open_viewer([f.photo_id], 0, highlight_face=f.id)

    def _faces_sel(self):
        n = len(self.faces.selected)
        self.face_bar.update_count(n, "faces selected" if n != 1 else "face selected")
        self.cover_btn.setEnabled(n == 1)
        self._update_hint()

    def _sug_sel(self):
        n = len(self.suggest.selected)
        self.sug_bar.update_count(n, "faces selected" if n != 1 else "face selected")
        self._update_hint()

    def _face_ids(self) -> list[int]:
        return [t.key for t in self.faces.selected_tiles()]

    def _not_person(self):
        ids = self._face_ids()
        with self.ctx.db.undoable(f"Take {plural(len(ids), 'face')} away from {self._who()}"):
            self.ctx.db.unassign_faces(ids)
        self.faces.clear_selection()
        self.ctx.data_changed(photos=False)

    def _move_faces(self):
        ids = self._face_ids()
        db = self.ctx.db
        with db.undoable(f"Move {plural(len(ids), 'face')}") as step:  # a new name makes a person first
            target = dialogs.pick_person(self, db, title="Move to…", exclude={self.person_id},
                                         hint=f"Who is in the {plural(len(ids), 'selected face')}?")
            if target is not None:
                t = db.person(target)
                step.label = f"Move {plural(len(ids), 'face')} to {t.display_name if t else 'another person'}"
                db.assign_faces(ids, target)
        if target is not None:
            self.faces.clear_selection()
            self.ctx.data_changed(photos=False)

    def _set_cover(self):
        ids = self._face_ids()
        if len(ids) == 1:
            with self.ctx.db.undoable(f"Change the profile photo of {self._who()}"):
                self.ctx.db.set_cover(self.person_id, ids[0])
            self.faces.clear_selection()
            self.ctx.data_changed(photos=False)

    def _not_a_face(self):
        ids = self._face_ids()
        with self.ctx.db.undoable(f"Mark {plural(len(ids), 'face')} as not a face"):
            self.ctx.db.ignore_faces(ids)
        self.faces.clear_selection()
        self.ctx.data_changed(photos=False)

    def _face_menu(self, tile, pos):
        m = QMenu(self)
        m.addAction(theme.icon("show"), "Open photo", lambda: self._open_face(tile))
        m.addSeparator()
        m.addAction(theme.icon("block"), self.not_btn.text(), self._not_person)
        m.addAction(theme.icon("person"), "Move to…", self._move_faces)
        a = m.addAction(theme.icon("star"), "Use as profile photo", self._set_cover)
        a.setEnabled(len(self.faces.selected) == 1)
        m.addAction(theme.icon("close"), "Not a face", self._not_a_face)
        show_menu(m, pos)

    def _accept_suggestions(self):
        ids = [t.key for t in self.suggest.selected_tiles()]
        with self.ctx.db.undoable(f"Add {plural(len(ids), 'face')} to {self._who()}"):
            self.ctx.db.assign_faces(ids, self.person_id)
        self._answered(ids)

    def _reject_suggestions(self):
        ids = [t.key for t in self.suggest.selected_tiles()]
        with self.ctx.db.undoable(f"Say {plural(len(ids), 'face')} {'is' if len(ids) == 1 else 'are'} not "
                                  f"{self._who()}"):
            self.ctx.db.reject_faces(ids, self.person_id)
        self._answered(ids)

    def _answered(self, ids: list[int]):
        """After Yes/No, the other suggestions stand: keep them rather than recompute all of them (it
        compares against every unassigned face)."""
        cached = self._cache.get(self.person_id)
        done = set(ids)
        if cached is not None and cached.suggestion_tiles is not None:
            self._carry_sug = (self.person_id, [t for t in cached.suggestion_tiles if t.key not in done])
        else:  # they are being worked out again (and are once more, with this answer): only these go now
            self.suggest.set_sections([Section(None, [t for t in self.suggest.flat if t.key not in done])])
        self.suggest.clear_selection()
        self.ctx.data_changed(photos=False)
        self._carry_sug = None


def _by_likeness(tiles: list[Tile], scores: dict[int, float]) -> list[Section]:
    """The faces that look least like the person first, with how alike they look; photos and videos apart. Those that
    can't be compared come last."""
    def order(some: list[Tile]) -> list[Tile]:
        known = sorted((t for t in some if t.key in scores), key=lambda t: scores[t.key])
        return ([replace(t, badge=f"{max(0, round(scores[t.key] * 100))}%") for t in known]
                + [t for t in some if t.key not in scores])

    videos = [t for t in tiles if t.video]
    if not videos:
        return [Section(None, order(tiles))]
    photos = [t for t in tiles if not t.video]
    return [Section("Photos", order(photos), plural(len(photos), "face")),
            Section("Videos", order(videos), plural(len(videos), "face"))]
