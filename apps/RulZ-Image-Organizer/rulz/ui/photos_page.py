"""The main timeline: every photo, grouped by month, searchable by person, expression and direction."""
from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timedelta
from datetime import time as dtime

from PySide6.QtCore import QSize, QStringListModel, Qt, QTimer
from PySide6.QtGui import QFontMetrics, QGuiApplication, QIcon
from PySide6.QtWidgets import QCompleter, QHBoxLayout, QLineEdit, QMenu, QPushButton, QVBoxLayout, QWidget

from .. import attributes, config, places, rulz_sendto
from .. import search as search_module
from ..scanner import unparked
from ..search import search
from . import dialogs, theme
from .bgquery import BackgroundQuery
from .common import (SelectionBar, button, circle_pixmap, face_image, h_scroll, label, media_count, menu_action,
                     month_sections, only_tiles, open_default, photo_tile, plural, show_in_explorer, show_menu)
from .date_dialog import change_date
from .onthisday import OnThisDayRow
from .slideshow import ids_to_play, play_button
from .tilegrid import TileGrid

OTD_HIDDEN_KEY = "otd_hidden_on"   # library setting: the date (ISO) the On this day row was closed

# (chip label, search phrase from attributes.SEARCH_TERMS)
EXPRESSION_CHIPS = [("Smiling", "smiling"), ("Neutral", "neutral"), ("Surprised", "surprised"), ("Sad", "sad"),
                    ("Angry", "angry"), ("Scared", "scared")]
DIRECTION_CHIPS = [("Facing camera", "facing camera"), ("Facing left", "facing left"),
                   ("Facing right", "facing right"), ("Looking up", "looking up"), ("Looking down", "looking down"),
                   ("Side profile", "side profile"), ("Head tilted", "head tilted")]
POSE_CHIPS = [("Standing", "standing"), ("Sitting", "sitting"), ("Lying down", "lying down"),
              ("Arms raised", "arms raised")]


SEND_TIP = ("Ask the launcher to open these photos in RulZ Image Preparer. "
            "Nothing is moved or copied.")
COPY_TIP = "Copy or move these photos to a folder on this PC"
RECYCLE_TIP = "Move these photos to the Recycle Bin"
DATE_TIP = "Say when these photos were really taken. The files are not changed."
XMP_TIP = "Write the names in these photos to .xmp files next to them, for other photo programs"


class _TermCompleter(QCompleter):
    """Completes the comma-separated term being typed ("Mom smiling, Da" offers names for "Da") and keeps the
    terms before it when a name is chosen."""

    # The terms before the one being typed. Kept from the typing: when a name is chosen, Qt puts it in the box and
    # asks for it again, and the box can't tell a comma in that name from one between two terms.
    _head = ""
    _QUOTED = re.compile(r"\b(?:album|place):\s*[\"\u201c][^\"\u201d]*[\"\u201d]?\s*$", re.IGNORECASE)

    def splitPath(self, path: str) -> list[str]:
        name = self._QUOTED.search(path)  # a comma in album:"Rome, May" is part of the name
        cut = path.rfind(",", 0, name.start() if name else len(path))
        self._head = path[:max(cut, 0)].strip()
        return [path[cut + 1:].strip()]

    def pathFromIndex(self, index) -> str:
        name = super().pathFromIndex(index)
        return f"{self._head}, {name}" if self._head else name


class PhotosPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.setObjectName("Page")
        self.dirty = True
        # Photos and their tiles, built once per library data version: a search edit, an AI result or a chip
        # only filters this (building 50,000 tiles took most of a second on the GUI thread, every time).
        self._cache_version = -1
        self._cache_state = None  # Database.state() when the photos were read
        self._cache_photos: list = []
        self._cache_known: dict = {}  # what they were made of (Database.photos)
        self._cache_tiles: dict = {}
        self._cache_all = None  # the unfiltered month sections
        self._names_from, self._names = None, []  # what the search box offers, and what that was made from
        self._waiting_places = False  # a search is waiting for the background work that works out the places
        # On this day is read on a pool thread; these say what it was last read for and what it found.
        self._otd_key = None
        self._otd_groups: list = []
        self._otd_closed = None  # the date the user closed the row (also kept in the library settings)
        self._otd_query = BackgroundQuery(self, lambda: self.ctx.db.path)
        self._otd_wanted = False
        self._midnight = QTimer(self, singleShot=True)  # the row's date changes at midnight
        self._midnight.timeout.connect(self._new_day)
        self._arm_midnight()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        top = QHBoxLayout()
        top.setContentsMargins(28, 22, 28, 10)
        top.setSpacing(12)
        title = label("Photos", "PageTitle")
        self.count = label("", "Muted")
        top.addWidget(title)
        top.addWidget(self.count, 0, Qt.AlignBottom)
        top.addStretch(1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search people, expressions & AI tags, e.g. “Mom smiling, Dad”")
        self.search.setToolTip("Words in one group describe one face; separate groups with commas.\n"
                               "Examples:  smiling   ·   Mom facing left   ·   Mom smiling, Dad   ·   looking down\n"
                               "Dates:  2019   ·   june 2019   ·   Mom 2010-2014   ·   on this day\n"
                               "Ages (with birthdays):  Mom age 3   ·   Mom aged 3 to 5\n"
                               "Also:  favourites   ·   album:Wedding   ·   Mom, album:\"Grandma's 90th\"\n"
                               "Other words search the AI results: AI tags, and what you had the AI look for "
                               "(AI ▸ Look for something).")
        self.search.setClearButtonEnabled(True)
        search_icon = self.search.addAction(theme.icon("search", theme.C["muted"], 16), QLineEdit.LeadingPosition)
        search_icon.setProperty("_rulzThemeIcon", "search|muted|16")
        self.search.setMinimumWidth(200)  # gives way in a narrow window, where the row's buttons need the room
        self.search.setMaximumWidth(380)
        self.search.setAcceptDrops(False)  # a photo dragged over it would leave its file name there
        self.names = QStringListModel()
        comp = _TermCompleter(self.names, self)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        comp.setFilterMode(Qt.MatchContains)
        self.search.setCompleter(comp)
        top.addWidget(self.search, 100)  # the free width is the search box's up to its full size, then the stretch's
        self.filter_btn = button("Filters", "filter")
        self.filter_btn.setCheckable(True)
        self.filter_btn.toggled.connect(self._show_filters)
        top.addWidget(self.filter_btn)
        self.ai_btn = button("AI", "tag", tooltip="Tag photos with a vision AI model, or have it look for something")
        self.ai_menu = QMenu(self)
        menu_action(self.ai_menu, "search", "Look for something…", lambda: self._ai("look"))
        menu_action(self.ai_menu, "tag", "Tag photos with AI…", lambda: self._ai("tag"))
        self.ai_menu.addSeparator()
        menu_action(self.ai_menu, "settings", "AI settings…", self._ai_settings)
        self.ai_btn.setMenu(self.ai_menu)
        top.addWidget(self.ai_btn)
        self.play_btn = play_button()
        self.play_btn.clicked.connect(lambda: self.ctx.open_slideshow(ids_to_play(self.grid)))
        top.addWidget(self.play_btn)
        lay.addLayout(top)

        self.note = label("", "Muted", wrap=True)  # what the search did that may surprise: a name taken as a person
        self.note.setContentsMargins(30, 0, 30, 8)
        self.note.hide()
        lay.addWidget(self.note)

        self.filters = QWidget()
        fl = QVBoxLayout(self.filters)
        fl.setContentsMargins(28, 0, 28, 10)
        fl.setSpacing(6)
        self.chips: dict[str, list[QPushButton]] = {}
        for title, chips in (("Expression", EXPRESSION_CHIPS), ("Direction", DIRECTION_CHIPS), ("Pose", POSE_CHIPS)):
            row = QHBoxLayout()
            row.setSpacing(6)
            lb = label(title, "Muted")
            lb.setFixedWidth(78)
            row.addWidget(lb)
            group: list[QPushButton] = []
            for text, phrase in chips:
                b = QPushButton(text)
                b.setObjectName("Chip")
                b.setCheckable(True)
                b.setCursor(Qt.PointingHandCursor)
                b.setProperty("phrase", phrase)
                if "left" in phrase or "right" in phrase:
                    b.setToolTip(f"Head turned towards the {'left' if 'left' in phrase else 'right'} side of the photo")
                b.clicked.connect(lambda checked, b=b, g=group: self._chip_clicked(b, g))
                row.addWidget(b)
                group.append(b)
            row.addStretch(1)
            if title == "Expression":
                clear = button("Clear filters", flat=True)
                clear.clicked.connect(self._clear_chips)
                row.addWidget(clear)
            self.chips[title] = group
            fl.addLayout(row)
        # No people at all, or people to leave out: a chip for each, and clicking it brings their photos back.
        # The chips scroll sideways when there are many.
        self._left_out: list[int] = []   # person ids, in the order they were picked
        self._left_out_shown: list = []  # what the chips were made for
        row = QHBoxLayout()
        row.setSpacing(6)
        lb = label("People", "Muted")
        lb.setFixedWidth(78)
        row.addWidget(lb)
        self.no_people = QPushButton("No people")
        self.no_people.setObjectName("Chip")
        self.no_people.setCheckable(True)
        self.no_people.setCursor(Qt.PointingHandCursor)
        self.no_people.setToolTip("Only photos in which no face was found")
        self.no_people.clicked.connect(lambda: self.refresh())
        row.addWidget(self.no_people)
        self.leave_out_btn = button("Leave out person…", "add_person", tooltip="Hide every photo this person is in")
        self.leave_out_btn.clicked.connect(self._pick_left_out)
        row.addWidget(self.leave_out_btn)
        host = QWidget()
        self.left_out_row = QHBoxLayout(host)
        self.left_out_row.setContentsMargins(0, 0, 0, 0)
        self.left_out_row.setSpacing(6)
        self.left_out_row.addStretch(1)
        self.left_out_area = h_scroll(host, 46)
        self.left_out_area.hide()
        row.addWidget(self.left_out_area, 1)
        row.addStretch(0)
        fl.addLayout(row)
        hint = label("Filters apply to the people you search for (or anyone, if the search is empty). "
                     "All of these are estimated automatically and won't always be right. Standing and "
                     "sitting need the person's ankles in the photo. People are found by their faces, so someone seen from behind can be missed.",
                     "Muted", wrap=True)
        hint.setStyleSheet("font-size: 12px;")
        fl.addWidget(hint)
        self.filters.hide()
        lay.addWidget(self.filters)

        self.sel_bar = SelectionBar()
        self.sel_bar.add(button("Show in folder", "open_folder")).clicked.connect(self._show_selected)
        self.sel_bar.add(button("Copy paths", "tag")).clicked.connect(self._copy_paths)
        self.copy_btn = self.sel_bar.add(button("Copy to folder…", "open_folder", tooltip=COPY_TIP))
        self.copy_btn.clicked.connect(lambda: self._transfer(self.grid.selected_tiles()))
        self.send_btn = self.sel_bar.add(button("Send to Image Preparer", "open_folder", tooltip=SEND_TIP))
        self.send_btn.clicked.connect(self._send)
        self.send_btn.setVisible(False)  # only while the launcher is there: looked at when the selection changes
        self.xmp_btn = self.sel_bar.add(button("Write XMP sidecars", "tag", tooltip=XMP_TIP))
        self.xmp_btn.clicked.connect(lambda: self._sidecars(self.grid.selected_tiles()))
        self.fav_btn = self.sel_bar.add(button("Favourite", "heart",
                                               tooltip="Mark these photos as favourites (or take them off again)"))
        self.fav_btn.clicked.connect(lambda: self._favorite(self.grid.selected_tiles()))
        self.sel_bar.add(button("Add to album…", "album", tooltip="Put these photos in an album")
                         ).clicked.connect(lambda: self._add_to_album(self.grid.selected_tiles()))
        self.date_btn = self.sel_bar.add(button("Change date…", "edit", tooltip=DATE_TIP))
        self.date_btn.clicked.connect(lambda: self._change_date(self.grid.selected_tiles()))
        look = self.sel_bar.add(button("Look for…", "search", tooltip="Have the AI look for something in these photos"))
        look.setProperty("tip", "Have the AI look for something in these photos.")
        look.clicked.connect(lambda: self._ai("look"))
        tag = self.sel_bar.add(button("Tag with AI", "tag", tooltip="Have the AI tag these photos"))
        tag.setProperty("tip", "Have the AI tag these photos.")
        tag.clicked.connect(lambda: self._ai("tag"))
        self._ai_buttons = (look, tag)
        self.recycle_btn = self.sel_bar.add(button("", "delete", danger=True, tooltip=RECYCLE_TIP))
        self.recycle_btn.setAccessibleName("Move to Recycle Bin")
        self.recycle_btn.clicked.connect(lambda: self._recycle(self.grid.selected_tiles()))
        bar_wrap = QHBoxLayout()
        bar_wrap.setContentsMargins(24, 0, 24, 6)
        bar_wrap.addWidget(self.sel_bar)
        lay.addLayout(bar_wrap)

        self.otd = OnThisDayRow()
        self.otd.seeAll.connect(lambda: self.ctx.show_search("on this day"))
        self.otd.dismissed.connect(self._close_on_this_day)
        self.otd.opened.connect(lambda ids, i: self.ctx.open_viewer(ids, i))
        self.otd_play = play_button(flat=True)  # beside "See all": the row's photos, all years
        self.otd_play.setEnabled(True)  # the row is only shown when it has photos
        self.otd_play.clicked.connect(lambda: self.ctx.open_slideshow(list(self.otd.ids)))
        head = self.otd.layout().itemAt(0).layout()
        head.insertWidget(head.indexOf(self.otd.see_btn), self.otd_play)
        self.otd_box = QWidget()
        otd_lay = QVBoxLayout(self.otd_box)
        otd_lay.setContentsMargins(24, 0, 24, 8)
        otd_lay.addWidget(self.otd)
        self.otd_box.hide()
        lay.addWidget(self.otd_box)

        self.grid = TileGrid(tile_size=190, spacing=4)
        self.grid.drag_path = lambda t: t.data.path
        self.grid.activated.connect(self._open)
        self.grid.contextMenuRequested.connect(self._menu)
        self.grid.selectionChanged.connect(self._sel_changed)
        self.sel_bar.cleared.connect(self.grid.clear_selection)
        lay.addWidget(self.grid, 1)

        self._search_timer = QTimer(self, singleShot=True, interval=250)
        self._search_timer.timeout.connect(self.refresh)
        self.search.textChanged.connect(lambda: self._search_timer.start())

    # ---- filters -------------------------------------------------------------
    def _show_filters(self, on: bool):
        # The button and the panel agree; active filters stay on, and the button says how many ("Filters (1)").
        self.filters.setVisible(on)

    def _chip_clicked(self, chip: QPushButton, group: list[QPushButton]):
        for other in group:  # one choice per row; clicking the active chip turns it off
            if other is not chip:
                other.setChecked(False)
        self.refresh()

    def _clear_chips(self):
        for group in self.chips.values():
            for b in group:
                b.setChecked(False)
        self._left_out = []
        self.no_people.setChecked(False)
        self.refresh()

    def _pick_left_out(self):
        pid = dialogs.pick_person(self, self.ctx.db, title="Leave out a person", exclude=set(self._left_out),
                                  allow_new=False, hint="Photos with this person will not be shown.")
        if pid is not None and pid not in self._left_out:
            self._left_out.append(pid)
            self.refresh()

    def _bring_back(self, person_id: int):
        self._left_out = [i for i in self._left_out if i != person_id]
        self.refresh()

    def _update_left_out(self):
        """The chips of the people left out, made again only when something in them changed. Someone who is gone from
        the library (merged into another person, or their group dissolved) is no longer left out."""
        people = [p for p in (self.ctx.db.person(i) for i in self._left_out) if p is not None]
        self._left_out = [p.id for p in people]
        shown = [(p.id, p.display_name, p.cover_face_id) for p in people]
        if shown == self._left_out_shown:
            return
        self._left_out_shown = shown
        while self.left_out_row.count() > 1:
            w = self.left_out_row.takeAt(0).widget()
            w.hide()
            w.deleteLater()  # not at once: this may run from the chip's own click
        for pid, name, cover in shown:
            b = QPushButton()
            b.setObjectName("Chip")
            b.setCursor(Qt.PointingHandCursor)
            b.setIcon(QIcon(circle_pixmap(face_image(cover), 20)))
            b.setIconSize(QSize(20, 20))
            short = QFontMetrics(b.font()).elidedText(name, Qt.ElideRight, 160)
            b.setText(short.replace("&", "&&") + "  ✕")
            b.setToolTip(f"Show photos with {name} again")
            b.setAccessibleName(f"{name} is left out. Show their photos again")
            b.clicked.connect(lambda _=False, i=pid: self._bring_back(i))
            self.left_out_row.insertWidget(self.left_out_row.count() - 1, b)
        self.left_out_area.setVisible(bool(shown))

    def _active_phrases(self) -> list[str]:
        return [b.property("phrase") for g in self.chips.values() for b in g if b.isChecked()]

    # ---- data ----------------------------------------------------------------
    def refresh(self):
        self.dirty = False
        db = self.ctx.db
        self.update_names()
        photos, tiles = self._photos_and_tiles()
        text = self.search.text().strip()
        phrases = self._active_phrases()
        self._update_left_out()
        no_people = self.no_people.isChecked()
        active = len(phrases) + len(self._left_out) + no_people
        self.filter_btn.setText(f"Filters ({active})" if active else "Filters")
        try:
            result = search(db, text, [attributes.SEARCH_TERMS[p] for p in phrases], places_limit=places.WINDOW_LIMIT,
                            leave_out=self._left_out, no_people=no_people)
        except places.NotReady:
            # A big library whose places are not worked out yet: the background work does it (not this thread), and
            # this search is made again when it is done.
            self._waiting_places = True
            self.note.setVisible(False)
            self.grid.set_sections([])
            self.play_btn.setEnabled(False)
            self.count.setText("")
            self.grid.set_empty("Working out where your photos were taken…",
                                "This search needs the places of your photos. It can take a moment the first time; "
                                "the result appears by itself.")
            self._update_on_this_day(False)
            self.ctx.ensure_places()
            return
        self._waiting_places = False
        wanted = result.photo_ids
        self.note.setText(result.note or "")
        self.note.setVisible(bool(result.note))
        # A new search starts at the top; the same search refreshed (AI results coming in) stays where it was.
        this_search = (text, phrases, list(self._left_out), no_people)
        same = this_search == getattr(self, "_shown_search", None)
        self._shown_search = this_search
        if wanted is None:
            if self._cache_all is None:
                self._cache_all = month_sections(photos, tiles)
            sections = self._cache_all
        elif self._cache_all is not None:
            sections = only_tiles(self._cache_all, wanted)
        else:  # (only the tiles this search shows are made)
            sections = month_sections([p for p in photos if p.id in wanted], tiles)
        self.grid.set_sections(sections, keep_scroll=wanted is None or same)
        shown = self.grid.flat
        self.play_btn.setEnabled(bool(shown))
        self._sel_changed()  # the same photos can be selected, but no longer be favourites (undo, the viewer)
        self.count.setText(media_count(len(shown), sum(t.video for t in shown)) if shown else "")
        if not shown:
            if result.problem:
                self.grid.set_empty("No matching photos", f"{result.problem} {result.hint}" if result.hint
                                    else result.problem)
            elif result.hint:
                self.grid.set_empty("No matching photos", result.hint)
            elif wanted is not None:
                self.grid.set_empty("No matching photos",
                                    "No faces match this search. Try fewer filters, or check that the people "
                                    "you're looking for are named on the People page.")
            elif not db.folders():
                self.grid.set_empty("Your library is empty",
                                    "Go to Library and add a folder with photos. RulZ will find them and "
                                    "organize everyone in them automatically.")
            else:
                self.grid.set_empty("Looking for photos…", "Photos will appear here as soon as they're found.")
        self._otd_wanted = wanted is None and not text and bool(shown)
        self._update_on_this_day(self._otd_wanted)

    def places_ready(self) -> bool:
        """The places are worked out (or can't be): search again if a search was waiting for them. Whatever goes
        wrong in that search, the waiting message does not stay. True: a search was waiting."""
        if not self._waiting_places:
            return False
        self._waiting_places = False
        try:
            self.refresh()
        except Exception:  # a busy library: say so; the next refresh tries again
            self._waiting_places = True
            self.places_failed()
        return True

    def places_failed(self):
        """The background work could not work the places out (a busy library): say so. The next refresh tries again."""
        if self._waiting_places:
            self._waiting_places = False
            self.grid.set_sections([])
            self.play_btn.setEnabled(False)
            self.grid.set_empty("Could not work out the places",
                                "RulZ could not read your library just now. Change the search or press F5 to try again.")

    def update_names(self):
        """The words the search box offers: people, earlier Look for searches, favourites, albums and the places the
        library has photos from (the window reads those in the background and calls this when they are in)."""
        db = self.ctx.db
        words = people, searches, albums = db.search_words()
        made_from = words, getattr(self.ctx, "place_names", ())
        if made_from == self._names_from:  # as at every search: only the list itself is given again
            self.names.setStringList(self._names)
            return
        names = people | {search_module.look_suggestion(t) for t in searches} | {"favourites", "on this day"} | {_album_term(a) for a in albums}
        # A place named like a person, an album, an expression or a date word is offered as place:Name, which
        # always means the place.
        taken = {places.norm(n) for n in people | set(albums)} | {w for n in people for w in places.norm(n).split()}
        taken |= {places.norm(p) for p in attributes.SEARCH_TERMS} | set(search_module.FAVOURITE_WORDS) | search_module.MONTH_NAMES
        taken |= {"on this day"}
        phrases = [places.norm(n) for n in people | set(albums) | searches]
        for name in getattr(self.ctx, "place_names", ()):
            names.add(search_module.place_suggestion(name, taken, phrases))
        self._names_from, self._names = made_from, sorted(names, key=str.lower)
        self.names.setStringList(self._names)

    # ---- on this day ---------------------------------------------------------------
    def _update_on_this_day(self, wanted: bool):
        """Show the On this day row while the search is empty and earlier years have photos of today's date.
        The photos are read on a pool thread; the row appears when they are in."""
        if not wanted:
            self._otd_query.cancel()
            self._otd_key = None  # a cancelled read must be made again when the row is wanted
            self.otd_box.hide()
            return
        today = search_module.current_date()
        if self._otd_closed != today:
            try:
                self._otd_closed = today if self.ctx.db.get_setting(OTD_HIDDEN_KEY) == today.isoformat() else None
            except sqlite3.OperationalError:
                pass
        if self._otd_closed == today:
            self.otd_box.hide()
            return
        key = (today, self.ctx.data_version)
        if key == self._otd_key:
            self.otd_box.setVisible(bool(self._otd_groups))
            return
        self._otd_key = key
        # Until the new answer is in, the row stays as it is: no flicker on each refresh during a scan.
        self._otd_query.start(lambda db: db.on_this_day(today), lambda groups: self._on_this_day_loaded(today, groups),
                              on_error=self._otd_failed)

    def _on_this_day_loaded(self, today, groups):
        if self.search.text().strip() or self._active_phrases() or self._left_out \
                or self.no_people.isChecked() or search_module.current_date() != today:
            self._otd_key = None
            return  # the page moved on while the photos were being read
        self._otd_groups = groups
        try:
            videos = self.ctx.db.video_ids()
        except sqlite3.Error:
            videos = set()
        self.otd.set_groups(groups, today, videos)
        self.otd_box.setVisible(bool(groups) and self._otd_closed != today)

    def _otd_failed(self):
        self._otd_key = None  # a busy library: the next refresh reads it again

    def _arm_midnight(self):
        now = datetime.now()
        tomorrow = datetime.combine(now.date() + timedelta(days=1), dtime(0, 0, 5))
        self._midnight.start(max(1000, int((tomorrow - now).total_seconds() * 1000)))

    def _new_day(self):
        """Just after local midnight: the row is read again for the new date (and a dismissal of yesterday ends)."""
        self._update_on_this_day(self._otd_wanted)
        self._arm_midnight()

    def _close_on_this_day(self):
        today = search_module.current_date()
        self._otd_closed = today
        self.otd_box.hide()
        try:  # remembered until tomorrow; a busy library only loses the memory
            self.ctx.db.set_setting(OTD_HIDDEN_KEY, today.isoformat())
        except sqlite3.OperationalError:
            pass

    def _photos_and_tiles(self):
        """All photos (newest first) and a tile lookup for them, read again only when the library data changed. The
        photos that are as they were keep their object and tile: a scan changes a few of them every few seconds."""
        version = self.ctx.data_version
        if version != self._cache_version:
            # A scan counts as a change even when it found nothing new (the one at each start mostly does): the photos
            # are read again only when something in the library file did change.
            state = self.ctx.db.state()
            if state is None or state != self._cache_state:
                self._cache_photos = self.ctx.db.photos(known=self._cache_known)
                self._cache_tiles = {i: t for i, t in self._cache_tiles.items() if i in self._cache_known}
                self._cache_all = None
                self._cache_state = state
            self._cache_version = version
        cache = self._cache_tiles
        thumb = config.thumb_namer()

        def tile(ph):
            t = cache.get(ph.id)
            if t is None or t.data is not ph:
                t = cache[ph.id] = photo_tile(ph, thumb)
            return t

        return self._cache_photos, tile

    def keep_photos(self) -> None:
        """The change just counted in data_version touched no photo row: the photos and tiles stay good. (Not when
        something else was counted since they were read.)"""
        if self._cache_version == self.ctx.data_version - 1:
            self._cache_version += 1

    def mark_favorites(self, photo_ids, on: bool) -> None:
        """These photos are favourites now (or no longer): shown without reading the whole library again."""
        ids = set(photo_ids)
        for ph in self._cache_photos:
            if ph.id in ids:
                self._cache_known.pop(ph.id, None)  # not what its row says any more: made anew with the next read
                ph.favorite = on
                t = self._cache_tiles.get(ph.id)
                if t is not None:
                    t.fav = on

    def _photo_ids(self) -> list[int]:
        return [t.key for t in self.grid.flat]

    def _open(self, tile):
        ids = self._photo_ids()
        if tile.key in ids:  # a refresh can have taken it away while its menu was open
            self.ctx.open_viewer(ids, ids.index(tile.key))

    def _menu(self, tile, pos):
        m = QMenu(self)
        m.addAction(theme.icon("show"), "Open", lambda: self._open(tile))
        m.addAction(theme.icon("open_folder"), "Show in folder", lambda: show_in_explorer(tile.data.path))
        m.addAction(theme.icon("photos"), "Open with default app", lambda: open_default(tile.data.path))
        m.addSeparator()
        m.addAction(theme.icon("tag"), "Copy path",
                    lambda: QGuiApplication.clipboard().setText(unparked(tile.data.path)))
        picked = self.grid.selected_tiles() if tile.key in self.grid.selected else [tile]
        m.addAction(theme.icon("open_folder"), "Copy to folder…", lambda: self._transfer(picked))
        m.addAction(theme.icon("tag"), "Write XMP sidecars", lambda: self._sidecars(picked))
        m.addSeparator()
        all_fav = all(t.fav for t in picked)
        m.addAction(theme.icon("heart_fill" if all_fav else "heart"),
                    "Remove from favourites" if all_fav else "Add to favourites", lambda: self._favorite(picked))
        m.addAction(theme.icon("album"), "Add to album…", lambda: self._add_to_album(picked))
        m.addAction(theme.icon("edit"), "Change date…", lambda: self._change_date(picked))
        m.addSeparator()
        m.addAction(theme.icon("search"), "Look for something in this photo…",
                    lambda: self.ctx.ai_dialog("look", current=tile.key))
        m.addAction(theme.icon("tag"), "Tag with AI…", lambda: self.ctx.ai_dialog("tag", current=tile.key))
        m.addSeparator()
        m.addAction(theme.icon("delete"), "Move to Recycle Bin…", lambda: self._recycle(picked))
        show_menu(m, pos)

    # ---- AI ------------------------------------------------------------------
    def _ai(self, kind: str):
        selected = [t.key for t in self.grid.selected_tiles()]
        self.ctx.ai_dialog(kind, selected=selected or None, shown=self._photo_ids(),
                           combine_with=self.search.text().strip())

    def _ai_settings(self):
        self.ctx.navigate(self.ctx.LIBRARY)
        self.ctx.library.show_ai_card()

    def _sel_changed(self):
        tiles = self.grid.selected_tiles() if self.grid.selected else []
        self.sel_bar.update_count(len(self.grid.selected))
        self.send_btn.setVisible(rulz_sendto.available())
        self.fav_btn.setText("Remove favourite" if tiles and all(t.fav for t in tiles) else "Favourite")
        # The Image Preparer, the XMP files and the AI take pictures only: say so where a video is selected.
        videos = sum(1 for t in tiles if t.data.is_video)
        left = f" The {plural(videos, 'video')} you selected will be left out." if videos else ""
        self.send_btn.setEnabled(not tiles or videos < len(tiles))
        self.send_btn.setToolTip(SEND_TIP + left if videos < len(tiles) else
                                 "The Image Preparer takes pictures only, and only videos are selected.")
        self.xmp_btn.setToolTip(XMP_TIP + ("." + left if videos else ""))
        for b in self._ai_buttons:
            b.setToolTip(b.property("tip") + (left if videos else ""))
        has = self.ctx.has_videos()
        self.copy_btn.setToolTip(COPY_TIP.replace("photos", "photos and videos") if has else COPY_TIP)

    def _send(self):
        tiles = self.grid.selected_tiles()
        pictures = [t.data.path for t in tiles if not t.data.is_video]
        self.ctx.send_to_preparer(pictures, videos_left_out=len(tiles) - len(pictures))

    def _favorite(self, tiles: list):
        ids = [t.key for t in tiles]
        if ids:
            self.ctx.toggle_favorites(ids)
            self._sel_changed()  # the button now offers the opposite

    def _add_to_album(self, tiles: list):
        ids = [t.key for t in tiles]
        if ids and self.ctx.add_to_album(ids):
            self.grid.clear_selection()

    def _change_date(self, tiles: list):
        ids = [t.key for t in tiles]
        if ids and change_date(self, self.ctx, ids):
            self.grid.clear_selection()

    def _transfer(self, tiles: list):
        ids = [t.key for t in tiles]
        if ids and self.ctx.copy_photos(ids, {t.key: t.data.path for t in tiles}):
            self.grid.clear_selection()

    def _recycle(self, tiles: list):
        if tiles and self.ctx.recycle_photos(tiles):
            self.grid.clear_selection()

    def _sidecars(self, tiles: list):
        ids = [t.key for t in tiles]
        if ids:
            self.ctx.write_sidecars(ids)

    def _selected_paths(self) -> list[str]:
        return [t.data.path for t in self.grid.selected_tiles()]

    def _show_selected(self):
        paths = self._selected_paths()
        if paths:
            show_in_explorer(paths[0])

    def _copy_paths(self):
        QGuiApplication.clipboard().setText("\n".join(map(unparked, self._selected_paths())))


def _album_term(name: str) -> str:
    """The search words for an album: album:Wedding, or album:"Grandma's 90th" when the name needs quotes.
    A name with a quote in it goes in the other kind of quotes."""
    if '"' in name:
        return f"album:\u201c{name}\u201d"
    return f'album:"{name}"' if any(c in name for c in " ,;&+\u201c\u201d") else f"album:{name}"
