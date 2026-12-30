"""Unsorted faces: the faces that are nobody's yet, look-alikes together, to name them or mark them "not a face" many
at a time. A second view lists those marked "not a face", to take that back.

Working out which faces look alike takes seconds in a big library. It runs on a pool thread, and the result is kept
until the faces change: an action on this page only takes the handled faces away.
"""
from __future__ import annotations

import threading
from typing import Callable

from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QMenu, QPushButton, QVBoxLayout, QWidget

from .. import clustering
from ..db import Database
from . import dialogs, theme
from .bgquery import BackgroundQuery
from .common import (SelectionBar, Segmented, alt_left_goes_back, back_key, button, face_image, label, menu_action,
                     plural, show_menu)
from .tilegrid import Section, Tile, TileGrid

UNSORTED, NOT_FACES = range(2)  # the two views

BUSY = "Looking for faces that look alike…"
CHANGED = "Faces changed."
UNREADABLE = ("Could not read your library", "RulZ could not read your library just now. Press Refresh to try again.")
NOBODY = "f.person_id IS NULL AND f.ignored=0"  # what an action on unsorted faces may still take


def _work_out(db: Database, videos: bool, small: bool, should_stop: Callable[[], bool], before: list[list[Tile]]):
    """On a pool thread: (batches of tiles, the tiles of the rest, are more faces hidden by the two switches, how many
    are marked "not a face"). The tiles are made here too: 100,000 of them would be felt on the window's thread.
    ``before``: the lists shown until now, whose tiles are used again (less garbage, shorter pauses)."""
    found = clustering.unsorted_faces(db, videos, small, should_stop)
    known = {t.key: t for part in before for t in part}
    moving = {r[0] for r in db.q("SELECT id FROM faces WHERE from_ms IS NOT NULL AND person_id IS NULL")} \
        if videos else set()

    def tile(face_id: int) -> Tile:
        return known.get(face_id) or Tile(key=face_id, image=face_image(face_id), video=face_id in moving)

    batches = [[tile(i) for i in b] for b in found.batches]
    singles = [tile(i) for i in found.singles]
    shown = sum(map(len, batches)) + len(singles)
    return batches, singles, db.unsorted_count(True, True) > shown, _ignored_count(db)


def _ignored_count(db: Database) -> int:
    return db.one("SELECT COUNT(*) FROM faces WHERE ignored=1")[0]


def _look_again(db: Database, videos: bool, small: bool):
    """On a pool thread, after the library changed: which faces are unsorted now (much cheaper than grouping them)."""
    rows = db.conn.execute(f"SELECT f.id FROM faces f JOIN photos p ON p.id=f.photo_id "
                           f"WHERE {db.unsorted_where(videos, small)}")
    ids = {r[0] for r in rows}
    return ids, db.unsorted_count(True, True) > len(ids), _ignored_count(db)


def _marked(db: Database) -> list[Tile]:
    return [Tile(key=f.id, image=face_image(f.id), video=f.from_ms is not None) for f in db.ignored_faces()]


class UnsortedPage(QWidget):
    """``owner.back()`` goes back; ``open()`` when the page is shown, ``refresh()`` when the library changed."""

    def __init__(self, ctx, owner):
        super().__init__()
        self.ctx, self.owner = ctx, owner
        self._batches: list[list[Tile]] | None = None  # None: not worked out (for these switches)
        self._singles: list[Tile] = []
        self._ids: set[int] = set()            # the faces in the two above
        self._batch_of: dict[int, int] = {}
        self._hidden_more = False              # faces the two switches leave out
        self._marked: list[Tile] | None = None  # the "not a face" ones
        self._marked_at: int | None = None     # data version they were read for
        self._not_faces = 0
        self._seen: int | None = None          # data version the unsorted faces were worked out or checked for
        self._undo_at = 0                      # the window's undo count then
        self._computing = False
        self._failed = False
        self._gone: set[int] = set()           # handled while they were being worked out
        self._stopped = False
        self._stop = threading.Event()
        self._query = BackgroundQuery(self, lambda: self.ctx.db.path)
        self._checker = BackgroundQuery(self, lambda: self.ctx.db.path)  # its own: a check must not end the grouping
        self._reader = BackgroundQuery(self, lambda: self.ctx.db.path)

        self.setObjectName("Page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        head = QHBoxLayout()
        head.setContentsMargins(16, 16, 28, 4)
        head.setSpacing(12)
        self.back_btn = QPushButton()
        theme.set_icon(self.back_btn, "back", "text", 18)
        self.back_btn.setProperty("flat", True)
        self.back_btn.setToolTip("Back to People")
        self.back_btn.setAccessibleName("Back to People")
        self.back_btn.clicked.connect(lambda: self.owner.back())
        alt_left_goes_back(self, lambda: self.owner.back())
        head.addWidget(self.back_btn)
        head.addWidget(label("Unsorted faces", "PageTitle"))
        self.count = label("", "Muted")
        head.addWidget(self.count)
        head.addStretch(1)
        self.views = Segmented(["Unsorted", "Not faces"])
        self.views.changed.connect(self._view_changed)
        head.addWidget(self.views)
        lay.addLayout(head)

        row = QHBoxLayout()
        row.setContentsMargins(30, 0, 28, 8)
        row.setSpacing(16)
        self.hint = label("", "Muted", wrap=True)
        row.addWidget(self.hint, 1)
        self.videos = QCheckBox("Faces in videos")
        self.small = QCheckBox("Small faces")
        for box in (self.videos, self.small):
            box.toggled.connect(self._switched)
            row.addWidget(box)
        lay.addLayout(row)

        self.notice = QWidget()  # "Faces changed. Refresh", and the busy and error lines over what is still shown
        line = QHBoxLayout(self.notice)
        line.setContentsMargins(30, 0, 28, 6)
        line.setSpacing(8)
        self.notice_text = label("", "Muted")
        line.addWidget(self.notice_text)
        self.refresh_btn = button("Refresh", flat=True, tooltip="Look at the faces again")
        self.refresh_btn.clicked.connect(self._again)
        line.addWidget(self.refresh_btn)
        line.addStretch(1)
        self.notice.hide()
        lay.addWidget(self.notice)

        self.sel_bar = SelectionBar()
        self.batch_btn = self.sel_bar.add(button("Select batch", "check",
                                                 tooltip="Also select the faces that look like the selected ones"))
        self.batch_btn.clicked.connect(self._select_batch)
        self.not_btn = self.sel_bar.add(button("Not a face", "close", tooltip="Hide these detections everywhere"))
        self.not_btn.clicked.connect(self._not_a_face)
        self.move_btn = self.sel_bar.add(button("Name or move…", "person", primary=True,
                                                tooltip="Say who is in the selected faces"))
        self.move_btn.clicked.connect(self._move)
        self.face_btn = self.sel_bar.add(button("This is a face", "check", primary=True,
                                                tooltip="Take “not a face” back"))
        self.face_btn.clicked.connect(self._is_a_face)
        wrap = QHBoxLayout()
        wrap.setContentsMargins(24, 0, 24, 6)
        wrap.addWidget(self.sel_bar)
        lay.addLayout(wrap)

        self.grid = TileGrid(tile_size=120, spacing=10)
        self.grid.setAccessibleName("Faces")
        self.grid.activated.connect(self._open_face)
        self.grid.contextMenuRequested.connect(self._menu)
        self.grid.selectionChanged.connect(self._sel_changed)
        self.sel_bar.cleared.connect(self.grid.clear_selection)
        lay.addWidget(self.grid, 1)
        self._show(keep_scroll=False)

    # ---- shown, left ------------------------------------------------------------
    def open(self) -> None:
        self.grid.clear_selection()
        self._stopped = False
        self.refresh()
        self.grid.setFocus()

    def refresh(self) -> None:
        """Bring the view that is shown up to date. Cheap when nothing changed."""
        version = self.ctx.data_version
        if self.views.current() == NOT_FACES:
            if self._marked is None or self._marked_at != version:
                self._marked_at = version
                self._reader.start(_marked, self._marked_read, on_error=self._read_failed)
        elif self._computing:
            return  # it looks again when it is done: starting over at every change of a scan would never end
        elif self._batches is None:
            self._compute()
        elif self._seen != version:
            self._seen = version
            videos, small = self.videos.isChecked(), self.small.isChecked()
            self._checker.start(lambda db: _look_again(db, videos, small), self._looked, on_error=self._check_failed)

    def stop(self) -> None:
        """Drop all background work: the page was left or the window closes. ``refresh()`` takes it up again."""
        self._stop.set()
        for query in (self._query, self._checker, self._reader):
            query.cancel()
        self._computing = False
        self._seen = self._marked_at = None
        self._stopped = True
        if self.notice_text.text() == BUSY:
            self._say("")

    def hideEvent(self, e):
        super().hideEvent(e)
        if not e.spontaneous():  # not a minimized window: the work goes on there
            self.stop()

    def keyPressEvent(self, e):
        if not back_key(self, e, self.owner.back):
            super().keyPressEvent(e)

    def showEvent(self, e):
        super().showEvent(e)
        if not e.spontaneous() and self._stopped:  # back from the viewer or another page
            self._stopped = False
            self.refresh()

    # ---- data -------------------------------------------------------------------
    def _compute(self) -> None:
        self._stop.set()
        stop = self._stop = threading.Event()
        self._checker.cancel()
        videos, small = self.videos.isChecked(), self.small.isChecked()
        self._computing, self._failed, self._gone = True, False, set()
        self._seen, self._undo_at = self.ctx.data_version, getattr(self.ctx, "undo_seq", 0)
        before = [*(self._batches or []), self._singles]  # lists that are replaced, never changed
        self._query.start(lambda db: _work_out(db, videos, small, stop.is_set, before), self._computed,
                          on_error=self._compute_failed)
        if self._batches is None:
            self._show(keep_scroll=False)
        else:
            self._say(BUSY, again=False)

    def _computed(self, result) -> None:
        self._computing = False
        self._batches, self._singles, self._hidden_more, self._not_faces = result
        self._ids = {t.key for part in (*self._batches, self._singles) for t in part}
        if self._gone:
            self._drop(self._gone)
        self._say("")
        self._show()
        if self._seen != self.ctx.data_version:
            self.refresh()

    def _compute_failed(self) -> None:
        self._computing, self._failed = False, True
        self._say("Could not read your library just now.")
        self._show()

    def _check_failed(self) -> None:
        self._seen = None  # a busy library: the next refresh looks again

    def _looked(self, result) -> None:
        ids, self._hidden_more, self._not_faces = result
        self._set_counts()
        if self.views.current() == NOT_FACES:
            self._seen = None  # looked at again when the unsorted faces are shown
            return
        if self._batches is None or self._computing:
            return
        new, gone = ids - self._ids, self._ids - ids
        undo_seq = getattr(self.ctx, "undo_seq", 0)
        undone, self._undo_at = undo_seq != self._undo_at, undo_seq  # an undo counts once
        if not new and not gone:
            self._say("")
        elif self.ctx.scanner.running and not undone:
            self._say(CHANGED)  # a scan changes the faces every few seconds: the user says when to look
        elif new:
            self._compute()
            return
        else:  # named or marked elsewhere (the viewer): they only have to go
            self._drop(gone)
            self._say("")
            self._show()
        if not self._ids:
            self._show()  # the empty text depends on what is hidden

    def _marked_read(self, tiles: list[Tile]) -> None:
        self._marked, self._not_faces = tiles, len(tiles)
        if self.views.current() == NOT_FACES:
            self._say("")
            self._show()

    def _read_failed(self) -> None:
        self._marked_at = None
        if self.views.current() == NOT_FACES:
            self._say("Could not read your library just now.")
            if self._marked is None:
                self.grid.set_empty(*UNREADABLE)

    def _again(self) -> None:
        """Refresh, asked for by the user."""
        self._say("")
        if self.views.current() == NOT_FACES:
            self._marked_at = None
            self.refresh()
        else:
            self._compute()

    def _drop(self, face_ids) -> None:
        """Take these faces off the unsorted view, without working the rest out again."""
        ids = set(face_ids)
        if self._computing:
            self._gone |= ids
        if self._batches is not None:
            self._batches = [left for b in self._batches if (left := [t for t in b if t.key not in ids])]
            self._singles = [t for t in self._singles if t.key not in ids]
            self._ids -= ids

    # ---- what is shown ----------------------------------------------------------
    def _say(self, text: str, again: bool = True) -> None:
        self.notice_text.setText(text)
        self.refresh_btn.setVisible(again)
        self.notice.setVisible(bool(text))

    def _set_counts(self) -> None:
        if self.views.current() == NOT_FACES:
            n = len(self._marked) if self._marked is not None else 0
        else:
            n = len(self._ids)
        self.count.setText(plural(n, "face") if n else "")
        self.views.set_text(NOT_FACES, f"Not faces ({self._not_faces:,})" if self._not_faces else "Not faces")

    def _show(self, keep_scroll: bool = True) -> None:
        marked = self.views.current() == NOT_FACES
        self.videos.setVisible(not marked)
        self.small.setVisible(not marked)
        self.hint.setText("Detections you marked as not a face. Select any that are faces after all." if marked else
                          "Faces that aren't anyone's yet, look-alikes together. Select faces to say who they are.")
        if marked:
            none = "What you mark as not a face is listed here, so that you can take it back."
            self.grid.set_empty(*(("Reading your faces…", "") if self._marked is None else
                                  ("Nothing is marked as not a face", none)))
            sections = [Section(None, self._marked or [])]
        else:
            if self._batches is None:
                empty = UNREADABLE if self._failed else (BUSY, "With a lot of faces this takes a moment.")
            elif self._hidden_more:
                more = "The others are small faces or faces in videos. Switch them on above to see them."
                empty = ("No unsorted faces to show", more)
            else:
                empty = ("No unsorted faces", "Every face RulZ found is someone's, or marked as not a face.")
            self.grid.set_empty(*empty)
            batches = self._batches or []
            sections = [Section(f"{plural(len(b), 'face')} that look alike" if len(b) > 1 else "1 face", b)
                        for b in batches]
            if self._batches is not None:
                sections.append(Section("One of a kind", self._singles, plural(len(self._singles), "face")))
            self._batch_of = {t.key: n for n, b in enumerate(batches) for t in b}
        self.grid.set_sections(sections, keep_scroll=keep_scroll)
        self._set_counts()
        self._sel_changed()

    def _view_changed(self, _view: int) -> None:
        self.grid.clear_selection()
        self._seen = None
        busy = self._computing and self._batches is not None and self.views.current() == UNSORTED
        self._say(BUSY if busy else "", again=False)
        self._show(keep_scroll=False)
        self.refresh()

    def _switched(self) -> None:
        """Another set of faces: what was worked out is for the other one."""
        self.grid.clear_selection()
        self._batches, self._singles, self._ids = None, [], set()
        self._say("")
        self._compute()

    # ---- selection --------------------------------------------------------------
    def _selected(self) -> list[int]:
        return [t.key for t in self.grid.selected_tiles()]

    def _rest_of_batches(self) -> set[int]:
        """The faces not selected in the batches that have a selected one."""
        picked = self.grid.selected
        mine = {self._batch_of[k] for k in picked if k in self._batch_of}
        return {t.key for n in mine for t in self._batches[n] if t.key not in picked}

    def _sel_changed(self) -> None:
        n = len(self.grid.selected)
        marked = self.views.current() == NOT_FACES
        self.sel_bar.update_count(n, "faces selected" if n != 1 else "face selected")
        for b in (self.batch_btn, self.not_btn, self.move_btn):
            b.setVisible(not marked)
        self.face_btn.setVisible(marked)
        self.batch_btn.setEnabled(not marked and bool(n) and bool(self._rest_of_batches()))

    def _select_batch(self) -> None:
        rest = self._rest_of_batches()
        if rest:
            self.grid.selected |= rest
            self.grid.viewport().update()
            self.grid.selectionChanged.emit()

    # ---- actions ----------------------------------------------------------------
    def _still_nobodys(self, ids: list[int]) -> list[int]:
        """A scan or the viewer may have sorted some since the grid was filled: those are left alone."""
        found: set[int] = set()
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            found |= {r[0] for r in self.ctx.db.q(
                f"SELECT f.id FROM faces f WHERE {NOBODY} AND f.id IN ({','.join('?' * len(chunk))})", chunk)}
        return [i for i in ids if i in found]

    def _handled(self, ids: list[int]) -> None:
        self.grid.clear_selection()
        self._drop(ids)
        self._show()

    def _move(self) -> None:
        picked = self._selected()
        ids = self._still_nobodys(picked)
        if not ids:
            self._handled(picked)
            return
        db = self.ctx.db
        with db.undoable(f"Move {plural(len(ids), 'face')}") as step:  # a new name makes a person first
            target = dialogs.pick_person(self, db, title="Name or move…",
                                         hint=f"Who is in the {plural(len(ids), 'selected face')}?")
            if target is not None:
                t = db.person(target)
                step.label = f"Move {plural(len(ids), 'face')} to {t.display_name if t else 'another person'}"
                db.assign_faces(ids, target)
        if target is not None:
            self._handled(picked)
            self.ctx.data_changed(photos=False)

    def _not_a_face(self) -> None:
        picked = self._selected()
        ids = self._still_nobodys(picked)
        if ids:
            with self.ctx.db.undoable(f"Mark {plural(len(ids), 'face')} as not a face"):
                self.ctx.db.ignore_faces(ids)
            self._not_faces += len(ids)
        self._handled(picked)
        if ids:
            self.ctx.data_changed(photos=False)

    def _is_a_face(self) -> None:
        ids = self._selected()
        if not ids:
            return
        with self.ctx.db.undoable(f"Mark {plural(len(ids), 'face')} as {'a face' if len(ids) == 1 else 'faces'} again"):
            self.ctx.db.unignore_faces(ids)
        done = set(ids)
        self._marked = [t for t in self._marked or [] if t.key not in done]
        self._not_faces = len(self._marked)
        self.grid.clear_selection()
        self._show()
        self.ctx.data_changed(photos=False)

    def _open_face(self, tile: Tile) -> None:
        f = self.ctx.db.face(tile.key)
        if f:
            self.ctx.open_viewer([f.photo_id], 0, highlight_face=f.id)

    def _menu(self, tile: Tile, pos) -> None:
        m = QMenu(self)
        menu_action(m, "show", "Open photo", lambda: self._open_face(tile))
        m.addSeparator()
        if self.views.current() == NOT_FACES:
            menu_action(m, "check", "This is a face", self._is_a_face)
        else:
            if tile.key in self._batch_of:
                menu_action(m, "check", "Select batch", self._select_batch).setEnabled(self.batch_btn.isEnabled())
            menu_action(m, "person", "Name or move…", self._move)
            menu_action(m, "close", "Not a face", self._not_a_face)
        show_menu(m, pos)
