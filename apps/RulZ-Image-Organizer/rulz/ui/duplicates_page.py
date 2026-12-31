"""Duplicates: groups of identical or look-alike photos, with a tick on each one that goes to the Recycle Bin.

Opened from a card on the Library page. The groups are found on a pool thread (``duplicates.find``) and kept: the page
looks again only when the library changed, and not while a scan runs. What the user ticked survives that.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QMenu, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from .. import config, duplicates
from ..duplicates import ALIKE, IDENTICAL, Group, Member, Request, size_text
from ..scanner import unparked
from . import dialogs, theme
from .bgquery import BackgroundQuery
from .common import (Segmented, alt_left_goes_back, back_key, button, label, menu_action, plural, show_menu,
                     show_in_explorer)
from .tilegrid import Section, Tile, TileGrid
from .worker import FILE_JOBS

LOOK_AGAIN = 300       # seconds between two searches while a scan keeps changing the library
RETRY_MS = 5000        # the library was busy: try again after this
KEEP_ONE = "One photo of each group has to stay: untick another one first."

HINT = {IDENTICAL: "Files with the same content. The ticked ones go to the Recycle Bin, the one marked Keep stays. "
                   "RulZ compares the files completely before it moves one.",
        ALIKE: "Photos that look nearly the same: a smaller, recompressed or slightly edited copy, or two shots in a "
               "row. Nothing is ticked: look at them first, then tick what can go."}


class _View:
    """One kind of duplicates: its groups, its grid, and the photo the user wants to keep in each group."""

    def __init__(self, kind: str, page: "DuplicatesPage"):
        self.kind = kind
        self.page = page
        self.groups: list[Group] = []
        self.group_of: dict[int, Group] = {}
        self.member: dict[int, Member] = {}
        self.wanted: dict[int, int] = {}  # id of a group's first photo -> the photo suggested to keep
        self.grid = TileGrid(tile_size=200, spacing=18, captions=True, ticks=True)
        self.grid.may_toggle = self.may_toggle
        self.grid.activated.connect(self.open)
        self.grid.contextMenuRequested.connect(self.menu)
        self.grid.selectionChanged.connect(page.ticks_changed)

    @property
    def ticked(self) -> set[int]:
        return self.grid.selected

    def keeper(self, group: Group) -> int:
        """The photo that stays for the others: the suggested one, or the best of the others when that is ticked."""
        wanted = self.wanted.get(group.members[0].id, group.members[0].id)
        if wanted not in self.ticked:
            return wanted
        return next(m.id for m in group.members if m.id not in self.ticked)

    def show(self, groups: list[Group]) -> None:
        """Show new groups. Photos that were on screen before keep their ticks, unless their file is another version now
        (the user hasn't seen that one: no tick), and a group the photo the user chose to keep. Of the new ones,
        identical files are ticked (all but the one to keep), look-alikes aren't."""
        old_wanted, old_version = self.wanted, {i: m.version for i, m in self.member.items()}
        old_ticked = set(self.ticked)
        before = {m: g.members[0].id for m, g in self.group_of.items()}
        # A group that only stays ("Not duplicates" shows all the others again) keeps its tiles.
        made = {tuple((id(t.data), t.version) for t in s.tiles): s for s in self.grid.sections}
        self.groups = groups
        self.group_of = {m.id: g for g in groups for m in g.members}
        self.member = {m.id: m for g in groups for m in g.members}
        self.wanted = {}
        ticked: set[int] = set()
        for g in groups:
            ids = [m.id for m in g.members]
            wanted = next((old_wanted[before[i]] for i in ids if i in before and old_wanted[before[i]] in ids), ids[0])
            mine = {m.id for m in g.members if not m.problem and (
                m.id in old_ticked and m.version == old_version[m.id] if m.id in before
                else self.kind == IDENTICAL and m.id != wanted)}
            if len(mine) == len(ids):  # the one that was to stay is gone
                mine.discard(wanted)
            self.wanted[ids[0]] = wanted
            ticked |= mine
        self.grid.blockSignals(True)
        self.grid.selected = ticked
        self.grid.set_sections([made.get(tuple((id(m), m.version) for m in g.members)) or self._section(g)
                                for g in groups])
        self.grid.blockSignals(False)
        self.update_badges()

    def _section(self, g: Group) -> Section:
        shown = {m.id: unparked(m.path) for m in g.members}
        folder = {i: os.path.dirname(p) for i, p in shown.items()}
        tiles = [Tile(key=m.id, image=config.thumb_file(m.id), fallback=m.path,
                      caption=os.path.basename(folder[m.id]) or folder[m.id],
                      subcaption=f"Stays: {m.problem}" if m.problem else
                      f"{m.width:,} × {m.height:,} · {size_text(m.size)}",
                      tip=f"{shown[m.id]}\n{m.width:,} × {m.height:,} pixels, {size_text(m.size)}"
                          + (f"\nIt can't go to the Recycle Bin: {m.problem}." if m.problem else ""),
                      data=m, locked=bool(m.problem), version=m.version) for m in g.members]
        return Section(os.path.basename(g.members[0].path), tiles,
                       f"{len(tiles):,} {'identical files' if g.kind == IDENTICAL else 'photos that look alike'}")

    def update_badges(self) -> None:
        keepers = {self.keeper(g) for g in self.groups}
        for t in self.grid.flat:
            t.badge = "Keep" if t.key in keepers else None
        self.grid.viewport().update()

    # ---- what the user does ------------------------------------------------------
    def may_toggle(self, tile: Tile) -> bool:
        if tile.key in self.ticked:
            return True
        if tile.locked:
            self.page.ctx.toast.show_message(f"This photo can't go to the Recycle Bin: {tile.data.problem}.")
            return False
        if all(m.id in self.ticked for m in self.group_of[tile.key].members if m.id != tile.key):
            self.page.ctx.toast.show_message(KEEP_ONE)
            return False
        return True

    def keep_instead(self, photo_id: int) -> None:
        """Keep this photo of its group. When it was to go, the one kept until now goes instead."""
        g = self.group_of.get(photo_id)
        if g is None:
            return
        last = self.keeper(g)
        if photo_id in self.ticked:
            self.ticked.discard(photo_id)
            if not self.member[last].problem:
                self.ticked.add(last)
        self.wanted[g.members[0].id] = photo_id
        self.page.ticks_changed()

    def open(self, tile: Tile) -> None:
        g = self.group_of.get(tile.key)
        if g is not None:
            self.page.ctx.toast.hide()  # the first click of a double click may have said that one has to stay
            ids = [m.id for m in g.members]
            self.page.ctx.open_viewer(ids, ids.index(tile.key))

    def menu(self, tile: Tile, pos) -> None:
        m = QMenu(self.page)
        menu_action(m, "show", "Open", lambda: self.open(tile))
        menu_action(m, "open_folder", "Show in folder", lambda: show_in_explorer(tile.data.path))
        m.addSeparator()
        keep = menu_action(m, "check", "Keep this one instead", lambda: self.keep_instead(tile.key))
        g = self.group_of.get(tile.key)
        keep.setEnabled(g is not None and self.keeper(g) != tile.key)
        menu_action(m, "close", "Not duplicates", lambda: self.page.dismiss(self, tile.key))
        show_menu(m, pos)

    def requests(self) -> list[Request]:
        out = []
        for g in self.groups:
            keep = self.member[self.keeper(g)]
            out += [Request(m.id, m.path, m.version, keep.id, keep.path, keep.version, g.kind)
                    for m in g.members if m.id in self.ticked]
        return out

    def ticked_size(self) -> int:
        return sum(self.member[i].size for i in self.ticked)


class DuplicatesPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.dirty = True
        self.setObjectName("Page")
        self.found: duplicates.Found | None = None
        self._version: int | None = None       # the library as it was when the last search began
        self._searched_at = 0.0
        self._searching = False
        self._again = False                    # photos were removed: look again, scan or not
        self._missed = False                   # the library changed during the search
        self._stop = threading.Event()         # ends the running search
        self._query = BackgroundQuery(self, lambda: str(config.db_path()))
        self._writes: list[BackgroundQuery] = []  # the "not duplicates" answers being saved, each on its own
        self._retry = QTimer(self, singleShot=True, interval=RETRY_MS)
        self._retry.timeout.connect(self._retry_now)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(16, 16, 28, 8)
        head.setSpacing(14)
        self.back_btn = QPushButton()
        theme.set_icon(self.back_btn, "back", "text", 18)
        self.back_btn.setProperty("flat", True)
        self.back_btn.setToolTip("Back to Library")
        self.back_btn.setAccessibleName("Back to Library")
        self.back_btn.setCursor(Qt.PointingHandCursor)
        self.back_btn.clicked.connect(lambda: ctx.navigate(ctx.LIBRARY))
        alt_left_goes_back(self, self.back_btn.click)
        head.addWidget(self.back_btn)
        head.addWidget(label("Duplicates", "PageTitle"))
        head.addStretch(1)
        self.kinds = Segmented(["Identical files", "Look alike"])
        self.kinds.changed.connect(self._show_kind)
        head.addWidget(self.kinds)
        lay.addLayout(head)
        self.hint = label("", "Muted", wrap=True)
        self.hint.setContentsMargins(30, 0, 30, 4)
        lay.addWidget(self.hint)
        self.state = label("", "Muted", wrap=True)
        self.state.setContentsMargins(30, 0, 30, 4)
        lay.addWidget(self.state)

        self.stack = QStackedWidget()
        self.views = [_View(IDENTICAL, self), _View(ALIKE, self)]
        for v in self.views:
            self.stack.addWidget(v.grid)
        lay.addWidget(self.stack, 1)

        self.bar = QFrame()
        self.bar.setObjectName("SelectionBar")
        row = QHBoxLayout(self.bar)
        row.setContentsMargins(16, 8, 12, 8)
        row.setSpacing(12)
        self.count = label("")
        row.addWidget(self.count, 1)
        self.remove_btn = button("Move to Recycle Bin…", "delete", danger=True)
        self.remove_btn.clicked.connect(self.remove)
        row.addWidget(self.remove_btn)
        wrap = QHBoxLayout()
        wrap.setContentsMargins(24, 6, 24, 16)
        wrap.addWidget(self.bar)
        lay.addLayout(wrap)

        ctx.scanner.reported.connect(self._reported)
        ctx.scanner.started.connect(self.ticks_changed)
        ctx.scanner.finished.connect(lambda _msg: self.ticks_changed())
        self._show_kind(0)

    @property
    def view(self) -> _View:
        return self.views[self.stack.currentIndex()]

    def keyPressEvent(self, e):
        if not back_key(self, e, self.back_btn.click):
            super().keyPressEvent(e)

    def showEvent(self, e):
        super().showEvent(e)
        self.view.grid.setFocus()  # the keys work at once (else Back, the first button, has the focus)

    # ---- finding -----------------------------------------------------------------
    def refresh(self) -> None:
        """Look for duplicates when there is a reason to. Called whenever the page is shown or the library changed
        (every few seconds during a scan): the groups on screen stay until new ones are there."""
        self.dirty = False
        self._missed = self._searching and self._version != self.ctx.data_version
        if self._due():
            self._search()
        self._update()

    def _due(self) -> bool:
        if self._searching or self._writes or self.ctx.scanner.removing_duplicates:
            return False
        if self.found is None or self._again:
            return True
        if self._version == self.ctx.data_version:
            return False
        return not self.ctx.scanner.running or time.monotonic() - self._searched_at > LOOK_AGAIN

    def _search(self) -> None:
        self._retry.stop()
        self._searching, self._again = True, False
        self._version = self.ctx.data_version
        stop = self._stop = threading.Event()
        self._query.start(lambda db: duplicates.find(db, stop.is_set), self._found, self._failed)

    def _found(self, found: duplicates.Found) -> None:
        self._searching = False
        self._searched_at = time.monotonic()
        self.found = found
        for v, groups in zip(self.views, (found.identical, found.alike)):
            v.show(groups)
        for i, (text, groups) in enumerate((("Identical files", found.identical), ("Look alike", found.alike))):
            self.kinds.set_text(i, f"{text} ({len(groups):,})" if groups else text)
        if self._again or self._missed:
            self.refresh()
        else:
            self._update()

    def _failed(self) -> None:
        """The library was busy (a search that was stopped isn't reported)."""
        self._searching = False
        self._again = True
        self._retry.start()
        self._update()

    def _retry_now(self) -> None:
        if self.ctx.pages.currentWidget() is self:
            self.refresh()
        else:
            self.dirty = True

    def stop_finding(self) -> None:
        """The window closes: end the search, so that the app doesn't wait for it."""
        self._retry.stop()
        self._stop.set()
        self._query.cancel()

    def forget(self) -> None:
        """The files are somewhere else now: end a running search and drop the groups, which name the old places.
        The next refresh looks again."""
        self.stop_finding()
        self._searching, self.found, self.dirty = False, None, True
        for v in self.views:
            v.show([])
        self.ticks_changed()

    def _reported(self, title: str, *_rest) -> None:
        if title == FILE_JOBS["duplicates"]:
            self._again = self.dirty = True
            # The job still counts as running until its thread has ended: the refresh that follows comes too early.
            QTimer.singleShot(0, self._after_job)

    def _after_job(self) -> None:
        if self.ctx.scanner.removing_duplicates:
            QTimer.singleShot(100, self._after_job)
        elif self.ctx.pages.currentWidget() is self:
            self.refresh()

    # ---- what is shown -----------------------------------------------------------
    def _show_kind(self, i: int) -> None:
        self.stack.setCurrentIndex(i)
        self._update()

    def _pending(self) -> int:
        try:
            return duplicates.pending_details(self.ctx.db)
        except sqlite3.Error:
            return self.found.pending if self.found else 0

    def _update(self) -> None:
        v, found = self.view, self.found
        self.hint.setText(HINT[v.kind])
        state = ""
        pending = self._pending() if v.kind == ALIKE else 0
        if pending:
            state = f"RulZ is still reading photo details: {pending:,} left. More photos that look alike can turn up."
            if not self.ctx.scanner.running:
                state = (f"The details of {plural(pending, 'photo')} aren't read yet. A scan reads them; more photos "
                         "that look alike can turn up then.")
        if found is not None and found.off:
            state = found.off
        self.state.setText(state)
        self.state.setVisible(bool(state) and bool(v.groups))
        if found is None:
            v.grid.set_empty("Looking for duplicates…", "This can take a minute in a large library." if self._searching
                             else "Your library is busy right now. RulZ tries again in a moment.")
        elif v.kind == IDENTICAL:
            v.grid.set_empty("No identical files", "RulZ found no photos with the same size and fingerprint. When it "
                                                   "does, it compares the files completely before it moves one.")
        else:
            v.grid.set_empty("No photos that look alike" + (" yet" if pending else ""), state if pending else
                             "RulZ found no smaller, recompressed or slightly edited copies.")
        self.ticks_changed()

    def ticks_changed(self) -> None:
        v = self.view
        v.update_badges()
        n, busy = len(v.ticked), self.ctx.scanner.removing_duplicates
        self.bar.setVisible(bool(v.groups))
        self.count.setText("Moving photos to the Recycle Bin…" if busy else
                           f"{plural(n, 'photo')}, {size_text(v.ticked_size())}" if n else "No photos ticked")
        self.remove_btn.setEnabled(n > 0 and not busy and not (self.found is not None and self.found.off))

    # ---- actions -----------------------------------------------------------------
    def dismiss(self, view: _View, photo_id: int) -> None:
        """"Not duplicates": the photos of this group are never shown together again. The group and its ticks go at
        once, so they can't be removed while the answer is being saved; if that fails, the next search brings them
        back."""
        g = view.group_of.get(photo_id)
        if g is None:
            return
        ids = [m.id for m in g.members]
        if len(ids) > duplicates.MAX_DISMISS:
            dialogs.info(self, "Not duplicates", duplicates.TOO_MANY)
            return
        # A search that runs now doesn't know the answer.
        self._stop.set()
        self._query.cancel()
        self._searching = False
        self._again = True
        gone = set(ids)
        for v in self.views:  # the search puts together what is left of others
            v.show([x for x in v.groups if len(gone & {m.id for m in x.members}) < 2])
        # One query for each answer: every one of them is saved, and every failure is told.
        write = BackgroundQuery(self, lambda: str(config.db_path()))
        self._writes.append(write)
        write.start(lambda db: duplicates.dismiss(db, ids), lambda _r: self._dismissed(write, len(ids), True),
                    lambda: self._dismissed(write, len(ids), False))
        self._update()

    def _dismissed(self, write: BackgroundQuery, count: int, saved: bool) -> None:
        self._writes.remove(write)
        write.deleteLater()
        self._again = True
        if self.ctx.pages.currentWidget() is self:
            self.refresh()  # waits while other answers are being saved
        else:
            self.dirty = True
        if saved:
            self.ctx.toast.show_message(f"{plural(count, 'photo')} won't be shown as duplicates of each other again.")
        else:
            dialogs.info(self, "Library is busy", "RulZ is saving other things right now, so your answer about "
                                                  f"{count:,} photos wasn't saved. They will be shown as duplicates "
                                                  "again.")

    def remove(self) -> None:
        if self.ctx.refused_while_restoring():
            return
        view = self.view
        requests = view.requests()  # what is on screen now: a search can end while the dialog is open
        if not requests or self.ctx.scanner.removing_duplicates:
            return
        size = sum(view.member[r.photo_id].size for r in requests)
        faces = ("The names you gave to faces, favourites and albums move to the photo that is kept."
                 if view.kind == IDENTICAL else
                 "Favourites and albums move to the photo that is kept. Names you gave to faces don't: a name that is "
                 "only on a removed photo goes with it.")
        if not dialogs.confirm(
                self, "Move to the Recycle Bin",
                f"Move {plural(len(requests), 'photo')} ({size_text(size)}) to the Recycle Bin? One photo of each "
                f"group stays.\n\n{faces}\n\nUndo in RulZ doesn't cover this, and the steps before it can't be undone "
                "any more. Until you empty the Recycle Bin you can restore "
                f"{'the file' if len(requests) == 1 else 'the files'} from there.",
                ok_text="Move to Recycle Bin", danger=True):
            return
        self.ctx.scanner.remove_duplicates(requests)
        self.ticks_changed()
