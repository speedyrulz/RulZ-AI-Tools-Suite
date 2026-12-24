"""Which pictures of the list the grid shows: the Show filter, the training size behind the Small mark, and the groups
of pictures that look alike (rulz/checks.py has the rules).

Cards are hidden, never moved: the grid and the window's list keep the same order. While a filter is on, new pictures
and new values only ever bring cards in. One that no longer matches stays until the filter is chosen again or the editor
is left, so nothing goes away under the user's hands. The filter is not remembered: a start shows the whole list."""
from __future__ import annotations

from bisect import bisect_left

from PySide6.QtCore import QItemSelectionModel, QModelIndex, QPoint, QRunnable, QThreadPool, QTimer
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from .. import checks, config
from .receive import plural
from .workers import MISSING, ImageItem, make_emitter

ALL, SMALL, ALIKE, OWN, UNOPENED = "all", "small", "alike", "own", "unopened"
FILTERS = ((ALL, "All"), (SMALL, "Too small"), (ALIKE, "Look-alikes"), (OWN, "Own settings"),
           (UNOPENED, "Could not open"))
TARGET_KEY, DEFAULT_TARGET = "training_size", 1024
CATCH_UP_MS = 100  # what thumbnails and file checks bring is shown at most this often
LOOK_HERE = 500  # more prints than this are compared on a thread
LOOK_AGAIN_MS = 1000  # and, while pictures keep coming in, not more often than this
LOOKING = "Looking for look-alikes…"
# Said when pictures are added while a filter is on, as they may not be seen
FILTER_NOTE = "The filter shows only the pictures that match it."


def stored_target() -> int:
    """The saved training size; the default when there is none, or it is none of the choices."""
    v = config.stored_int(TARGET_KEY, DEFAULT_TARGET, 0, 10 ** 6)
    return v if v in checks.TARGETS else DEFAULT_TARGET


class LookJob(QRunnable):
    """Finds the look-alikes on a thread. Emits (pictures, groups of indexes into them)."""

    def __init__(self, items: list[ImageItem], emitter):
        super().__init__()
        self.items, self.emitter = items, emitter
        self.prints = [it.fingerprint for it in items]

    def run(self):
        items, prints, emitter = self.items, self.prints, self.emitter
        self.items = self.prints = self.emitter = None  # as in RenderThumb: PySide6 may never free this job
        try:
            groups = checks.look_alikes(prints)
        except Exception:  # noqa: BLE001 - never met; the view is empty then, and the app goes on
            groups = []
        emitter.done.emit(items, groups)


class _Choice(QComboBox):
    def wheelEvent(self, e):
        e.ignore()  # scrolling past must not change it


class Showing(QWidget):
    """The row under the sliders, and what follows from it. One per window, which calls it."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.filter = ALL
        self.target = stored_target()
        self.groups: list[list[ImageItem]] = []  # the pictures that look alike, each group's largest first
        self._rows: list[int] | None = None  # rows of the shown cards while a filter is on; None: to be counted again
        self._stale = False  # pictures came or went since the groups were made
        self._looking = False  # a LookJob is out
        self._choosing = False  # the filter is to be applied in full when it is back
        self._closed = False
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._emitter = make_emitter(self)
        self._emitter.done.connect(self._looked)
        self._timer = QTimer(self, singleShot=True, timeout=self._catch_up)

        self.box = _Choice()
        for value, label in FILTERS:
            self.box.addItem(label, value)
        self.box.setToolTip("Show only some of the pictures. The others stay in the list, and Save all saves them "
                            "too.\nOwn settings: pictures with their own values, painted areas or a crop box set by "
                            "hand.\nCould not open: also pictures whose files were not found.")
        # activated, not currentIndexChanged: choosing the same filter again applies it again
        self.box.activated.connect(lambda _: self.choose(self.box.currentData()))
        self.target_box = _Choice()
        for side in checks.TARGETS:
            self.target_box.addItem(str(side), side)
        self.target_box.setCurrentIndex(self.target_box.findData(self.target))
        self.target_box.setToolTip("The size you train at, in RulZ Trainer or elsewhere. A picture is marked Small "
                                   "when training would have to enlarge it by more than a quarter in area.")
        self.target_box.activated.connect(lambda _: self.set_target(self.target_box.currentData()))
        self.count = QLabel(objectName="Muted")
        self.count.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # a long text never widens the window
        self.select_btn = QPushButton("Select all but the largest", clicked=self.select_all_but_largest)
        self.select_btn.setToolTip("Selects every picture that looks like a larger one shown here. Different pictures "
                                   "with the same layout can look alike too:\nlook at them before you remove any. "
                                   "Removing takes them off the list; the files stay on the disk.")
        keep = self.select_btn.sizePolicy()
        keep.setRetainSizeWhenHidden(True)  # or the row and the grid under it moved when it comes and goes
        self.select_btn.setSizePolicy(keep)
        self.select_btn.setVisible(False)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        for text, box in (("Show", self.box), ("Training size", self.target_box)):
            label = QLabel(text)
            label.setBuddy(box)
            lay.addWidget(label)
            lay.addWidget(box)
            lay.addSpacing(12)
        lay.addWidget(self.count, 1)
        lay.addWidget(self.select_btn)

    # ---- what shows ------------------------------------------------------------------------------------------
    @property
    def on(self) -> bool:
        return self.filter != ALL

    def rows(self):
        """The rows of the shown cards, in order."""
        if not self.on:
            return range(len(self.win.items))
        if self._rows is None:
            self._rows = [row for row, it in enumerate(self.win.items) if not it.hidden]
        return self._rows

    def items(self) -> list[ImageItem]:
        """The shown pictures, in order. Not to be changed."""
        return [self.win.items[row] for row in self.rows()] if self.on else self.win.items

    def between(self, first: int, last: int) -> list[ImageItem]:
        """The shown pictures from one place among them to another, both included."""
        items = self.win.items
        return [items[row] for row in self.rows()[max(0, first):last + 1]] if self.on else items[max(0, first):last + 1]

    def total(self) -> int:
        return len(self.rows())

    def place(self, row: int) -> int:
        """Where a row's card comes among the shown ones, counted from 0."""
        return bisect_left(self.rows(), row) if self.on else row

    def hidden_among(self, items) -> int:
        return sum(1 for it in items if it.hidden)

    # ---- the marks -------------------------------------------------------------------------------------------
    def is_small(self, it: ImageItem) -> bool:
        return it.size is not None and checks.too_small(*it.size, self.target)

    def alike_text(self, it: ImageItem) -> str:
        """Its mark in the Look-alikes view: the group, and its place in there (1 is the largest)."""
        if self.filter != ALIKE or it.alike is None:
            return ""
        group, place, size = it.alike
        return f"Alike {group} · {place} of {size}"

    def tips(self, it: ImageItem) -> list[str]:
        """What the card's tooltip says about these marks."""
        tips = []
        if self.is_small(it):
            tips.append(f"Small: training at {self.target} would enlarge it by more than a quarter in area.")
        if self.alike_text(it):
            group, place, size = it.alike
            what = "the largest" if place == 1 else f"number {place}"
            tips.append(f"It looks like the other pictures of group {group}: {what} of {size}. They can still be "
                        "different pictures: look before you remove one.")
        return tips

    # ---- choosing --------------------------------------------------------------------------------------------
    def choose(self, value: str) -> None:
        """Show exactly the pictures that match now."""
        self.filter = value
        self.box.setCurrentIndex(self.box.findData(value))
        self.select_btn.setVisible(value == ALIKE)
        self._rows = None
        self._choosing = False
        if value == ALIKE and not self._look():
            self._choosing = True  # what shows stays until the groups are there
        else:
            self._apply(True)
        self.win.filter_changed()

    def set_target(self, side: int) -> None:
        self.target = side
        self.target_box.setCurrentIndex(self.target_box.findData(side))
        config.settings().setValue(TARGET_KEY, side)
        if self.filter == SMALL:
            self._apply(True)
        self.win.grid.viewport().update()

    def matches(self, it: ImageItem) -> bool:
        if self.filter == SMALL:
            return self.is_small(it)
        if self.filter == ALIKE:
            return it.alike is not None
        if self.filter == OWN:
            return it.edited
        if self.filter == UNOPENED:
            return it.error is not None or it.state == MISSING
        return True

    def editor_left(self) -> None:
        if self.on:
            self.choose(self.filter)

    def select_all_but_largest(self) -> None:
        cards, grid = self.win._cards, self.win.grid
        rows = sorted(grid.row(cards[id(it)]) for group in self.groups for it in group[1:] if not it.hidden)
        if not rows:
            return
        grid.select_rows(rows)
        grid.setFocus()
        text = (f"Selected {plural(len(rows), 'picture')}: all but the largest of each group. They can still be "
                "different pictures, so look before you remove them. Removing never deletes files")
        edited = sum(1 for row in rows if self.win.items[row].edited)
        text += f", but the own settings, painted areas and crop boxes of {edited} of them would go." if edited else "."
        self.win.statusBar().showMessage(text, 15000)

    # ---- what happens to the list ----------------------------------------------------------------------------
    def added(self, row: int, it: ImageItem) -> None:
        """A new card: with a filter on it waits, hidden, until it is known to match."""
        if self.on:
            self._hide(row, it, True)

    def learnt(self, it: ImageItem) -> None:
        """A picture's thumbnail came, with its size and print, or it could not be read."""
        # One without a print can have had one: its file was replaced, or can't be read any more
        self._stale = self._stale or it.fingerprint is not None or it.alike is not None
        self.soon()

    def removed(self) -> None:
        """Pictures were taken off the list (`removed` is set on them). Their groups are put right at once: one that
        lost its largest is gone until the groups are made again, or "all but the largest" could take all of them."""
        self._rows = None
        self._stale = True
        kept = []
        for group in self.groups:
            left = [it for it in group if not it.removed]
            if len(left) < len(group):
                number = group[0].alike[0]
                for it in group:
                    it.alike = None
                if group[0].removed or len(left) < 2:
                    continue
                for place, it in enumerate(left, 1):
                    it.alike = (number, place, len(left))
            kept.append(left)
        self.groups = kept
        self._current_to_shown()
        self.soon()

    def cleared(self) -> None:
        """The whole list went. What comes next is a new list, so all of it shows."""
        self.filter = ALL
        self.box.setCurrentIndex(self.box.findData(ALL))
        self.select_btn.setVisible(False)
        self.groups = []
        self._rows = None
        self._stale = self._choosing = False
        self._timer.stop()
        self.win.filter_changed()

    def soon(self) -> None:
        """Something may match now that did not: bring it in shortly, many pictures at a time."""
        if self.on and not self._closed and not self._timer.isActive():
            slow = self.filter == ALIKE and self._stale and len(self.win.items) > LOOK_HERE
            self._timer.start(LOOK_AGAIN_MS if slow else CATCH_UP_MS)

    def stop(self) -> None:
        self._closed = True
        self._timer.stop()
        self._pool.clear()
        self._pool.waitForDone()  # its emitter goes away with the window

    # ---- inside ----------------------------------------------------------------------------------------------
    def update_count(self) -> None:
        self.select_btn.setEnabled(bool(self.groups))
        self.win.reset_all.setEnabled(any(it.custom for it in self.items()))
        if not self.on:
            self.count.setText("")
            return
        if self._choosing:
            self.count.setText(LOOKING)
            return
        text = f"{self.total()} of {len(self.win.items)} shown"
        if self.filter != OWN:  # own settings are known without the file
            loading = sum(1 for it in self.win.items if it.thumb is None and it.error is None and it.state != MISSING)
            text += f"  ·  {loading} still loading" if loading else ""
        self.count.setText(text)

    def _catch_up(self) -> None:
        if self._closed or not self.on:
            return
        if self.filter != ALIKE or self._look():  # else _looked goes on when the groups are there
            self._apply(False)

    def _look(self) -> bool:
        """Bring the groups up to date. False when that is done on a thread, which ends in _looked."""
        if self._looking or not self._stale:
            return not self._looking
        self._stale = False
        job = LookJob([it for it in self.win.items if it.fingerprint is not None], self._emitter)
        if len(job.prints) <= LOOK_HERE:
            self._take_groups(job.items, checks.look_alikes(job.prints))
            return True
        self._looking = True
        self._pool.start(job)
        return False

    def _looked(self, items, groups) -> None:
        self._looking = False
        if self._closed:
            return
        self._take_groups(items, groups)
        if self._stale:
            self.soon()  # pictures came or went meanwhile
        if self.filter == ALIKE:
            full, self._choosing = self._choosing, False
            self._apply(full and not self.win.editing())  # leaving the editor applies it in full anyway

    def _take_groups(self, items: list[ImageItem], groups: list[list[int]]) -> None:
        for group in self.groups:
            for it in group:
                it.alike = None
        self.groups = []
        for group in groups:
            pictures = [items[i] for i in group]
            left = [it for it in pictures if not it.removed]
            if pictures[0].removed or len(left) < 2:
                continue  # taken off meanwhile; looked at again in a moment
            self.groups.append(left)
            for place, it in enumerate(left, 1):
                it.alike = (len(self.groups), place, len(left))
        self.win.grid.viewport().update()

    def _hide(self, row: int, it: ImageItem, hide: bool) -> None:
        it.hidden = hide
        self.win.grid.setRowHidden(row, hide)
        self._rows = None

    def _apply(self, full: bool) -> None:
        """Hide and show cards. `full`: also hide the shown ones that don't match. The first card on screen keeps its
        place, or the next one that still shows."""
        changes = [(row, it) for row, it in enumerate(self.win.items)
                   if (it.hidden or full) and it.hidden == self.matches(it)]
        if changes:
            grid = self.win.grid
            bar = grid.verticalScrollBar()
            top = grid.indexAt(QPoint(0, 0))
            row, y = top.row(), grid.visualRect(top).top()
            to_top = full and bar.value() == 0
            for changed, it in changes:
                self._hide(changed, it, not it.hidden)
            if full:
                self._deselect_hidden()
                self._current_to_shown()
            grid.doItemsLayout()
            rows = self.rows()
            if to_top:
                bar.setValue(0)
            elif rows and row >= 0:
                kept = rows[min(bisect_left(rows, row), len(rows) - 1)]
                bar.setValue(bar.value() + grid.visualRect(grid.model().index(kept, 0)).top() - y)
            self.win.shown_changed()
        self.update_count()

    def _deselect_hidden(self) -> None:
        """A hidden card must not be selected: what is done to the selection would be done to it unseen."""
        grid, items = self.win.grid, self.win.items
        selected = sorted(i.row() for i in grid.selectionModel().selectedIndexes())
        shown = [row for row in selected if not items[row].hidden]
        if len(shown) < len(selected):
            grid.select_rows(shown)

    def _current_to_shown(self) -> None:
        """The arrow keys go on from the current card: not from a hidden one."""
        grid = self.win.grid
        row, rows = grid.currentRow(), self.rows()
        if row < 0 or not self.win.items[row].hidden:
            return
        index = grid.model().index(rows[min(self.place(row), len(rows) - 1)], 0) if rows else QModelIndex()
        grid.setAutoScroll(False)  # or the grid would jump to it
        grid.selectionModel().setCurrentIndex(index, QItemSelectionModel.NoUpdate)
        grid.setAutoScroll(True)
