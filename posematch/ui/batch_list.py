"""The rows of the Batch window: one painted row for each input image, its matches as tiles.

A QListView over ``BatchModel`` paints only the rows on screen, so a few hundred inputs cost
little. The tiles and the person chooser are painted and hit-tested here: no widget per row. Input
pictures are decoded and shrunk on one thread (``InputThumbs``), and only the small copies are
kept; reference thumbnails come through the results' ``ThumbCache``. The window
(``batch_window.py``) keeps the state in the model's items.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QModelIndex,
    QObject,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QAccessible, QAccessibleEvent, QFontMetrics, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QMenu,
    QStyledItemDelegate,
    QToolTip,
    QWidget,
)

from posematch.batch import BatchRow

from . import theme
from .input_panel import decode_preview
from .results import ResultDelegate, ThumbCache, person_words

INPUT_SIDE = 320  # the longer side of the kept copy of an input picture, in pixels
INPUT_KEPT = 160  # how many of those copies are kept (about 0.2 MB each)
INPUT_WAITING = 48  # requests that may wait; an older one is dropped and asked for again if seen
LEFT_OUT_OPACITY = 0.35
ItemRole = Qt.ItemDataRole.UserRole
CHOOSER = -1  # the keyboard's place in a row: the person chooser, else a tile number from 0
STALE_NOTE = "Start again to choose"
STALE_TIP = ("This row cannot be matched again: the library or the engine changed, or the list was "
             "cleared. Press Start again to choose another person.")


@dataclass
class Item:
    """One input of the list.

    row       what the batch gave, None until it has.
    in_batch  part of the batch started last, so it gets a full row.
    waiting   what to say while there is no row.
    left_out  the ranks (1 is the best) the user left out.
    asked     the person being matched again, None when none is.
    unreached the batch ended before this input, so it gets no row.
    note      what went wrong when matching another person.
    saved     the matches of this input that a save has written, so they are not lost with the app.
    """

    path: str
    row: BatchRow | None = None
    in_batch: bool = False
    waiting: str = "Not matched yet"
    left_out: set[int] = field(default_factory=set)
    asked: int | None = None
    unreached: bool = False
    note: str = ""
    saved: set[tuple[int, str, bool]] = field(default_factory=set)


def _same(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def row_words(item: Item, place: int | None) -> str:
    """What a row shows, for a screen reader: it is all painted. ``place`` is where the keys are
    in it (CHOOSER or a tile number from 0), None for a row that is not the current one."""
    words = [os.path.basename(item.path)]
    row = item.row
    if row is None:
        words.append(item.waiting)
    elif not row.entries:
        words.append(row.error or "")
    else:
        matches = [f"match {n + 1}: {os.path.basename(e.path)}, score {round(e.total)}, "
                   f"{'mirrored, ' if e.mirrored else ''}{'left out' if n + 1 in item.left_out else 'picked'}"
                   for n, e in enumerate(row.entries)]
        if place is not None and 0 <= place < len(matches):
            words.append(f"on {matches[place]}")
            words.append(f"{len(matches)} {'match' if len(matches) == 1 else 'matches'} in this row")
        else:
            words += matches
    if row is not None and len(row.people) > 1:
        who = f"person {(row.person if item.asked is None else item.asked) + 1} of {len(row.people)}"
        words.append(f"on the choice of person, {who}" if place == CHOOSER else who)
    if item.note:
        words.append(item.note)
    return ". ".join(word.rstrip(".") for word in words if word)


class BatchModel(QAbstractListModel):
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.items: list[Item] = []
        self._known: set[str] = set()
        self.place_of: Callable[[int], int | None] = lambda _row: None  # the view's, for the words

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.items)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self.items):
            return None
        if role == ItemRole:
            return self.items[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return os.path.basename(self.items[index.row()].path)
        if role == Qt.ItemDataRole.AccessibleTextRole:
            return row_words(self.items[index.row()], self.place_of(index.row()))
        return None

    def add(self, paths: list[str]) -> tuple[int, int]:
        """Append the paths not in the list yet: (how many were added, how many were there)."""
        fresh = []
        for path in paths:
            key = _same(path)
            if key not in self._known:
                self._known.add(key)
                fresh.append(Item(str(Path(path))))  # Qt hands over C:/in/a.png on Windows
        if fresh:
            first = len(self.items)
            self.beginInsertRows(QModelIndex(), first, first + len(fresh) - 1)
            self.items.extend(fresh)
            self.endInsertRows()
        return len(fresh), len(paths) - len(fresh)

    def clear(self) -> None:
        self.beginResetModel()
        self.items = []
        self._known = set()
        self.endResetModel()

    def paths(self) -> list[str]:
        return [item.path for item in self.items]

    def changed(self, row: int | None = None) -> None:
        """Repaint one row, or all."""
        if not self.items:
            return
        first, last = (0, len(self.items) - 1) if row is None else (row, row)
        self.dataChanged.emit(self.index(first), self.index(last))


class InputThumbs(QObject):
    """Small copies of the input pictures, made one at a time on a thread of its own. The newest
    request comes first, so what is on screen is not behind what was scrolled past."""

    ready = Signal()
    _decoded = Signal(str, object)  # from the thread: path, a small QImage or None

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cache: OrderedDict[str, QImage | None] = OrderedDict()
        self._old: set[str] = set()  # of these a new copy is asked for, and the kept one shown until then
        self._cond = threading.Condition()
        self._wanted: OrderedDict[str, None] = OrderedDict()
        self._busy: str | None = None
        self._closed = False
        self._thread: threading.Thread | None = None
        self._decoded.connect(self._store, Qt.ConnectionType.QueuedConnection)

    def get(self, path: str) -> QImage | None:
        """The small copy when it is there; else None, and it is asked for."""
        if path in self._cache:
            self._cache.move_to_end(path)
            if path not in self._old:
                return self._cache[path]
        with self._cond:
            if not self._closed and path != self._busy:
                self._wanted[path] = None
                self._wanted.move_to_end(path)
                while len(self._wanted) > INPUT_WAITING:
                    self._wanted.popitem(last=False)
                if self._thread is None:
                    self._thread = threading.Thread(
                        target=self._run, name="posematch-batch-thumbs", daemon=True)
                    self._thread.start()
                self._cond.notify_all()
        return self._cache.get(path)

    def __len__(self) -> int:
        return len(self._cache)

    def renew(self) -> None:
        """Read every picture again when it is next seen: the files may have been repaired or replaced."""
        self._old = set(self._cache)

    def forget(self) -> None:
        """Drop every copy and request (the list was cleared)."""
        self._cache.clear()
        self._old.clear()
        with self._cond:
            self._wanted.clear()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._wanted.clear()
            self._cond.notify_all()
        self._cache.clear()

    def _run(self) -> None:
        while self._run_one():
            pass

    def _run_one(self) -> bool:
        with self._cond:
            self._busy = None
            while not self._wanted and not self._closed:
                self._cond.wait()
            if self._closed:
                return False
            path, _ = self._wanted.popitem(last=True)
            self._busy = path
        try:
            image = decode_preview(path)[0].scaled(
                INPUT_SIDE, INPUT_SIDE, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
        except Exception:  # noqa: BLE001 - the row says what is wrong with an unreadable image
            image = None
        try:
            self._decoded.emit(path, image)
        except (RuntimeError, TypeError):
            return False  # deleted while this ran
        return True

    def _store(self, path: str, image: QImage | None) -> None:
        if self._closed:
            return
        self._cache[path] = image
        self._cache.move_to_end(path)
        self._old.discard(path)
        while len(self._cache) > INPUT_KEPT:
            self._cache.popitem(last=False)
        self.ready.emit()


@dataclass
class _Places:
    """Where the parts of one row are, in viewport pixels."""

    card: QRect
    thumb: QRect
    name: QRect
    people: QRect  # the person chooser, or the line that counts the people
    note: QRect
    right: QRect  # the room for the tiles, or for the reason there are none
    tiles: list[QRect]


def _sizes() -> dict[str, int]:
    """The sizes of a row's parts in the look and page size in use. Not to be changed: the dict is kept."""
    return _sizes_of(theme.NEW_LOOK, theme.SCALE)


@lru_cache(maxsize=1)  # asked for several times per row, of every row at a layout
def _sizes_of(_new_look: bool, _scale: float) -> dict[str, int]:
    pick = theme.pick
    sizes = {
        "pad": pick(10, 12), "gap": pick(8, 10), "left": pick(196, 236), "thumb": pick(96, 112),
        "line": pick(18, 22), "chooser": pick(32, 40), "tile_w": pick(140, 166), "tile_thumb": pick(96, 112),
        "tile_pad": pick(6, 8), "score": pick(28, 34), "compact": pick(52, 60), "box": pick(22, 28),
    }
    sizes["tile_h"] = 2 * sizes["tile_pad"] + sizes["tile_thumb"] + sizes["line"] + sizes["score"]
    return sizes


class _RowDelegate(QStyledItemDelegate):
    def __init__(self, view: "BatchList") -> None:
        super().__init__(view)
        self._view = view

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        item = index.data(ItemRole)
        return QSize(self._view.viewport().width(), self._view.row_height(item))

    def paint(self, painter: QPainter, option, index) -> None:
        item = index.data(ItemRole)
        if item is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self._view.paint_row(painter, option.rect, index.row(), item)
        painter.restore()


class BatchList(QListView):
    """The rows. A click on a tile leaves it out or picks it again (Space with the keyboard), a
    double-click or Enter asks to compare it; the person chooser opens a menu. Left and Right move
    between the chooser and the tiles of a row, Up and Down between rows."""

    picks_changed = Signal()
    open_requested = Signal(int, int)  # row, rank
    person_chosen = Signal(int, int)  # row, person

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.batch = BatchModel(self)
        self.thumbs = ThumbCache()
        self.inputs = InputThumbs(self)
        self.top_n = 1  # of the batch started last
        self.rankable = True  # whether another person of a row can be matched
        self.marks_provider: Callable[[], object] = lambda: None
        self.column = 0
        self.menu: QMenu | None = None
        self._layout_due = False  # a changed row waits for the next layout
        self.setModel(self.batch)
        self.batch.place_of = lambda row: self._place(row) if row == self.currentIndex().row() else None
        self.setAccessibleName("Batch images and their matches")
        self.setItemDelegate(_RowDelegate(self))
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.verticalScrollBar().setSingleStep(24)
        self.inputs.ready.connect(self.viewport().update)

    # -- sizes and places -------------------------------------------------------------------
    def dataChanged(self, top_left: QModelIndex, bottom_right: QModelIndex, roles=()) -> None:  # noqa: N802
        """QListView lays out every row again whenever one changed, which takes longer with each input.
        A row that keeps its height, as nearly all do while they fill, is only painted again."""
        row = top_left.row()
        # While a layout is due nothing is asked: visualRect would do it at once, for every changed row.
        # The height of the last row cannot be told, so it always gets a layout.
        if (not self._layout_due and self.isVisible()
                and row == bottom_right.row() and row + 1 < len(self.batch.items)):
            # (the height of visualRect is the new one already; where the next row is comes from the layout)
            laid_out = self.visualRect(self.batch.index(row + 1)).y() - self.visualRect(top_left).y()
            if laid_out == self.row_height(self.batch.items[row]):
                self.update(top_left)
                return
        self._layout_due = True
        super().dataChanged(top_left, bottom_right, roles)

    def doItemsLayout(self) -> None:  # noqa: N802
        self._layout_due = False
        super().doItemsLayout()

    def _columns(self, width: int) -> int:
        s = _sizes()
        room = width - (s["left"] + 3 * s["pad"] + s["gap"])
        return max(1, (room + s["gap"]) // (s["tile_w"] + s["gap"]))

    def row_height(self, item: Item) -> int:
        """A row of a batch is as high as `top_n` tiles need, so rows do not move as they fill. Once
        it is known that a row gets no tiles, it is only as high as what it shows."""
        s = _sizes()
        if not item.in_batch:
            return s["compact"] + s["gap"]
        row = item.row
        if (row is None and item.unreached) or (row is not None and not row.entries):
            left = s["thumb"] + s["gap"] + s["line"]
            if row is not None and row.people:
                left += s["gap"] + s["chooser"] + (s["line"] if self.has_chooser(item) else 0)
            room = self.viewport().width() - s["gap"] // 2 - s["left"] - 3 * s["pad"]
            reason = QFontMetrics(theme.font("ui")).boundingRect(
                QRect(0, 0, max(1, room), 100_000), int(Qt.TextFlag.TextWordWrap),
                item.waiting if row is None else row.error)
            return max(left, reason.height()) + 2 * s["pad"] + s["gap"]
        lines = -(-self.top_n // self._columns(self.viewport().width()))
        tiles = lines * s["tile_h"] + (lines - 1) * s["gap"]
        left = s["thumb"] + 2 * s["gap"] + s["line"] + s["chooser"] + s["line"]
        return max(tiles, left) + 2 * s["pad"] + s["gap"]

    def _places(self, rect: QRect, item: Item) -> _Places:
        s = _sizes()
        card = rect.adjusted(0, 0, -s["gap"] // 2, -s["gap"])
        x, y = card.x() + s["pad"], card.y() + s["pad"]
        empty = QRect()
        if not item.in_batch:
            side = s["compact"] - 8
            thumb = QRect(x, card.y() + 4, side * 3 // 2, side)
            text = QRect(thumb.right() + s["pad"], card.y(), card.right() - thumb.right() - 2 * s["pad"],
                         card.height())
            return _Places(card, thumb, text, empty, empty, empty, [])
        thumb = QRect(x, y, s["left"], s["thumb"])
        name = QRect(x, thumb.bottom() + 1 + s["gap"], s["left"], s["line"])
        people = QRect(x, name.bottom() + 1 + s["gap"], s["left"], s["chooser"])
        note = QRect(x, people.bottom() + 1, s["left"], s["line"])
        right = QRect(x + s["left"] + s["pad"], y, card.right() - (x + s["left"] + s["pad"]) - s["pad"] + 1,
                      card.height() - 2 * s["pad"])
        tiles = []
        columns = self._columns(rect.width())
        for n in range(len(item.row.entries) if item.row else 0):
            row, column = divmod(n, columns)
            tiles.append(QRect(right.x() + column * (s["tile_w"] + s["gap"]),
                               right.y() + row * (s["tile_h"] + s["gap"]), s["tile_w"], s["tile_h"]))
        return _Places(card, thumb, name, people, note, right, tiles)

    def places(self, row: int) -> _Places:
        index = self.batch.index(row)
        return self._places(self.visualRect(index), self.batch.items[row])

    @staticmethod
    def has_chooser(item: Item) -> bool:
        return item.row is not None and len(item.row.people) > 1

    # -- painting ---------------------------------------------------------------------------
    def paint_row(self, p: QPainter, rect: QRect, number: int, item: Item) -> None:
        s = _sizes()
        t = theme.colour
        places = self._places(rect, item)
        card = QRectF(places.card).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(t("border"), 1.0))
        p.setBrush(t("panel-2"))
        p.drawRoundedRect(card, theme.RADIUS_LG, theme.RADIUS_LG)
        self._picture(p, places.thumb, item)
        current = self.hasFocus() and self.currentIndex().row() == number
        focus = self._place(number) if current else None
        caption = theme.font("caption")
        name = os.path.basename(item.path)
        if not item.in_batch:
            self._line(p, places.name, f"{name}  ·  {item.waiting}", "muted", caption)
            if current:
                self._ring(p, places.card, theme.RADIUS_LG)
            return
        self._line(p, places.name, name, "text", caption)
        row = item.row
        if row is None:
            self._reason(p, places.right, item.waiting)
        elif row.entries:
            for n, area in enumerate(places.tiles):
                self._tile(p, area, item, n + 1)
                if focus == n:
                    self._ring(p, area, theme.RADIUS_LG)
        else:
            self._reason(p, places.right, row.error)
        if row is not None and row.people:
            if self.has_chooser(item):
                self._chooser(p, places.people, item)
                if focus == CHOOSER:
                    self._ring(p, places.people, theme.RADIUS_MD)
            else:
                self._line(p, places.people, "1 person", "muted", caption)
        if item.note:
            self._line(p, places.note, item.note, "danger-text", caption)
        elif self.has_chooser(item) and not self.rankable:
            self._line(p, places.note, STALE_NOTE, "muted", caption)
        elif self.has_chooser(item):
            self._line(p, places.note, f"{len(row.people)} people in this image", "faint", caption)
        if current and focus is None:  # nothing to choose in this row: the ring is round its input
            column = QRect(places.card.x(), places.card.y(), s["left"] + 2 * s["pad"], places.card.height())
            self._ring(p, column, theme.RADIUS_LG)

    @staticmethod
    def _line(p: QPainter, area: QRect, text: str, token: str, font) -> None:
        p.setFont(font)
        p.setPen(theme.colour(token))
        shown = QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideMiddle, area.width())
        p.drawText(area, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), shown)

    @staticmethod
    def _reason(p: QPainter, area: QRect, text: str) -> None:
        p.setFont(theme.font("ui"))
        p.setPen(theme.colour("muted"))
        flags = Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap
        p.drawText(area, int(flags), text)

    @staticmethod
    def _ring(p: QPainter, area: QRect, radius: int) -> None:
        p.setPen(QPen(theme.colour("accent"), 2.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(area).adjusted(1, 1, -1, -1), radius, radius)

    def _picture(self, p: QPainter, area: QRect, item: Item) -> None:
        """The input's picture, with the matched person outlined when there are several."""
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour("media-bg"))
        p.drawRoundedRect(QRectF(area), theme.RADIUS_MD, theme.RADIUS_MD)
        image = self.inputs.get(item.path)
        if image is None:
            p.drawPixmap(QPoint(area.center().x() - 8, area.center().y() - 8),
                         theme.icon_pixmap("image", "faint", 16))
            return
        scaled = image.size().scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRectF(0, 0, scaled.width(), scaled.height())
        target.moveCenter(QRectF(area).center())
        p.drawImage(target, image)
        row = item.row
        if not self.has_chooser(item) or not row.width or not row.height:
            return
        x0, y0, x1, y1 = row.people[row.person if item.asked is None else item.asked].bbox
        sx, sy = target.width() / row.width, target.height() / row.height
        box = QRectF(target.x() + x0 * sx, target.y() + y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy)
        box = box.intersected(target.adjusted(2, 2, -2, -2))
        dark = theme.colour("shadow")
        dark.setAlphaF(0.75)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for colour, width in ((dark, 4.0), (theme.colour("accent"), 2.0)):
            p.setPen(QPen(colour, width))
            p.drawRect(box)

    def _chooser(self, p: QPainter, area: QRect, item: Item) -> None:
        row = item.row
        t = theme.colour
        p.save()
        if not self.rankable:
            p.setOpacity(theme.DISABLED_OPACITY)
        p.setPen(QPen(t("border-strong"), 1.0))
        p.setBrush(t("panel"))
        p.drawRoundedRect(QRectF(area).adjusted(0.5, 0.5, -0.5, -0.5), theme.RADIUS_MD, theme.RADIUS_MD)
        text = (f"Person {row.person + 1} of {len(row.people)}" if item.asked is None
                else f"Matching person {item.asked + 1}…")
        side = theme.icon_size(14)
        pad = theme.pick(10, 12)
        self._line(p, area.adjusted(pad, 0, -(pad + side), 0), text, "text", theme.font("ui", weight=500))
        p.drawPixmap(QPoint(area.right() - pad - side, area.center().y() - side // 2),
                     theme.icon_pixmap("chevron-down", "muted", side))
        p.restore()

    def _tile(self, p: QPainter, area: QRect, item: Item, rank: int) -> None:
        s = _sizes()
        t = theme.colour
        entry = item.row.entries[rank - 1]
        picked = rank not in item.left_out
        card = QRectF(area).adjusted(0.5, 0.5, -0.5, -0.5)
        p.save()
        if not picked:
            p.setOpacity(LEFT_OUT_OPACITY)
        p.setPen(QPen(t("accent" if picked else "border"), 1.0))
        p.setBrush(t("panel"))
        p.drawRoundedRect(card, theme.RADIUS_LG, theme.RADIUS_LG)
        pad = s["tile_pad"]
        thumb = QRectF(area.x() + pad, area.y() + pad, area.width() - 2 * pad, s["tile_thumb"])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(t("media-bg"))
        p.drawRoundedRect(thumb, theme.RADIUS_MD, theme.RADIUS_MD)
        pixmap = self.thumbs.get(entry.thumbnail)
        if pixmap is None:
            p.drawPixmap(QPoint(int(thumb.center().x()) - 8, int(thumb.center().y()) - 8),
                         theme.icon_pixmap("image", "faint", 16))
        else:
            scaled = pixmap.size().scaled(
                int(thumb.width()), int(thumb.height()), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(0, 0, scaled.width(), scaled.height())
            target.moveCenter(thumb.center())
            p.drawPixmap(target.toRect(), pixmap)
            ResultDelegate._outline(p, entry, QRectF(target.toRect()))
        marks = self.marks_provider()
        if marks is not None:
            mark = marks.get(entry.key)
            if mark.pinned or mark.used:
                ResultDelegate._mark_badges(p, mark, thumb)
        x, width = area.x() + pad, area.width() - 2 * pad
        y = int(thumb.bottom())
        name = os.path.basename(entry.path)
        self._line(p, QRect(x, y, width, s["line"]), name, "faint", theme.font("caption"))
        y += s["line"]
        score, score_font = f"{round(entry.total)}", theme.font("page-title", size_px=theme.pick(20, 24))
        score_w = QFontMetrics(score_font).horizontalAdvance(score) + 2  # (100 is the widest)
        self._line(p, QRect(x, y, score_w, s["score"]), score, "text", score_font)
        if entry.mirrored:
            height = theme.pick(22, 26)
            top = y + (s["score"] - height) / 2
            ResultDelegate._badge(p, QRectF(x + score_w, top, width - score_w, height))
        p.restore()
        # The pick box, never dimmed: filled with a check when the match is picked.
        box = QRectF(area.x() + pad + 4, area.y() + pad + 4, s["box"], s["box"])
        p.setPen(Qt.PenStyle.NoPen if picked else QPen(t("border-strong"), 2.0))
        p.setBrush(t("accent") if picked else t("panel"))
        p.drawRoundedRect(box, theme.RADIUS_SM, theme.RADIUS_SM)
        if picked:
            tick = theme.pick(14, 18)
            p.drawPixmap(QPoint(round(box.center().x() - tick / 2), round(box.center().y() - tick / 2)),
                         theme.icon_pixmap("check", "accent-fg", tick, stroke=3.0))

    # -- the mouse and the keys ---------------------------------------------------------------
    def hit(self, pos: QPoint) -> tuple[int, int] | None:
        """(row, column) of the tile or chooser at ``pos``: CHOOSER, or a tile number from 0."""
        index = self.indexAt(pos)
        if not index.isValid():
            return None
        item = self.batch.items[index.row()]
        places = self.places(index.row())
        for n, area in enumerate(places.tiles):
            if area.contains(pos):
                return index.row(), n
        if self.has_chooser(item) and places.people.contains(pos):
            return index.row(), CHOOSER
        return None

    def toggle(self, row: int, rank: int) -> None:
        item = self.batch.items[row]
        if item.row is None or not 1 <= rank <= len(item.row.entries):
            return
        item.left_out ^= {rank}
        self.batch.changed(row)
        self.picks_changed.emit()
        self._announce(row)

    def _announce(self, row: int) -> None:
        """Tell a screen reader that a row's words changed: the current index stays where it is."""
        event = QAccessibleEvent(self, QAccessible.Event.NameChanged)
        event.setChild(row)
        QAccessible.updateAccessibility(event)

    def _make_current(self, row: int) -> None:
        """Move the keyboard's row without scrolling to it."""
        with self._still():
            model = self.selectionModel()
            model.setCurrentIndex(self.batch.index(row), model.SelectionFlag.NoUpdate)

    @contextmanager
    def _still(self) -> Iterator[None]:
        """Within, a row that becomes current is not scrolled to: what was clicked stays under the
        pointer."""
        scrolls = self.hasAutoScroll()
        self.setAutoScroll(False)
        try:
            yield
        finally:
            self.setAutoScroll(scrolls)

    def open_chooser(self, row: int) -> None:
        item = self.batch.items[row]
        if not self.has_chooser(item) or not self.rankable:
            return
        current = item.row.person if item.asked is None else item.asked
        menu = QMenu(self)
        for person in range(len(item.row.people)):
            action = menu.addAction(f"Person {person + 1}" + (" (the main one)" if person == 0 else ""))
            action.setCheckable(True)
            action.setChecked(person == current)
            action.triggered.connect(lambda _checked=False, n=person: self.person_chosen.emit(row, n))
        menu.aboutToHide.connect(menu.deleteLater)
        self.menu = menu
        area = self.places(row).people
        menu.popup(self.viewport().mapToGlobal(area.bottomLeft()))

    def _press(self, event, double: bool) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        found = self.hit(event.position().toPoint())
        if found is None:
            return False
        row, column = found
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.column = column
        self._make_current(row)
        if column == CHOOSER:
            if not double:
                self.open_chooser(row)
        else:
            self.toggle(row, column + 1)  # a double-click's second toggle takes the first one back
            if double:
                self.open_requested.emit(row, column + 1)
        self.viewport().update()
        event.accept()
        return True

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if not self._press(event, False):
            with self._still():
                super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if not self._press(event, True):
            super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        found = self.hit(event.position().toPoint())
        hand = found is not None and (found[1] != CHOOSER or self.rankable)
        self.viewport().setCursor(Qt.CursorShape.PointingHandCursor if hand else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def _stops(self, row: int) -> list[int]:
        """The places the keys can be at in a row."""
        item = self.batch.items[row]
        stops = [CHOOSER] if self.has_chooser(item) else []
        return stops + list(range(len(item.row.entries) if item.row else 0))

    def _place(self, row: int) -> int | None:
        """Where the keys are in ``row``: ``column``, or the nearest place the row has; None when it
        has none."""
        stops = self._stops(row)
        if not stops:
            return None
        if self.column in stops:
            return self.column
        return stops[-1] if self.column >= 0 else stops[0]

    def _show_place(self) -> None:
        """Scroll so that the place the keys are at can be seen."""
        row = self.currentIndex().row()
        column = self._place(row) if 0 <= row < len(self.batch.items) else None
        if column is None:
            return
        places = self.places(row)
        area = places.people if column == CHOOSER else places.tiles[column]
        gap = _sizes()["gap"]
        over = area.bottom() + 1 + gap - self.viewport().height()
        bar = self.verticalScrollBar()
        if area.top() < gap:
            bar.setValue(bar.value() + area.top() - gap)
        elif over > 0:
            bar.setValue(bar.value() + min(over, area.top() - gap))

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        row = self.currentIndex().row()
        if not 0 <= row < len(self.batch.items) or event.modifiers() not in (
                Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier):
            super().keyPressEvent(event)
            return
        stops, column = self._stops(row), self._place(row)
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            if column is not None:
                at = stops.index(column) + (1 if key == Qt.Key.Key_Right else -1)
                self.column = stops[min(max(at, 0), len(stops) - 1)]
                self._show_place()
                self.viewport().update()
                self._announce(row)
        elif key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if column is not None:
                self.column = column
                self._show_place()
                if column == CHOOSER:
                    self.open_chooser(row)
                elif key == Qt.Key.Key_Space:
                    if not event.isAutoRepeat():
                        self.toggle(row, column + 1)
                else:
                    self.open_requested.emit(row, column + 1)
        elif key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            # (Qt's own step does not move at all when a row is nearly as high as the view)
            rows = max(1, self.viewport().height() // max(1, self.visualRect(self.currentIndex()).height()))
            to = row + (rows if key == Qt.Key.Key_PageDown else -rows)
            self.setCurrentIndex(self.batch.index(min(max(to, 0), len(self.batch.items) - 1)))
            self._show_place()
            self.viewport().update()
        else:
            super().keyPressEvent(event)
            current = self.currentIndex()
            column = self._place(current.row()) if current.isValid() else None
            if column is not None:
                self.column = column
                if current.row() != row:
                    self._show_place()
            return
        event.accept()

    def focusInEvent(self, event) -> None:  # noqa: N802
        super().focusInEvent(event)
        if not self.currentIndex().isValid() and self.batch.items:
            self._make_current(0)
        row = self.currentIndex().row()
        stops = self._stops(row) if 0 <= row < len(self.batch.items) else []
        if stops and self.column not in stops:
            self.column = stops[0]
        self.viewport().update()

    # -- tooltips -----------------------------------------------------------------------------
    def tip_at(self, pos: QPoint) -> str:
        index = self.indexAt(pos)
        if not index.isValid():
            return ""
        item = self.batch.items[index.row()]
        places = self.places(index.row())
        for n, area in enumerate(places.tiles):
            if area.contains(pos):
                entry = item.row.entries[n]
                who = person_words(entry)
                lines = [entry.path, *([f"Matched: {who}"] if who else []),
                         "Left out" if n + 1 in item.left_out else "Picked",
                         "Click to leave out or pick; double-click to compare"]
                return "\n".join(lines)
        if self.has_chooser(item) and (places.people.contains(pos) or places.note.contains(pos)):
            return item.note or ("Choose the person to match" if self.rankable else STALE_TIP)
        return item.path if places.card.contains(pos) else ""

    def viewportEvent(self, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.ToolTip:
            text = self.tip_at(event.pos())
            if text:
                QToolTip.showText(event.globalPos(), text, self.viewport())
            else:
                QToolTip.hideText()
            return True
        return super().viewportEvent(event)

    # -- looks --------------------------------------------------------------------------------
    def restyle(self) -> None:
        self.scheduleDelayedItemsLayout()

    def retheme(self) -> None:
        self.viewport().update()
