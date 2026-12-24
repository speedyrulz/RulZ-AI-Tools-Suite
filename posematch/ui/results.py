"""The results: a grid of matches best first, and the groups of files that could not be scored.

The grid is a QListView (icon mode) over a model of ``RankedEntry`` rows, painted by a delegate.
Thumbnails are read lazily on first paint and cached; a re-score or a filter change only
reorders rows, it never reloads a thumbnail. A tile whose match is someone other than the main
person of the picture outlines that person on the thumbnail. The groups of ``posematch.library.rank`` sit in a
row of chips above the grid: "Matches" first, then one chip per non-empty group; picking a
group shows its files instead of the grid.

What the user marked (``library/marks.py``) shows as small badges on a tile. Hidden pictures leave
the matches; the "Pinned" and "Hidden" chips after "Matches" show the tiles of the marked pictures
of the ranking. Several tiles can be selected; what can be done with them is ``shortlist.py``.
"""

from __future__ import annotations

import dataclasses
import os
from collections import OrderedDict
from collections.abc import Callable

from PySide6.QtCore import (
    QAbstractListModel,
    QItemSelection,
    QItemSelectionModel,
    QMimeData,
    QModelIndex,
    QPoint,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QDrag, QFontMetrics, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QListView,
    QMenu,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from posematch.library.marks import Mark, Marks
from posematch.library.rank import GROUP_ORDER, GROUP_TITLES, RankedEntry, RankResult
from posematch.library.view import ViewFilters, facing_counts, visible_entries

from . import theme
from .search_options import filter_words
from .widgets import Button, Chip, FlowLayout, IconLabel, Label, SectionHeader

ITEM_W, ITEM_H = 176, 236  # a tile in the old look
THUMB_W, THUMB_H = 160, 120


def tile_size() -> QSize:
    """A tile's size: the old look's, or the new look's (radius 16, the score at 28 px)."""
    return QSize(ITEM_W, ITEM_H) if not theme.NEW_LOOK else QSize(theme.px(204), theme.px(286))


def thumb_size() -> tuple[int, int]:
    return (THUMB_W, THUMB_H) if not theme.NEW_LOOK else (theme.px(176), theme.px(132))
CACHE_LIMIT = 240  # about 0.3 MB each; "Show top" starts at 200
MATCHES_KEY = "matches"
PARTS_TOO_LITTLE = "The parts left out leave too little to compare."
OUTLINE_WIDTH = 2.0  # the line round the matched person on a thumbnail, with a dark line under it
OUTLINE_UNDER = 4.0
# The rank titles name command-line steps ("run index"); the window has its own words for them.
_CHIP_TITLES = {**GROUP_TITLES, "not_analysed": "Not analysed yet", "engine_error": "Engine error"}
EntryRole = Qt.ItemDataRole.UserRole
MarkRole = Qt.ItemDataRole.UserRole + 1  # the Mark of a marked picture, else None
# The chips of the marked pictures, after "Matches": they show tiles, not the table.
MARK_CHIPS = {"pinned": "Pinned", "hidden": "Hidden"}
ALL_HIDDEN = "Every match is hidden."
BADGE_FILL_ALPHA = 0.6  # a badge on a picture: 60 percent black with a white icon
# The keys of the grid that set a mark of the selected tiles (no modifier).
MARK_KEYS = {Qt.Key.Key_P: "pinned", Qt.Key.Key_H: "hidden"}


class ThumbCache:
    """Thumbnails by file path, read on first use. At most CACHE_LIMIT are kept (the least
    recently used go first)."""

    def __init__(self, limit: int = CACHE_LIMIT) -> None:
        self._limit = limit
        self._items: OrderedDict[str, QPixmap | None] = OrderedDict()
        self.loads = 0

    def get(self, path: str | None) -> QPixmap | None:
        if not path:
            return None
        if path in self._items:
            self._items.move_to_end(path)
            return self._items[path]
        self.loads += 1
        pixmap = QPixmap(path)
        value = None if pixmap.isNull() else pixmap
        self._items[path] = value
        while len(self._items) > self._limit:
            self._items.popitem(last=False)
        return value

    def forget_missing(self) -> None:
        """Try a thumbnail that could not be read again the next time it is drawn."""
        for path in [p for p, pixmap in self._items.items() if pixmap is None]:
            del self._items[path]

    def __len__(self) -> int:
        return len(self._items)


def person_words(entry: RankedEntry) -> str:
    """'person 2 of 3' for a match by someone other than the main person of the picture, else ''."""
    return f"person {entry.person + 1} of {entry.people_in_reference}" if entry.person > 0 else ""


def person_outline(entry: RankedEntry, picture: QRectF) -> QRectF | None:
    """Where the matched person is in ``picture`` (where the thumbnail is drawn), kept inside it so
    that the whole line shows. None for the main person, without a box or picture size, or when
    nothing of the box is in the picture. Not mirrored: thumbnails are drawn as the file is."""
    if entry.person <= 0:
        return None
    box, size = entry.box, entry.image_size
    if box is None or size is None:
        return None
    sx, sy = picture.width() / size[0], picture.height() / size[1]
    area = QRectF(picture.left() + box[0] * sx, picture.top() + box[1] * sy,
                  (box[2] - box[0]) * sx, (box[3] - box[1]) * sy)
    half = OUTLINE_UNDER / 2
    area = area.intersected(picture.adjusted(half, half, -half, -half))
    return None if area.isEmpty() else area


def limbs_line(entry: RankedEntry) -> str:
    """A tile's last line: the limbs compared, after the matched person when that is not the main one."""
    limbs = f"{entry.limbs_compared} limbs"
    who = person_words(entry)
    return f"{who.capitalize()} · {limbs}" if who else limbs


class ResultsModel(QAbstractListModel):
    """The visible matches: best first, those that pass the view filters, at most top N. With
    ``only`` set (a chip of marked pictures), those entries are the rows instead."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._all: list[RankedEntry] = []
        self._rows: list[RankedEntry] = []
        self._filters = ViewFilters()
        self._top_n = 200
        self._matches = 0
        self.only: list[RankedEntry] | None = None
        self.marks: Marks | None = None

    def set_entries(self, entries: list[RankedEntry]) -> None:
        self._all = list(entries)
        self.show_rows(self.next_rows())

    def set_filters(self, filters: ViewFilters | float, top_n: int) -> None:
        """``filters``, or just a minimum score."""
        if not isinstance(filters, ViewFilters):
            filters = ViewFilters(min_score=float(filters))
        self._top_n = int(top_n)
        self.use_filters(filters)
        self.show_rows(self.next_rows())

    def use_filters(self, filters: ViewFilters) -> None:
        """Filter by ``filters`` from the next ``next_rows`` on; no row changes yet."""
        self._filters = filters

    def next_rows(self) -> list[RankedEntry]:
        """The rows as they should be now (``show_rows`` shows them)."""
        matches = visible_entries(self._all, self._filters, self._top_n)
        self._matches = len(matches)
        return matches if self.only is None else list(self.only)

    def show_rows(self, rows: list[RankedEntry]) -> None:
        self.beginResetModel()
        self._rows = rows
        self.endResetModel()

    def rows(self) -> list[RankedEntry]:
        """The rows themselves, not a copy: only to be read."""
        return self._rows

    def matches_count(self) -> int:
        """How many matches there are, also while the rows are the marked pictures."""
        return self._matches

    def mark_of(self, entry: RankedEntry) -> Mark | None:
        """The marks of a marked picture, else None."""
        if self.marks is None or not len(self.marks):
            return None
        mark = self.marks.get(entry.key)
        return mark if mark.pinned or mark.hidden or mark.used else None

    def entries(self) -> list[RankedEntry]:
        return list(self._rows)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self._rows)

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        flags = super().flags(index)
        return flags | Qt.ItemFlag.ItemIsDragEnabled if index.isValid() else flags

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self._rows):
            return None
        entry = self._rows[index.row()]
        if role == EntryRole:
            return entry
        if role == MarkRole:
            return self.mark_of(entry)
        if role == Qt.ItemDataRole.DisplayRole:
            return os.path.basename(entry.path)
        if role == Qt.ItemDataRole.ToolTipRole:
            who = person_words(entry)
            lines = [entry.path, *([f"Matched: {who}"] if who else [])]
            mark = self.mark_of(entry)
            if mark is not None:
                words = (("Pinned", mark.pinned), ("Hidden", mark.hidden), ("Used", mark.used))
                lines += [word for word, on in words if on]
            return "\n".join(lines)
        return None


class ResultDelegate(QStyledItemDelegate):
    """One match: thumbnail, file name, the total score large, pose and facing, a Mirrored
    badge when the mirrored pose matched, and the number of limbs compared. A match by someone other
    than the main person is outlined on the thumbnail and named before the limbs."""

    def __init__(self, cache: ThumbCache, parent=None) -> None:
        super().__init__(parent)
        self._cache = cache

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return tile_size()

    def paint(self, painter: QPainter, option, index) -> None:
        entry = index.data(EntryRole)
        if entry is None:
            return
        t = theme.colour
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        new = theme.NEW_LOOK
        inset = theme.pick(4, 7)  # half the gap between tiles: 8 px, 14 px (space-3.5) in the new look
        card = QRectF(option.rect).adjusted(inset, inset, -inset, -inset)
        radius = theme.RADIUS_XL if new else theme.RADIUS_LG
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(t("hover") if hover else t("panel-2"))
        painter.drawRoundedRect(card, radius, radius)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(t("accent") if selected else (t("border-strong") if hover else t("border")), 2.0 if selected else 1.0))
        painter.drawRoundedRect(card.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)

        pad = theme.pick(8, 12)
        thumb_w, thumb_h = thumb_size()
        thumb_rect = QRectF(card.left() + pad, card.top() + pad, card.width() - 2 * pad if new else thumb_w, thumb_h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(t("media-bg"))
        painter.drawRoundedRect(thumb_rect, theme.RADIUS_MD, theme.RADIUS_MD)
        pixmap = self._cache.get(entry.thumbnail)
        if pixmap is not None:
            scaled = pixmap.size().scaled(int(thumb_rect.width()), int(thumb_rect.height()), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(0, 0, scaled.width(), scaled.height())
            target.moveCenter(thumb_rect.center())
            painter.drawPixmap(target.toRect(), pixmap)
            self._outline(painter, entry, QRectF(target.toRect()))
        else:
            painter.drawPixmap(QPoint(int(thumb_rect.center().x() - 8), int(thumb_rect.center().y() - 8)),
                               theme.icon_pixmap("image", "faint", 16))
        mark = index.data(MarkRole)
        if mark is not None:
            self._mark_badges(painter, mark, thumb_rect)

        x = card.left() + pad
        width = card.width() - 2 * pad
        y = thumb_rect.bottom() + theme.pick(6, 10)
        line = theme.pick(16, 20)
        name_font = theme.font("caption")
        painter.setFont(name_font)
        painter.setPen(t("faint"))
        name = QFontMetrics(name_font).elidedText(os.path.basename(entry.path), Qt.TextElideMode.ElideMiddle, int(width))
        painter.drawText(QRectF(x, y, width, line), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), name)

        y += theme.pick(18, 24)
        score_font = theme.font("page-title", size_px=22 if not new else 28)
        score_h, score_w = theme.pick(30, 38), theme.pick(60, 60)
        painter.setFont(score_font)
        painter.setPen(t("text"))
        painter.drawText(QRectF(x, y, score_w, score_h), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), f"{round(entry.total)}")
        if entry.mirrored:
            badge_h = theme.pick(22, 28)
            self._badge(painter, QRectF(x + score_w - theme.pick(6, 0), y + (score_h - badge_h) / 2, width - score_w + theme.pick(6, 0), badge_h))

        y += theme.pick(32, 42)
        small = theme.font("caption")
        painter.setFont(small)
        painter.setPen(t("muted"))
        facing = "n/a" if entry.facing is None else f"{round(entry.facing)}"
        painter.drawText(QRectF(x, y, width, line), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                         f"Pose {round(entry.pose)} · Facing {facing}")
        y += theme.pick(17, 22)
        painter.setPen(t("faint"))
        last = QFontMetrics(small).elidedText(limbs_line(entry), Qt.TextElideMode.ElideRight, int(width))
        painter.drawText(QRectF(x, y, width, line), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                         last)
        painter.restore()

    @staticmethod
    def _mark_badges(painter: QPainter, mark: Mark, picture: QRectF) -> None:
        """Round icon badges in the top right corner of the thumbnail: pinned, and left of it used."""
        side, inset, gap = theme.pick(24, 28), theme.pick(4, 6), theme.pick(4, 4)
        fill = theme.colour("shadow")  # black in both themes; faint in the light one
        fill.setAlphaF(BADGE_FILL_ALPHA)
        x = picture.right() - inset - side
        for name, on in (("pin", mark.pinned), ("check", mark.used)):
            if not on:
                continue
            area = QRectF(x, picture.top() + inset, side, side)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fill)
            painter.drawEllipse(area)
            icon = theme.ICON_SM
            corner = QPoint(round(area.center().x() - icon / 2), round(area.center().y() - icon / 2))
            painter.drawPixmap(corner, theme.icon_pixmap(name, "accent-fg", icon))
            x -= side + gap

    @staticmethod
    def _outline(painter: QPainter, entry: RankedEntry, picture: QRectF) -> None:
        """The accent line round the matched person, over a dark one so it shows on any picture."""
        area = person_outline(entry, picture)
        if area is None:
            return
        dark = theme.colour("shadow")  # black in both themes; faint in the light one
        dark.setAlphaF(0.75)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for colour, width in ((dark, OUTLINE_UNDER), (theme.colour("accent"), OUTLINE_WIDTH)):
            painter.setPen(QPen(colour, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap,
                                Qt.PenJoinStyle.MiterJoin))
            painter.drawRect(area)

    @staticmethod
    def _badge(painter: QPainter, area: QRectF) -> None:
        """A small 'Mirrored' pill with the flip icon, right-aligned in ``area``."""
        font = theme.font("badge")
        text = "Mirrored"
        side, gap = theme.pick(8, 10), theme.pick(4, 6)
        w = QFontMetrics(font).horizontalAdvance(text) + side + theme.ICON_SM + gap + side + theme.pick(2, 0)
        rect = QRectF(area.right() - w, area.top(), w, area.height())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.colour("accent-soft"))
        painter.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
        painter.drawPixmap(QPoint(int(rect.left() + side), int(rect.center().y() - theme.ICON_SM / 2)),
                           theme.icon_pixmap("flip-horizontal-2", "accent-text", theme.ICON_SM))
        painter.setFont(font)
        painter.setPen(theme.colour("accent-text"))
        painter.drawText(QRectF(rect.left() + side + theme.ICON_SM + gap, rect.top(), rect.width(), rect.height()),
                         int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), text)


class DragGrid(QListView):
    """The result grid. A press-and-move on a tile calls ``startDrag``, which here only emits
    ``drag_wanted(index)``; the panel builds the drag. (Measured: ``setMovement(Static)``
    switches ``dragEnabled`` off, so ``setDragEnabled(True)`` must come after it; the model must also
    flag its rows draggable. Qt's own mime data is not used.) P and H ask to pin or hide the
    selected tiles; the keys do this only while the grid has the focus."""

    drag_wanted = Signal(QModelIndex)
    mark_key = Signal(str)  # "pinned" or "hidden"

    def keyPressEvent(self, event) -> None:  # noqa: N802
        mark = MARK_KEYS.get(event.key())
        if mark is None or event.modifiers() != Qt.KeyboardModifier.NoModifier:
            super().keyPressEvent(event)
            return
        if not event.isAutoRepeat():  # a held key must not switch the mark on and off
            self.mark_key.emit(mark)
        event.accept()

    def startDrag(self, supported_actions) -> None:  # noqa: N802
        index = self.currentIndex()
        if index.isValid():
            self.drag_wanted.emit(index)


class _GivingStack(QStackedWidget):
    """The pages under the chips. In a low window they give way, so the chips keep their height:
    without this the wrapped text of the empty page claims half of the space."""

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return False


class ResultsPanel(QFrame):
    """Chips, the grid and the group lists, with an empty state in front of them."""

    result_activated = Signal(object)  # RankedEntry: double-click or Enter (the compare view, task 3.2)
    summary_changed = Signal(str)  # "9 shown of 9 scored · 10 in the library", or "" (the new look's header shows it)
    # Called with (RankedEntry, QMenu) before a context menu is shown; the menu is shown only if
    # a slot added an action (the hand-over actions, task 3.3).
    context_menu_requested = Signal(object, object)
    reset_requested = Signal()  # "Reset options" on the empty page
    # Like context_menu_requested, for a right-click inside a selection of several (a list, QMenu).
    selection_menu_requested = Signal(object, object)
    mark_key_pressed = Signal(str, object)  # "pinned" or "hidden", the selected entries
    dragged_out = Signal(object)  # the entry whose file was dragged out and dropped
    facing_counts_changed = Signal(object)  # {facing group: entries}, or None without a result

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        pad = int(theme.SPACE["space-3.5"])
        col = QVBoxLayout(self)
        col.setContentsMargins(pad, pad, pad, pad)
        col.setSpacing(int(theme.SPACE["space-3"]))
        self.header = SectionHeader("Results", "search")
        self.summary = Label("", "caption", "faint")
        self.header.addAction(self.summary)
        col.addWidget(self.header)

        self.chip_row = FlowLayout()
        self.chip_row.setSpacing(int(theme.SPACE["space-2"]))
        self.chip_widget = QWidget()
        self.chip_widget.setLayout(self.chip_row)
        self.chip_widget.setVisible(False)
        col.addWidget(self.chip_widget)

        # Shown while several copies are saved, whatever the panel shows (``shortlist.py``).
        self.stop_button = Button("Stop saving", "secondary", "md", icon="square")
        self.stop_button.setVisible(False)
        col.addWidget(self.stop_button, 0, Qt.AlignmentFlag.AlignLeft)

        self.cache = ThumbCache()
        self.model = ResultsModel(self)
        self.drag_mime_provider: Callable[[RankedEntry], QMimeData | None] | None = None
        self.grid = DragGrid()
        self.grid.drag_wanted.connect(self._on_drag_wanted)
        self.grid.mark_key.connect(self._on_mark_key)
        self.grid.setModel(self.model)
        self.grid.setItemDelegate(ResultDelegate(self.cache, self.grid))
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        # after setMovement: Static switches Qt's drag off, and this turns it back on
        self.grid.setDragEnabled(True)
        self.grid.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.grid.setUniformItemSizes(True)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.grid.setMouseTracking(True)
        self.grid.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        # `activated` comes on a double-click and on Enter (a double-click also sends `doubleClicked`;
        # connecting both opened the compare view twice).
        self.grid.activated.connect(self._on_activated)
        self.grid.customContextMenuRequested.connect(self._on_context_menu)

        self.group_table = QTableWidget(0, 3)
        self.group_table.setHorizontalHeaderLabels(["File", "Folder", "Detail"])
        self.group_table.horizontalHeader().setStretchLastSection(True)
        self.group_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.group_table.verticalHeader().setVisible(False)
        self.group_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.group_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.group_table.setAlternatingRowColors(True)

        self.empty = Label("", "ui", "muted")
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # The empty state: the words, and in the new look an icon tile and one button (New library,
        # Browse) from ``empty_action_provider``.
        self.empty_action_provider: Callable[[], tuple | None] | None = None
        self.empty_page = QWidget()
        empty_col = QVBoxLayout(self.empty_page)
        empty_col.setContentsMargins(0, 0, 0, 0)
        empty_col.setSpacing(int(theme.SPACE["space-3"]))
        self.empty_icon = IconLabel("image", "muted", 24)
        self.empty_icon.setVisible(False)
        self.empty_button = Button("", "primary", "md")
        self.empty_button.setVisible(False)
        self.empty_button.clicked.connect(self._on_empty_action)
        self._empty_callback: Callable[[], None] | None = None
        empty_col.addStretch(1)
        empty_col.addWidget(self.empty_icon, 0, Qt.AlignmentFlag.AlignHCenter)
        empty_col.addWidget(self.empty)
        empty_col.addWidget(self.empty_button, 0, Qt.AlignmentFlag.AlignHCenter)
        empty_col.addStretch(1)
        self.stack = _GivingStack()
        self.stack.setMinimumHeight(60)
        self.stack.addWidget(self.empty_page)  # 0
        self.stack.addWidget(self.grid)  # 1
        self.stack.addWidget(self.group_table)  # 2
        col.addWidget(self.stack, 1)

        self._result: RankResult | None = None
        self._message: str | None = None
        self._group = MATCHES_KEY
        self._options = ViewFilters()  # as the search options set them
        self._filters = ViewFilters()  # the same, with the hidden pictures
        self._marks: Marks | None = None
        # the entries of this ranking per mark chip, and what they were found for
        self._marked: dict[str, list[RankedEntry]] = {key: [] for key in MARK_CHIPS}
        self._marked_for: tuple = (None, frozenset(), frozenset())
        self._parts_left_out = False  # the result was scored with body parts left out
        self._counts: dict[str, int] | None = None
        self._counting = False  # counted only while the chips show (the options are unfolded)
        self._chips: dict[str, Chip] = {}
        self._filled: tuple[str, list] | None = None  # the group the table shows, to skip a refill
        self._summary = ""
        self._refresh()

    def apply_look(self, new: bool) -> None:
        """A card of its own in the old look; in the new look the lower part of the results card
        (the window's header shows the counts)."""
        self.setObjectName("resultsArea" if new else "card")
        self.style().unpolish(self)
        self.style().polish(self)
        self.setFrameStyle(self.frameStyle())  # the frame width the card's border sets, again
        self.header.setVisible(not new)
        pad = 0 if new else 14
        theme.set_margins(self.layout(), pad, pad, pad, pad, 14 if new else 12)
        self.grid.setSpacing(0)
        self.grid.doItemsLayout()
        self._refresh()

    def summary_text(self) -> str:
        return self._summary

    def _set_summary(self, text: str) -> None:
        self.summary.setText(text)
        if text != self._summary:
            self._summary = text
            self.summary_changed.emit(text)

    def _show_empty(self, text: str, action: tuple | None = None) -> None:
        self.empty.setText(text)
        if action is None and theme.NEW_LOOK and self.empty_action_provider:
            action = self.empty_action_provider()
        self.empty_icon.setVisible(theme.NEW_LOOK)
        if action is None:
            self.empty_button.setVisible(False)
            self._empty_callback = None
        else:
            label, icon, callback = action
            self.empty_button.setText(label)
            self.empty_button.setIconName(icon)
            self.empty_button.updateGeometry()
            self.empty_button.setVisible(True)
            self._empty_callback = callback
        self.stack.setCurrentIndex(0)

    def _on_empty_action(self) -> None:
        if self._empty_callback is not None:
            self._empty_callback()

    # -- API --------------------------------------------------------------------------------
    def set_filters(self, filters: ViewFilters | float, top_n: int) -> None:
        """Filter the grid (``filters``, or just a minimum score). Only reorders and refilters
        rows: thumbnails stay cached."""
        if not isinstance(filters, ViewFilters):
            filters = ViewFilters(min_score=filters)
        self._options = filters
        self._sync_view()
        self._keeping_current(lambda: self.model.set_filters(self._filters, top_n))
        self._refresh()

    def set_marks(self, marks: Marks) -> None:
        """What the user has marked. The scroll position and the selection stay."""
        self._marks = marks
        self.model.marks = marks
        self._sync_view()
        self.model.use_filters(self._filters)
        rows = self.model.next_rows()
        old = self.model.rows()
        if len(rows) == len(old) and all(a is b for a, b in zip(rows, old)):
            self.grid.viewport().update()  # only badges change
        else:
            self._replace_rows(rows)
        self._refresh()

    def set_parts_left_out(self, left_out: bool) -> None:
        """Whether the result set next was scored with body parts left out (for its empty text)."""
        self._parts_left_out = left_out

    def set_result(self, result: RankResult | None) -> None:
        self._result = result
        self._message = None
        self.cache.forget_missing()
        if (self._group != MATCHES_KEY and self._group not in MARK_CHIPS
                and (result is None or not result.groups.get(self._group))):
            self._group = MATCHES_KEY
            self._empty_group_table()
        self._sync_view()
        self._keeping_current(lambda: self.model.set_entries([] if result is None else result.people))
        self._refresh()

    def clear(self, message: str | None = None) -> None:
        """Forget the results (a new input, another library or engine). ``message`` replaces the
        empty-state text."""
        self._result = None
        self._group = MATCHES_KEY
        self._message = message
        self.cache.forget_missing()
        self._sync_view()
        self.model.set_entries([])
        self._empty_group_table()
        self._refresh()

    def has_result(self) -> bool:
        return self._result is not None

    def entry_for(self, path: str) -> RankedEntry | None:
        """The match of a file as the list has it: the one its tile shows, or the file's best when
        no tile shows it. None when the file is not in the ranking."""
        for entry in self.model.rows():
            if entry.path == path:
                return entry
        ranked = [] if self._result is None else self._result.ranked
        return next((e for e in ranked if e.path == path), None)

    def show_message(self, message: str | None) -> None:
        self._message = message
        self._refresh()

    def group_keys(self) -> list[str]:
        return [k for k in self._chips if k != MATCHES_KEY]

    def select_group(self, key: str) -> None:
        if key == MATCHES_KEY or (self._result is not None
                                  and (self._marked.get(key) or self._result.groups.get(key))):
            shown = self.model.only
            self._group = key
            self._sync_view()
            if self.model.only is not shown:
                rows = self.model.next_rows()
                self._keeping_current(lambda: self.model.show_rows(rows))
                self.grid.scrollToTop()
            self._refresh()

    def selected_entries(self) -> list[RankedEntry]:
        """The selected tiles' entries, in the order of the grid."""
        rows = self.model.rows()
        return [rows[r] for r in sorted(self._selected_rows())]

    # -- internals --------------------------------------------------------------------------
    def _sync_view(self) -> None:
        """The hidden pictures for the filters, the marked pictures of this ranking, the chip that
        can stay chosen and what the model therefore shows. No row changes yet."""
        marks, result = self._marks, self._result
        pinned = frozenset() if marks is None else marks.keys("pinned")
        hidden = frozenset() if marks is None else marks.keys("hidden")
        self._filters = dataclasses.replace(self._options, hidden=hidden) if hidden else self._options
        found, pinned_for, hidden_for = self._marked_for
        if result is not found or pinned != pinned_for or hidden != hidden_for:
            # (only when one of these changed: a slider step does not look through the ranking again)
            self._marked_for = (result, pinned, hidden)
            for chip, keys in (("pinned", pinned), ("hidden", hidden)):
                self._marked[chip] = ([] if result is None or not keys
                                      else [e for e in result.ranked if e.key in keys])
        if self._group in MARK_CHIPS and not self._marked[self._group]:
            self._group = MATCHES_KEY
        self.model.only = self._marked.get(self._group)

    def _selected_rows(self) -> set[int]:
        rows: set[int] = set()
        for part in self.grid.selectionModel().selection():
            rows.update(range(part.top(), part.bottom() + 1))
        return rows

    def _keeping_current(self, change: Callable[[], None]) -> None:
        """Run a model change (it resets the model), select again the tiles of the files that were
        selected and are still shown, and make the current tile current again when its file is.
        The scroll position is left as the reset made it."""
        view = self.grid
        entry = self._entry_at(view.currentIndex())
        rows = self.model.rows()
        chosen = {rows[r].path for r in self._selected_rows()}
        change()
        if entry is None and not chosen:
            return
        current, runs = None, []  # runs: [first, last] rows to select
        for i, e in enumerate(self.model.rows()):
            if e.path in chosen:
                if runs and runs[-1][1] == i - 1:
                    runs[-1][1] = i
                else:
                    runs.append([i, i])
            if entry is not None and current is None and e.path == entry.path:
                current = i
        selection = view.selectionModel()
        if current is not None:
            bar = view.verticalScrollBar()
            value = bar.value()
            index = self.model.index(current, 0)
            selection.setCurrentIndex(index, QItemSelectionModel.SelectionFlag.NoUpdate)
            bar.setValue(value)
        if runs:
            keep = QItemSelection()
            for first, last in runs:  # one call at the end: a few thousand tiles stay quick
                keep.select(self.model.index(first, 0), self.model.index(last, 0))
            selection.select(keep, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def _replace_rows(self, rows: list[RankedEntry]) -> None:
        """Show ``rows`` after a mark changed: the grid stays where it is, and when the current tile
        left it, the one now in its place is current, and selected if the old one was and no other is, so the keys go
        on from there and the grid shows where."""
        view = self.grid
        bar = view.verticalScrollBar()
        value, before = bar.value(), view.currentIndex().row()
        was_selected = view.selectionModel().isSelected(view.currentIndex())
        self._keeping_current(lambda: self.model.show_rows(rows))
        if before >= 0 and rows and not view.currentIndex().isValid():
            index = self.model.index(min(before, len(rows) - 1), 0)
            flag = QItemSelectionModel.SelectionFlag
            take = was_selected and not self._selected_rows()
            view.selectionModel().setCurrentIndex(index, flag.Select if take else flag.NoUpdate)
        view.doItemsLayout()  # at once: without it the scroll bar has no range to be set in
        bar.setValue(value)

    def set_counting(self, on: bool) -> None:
        """Whether the facing counts are wanted. Off, they are cleared, never left to go stale."""
        self._counting = on
        self._sync_counts()

    def _sync_counts(self) -> None:
        counts = (facing_counts(self._result.people, self._filters)
                  if self._counting and self._result is not None else None)
        if counts != self._counts:
            self._counts = counts
            self.facing_counts_changed.emit(counts)

    def _refresh(self) -> None:
        self._rebuild_chips()
        self._sync_counts()
        result = self._result
        if result is None:
            self._set_summary("")
            self._show_empty(self._message or "Drop an image to see the matches, best first.")
            return
        shown = self.model.matches_count()
        hidden = len(self._marked["hidden"])
        aside = f" · {hidden} hidden" if hidden else ""
        scored = f"{shown} shown of {result.scored} scored{aside}"
        self._set_summary(f"{scored} · {result.members} in the library")
        if self._group != MATCHES_KEY and self._group not in MARK_CHIPS:
            self._fill_group(self._group)
            self.stack.setCurrentIndex(2)
        elif self._group == MATCHES_KEY and shown == 0:
            reset = None
            if result.scored == 0:
                text = "Nothing in this library could be scored yet. Analyse the library first, or look at the groups above."
            elif not result.ranked and self._parts_left_out and result.groups.get("not_enough_body"):
                text, reset = PARTS_TOO_LITTLE, self._reset_action()
            elif not result.ranked:
                text = "Not enough of the body is visible to compare. Look at the groups above."
            elif self._filters.hidden and visible_entries(
                    result.people, dataclasses.replace(self._filters, hidden=frozenset()), 1):
                text = ALL_HIDDEN
            elif self._filters.narrows and any(e.total >= self._filters.min_score for e in result.people):
                text = f"No match passes the options: {', '.join(filter_words(self._filters))}."
                reset = self._reset_action()
            else:
                text = f"No match at or above {self._filters.min_score:g}"
            self._show_empty(self._message or text, None if self._message else reset)
        else:
            self.stack.setCurrentIndex(1)

    def _reset_action(self) -> tuple:
        return "Reset options", "refresh-cw", self.reset_requested.emit

    def _rebuild_chips(self) -> None:
        result = self._result
        entries = []
        if result is not None:
            entries = [(MATCHES_KEY, "Matches", self.model.matches_count())]
            entries += [(key, title, len(self._marked[key])) for key, title in MARK_CHIPS.items()
                        if self._marked[key]]
            for key in GROUP_ORDER:
                n = len(result.groups.get(key, ()))
                if n:
                    entries.append((key, _CHIP_TITLES[key], n))
        if result is not None and [k for k, _t, _n in entries] == list(self._chips):
            # The same chips as before (every slider tick lands here): only the counts and the
            # checked one change, so no widget is destroyed or made.
            for key, _title, count in entries:
                chip = self._chips[key]
                if chip.count() != count:
                    chip.setCount(count)
                chip.setChecked(key == self._group)
            self.chip_widget.setVisible(len(entries) > 1)
            return
        while self.chip_row.count():
            item = self.chip_row.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._chips = {}
        if result is None:
            self.chip_widget.setVisible(False)
            return
        for key, title, count in entries:
            chip = Chip(title, count)
            chip.setChecked(key == self._group)
            chip.clicked.connect(lambda _checked=False, k=key: self.select_group(k))
            self.chip_row.addWidget(chip)
            self._chips[key] = chip
        self.chip_widget.setVisible(len(entries) > 1)

    def _empty_group_table(self) -> None:
        """The table is not shown: let its cells go (three per file, for a whole library)."""
        self.group_table.setRowCount(0)
        self._filled = None

    def _fill_group(self, key: str) -> None:
        entries = self._result.groups.get(key, []) if self._result else []
        if self._filled == (key, entries) and self.group_table.rowCount() == len(entries):
            return  # set_filters does not change the groups: nothing to refill
        table = self.group_table
        header = table.horizontalHeader()
        # ResizeToContents on column 0 measures the whole column after every row added (quadratic):
        # fill with a fixed mode and updates off, then measure once.
        table.setUpdatesEnabled(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        try:
            table.setRowCount(len(entries))
            for row, entry in enumerate(entries):
                table.setItem(row, 0, QTableWidgetItem(os.path.basename(entry.path)))
                table.setItem(row, 1, QTableWidgetItem(os.path.dirname(entry.path)))
                table.setItem(row, 2, QTableWidgetItem(entry.error or ""))
            table.resizeColumnToContents(0)
        finally:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            table.setUpdatesEnabled(True)
        self._filled = (key, list(entries))

    def _entry_at(self, index: QModelIndex) -> RankedEntry | None:
        return index.data(EntryRole) if index.isValid() else None

    def _on_activated(self, index: QModelIndex) -> None:
        entry = self._entry_at(index)
        if entry is not None:
            self.result_activated.emit(entry)

    def _on_drag_wanted(self, index: QModelIndex) -> None:
        """A press-and-move on a result: drag its file out (the window sets ``drag_mime_provider``;
        none, no drag). The grid always drags the original file."""
        entry = self._entry_at(index)
        provider = self.drag_mime_provider
        if entry is None or provider is None:
            return
        mime = provider(entry)
        if mime is None:
            return
        drag = QDrag(self.grid)
        drag.setMimeData(mime)
        pixmap = self.cache.get(entry.thumbnail)
        if pixmap is not None:
            thumb_w, thumb_h = thumb_size()
            drag.setPixmap(pixmap.scaled(thumb_w // 2, thumb_h // 2, Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))
        if drag.exec(Qt.DropAction.CopyAction) != Qt.DropAction.IgnoreAction:
            self.dragged_out.emit(entry)

    def _on_mark_key(self, mark: str) -> None:
        chosen = self.selected_entries()
        if chosen:
            self.mark_key_pressed.emit(mark, chosen)

    def _on_context_menu(self, pos: QPoint) -> None:
        index = self.grid.indexAt(pos)
        entry = self._entry_at(index)
        if entry is None:
            return
        selection = self.grid.selectionModel()
        if not selection.isSelected(index):  # a tile outside the selection: the menu is its own
            selection.setCurrentIndex(index, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        chosen = self.selected_entries()
        menu = QMenu(self)
        if len(chosen) > 1:
            self.selection_menu_requested.emit(chosen, menu)
        else:
            self.context_menu_requested.emit(entry, menu)
        if menu.actions():  # shows nothing until a later task adds actions
            menu.aboutToHide.connect(menu.deleteLater)  # (an action runs before the deferred delete)
            menu.popup(self.grid.viewport().mapToGlobal(pos))
        else:
            menu.deleteLater()

    def retheme(self) -> None:
        self.grid.viewport().update()
