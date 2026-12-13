"""The results: a grid of matches best first, and the groups of files that could not be scored.

The grid is a QListView (icon mode) over a model of ``RankedEntry`` rows, painted by a delegate.
Thumbnails are read lazily on first paint and cached; a re-score or a filter change only
reorders rows, it never reloads a thumbnail. The groups of ``posematch.library.rank`` sit in a
row of chips above the grid: "Matches" first, then one chip per non-empty group; picking a
group shows its files instead of the grid.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable

from PySide6.QtCore import (
    QAbstractListModel,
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
    QHBoxLayout,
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

from posematch.library.rank import GROUP_ORDER, GROUP_TITLES, RankedEntry, RankResult

from . import theme
from .widgets import Chip, Label, SectionHeader

ITEM_W, ITEM_H = 176, 236
THUMB_W, THUMB_H = 160, 120
CACHE_LIMIT = 600
MATCHES_KEY = "matches"
EntryRole = Qt.ItemDataRole.UserRole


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

    def __len__(self) -> int:
        return len(self._items)


class ResultsModel(QAbstractListModel):
    """The visible matches: best first, at or above the minimum score, at most top N."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._all: list[RankedEntry] = []
        self._rows: list[RankedEntry] = []
        self._min_score = 0.0
        self._top_n = 200

    def set_entries(self, entries: list[RankedEntry]) -> None:
        self._all = list(entries)
        self._refilter()

    def set_filters(self, min_score: float, top_n: int) -> None:
        self._min_score, self._top_n = float(min_score), int(top_n)
        self._refilter()

    def _refilter(self) -> None:
        rows = [e for e in self._all if e.total >= self._min_score][: self._top_n]
        self.beginResetModel()
        self._rows = rows
        self.endResetModel()

    def entries(self) -> list[RankedEntry]:
        return list(self._rows)

    def total_scored(self) -> int:
        return len(self._all)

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
        if role == Qt.ItemDataRole.DisplayRole:
            return os.path.basename(entry.path)
        if role == Qt.ItemDataRole.ToolTipRole:
            return entry.path
        return None


class ResultDelegate(QStyledItemDelegate):
    """One match: thumbnail, file name, the total score large, pose and facing, a Mirrored
    badge when the mirrored pose matched, and the number of limbs compared."""

    def __init__(self, cache: ThumbCache, parent=None) -> None:
        super().__init__(parent)
        self._cache = cache

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return QSize(ITEM_W, ITEM_H)

    def paint(self, painter: QPainter, option, index) -> None:
        entry = index.data(EntryRole)
        if entry is None:
            return
        t = theme.colour
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        card = QRectF(option.rect).adjusted(4, 4, -4, -4)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(t("hover") if hover else t("panel-2"))
        painter.drawRoundedRect(card, theme.RADIUS_LG, theme.RADIUS_LG)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(t("accent") if selected else (t("border-strong") if hover else t("border")), 2.0 if selected else 1.0))
        painter.drawRoundedRect(card.adjusted(0.5, 0.5, -0.5, -0.5), theme.RADIUS_LG, theme.RADIUS_LG)

        thumb_rect = QRectF(card.left() + 8, card.top() + 8, THUMB_W, THUMB_H)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(t("media-bg"))
        painter.drawRoundedRect(thumb_rect, theme.RADIUS_MD, theme.RADIUS_MD)
        pixmap = self._cache.get(entry.thumbnail)
        if pixmap is not None:
            scaled = pixmap.size().scaled(int(thumb_rect.width()), int(thumb_rect.height()), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(0, 0, scaled.width(), scaled.height())
            target.moveCenter(thumb_rect.center())
            painter.drawPixmap(target.toRect(), pixmap)
        else:
            painter.drawPixmap(QPoint(int(thumb_rect.center().x() - 8), int(thumb_rect.center().y() - 8)),
                               theme.icon_pixmap("image", "faint", 16))

        x = card.left() + 8
        width = card.width() - 16
        y = thumb_rect.bottom() + 6
        name_font = theme.font("caption")
        painter.setFont(name_font)
        painter.setPen(t("faint"))
        name = QFontMetrics(name_font).elidedText(os.path.basename(entry.path), Qt.TextElideMode.ElideMiddle, int(width))
        painter.drawText(QRectF(x, y, width, 16), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), name)

        y += 18
        score_font = theme.font("page-title", size_px=22)
        painter.setFont(score_font)
        painter.setPen(t("text"))
        painter.drawText(QRectF(x, y, 60, 30), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), f"{round(entry.total)}")
        if entry.mirrored:
            self._badge(painter, QRectF(x + 54, y + 4, width - 54, 22))

        y += 32
        small = theme.font("caption")
        painter.setFont(small)
        painter.setPen(t("muted"))
        facing = "n/a" if entry.facing is None else f"{round(entry.facing)}"
        painter.drawText(QRectF(x, y, width, 16), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                         f"Pose {round(entry.pose)} · Facing {facing}")
        y += 17
        painter.setPen(t("faint"))
        painter.drawText(QRectF(x, y, width, 16), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                         f"{entry.limbs_compared} limbs")
        painter.restore()

    @staticmethod
    def _badge(painter: QPainter, area: QRectF) -> None:
        """A small 'Mirrored' pill with the flip icon, right-aligned in ``area``."""
        font = theme.font("badge")
        text = "Mirrored"
        w = QFontMetrics(font).horizontalAdvance(text) + 12 + theme.ICON_SM + 4 + 6
        rect = QRectF(area.right() - w, area.top(), w, area.height())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.colour("accent-soft"))
        painter.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
        painter.drawPixmap(QPoint(int(rect.left() + 8), int(rect.center().y() - theme.ICON_SM / 2)),
                           theme.icon_pixmap("flip-horizontal-2", "accent-text", theme.ICON_SM))
        painter.setFont(font)
        painter.setPen(theme.colour("accent-text"))
        painter.drawText(QRectF(rect.left() + 8 + theme.ICON_SM + 4, rect.top(), rect.width(), rect.height()),
                         int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), text)


class DragGrid(QListView):
    """The result grid. A press-and-move on a tile calls ``startDrag``, which here only emits
    ``drag_wanted(index)``; the panel builds the drag. (Measured: ``setMovement(Static)``
    switches ``dragEnabled`` off, so ``setDragEnabled(True)`` must come after it; the model must also
    flag its rows draggable. Qt's own mime data is not used.)"""

    drag_wanted = Signal(QModelIndex)

    def startDrag(self, supported_actions) -> None:  # noqa: N802
        index = self.currentIndex()
        if index.isValid():
            self.drag_wanted.emit(index)


class ResultsPanel(QFrame):
    """Chips, the grid and the group lists, with an empty state in front of them."""

    result_activated = Signal(object)  # RankedEntry: double-click or Enter (the compare view, task 3.2)
    # Called with (RankedEntry, QMenu) before a context menu is shown; the menu is shown only if
    # a slot added an action (the hand-over actions, task 3.3).
    context_menu_requested = Signal(object, object)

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

        self.chip_row = QHBoxLayout()
        self.chip_row.setSpacing(int(theme.SPACE["space-2"]))
        self.chip_widget = QWidget()
        self.chip_widget.setLayout(self.chip_row)
        self.chip_widget.setVisible(False)
        col.addWidget(self.chip_widget)

        self.cache = ThumbCache()
        self.model = ResultsModel(self)
        self.drag_mime_provider: Callable[[RankedEntry], QMimeData | None] | None = None
        self.grid = DragGrid()
        self.grid.drag_wanted.connect(self._on_drag_wanted)
        self.grid.setModel(self.model)
        self.grid.setItemDelegate(ResultDelegate(self.cache, self.grid))
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        # after setMovement: Static switches Qt's drag off, and this turns it back on
        self.grid.setDragEnabled(True)
        self.grid.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.grid.setUniformItemSizes(True)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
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
        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)  # 0
        self.stack.addWidget(self.grid)  # 1
        self.stack.addWidget(self.group_table)  # 2
        col.addWidget(self.stack, 1)

        self._result: RankResult | None = None
        self._message: str | None = None
        self._group = MATCHES_KEY
        self._min_score = 0
        self._chips: dict[str, Chip] = {}
        self._filled: tuple[str, list] | None = None  # the group the table shows, to skip a refill
        self._refresh()

    # -- API --------------------------------------------------------------------------------
    def set_filters(self, min_score: int, top_n: int) -> None:
        """Filter the grid. Only reorders and refilters rows: thumbnails stay cached."""
        self._min_score = min_score
        self._keeping_current(lambda: self.model.set_filters(min_score, top_n))
        self._refresh()

    def set_result(self, result: RankResult | None) -> None:
        self._result = result
        self._message = None
        self._keeping_current(lambda: self.model.set_entries([] if result is None else result.ranked))
        if self._group != MATCHES_KEY and (result is None or not result.groups.get(self._group)):
            self._group = MATCHES_KEY
        self._refresh()

    def clear(self, message: str | None = None) -> None:
        """Forget the results (a new input, another library or engine). ``message`` replaces the
        empty-state text."""
        self._result = None
        self._group = MATCHES_KEY
        self._message = message
        self.model.set_entries([])
        self._refresh()

    def show_message(self, message: str | None) -> None:
        self._message = message
        self._refresh()

    def current_group(self) -> str:
        return self._group

    def group_keys(self) -> list[str]:
        return [k for k in self._chips if k != MATCHES_KEY]

    def select_group(self, key: str) -> None:
        if key == MATCHES_KEY or (self._result is not None and self._result.groups.get(key)):
            self._group = key
            self._refresh()

    # -- internals --------------------------------------------------------------------------
    def _keeping_current(self, change: Callable[[], None]) -> None:
        """Run a model change (it resets the model) and make the tile that was current, and
        selected if it was, current again when its file is still shown. The scroll position is
        left as the reset made it."""
        view = self.grid
        index = view.currentIndex()
        entry = self._entry_at(index)
        was_selected = entry is not None and view.selectionModel().isSelected(index)
        change()
        if entry is None:
            return
        row = next((i for i, e in enumerate(self.model.entries()) if e.path == entry.path), None)
        if row is None:
            return
        bar = view.verticalScrollBar()
        value = bar.value()
        flags = QItemSelectionModel.SelectionFlag.ClearAndSelect if was_selected else QItemSelectionModel.SelectionFlag.NoUpdate
        view.selectionModel().setCurrentIndex(self.model.index(row, 0), flags)
        bar.setValue(value)

    def _refresh(self) -> None:
        self._rebuild_chips()
        result = self._result
        if result is None:
            self.summary.setText("")
            self.empty.setText(self._message or "Drop an image to see the matches, best first.")
            self.stack.setCurrentIndex(0)
            return
        shown = self.model.rowCount()
        self.summary.setText(f"{shown} shown of {result.scored} scored · {result.members} in the library")
        if self._group != MATCHES_KEY:
            self._fill_group(self._group)
            self.stack.setCurrentIndex(2)
        elif shown == 0:
            if result.scored == 0:
                text = "Nothing in this library could be scored yet. Analyse the library first, or look at the groups above."
            else:
                text = f"No match at or above {self._min_score}"
            self.empty.setText(self._message or text)
            self.stack.setCurrentIndex(0)
        else:
            self.stack.setCurrentIndex(1)

    def _rebuild_chips(self) -> None:
        result = self._result
        entries = []
        if result is not None:
            entries = [(MATCHES_KEY, "Matches", self.model.rowCount())]
            for key in GROUP_ORDER:
                n = len(result.groups.get(key, ()))
                if n:
                    entries.append((key, GROUP_TITLES[key], n))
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
        self.chip_row.addStretch(1)
        self.chip_widget.setVisible(len(entries) > 1)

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
            drag.setPixmap(pixmap.scaled(THUMB_W // 2, THUMB_H // 2, Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))
        drag.exec(Qt.DropAction.CopyAction)

    def _on_context_menu(self, pos: QPoint) -> None:
        entry = self._entry_at(self.grid.indexAt(pos))
        if entry is None:
            return
        menu = QMenu(self)
        self.context_menu_requested.emit(entry, menu)
        if menu.actions():  # shows nothing until a later task adds actions
            menu.aboutToHide.connect(menu.deleteLater)  # (an action runs before the deferred delete)
            menu.popup(self.grid.viewport().mapToGlobal(pos))
        else:
            menu.deleteLater()

    def retheme(self) -> None:
        self.grid.viewport().update()
