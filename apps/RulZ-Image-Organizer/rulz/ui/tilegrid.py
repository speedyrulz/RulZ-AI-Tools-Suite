"""A fast, virtualized grid of image tiles with section headers and Google-Photos-style selection."""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any, Callable

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QAbstractScrollArea, QApplication, QToolTip

from . import theme
from .dragout import drag_files
from .thumbs import ThumbLoader


def paint_play_mark(p: QPainter, r: QRectF, backdrop: bool = True) -> None:
    """A white play triangle in the middle of ``r`` (on a dark round backdrop, unless it is painted on one already)."""
    p.save()
    p.setPen(Qt.NoPen)
    if backdrop:
        p.setBrush(QColor(0, 0, 0, 165))
        p.drawEllipse(r)
    p.setBrush(QColor("white"))
    c, k = r.center(), min(r.width(), r.height()) / 18.0
    p.drawPolygon([QPointF(c.x() - 3 * k, c.y() - 4.5 * k), QPointF(c.x() - 3 * k, c.y() + 4.5 * k),
                   QPointF(c.x() + 4 * k, c.y())])
    p.restore()


@dataclass
class Tile:
    key: Any
    image: str
    fallback: str | None = None
    caption: str | None = None
    subcaption: str | None = None
    data: Any = None
    badge: str | None = None
    fav: bool = False   # marked as a favourite: a small heart in the corner
    tip: str | None = None  # shown while the mouse rests on the tile
    locked: bool = False    # in a grid with ticks: can't be ticked (no tick circle)
    version: Any = None     # of what the tile shows: a tile with the same key and another version is something new
    video: bool = False     # a video (or a face in one): a play mark, and the length when it is known
    length: str | None = None   # "0:42"


@dataclass
class Section:
    title: str | None
    tiles: list[Tile] = field(default_factory=list)
    subtitle: str | None = None


class TileGrid(QAbstractScrollArea):
    """``ticks``: every tile shows a tick that a click or Space sets or clears, and only those do: a right-click or
    the arrow keys leave the ticks alone, there is no selecting of ranges, and a double click (or Enter) opens.
    ``may_toggle(tile)`` can refuse a change."""

    activated = Signal(object)            # Tile
    selectionChanged = Signal()
    contextMenuRequested = Signal(object, QPoint)  # Tile, global position

    MARGIN = 24
    HEADER_H = 56
    CHECK = 24

    def __init__(self, parent=None, *, tile_size: int = 190, spacing: int = 4, circle: bool = False,
                 captions: bool = False, selectable: bool = True, zoomable: bool = True, ticks: bool = False):
        super().__init__(parent)
        self.tile_target = tile_size
        self.spacing = spacing
        self.circle = circle
        self.captions = captions
        self.selectable = selectable
        self.zoomable = zoomable
        self.ticks = ticks
        self.may_toggle = lambda tile: not tile.locked
        # Tile -> the file it stands for: its photos can then be dragged into other programs. None: no dragging.
        self.drag_path: Callable[[Tile], str] | None = None
        self._ticked_by_click = None  # the last click's tick: (key and version of its tile, is it ticked now)
        self.empty_title = ""
        self.empty_text = ""
        self.sections: list[Section] = []
        self.flat: list[Tile] = []
        self.index_of: dict[Any, int] = {}
        self.selected: set[Any] = set()
        self.anchor: int | None = None
        self.current: int | None = None   # the tile the keyboard is on
        self._kb_active = False           # True once the keyboard moved it: only then is the focus mark drawn
        self.hover: int | None = None
        # The left button is down on a tile: (its key, did the press select or deselect something, deselect it when
        # the button is let go, where the press was)
        self._press: tuple[Any, bool, bool, QPoint] | None = None
        # layout cache
        self._cols = 1
        self._tile = tile_size
        self._rows: list[tuple[int, int, int, int]] = []  # (y, section, first flat index, count)
        self._row_ys: list[int] = []
        self._row_firsts: list[int] = []
        self._headers: list[tuple[int, int]] = []          # (y, section)
        self._height = 0
        self._layout_width = -1

        self.setFrameShape(QAbstractScrollArea.NoFrame)
        self.viewport().setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.verticalScrollBar().setSingleStep(48)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        ThumbLoader.instance().loaded.connect(self._on_thumb)
        self._forgotten = 0  # ThumbLoader.forgotten when a scroll last painted everything

    # ---- data ---------------------------------------------------------------
    def set_sections(self, sections: list[Section], keep_scroll: bool = True) -> None:
        pos = self.verticalScrollBar().value() if keep_scroll else 0
        # the shift-click anchor and the keyboard's tile survive a refresh (a scan refreshes every 10 s)
        anchor_key = self.flat[self.anchor].key if self.anchor is not None and self.anchor < len(self.flat) else None
        current_key = self.flat[self.current].key if self.current is not None and self.current < len(self.flat) else None
        self.sections = [s for s in sections if s.tiles]
        self.flat = [t for s in self.sections for t in s.tiles]
        self.index_of = {t.key: i for i, t in enumerate(self.flat)}
        before = set(self.selected)
        self.selected &= set(self.index_of)
        self.hover = None
        self.anchor = self.index_of.get(anchor_key) if anchor_key is not None else None
        self.current = self.index_of.get(current_key) if current_key is not None else None
        self._layout_width = -1
        self._relayout()
        self.verticalScrollBar().setValue(pos)
        self.viewport().update()
        if before != self.selected:
            self.selectionChanged.emit()

    def set_empty(self, title: str, text: str = "") -> None:
        self.empty_title, self.empty_text = title, text
        self.viewport().update()

    def selected_tiles(self) -> list[Tile]:
        return [t for t in self.flat if t.key in self.selected]

    def clear_selection(self) -> None:
        if self.selected:
            self.selected.clear()
            self.viewport().update()
            self.selectionChanged.emit()

    def select_all(self) -> None:
        if self.selectable and not self.ticks:
            self.selected = set(self.index_of)
            self.viewport().update()
            self.selectionChanged.emit()

    # ---- layout -------------------------------------------------------------
    def _caption_h(self) -> int:
        return 48 if self.captions else 0

    def _relayout(self) -> None:
        width = self.viewport().width()
        avail = max(100, width - 2 * self.MARGIN)
        cols = max(1, (avail + self.spacing) // (self.tile_target + self.spacing))
        tile = (avail - (cols - 1) * self.spacing) // cols
        if self.circle:
            tile = min(tile, self.tile_target + 20)
        self._cols, self._tile = cols, tile
        row_h = tile + self._caption_h() + self.spacing
        y = 8
        self._rows, self._headers = [], []
        flat_i = 0
        for si, sec in enumerate(self.sections):
            if sec.title is not None:
                self._headers.append((y, si))
                y += self.HEADER_H
            for start in range(0, len(sec.tiles), cols):
                n = min(cols, len(sec.tiles) - start)
                self._rows.append((y, si, flat_i + start, n))
                y += row_h
            flat_i += len(sec.tiles)
            y += 12
        self._row_ys = [r[0] for r in self._rows]
        self._row_firsts = [r[2] for r in self._rows]
        self._height = y + 24
        self._layout_width = width
        sb = self.verticalScrollBar()
        sb.setRange(0, max(0, self._height - self.viewport().height()))
        sb.setPageStep(self.viewport().height())

    def _tile_rect(self, row: tuple[int, int, int, int], col: int) -> QRect:
        y = row[0] - self.verticalScrollBar().value()
        if self.circle:
            # Center circles in their cell.
            cell = (self.viewport().width() - 2 * self.MARGIN - (self._cols - 1) * self.spacing) / self._cols
            x = self.MARGIN + col * (cell + self.spacing) + (cell - self._tile) / 2
            return QRect(int(x), y, self._tile, self._tile)
        return QRect(self.MARGIN + col * (self._tile + self.spacing), y, self._tile, self._tile)

    def _hit(self, pos: QPoint) -> int | None:
        y = pos.y() + self.verticalScrollBar().value()
        i = bisect.bisect_right(self._row_ys, y) - 1
        if i < 0:
            return None
        row = self._rows[i]
        for c in range(row[3]):
            r = self._tile_rect(row, c)
            if self.captions:
                r = r.adjusted(0, 0, 0, self._caption_h())
            if r.contains(pos):
                return row[2] + c
        return None

    def _check_rect(self, tile_rect: QRect) -> QRect:
        if self.circle:
            return QRect(tile_rect.right() - self.CHECK - 2, tile_rect.top() + 2, self.CHECK, self.CHECK)
        return QRect(tile_rect.left() + 8, tile_rect.top() + 8, self.CHECK, self.CHECK)

    def _rect_of(self, index: int) -> QRect | None:
        for row in self._rows:
            if row[2] <= index < row[2] + row[3]:
                return self._tile_rect(row, index - row[2])
        return None

    # ---- events -------------------------------------------------------------
    def scrollContentsBy(self, dx: int, dy: int):
        """Move what is on screen and paint only the strip that came into view, not every tile again. All of it when a
        picture there may have to be read again, and at 125% or 175%, where moving can leave a faint line."""
        forgotten = ThumbLoader.instance().forgotten
        if forgotten != self._forgotten or self.devicePixelRatioF() * 2 % 1:
            self._forgotten = forgotten
            self.viewport().update()
        else:
            self.viewport().scroll(dx, dy)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._relayout()

    def _reach(self, rect: QRect) -> QRect:
        """Everything a tile paints: its caption, ring and focus mark stick out of its square."""
        return rect.adjusted(-12, -6, 12, 6 + self._caption_h())

    def _update_tile(self, index: int | None) -> None:
        if index is not None and index < len(self.flat):
            self.viewport().update(self._reach(self._tile_rect(self._rows[self._row_of(index)],
                                                               index - self._rows[self._row_of(index)][2])))

    def _on_thumb(self, key):
        """Repaint only the tiles that show this picture (the signal goes to every grid, hidden ones too)."""
        if not self.isVisible():
            return
        top = self.verticalScrollBar().value()
        bottom = top + self.viewport().height()
        first = max(0, bisect.bisect_right(self._row_ys, top - self._tile - self._caption_h()) - 1)
        for r in range(first, len(self._rows)):
            y, _, start, n = self._rows[r]
            if y > bottom:
                break
            for i in range(start, start + n):
                if self.flat[i].image == key:
                    self._update_tile(i)

    def viewportEvent(self, e):
        if e.type() == QEvent.ToolTip:
            i = self._hit(e.pos())
            if i is not None and self.flat[i].tip:
                QToolTip.showText(e.globalPos(), self.flat[i].tip, self.viewport(), self._rect_of(i))
                return True
        return super().viewportEvent(e)

    def _toggle_tick(self, i: int) -> bool:
        tile = self.flat[i]
        if not self.may_toggle(tile):
            return False
        self.selected ^= {tile.key}
        self.viewport().update()
        self.selectionChanged.emit()
        return True

    def wheelEvent(self, e):
        if self.zoomable and e.modifiers() & Qt.ControlModifier:
            dy = e.angleDelta().y()
            if dy == 0:  # a sideways tilt is not a zoom
                return
            ref = self._reference_row()
            offset = self._rows[ref][0] - self.verticalScrollBar().value() if ref is not None else 0
            self.tile_target = max(96, min(420, self.tile_target + (24 if dy > 0 else -24)))
            first = self._rows[ref][2] if ref is not None else None
            self._relayout()
            if first is not None:  # keep that row where it was on screen
                self.verticalScrollBar().setValue(self._rows[self._row_of(first)][0] - offset)
            self.viewport().update()
            return
        super().wheelEvent(e)

    def _drag_out(self, key) -> None:
        """Drag the tile's file, or those of all selected tiles when it is one of them."""
        i = self.index_of.get(key)
        if i is None:  # a refresh took it away meanwhile
            return
        tiles = self.selected_tiles() if key in self.selected else [self.flat[i]]
        drag_files(self, [self.drag_path(t) for t in tiles], ThumbLoader.instance().cache.get(self.flat[i].image))
        self.hover = None
        self.viewport().update()

    def mouseMoveEvent(self, e):
        if self._press is not None and self.drag_path is not None and e.buttons() & Qt.LeftButton:
            key, _, _, start = self._press
            if (e.position().toPoint() - start).manhattanLength() >= QApplication.startDragDistance():
                self._press = None  # no click any more: the photo doesn't open and stays selected
                self._drag_out(key)
            return
        h = self._hit(e.position().toPoint())
        if h != self.hover:
            old, self.hover = self.hover, h
            self._update_tile(old)
            self._update_tile(h)
            self.viewport().setCursor(Qt.PointingHandCursor if h is not None else Qt.ArrowCursor)

    def leaveEvent(self, e):
        old, self.hover = self.hover, None
        self._update_tile(old)

    def mousePressEvent(self, e):
        self.setFocus()
        self._kb_active = False  # the focus mark belongs to the keyboard
        pos = e.position().toPoint()
        i = self._hit(pos)
        if i is not None and e.button() == Qt.LeftButton:
            self.current = i
        if e.button() == Qt.RightButton:
            if i is not None:
                tile = self.flat[i]
                if self.selectable and not self.ticks and tile.key not in self.selected:
                    self.selected = {tile.key}
                    self.anchor = i
                    self.selectionChanged.emit()
                    self.viewport().update()
                self.contextMenuRequested.emit(tile, e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton or i is None:
            return
        if self.ticks:
            tile = self.flat[i]
            self._ticked_by_click = None
            if self._toggle_tick(i):
                self._ticked_by_click = tile.key, tile.version, tile.key in self.selected
            return
        handled = later = False
        if self.selectable:
            rect = self._rect_of(i)
            on_check = rect is not None and self._check_rect(rect).adjusted(-4, -4, 4, 4).contains(pos)
            mods = e.modifiers()
            if mods & Qt.ShiftModifier and self.anchor is not None:
                lo, hi = sorted((self.anchor, i))
                self.selected |= {self.flat[k].key for k in range(lo, hi + 1)}
                handled = True
            elif on_check or mods & Qt.ControlModifier or self.selected:
                key = self.flat[i].key
                # A press on a selected photo may be the start of dragging all of them: deselect when it was a click.
                later = self.drag_path is not None and key in self.selected
                if not later:
                    self.selected ^= {key}
                    self.anchor = i
                handled = True
            if handled and not later:
                self.viewport().update()
                self.selectionChanged.emit()
        self._press = (self.flat[i].key, handled, later, pos)

    def mouseDoubleClickEvent(self, e):
        if not self.ticks:
            super().mouseDoubleClickEvent(e)
            return
        i = self._hit(e.position().toPoint())
        if e.button() == Qt.LeftButton and i is not None:
            opened = self.flat[i]
            # The first click of the two was not meant as a tick. New tiles can have come since: that tile may be at
            # another place now, gone, or another version, and a tick it lost may not be allowed any more.
            key, version, ticked = self._ticked_by_click or (None, None, None)
            self._ticked_by_click = None
            first = self.index_of.get(key)
            if first is not None and self.flat[first].version == version and (key in self.selected) == ticked:
                self._toggle_tick(first)
            self.activated.emit(opened)

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or self._press is None:
            return
        key, handled, later, _ = self._press
        self._press = None
        i = self._hit(e.position().toPoint())
        if i is None or self.flat[i].key != key:
            return
        if later:
            self.selected.discard(key)
            self.anchor = i
            self.viewport().update()
            self.selectionChanged.emit()
        elif not handled:
            self.activated.emit(self.flat[i])

    # ---- keyboard -----------------------------------------------------------
    def _row_of(self, index: int) -> int:
        return max(0, bisect.bisect_right(self._row_firsts, index) - 1)

    def _reference_row(self) -> int | None:
        """The row to keep in place when the layout changes: the keyboard's tile if it is on screen, else the top row."""
        if not self._rows:
            return None
        top = self.verticalScrollBar().value()
        if self.current is not None and self.current < len(self.flat):
            r = self._row_of(self.current)
            y = self._rows[r][0]
            if top <= y and y + self._tile <= top + self.viewport().height():
                return r
        return max(0, bisect.bisect_right(self._row_ys, top) - 1)

    def _scroll_to(self, index: int) -> None:
        row = self._rows[self._row_of(index)]
        sb = self.verticalScrollBar()
        top, h = sb.value(), self.viewport().height()
        bottom = row[0] + self._tile + self._caption_h()
        if row[0] < top:
            # a section's first row brings its title into view too
            y = row[0] - 8
            for hy, si in self._headers:
                if si == row[1] and hy <= row[0] < hy + self.HEADER_H + 1 and row[2] == self._section_first(si):
                    y = hy - 8
            sb.setValue(max(0, y))
        elif bottom > top + h:
            sb.setValue(bottom - h + 8)

    def _section_first(self, si: int) -> int:
        return sum(len(s.tiles) for s in self.sections[:si])

    def _set_current(self, index: int, extend: bool = False) -> None:
        index = max(0, min(len(self.flat) - 1, index))
        prev, self.current = self.current, index
        self._kb_active = True
        if self.selectable and extend and not self.ticks:
            if self.anchor is None:
                self.anchor = prev if prev is not None else index
            lo, hi = sorted((self.anchor, index))
            self.selected = {self.flat[k].key for k in range(lo, hi + 1)}
            self.selectionChanged.emit()
        self._scroll_to(index)
        self.viewport().update()

    def _first_visible(self) -> int:
        if not self._rows:
            return 0
        return self._rows[max(0, bisect.bisect_right(self._row_ys, self.verticalScrollBar().value()) - 1)][2]

    def _move_vertical(self, cur: int, rows: int) -> int:
        r = self._row_of(cur)
        col = cur - self._rows[r][2]
        t = max(0, min(len(self._rows) - 1, r + rows))
        return self._rows[t][2] + min(col, self._rows[t][3] - 1)

    def focusInEvent(self, e):
        super().focusInEvent(e)
        if e.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason) and self.flat:
            self._kb_active = True
            if self.current is None or self.current >= len(self.flat):
                self.current = self._first_visible()
        self.viewport().update()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.viewport().update()

    def keyPressEvent(self, e):
        k, mods = e.key(), e.modifiers()
        if k == Qt.Key_Escape and self.selected and not self.ticks:
            self.clear_selection()
            return
        if k == Qt.Key_A and mods & Qt.ControlModifier:
            self.select_all()
            return
        if self.flat and not mods & (Qt.ControlModifier | Qt.AltModifier):
            shift = bool(mods & Qt.ShiftModifier)
            cur = self.current if self.current is not None and self.current < len(self.flat) else None
            page = max(1, self.viewport().height() // max(1, self._rows[1][0] - self._rows[0][0])
                       if len(self._rows) > 1 else 1)
            nav = {Qt.Key_Left: -1, Qt.Key_Right: 1}
            if k in nav or k in (Qt.Key_Up, Qt.Key_Down, Qt.Key_PageUp, Qt.Key_PageDown, Qt.Key_Home, Qt.Key_End):
                if cur is None:
                    self._set_current(self._first_visible(), shift)
                elif k in nav:
                    self._set_current(cur + nav[k], shift)
                elif k == Qt.Key_Up:
                    self._set_current(self._move_vertical(cur, -1), shift)
                elif k == Qt.Key_Down:
                    self._set_current(self._move_vertical(cur, 1), shift)
                elif k == Qt.Key_PageUp:
                    self._set_current(self._move_vertical(cur, -page), shift)
                elif k == Qt.Key_PageDown:
                    self._set_current(self._move_vertical(cur, page), shift)
                elif k == Qt.Key_Home:
                    self._set_current(0, shift)
                else:
                    self._set_current(len(self.flat) - 1, shift)
                return
            if cur is not None and k in (Qt.Key_Return, Qt.Key_Enter) and not shift:
                self.activated.emit(self.flat[cur])
                return
            if cur is not None and k == Qt.Key_Space and not shift:
                if self.ticks:
                    self._toggle_tick(cur)
                elif self.selectable:
                    self.selected ^= {self.flat[cur].key}
                    self.anchor = cur
                    self.viewport().update()
                    self.selectionChanged.emit()
                return
            if cur is not None and (k == Qt.Key_Menu or (k == Qt.Key_F10 and shift)):
                tile = self.flat[cur]
                if self.selectable and not self.ticks and tile.key not in self.selected:
                    self.selected = {tile.key}
                    self.anchor = cur
                    self.selectionChanged.emit()
                    self.viewport().update()
                rect = self._rect_of(cur) or QRect(0, 0, 0, 0)
                self.contextMenuRequested.emit(tile, self.viewport().mapToGlobal(rect.center()))
                return
        super().keyPressEvent(e)

    # ---- painting -----------------------------------------------------------
    def paintEvent(self, e):
        if self._layout_width != self.viewport().width():
            self._relayout()
        p = QPainter(self.viewport())
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        C = theme.C
        p.fillRect(self.viewport().rect(), QColor(C["bg"]))
        if not self.flat:
            self._paint_empty(p)
            return
        top = self.verticalScrollBar().value()
        bottom = top + self.viewport().height()

        title_font = QFont(self.font())
        title_font.setPixelSize(15)
        title_font.setWeight(QFont.DemiBold)
        sub_font = QFont(self.font())
        sub_font.setPixelSize(12)
        for y, si in self._headers:
            if y + self.HEADER_H < top or y > bottom:
                continue
            sec = self.sections[si]
            p.setFont(title_font)
            p.setPen(QColor(C["text"]))
            r = QRect(self.MARGIN + 2, y - top + 18, self.viewport().width() - 2 * self.MARGIN, 24)
            p.drawText(r, Qt.AlignLeft | Qt.AlignVCenter, sec.title)
            if sec.subtitle:
                w = QFontMetrics(title_font).horizontalAdvance(sec.title)
                p.setFont(sub_font)
                p.setPen(QColor(C["muted"]))
                p.drawText(r.adjusted(w + 10, 1, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, sec.subtitle)

        loader = ThumbLoader.instance()
        cap_font = QFont(self.font())
        cap_font.setPixelSize(13)
        cap_font.setWeight(QFont.DemiBold)
        any_selected = bool(self.selected) or self.ticks
        dirty = e.region()
        first = max(0, bisect.bisect_right(self._row_ys, top - self._tile - self._caption_h()) - 1)
        for row in self._rows[first:]:
            if row[0] > bottom:
                break
            for c in range(row[3]):
                i = row[2] + c
                tile = self.flat[i]
                rect = self._tile_rect(row, c)
                if not dirty.intersects(self._reach(rect)):
                    continue
                sel = tile.key in self.selected
                hov = self.hover == i
                self._paint_tile(p, loader, tile, rect, sel, hov, any_selected)
                if i == self.current and self._kb_active and self.hasFocus():
                    # large grids mark keyboard focus with a 1px border-strong outline, not the accent ring
                    p.setPen(QPen(QColor(C["border_strong"]), 1))
                    p.setBrush(Qt.NoBrush)
                    if self.circle:
                        p.drawEllipse(QRectF(rect).adjusted(-1.5, -1.5, 1.5, 1.5))
                    else:
                        p.drawRect(QRectF(rect).adjusted(0.5, 0.5, -0.5, -0.5))
                if self.captions:
                    cr = QRect(rect.left() - 10, rect.bottom() + 8, rect.width() + 20, 20)
                    p.setFont(cap_font)
                    muted = tile.data == "unnamed"  # e.g. "Add a name" placeholder captions
                    p.setPen(QColor(C["muted"] if muted else C["text"]))
                    fm = QFontMetrics(cap_font)
                    p.drawText(cr, Qt.AlignHCenter | Qt.AlignTop, fm.elidedText(tile.caption or "", Qt.ElideRight, cr.width()))
                    if tile.subcaption:
                        p.setFont(sub_font)
                        p.setPen(QColor(C["muted"]))
                        p.drawText(cr.translated(0, 19), Qt.AlignHCenter | Qt.AlignTop,
                                   QFontMetrics(sub_font).elidedText(tile.subcaption, Qt.ElideRight, cr.width()))

    def _paint_tile(self, p: QPainter, loader, tile: Tile, rect: QRect, sel: bool, hov: bool, any_sel: bool):
        C = theme.C
        inner = QRectF(rect)
        if sel:
            if not self.circle:
                p.fillRect(rect, QColor(C["select"]))
            inner = inner.adjusted(rect.width() * 0.08, rect.height() * 0.08, -rect.width() * 0.08, -rect.height() * 0.08)
        path = QPainterPath()
        if self.circle:
            path.addEllipse(inner)
        else:
            radius = 10 if sel else 4
            path.addRoundedRect(inner, radius, radius)
        p.save()
        p.setClipPath(path)
        pm = loader.get(tile.image, tile.fallback)
        if pm is None or pm.isNull():
            p.fillRect(inner, QColor(C["placeholder"]))
            if self.circle:
                p.setPen(QColor(C["muted"]))
                p.drawPixmap(inner.center().toPoint() - QPoint(16, 16), theme.icon_pixmap("person", C["muted"], 32))
        else:
            # "Cover" fit: crop the pixmap to the tile's aspect ratio.
            pw, ph = pm.width(), pm.height()
            scale = max(inner.width() / pw, inner.height() / ph)
            sw, sh = inner.width() / scale, inner.height() / scale
            src = QRectF((pw - sw) / 2, (ph - sh) / 2, sw, sh)
            p.drawPixmap(inner, pm, src)
        if hov and not sel:
            if self.circle:
                p.fillRect(inner, QColor(0, 0, 0, 30))
            else:
                grad_rect = QRectF(inner.left(), inner.top(), inner.width(), 44)
                p.fillRect(grad_rect, QColor(0, 0, 0, 60))
        p.restore()
        if tile.badge:
            self._paint_badge(p, rect, tile.badge)
        if tile.video:
            self._paint_video(p, rect, tile.length)
        if tile.fav and not self.circle:
            self._paint_heart(p, rect)
        if self.circle and sel:
            p.setPen(QPen(QColor(C["accent"]), 3))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(inner.adjusted(-3, -3, 3, 3))
        if not self.selectable or tile.locked:
            return
        if sel or hov or any_sel:
            cr = QRectF(self._check_rect(rect))
            if sel:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(C["accent"]))
                p.drawEllipse(cr)
                p.setPen(QPen(QColor(C["on_accent"]), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                c = cr.center()
                p.drawPolyline([QPointF(c.x() - 5, c.y()), QPointF(c.x() - 1.5, c.y() + 3.5), QPointF(c.x() + 5, c.y() - 4)])
            else:
                p.setPen(QPen(QColor(255, 255, 255, 230 if hov else 150), 2))
                p.setBrush(QColor(0, 0, 0, 40))
                p.drawEllipse(cr.adjusted(1, 1, -1, -1))

    def _paint_heart(self, p: QPainter, rect: QRect):
        """A white heart on a dark chip, top right (the selection check is top left)."""
        chip = QRectF(rect.right() - 28, rect.top() + 6, 22, 22)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawEllipse(chip)
        pm = theme.icon_pixmap("heart_fill", theme.C["on_accent"], 14)
        p.drawPixmap(QPointF(chip.center().x() - 7, chip.center().y() - 7), pm)

    def _paint_video(self, p: QPainter, rect: QRect, length: str | None):
        """A dark rounded badge, bottom left: a play mark and the length (the mark alone when it isn't known, and on
        a tile too small for the length)."""
        f = QFont(self.font())
        f.setPixelSize(11)
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        text = length if length and rect.width() >= 90 else ""
        w = 18 + (QFontMetrics(f).horizontalAdvance(text) + 6 if text else 0)
        r = QRectF(rect.left() + 6, rect.bottom() - 24, w, 18)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 165))
        p.drawRoundedRect(r, 9, 9)
        paint_play_mark(p, QRectF(r.left(), r.top(), 19, r.height()), backdrop=False)
        if text:
            p.setPen(QColor("white"))
            p.drawText(QRectF(r.left() + 17, r.top(), r.width() - 21, r.height()), Qt.AlignCenter, text)

    def _paint_badge(self, p: QPainter, rect: QRect, text: str):
        f = QFont(self.font())
        f.setPixelSize(11)
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        fm = QFontMetrics(f)
        w = fm.horizontalAdvance(text) + 12
        r = QRectF(rect.right() - w - 6, rect.bottom() - 24, w, 18)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRoundedRect(r, 9, 9)
        p.setPen(QColor("white"))
        p.drawText(r, Qt.AlignCenter, text)

    def _paint_empty(self, p: QPainter):
        C = theme.C
        r = self.viewport().rect()
        f = QFont(self.font())
        f.setPixelSize(18)
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        p.setPen(QColor(C["text"]))
        mid = r.center().y() - 40
        p.drawText(QRect(r.left() + 40, mid - 30, r.width() - 80, 30), Qt.AlignCenter, self.empty_title)
        f.setPixelSize(13)
        f.setWeight(QFont.Normal)
        p.setFont(f)
        p.setPen(QColor(C["muted"]))
        p.drawText(QRect(r.left() + 60, mid + 6, r.width() - 120, 80), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
                   self.empty_text)
