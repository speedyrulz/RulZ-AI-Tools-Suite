"""Auto crop's picture: what was found, tinted, and the crop box, which can be dragged by its edges and corners, moved
and drawn anew with the mouse or the keys (rulz/handbox.py has the rules). It keeps no box: it shows the one it is
given and tells the screen what the user made of it.

Boxes are in pixels of the full picture. The picture shown may be a smaller copy, so places are worked out from the
full size and from where the picture is drawn, never from the copy's own pixels."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..batch import Found
from ..handbox import drag, draw, hit, nudge, still_whole
from .theme import C

OVERLAY_MAX_SIDE = 512
MARGIN = 12  # around the picture: a box at its border can be taken hold of from outside too
TEXT_H = 30  # the line under the picture
# In screen pixels (the ones Qt counts in, so they grow with the screen's scaling)
REACH = 8  # how far from a side the mouse still takes hold of it
DRAG_START = 4  # a press that moves less is only a click
SMALL_SIDE = 24  # a box this narrow is moved from everywhere inside it, and resized from outside
HANDLE, SMALL_HANDLE = 10, 7
MIDDLE_FROM = 56  # a side this long also has a handle in its middle
# Drawn over pictures, so the same in both themes
LIGHT, SHADE, EDGE = "#f2f2f3", QColor(0, 0, 0, 150), QColor(0, 0, 0, 130)

CURSORS = {"n": Qt.SizeVerCursor, "s": Qt.SizeVerCursor, "e": Qt.SizeHorCursor, "w": Qt.SizeHorCursor,
           "nw": Qt.SizeFDiagCursor, "se": Qt.SizeFDiagCursor, "ne": Qt.SizeBDiagCursor, "sw": Qt.SizeBDiagCursor,
           "move": Qt.SizeAllCursor, "draw": Qt.CrossCursor}
ARROWS = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}


class MaskPreview(QWidget):
    """The picture fitted to the panel, the found area tinted red and the crop box."""

    moving = Signal(object)  # the box while it is dragged; None when that is called off
    changed = Signal(object, str, bool)  # the new box, its axes that stay whole, whether a held key goes on
    undo = Signal()
    back = Signal()  # give the box set by hand up
    draw_mode = Signal(bool)
    focused = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Crop box")
        self._pix: QPixmap | None = None
        self._overlay: QPixmap | None = None
        self._box: tuple[int, int, int, int] | None = None
        self._whole = ""
        self._full: tuple[int, int] | None = None  # the full picture's (height, width)
        self._message = ""
        self._multiple = 1
        self._by_hand = False
        self._editable = False
        self._draw = False  # the next drag draws a new box, wherever it begins
        self._press: tuple[str, QPointF] | None = None  # (what the mouse took hold of, where on the screen)
        self._start = None, ""  # the box and its whole axes when the mouse was pressed: a search can bring another one
        self._begun = False  # the press has become a drag
        self._live = None  # the box while it is dragged

    # ---- what shows ------------------------------------------------------------------------------------------
    def show_picture(self, pix: QPixmap | None, found: Found | None, box, message: str = "", size=None, **more):
        """`size` is the full picture's (height, width). For `more` see set_box()."""
        before = self._full
        self._pix = pix
        self._full = tuple(size) if size is not None else found.size if found is not None else None
        if self._full != before:
            self.cancel()  # a drag was measured in the pixels of the other size
        self._overlay = None
        if pix is not None and found is not None and found.scores:
            # at most OVERLAY_MAX_SIDE: it's a soft tint, drawn scaled up over the picture
            f = min(1.0, OVERLAY_MAX_SIDE / max(pix.width(), pix.height()))
            ow, oh = max(1, round(pix.width() * f)), max(1, round(pix.height() * f))
            m = cv2.resize(found.mask.view(np.uint8) * np.uint8(120), (ow, oh), interpolation=cv2.INTER_AREA)
            rgba = np.zeros((oh, ow, 4), np.uint8)
            rgba[..., 0] = 237
            rgba[..., 3] = m
            q = QImage(rgba.data, ow, oh, rgba.strides[0], QImage.Format_RGBA8888)
            self._overlay = QPixmap.fromImage(q.copy())
        self.set_box(box, message, **more)

    def set_box(self, box, message: str | None = None, whole: str = "", multiple: int = 1, by_hand: bool = False,
                editable: bool = False):
        """Show this box. `whole`: its axes that stay whole (handbox.py); `multiple`: Divisible by."""
        self._box, self._whole, self._multiple, self._by_hand = box, whole, multiple, by_hand
        self._editable = editable and self._full is not None and self._pix is not None
        if message is not None:
            self._message = message
        if not self._editable:
            self.cancel()
        self._update_cursor()
        self.update()

    def set_message(self, text: str):
        self._message = text
        self.update()

    @property
    def editable(self) -> bool:
        return self._editable

    @property
    def dragging(self) -> bool:
        return self._live is not None

    # ---- places ----------------------------------------------------------------------------------------------
    def target(self) -> QRectF:
        """Where the picture is drawn. Its shape comes from the full size, when that is known."""
        if self._full is not None:
            ph, pw = self._full
        else:
            pw, ph = self._pix.width(), self._pix.height()
        room_w, room_h = self.width() - 2 * MARGIN, self.height() - MARGIN - TEXT_H - 4
        f = min(room_w / pw, room_h / ph)
        w, h = max(1.0, pw * f), max(1.0, ph * f)
        return QRectF(MARGIN + (room_w - w) / 2, MARGIN + (room_h - h) / 2, w, h)

    def to_picture(self, pos: QPointF) -> tuple[float, float]:
        """A place on the screen in pixels of the full picture."""
        t, (h, w) = self.target(), self._full
        return (pos.x() - t.left()) * w / t.width(), (pos.y() - t.top()) * h / t.height()

    def to_screen(self, box) -> QRectF:
        t, (h, w) = self.target(), self._full
        x0, y0, x1, y1 = box
        sx, sy = t.width() / w, t.height() / h
        return QRectF(t.left() + x0 * sx, t.top() + y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy)

    def handle_at(self, pos: QPointF) -> str | None:
        """What a press here does: a side or corner, "move", "draw" or None."""
        if not self._editable:
            return None
        if self._box is not None and not self._draw:
            r = self.to_screen(self._box)
            x, y = pos.x(), pos.y()
            handle = hit((r.left(), r.top(), r.right(), r.bottom()), x, y, REACH)
            if handle and handle != "move" and r.contains(pos):
                if r.width() < SMALL_SIDE:
                    handle = handle.replace("w", "").replace("e", "")
                if r.height() < SMALL_SIDE:
                    handle = handle.replace("n", "").replace("s", "")
                handle = handle or "move"
            if handle:
                return handle
        # Also from just outside the picture, so that a box can begin right at its border
        return "draw" if self.target().adjusted(-MARGIN, -MARGIN, MARGIN, MARGIN).contains(pos) else None

    def _update_cursor(self, pos: QPointF | None = None):
        if self._press is not None:
            handle = self._press[0]
        else:
            handle = self.handle_at(QPointF(self.mapFromGlobal(QCursor.pos())) if pos is None else pos)
        cursor = CURSORS.get(handle, Qt.ArrowCursor)
        if self.cursor().shape() != cursor:
            self.setCursor(cursor)

    # ---- the mouse -------------------------------------------------------------------------------------------
    def set_draw_mode(self, on: bool):
        """Whether the next drag draws a new box, also one that begins on the box there is."""
        on = on and self._editable
        if on != self._draw:
            self._draw = on
            self._update_cursor()
        self.draw_mode.emit(on)

    def cancel(self) -> bool:
        """Call the drag and the draw mode off. Whether there was anything to call off."""
        was = self._press is not None or self._draw
        dragged, self._live = self._live, None
        self._press, self._begun = None, False
        if self._draw:
            self.set_draw_mode(False)
        if dragged is not None:
            self.moving.emit(None)
        if was:
            self._update_cursor()
            self.update()
        return was

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return  # also while the left one drags: it goes on
        handle = self.handle_at(e.position())
        self._press = (handle, e.position()) if handle else None
        self._start = self._box, self._whole
        self._begun = False

    def mouseMoveEvent(self, e):
        if self._press is not None and not e.buttons() & Qt.LeftButton:
            self.cancel()  # its release went elsewhere: a message came up meanwhile
        if self._press is None:
            self._update_cursor(e.position())
            return
        handle, start = self._press
        if not self._begun and (e.position() - start).manhattanLength() < DRAG_START:
            return
        self._begun = True
        (x0, y0), (x1, y1) = self.to_picture(start), self.to_picture(e.position())
        if handle == "draw":
            live = draw(x0, y0, x1, y1, self._full, self._multiple)
        else:
            box, whole = self._start
            live = drag(box, handle, x1 - x0, y1 - y0, self._full, self._multiple, whole)
        if live != self._live:
            self._live = live
            self.moving.emit(live)
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or self._press is None:
            return
        handle, live = self._press[0], self._live
        self._press, self._live, self._begun = None, None, False
        if live is not None:
            if self._draw:
                self.set_draw_mode(False)
            self._set(live, "" if handle == "draw" else self._start[1], before=self._start[0])
        self._update_cursor(e.position())
        self.update()

    def _set(self, box, whole: str, before, again: bool = False):
        """The user made this box. One that is where it was `before` is no change: a found box stays a found one."""
        if box == before:
            self.moving.emit(None)
        else:
            self.changed.emit(box, still_whole(box, self._full, whole), again)

    # ---- the keys --------------------------------------------------------------------------------------------
    def keyPressEvent(self, e):
        key, mods = e.key(), e.modifiers() & ~Qt.KeypadModifier
        if key == Qt.Key_Escape and self.cancel():
            return  # else it closes the screen, as everywhere on it
        if self._press is None:
            if e.matches(QKeySequence.Undo):
                self.undo.emit()
                return
            if key in (Qt.Key_Delete, Qt.Key_Backspace) and self._by_hand:
                self.back.emit()
                return
            if key in ARROWS and self._editable and not mods & ~(Qt.ShiftModifier | Qt.ControlModifier) \
                    and (self._box is not None or self._draw):
                self._arrow(key, mods, e.isAutoRepeat())
                return
        super().keyPressEvent(e)

    def _arrow(self, key, mods, again: bool):
        if self._draw:  # a box to begin with, for those who can't draw one: the middle of the picture
            h, w = self._full
            box = draw(w / 4, h / 4, w * 3 / 4, h * 3 / 4, self._full, self._multiple)
            self.set_draw_mode(False)
            if box is not None:
                self._set(box, "", before=self._box)
            return
        dx, dy = (d * (10 if mods & Qt.ControlModifier else 1) for d in ARROWS[key])
        handle = ("e" if dx else "s") if mods & Qt.ShiftModifier else "move"
        box = nudge(self._box, handle, dx, dy, self._full, self._multiple, self._whole)
        self._set(box, self._whole, before=self._box, again=again)

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.focused.emit(True)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.focused.emit(False)

    def event(self, e):
        # Esc is this widget's while something can be called off: not the screen's, which would close
        if e.type() == QEvent.ShortcutOverride and e.key() == Qt.Key_Escape \
                and (self._press is not None or self._draw):
            e.accept()
            return True
        return super().event(e)

    # ---- drawing ---------------------------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setRenderHint(QPainter.Antialiasing)
        if self._pix is None:
            p.setPen(QColor(C["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self._message or "Loading…")
            return
        target = self.target()
        p.drawPixmap(target, self._pix, QRectF(self._pix.rect()))
        if self._overlay is not None:
            p.drawPixmap(target, self._overlay, QRectF(self._overlay.rect()))
        box = self._live or self._box
        if box is not None and self._full is not None:
            self._paint_box(p, target, self.to_screen(box), self._by_hand or self._live is not None)
        if self._message:  # under the picture: over it, it hid the lower side of the box
            p.setPen(QColor(C["text"]))
            line = QRectF(MARGIN, self.height() - TEXT_H - 2, self.width() - 2 * MARGIN, TEXT_H)
            text = p.fontMetrics().elidedText(self._message, Qt.ElideRight, int(line.width()))
            p.drawText(line, Qt.AlignCenter, text)

    def _paint_box(self, p: QPainter, target: QRectF, r: QRectF, by_hand: bool):
        around = QPainterPath()  # in one piece: four parts beside each other showed their seams
        around.addRect(target)
        around.addRect(r)  # the inside of two outlines is left out
        p.fillPath(around, SHADE)
        # A found box is dashed, one set by hand has a full line. The dark line under it shows on white pictures.
        for pen in (QPen(EDGE, 4), QPen(QColor(LIGHT), 2, Qt.SolidLine if by_hand else Qt.DashLine)):
            p.setPen(pen)
            p.drawRect(r)
        if not self._editable:
            return
        side = HANDLE if min(r.width(), r.height()) >= SMALL_SIDE else SMALL_HANDLE
        p.setPen(QPen(QColor(C["accent"]), 2))
        p.setBrush(QColor(C["on_accent"]))
        xs = [r.left(), r.right()] + ([r.center().x()] if r.width() >= MIDDLE_FROM else [])
        ys = [r.top(), r.bottom()] + ([r.center().y()] if r.height() >= MIDDLE_FROM else [])
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                if i < 2 or j < 2:  # not one in the middle of the box
                    p.drawRoundedRect(QRectF(x - side / 2, y - side / 2, side, side), 2, 2)
        p.setBrush(Qt.NoBrush)
