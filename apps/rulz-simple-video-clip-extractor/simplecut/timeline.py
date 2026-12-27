"""Timeline bar: keyframe ticks, in/out region or draggable fixed-length
selection box, and the playhead. Click/drag to seek."""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal, QRectF, QPointF, QLineF
from PySide6.QtGui import QPainter, QColor, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from . import theme

DRAG_THRESHOLD = 3


class Timeline(QWidget):
    seekRequested = Signal(float)           # seconds
    selectionMoveRequested = Signal(float)  # new selection start, seconds
    scrubFinished = Signal()                # mouse released after dragging (see `scrubbing`)

    _pad = 8

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(56)
        self.setCursor(Qt.PointingHandCursor)
        self.start = 0.0
        self.end = 1.0
        self.position = 0.0
        self.keyframes: list[float] = []
        self.mark_in: float | None = None
        self.mark_out: float | None = None
        self.selection: tuple[float, float] | None = None  # fixed-length mode
        self.clips: list[tuple[float, float, bool]] = []   # clip list entries: (start, end, saved)
        self.scene_cuts: list[float] = []                  # first frames of new scenes, seconds
        self._press = None  # (x, mode, offset_seconds)
        self._dragging = False
        self._ticks: list[QLineF] = []
        self._ticks_key = None
        self._scene_ticks: list[QLineF] = []
        self._scene_key = None
        self._strip: QPixmap | None = None                 # the clips as drawn, see _clip_strip()
        self._strip_key = None

    def set_range(self, start: float, end: float):
        self.start, self.end = start, max(end, start + 1e-6)
        self.update()

    def set_keyframes(self, kfs: list[float]):
        self.keyframes = kfs
        self._ticks_key = None
        self.update()

    def set_position(self, t: float):
        self.position = t
        self.update()

    def set_marks(self, mark_in, mark_out):
        self.mark_in, self.mark_out = mark_in, mark_out
        self.update()

    def set_selection(self, sel: tuple[float, float] | None):
        self.selection = sel
        self.update()

    def set_clips(self, clips: list[tuple[float, float, bool]]):
        """The clip list's entries, drawn as a strip above the bar: (start, end, already saved)."""
        clips = list(clips)
        if clips != self.clips:
            self.clips = clips
            self._strip_key = None
            self.update()

    def set_scene_cuts(self, cuts: list[float]):
        """Scene cuts, drawn as coloured lines across the bar."""
        cuts = list(cuts)
        if cuts != self.scene_cuts:
            self.scene_cuts = cuts
            self._scene_key = None
            self.update()

    # --- geometry ---------------------------------------------------------
    def _x(self, t: float) -> float:
        w = self.width() - 2 * self._pad
        return self._pad + (t - self.start) / (self.end - self.start) * w

    def _t(self, x: float) -> float:
        w = self.width() - 2 * self._pad
        frac = min(max((x - self._pad) / max(w, 1), 0.0), 1.0)
        return self.start + frac * (self.end - self.start)

    def _tick_lines(self, bar_top: float) -> list[QLineF]:
        """Keyframe tick lines, at most one per 2 px. Only rebuilt when the keyframes, range or
        size change, not on every repaint (playback repaints per frame; a 3 h file has ~10k)."""
        key = (self.start, self.end, self.width(), bar_top)
        if self._ticks_key != key:
            lines: list[QLineF] = []
            last_x = -10.0
            for k in self.keyframes:
                x = self._x(k)
                if x - last_x < 2:
                    continue
                last_x = x
                lines.append(QLineF(x, bar_top, x, bar_top + 8))
            self._ticks, self._ticks_key = lines, key
        return self._ticks

    def _scene_lines(self, bar_top: float, bar_bot: float) -> list[QLineF]:
        """Scene cut lines, at most one per 2 px; kept like _tick_lines()."""
        key = (self.start, self.end, self.width(), bar_top, bar_bot)
        if self._scene_key != key:
            lines, last_x = [], -10.0
            for c in self.scene_cuts:
                x = self._x(c)
                if x - last_x >= 2:
                    lines.append(QLineF(x, bar_top + 1, x, bar_bot - 1))
                    last_x = x
            self._scene_ticks, self._scene_key = lines, key
        return self._scene_ticks

    def _clip_strip(self, bar_top: float) -> QPixmap:
        """The strip of clip list entries, on a transparent picture as wide as the timeline. Kept like
        _tick_lines(): a list can hold thousands of clips, and drawing each of them on every repaint made
        playback stutter."""
        dpr = self.devicePixelRatioF()
        key = (self.start, self.end, self.width(), bar_top, dpr, theme.mode())
        if self._strip_key != key:
            pm = QPixmap(math.ceil(self.width() * dpr), math.ceil(bar_top * dpr))
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.Antialiasing)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(theme.Q_MUTED, 1))
            for a, b, saved in self.clips:
                xa = self._x(max(a, self.start))
                # (1 px short at the end, so back-to-back clips, such as every scene of a video, show apart)
                r = QRectF(xa, bar_top - 6.5, max(self._x(min(b, self.end)) - xa - 1, 2.0), 4)
                if saved:
                    p.drawRect(r)
                else:
                    p.fillRect(r, theme.Q_RED)
            p.end()
            self._strip, self._strip_key = pm, key
        return self._strip

    @property
    def scrubbing(self) -> bool:
        """The mouse is held down and dragging the playhead or the clip box (not a plain click).
        Requests sent meanwhile may be answered approximately; scrubFinished follows."""
        return self._press is not None and self._dragging

    def _in_selection(self, x: float) -> bool:
        if not self.selection:
            return False
        a, b = self.selection
        return self._x(a) - 2 <= x <= self._x(b) + 2

    # --- events -----------------------------------------------------------
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        x = e.position().x()
        shift = bool(e.modifiers() & Qt.ShiftModifier)
        if self.selection and not shift:
            if self._in_selection(x):
                # potential box drag; a plain click seeks inside the box
                self._press = (x, "box", self._t(x) - self.selection[0])
                self._dragging = False
                return
            self.selectionMoveRequested.emit(self._t(x))
            self._press = (x, "box", 0.0)
            self._dragging = True
            return
        self._press = (x, "seek", 0.0)
        self.seekRequested.emit(self._t(x))

    def mouseMoveEvent(self, e):
        if not (e.buttons() & Qt.LeftButton) or not self._press:
            return
        x = e.position().x()
        px, mode, offset = self._press
        if mode == "seek":
            self._dragging = True
            self.seekRequested.emit(self._t(x))
            return
        if not self._dragging and abs(x - px) < DRAG_THRESHOLD:
            return
        self._dragging = True
        self.selectionMoveRequested.emit(self._t(x) - offset)

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or not self._press:
            return
        x, mode, _ = self._press
        if mode == "box" and not self._dragging:
            self.seekRequested.emit(self._t(e.position().x()))
        dragged = self._dragging
        self._press = None
        self._dragging = False
        if dragged:
            self.scrubFinished.emit()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        h = self.height()
        bar_top, bar_bot = 18, h - 14

        # base bar
        p.fillRect(QRectF(self._pad, bar_top, self.width() - 2 * self._pad, bar_bot - bar_top),
                   theme.Q_TL_BAR)
        p.setPen(QPen(theme.Q_TL_BAR_BORDER, 1))
        p.drawRect(QRectF(self._pad, bar_top, self.width() - 2 * self._pad, bar_bot - bar_top))

        if self.selection:
            a, b = self.selection
            xa, xb = self._x(a), self._x(b)
            p.fillRect(QRectF(xa, bar_top, xb - xa, bar_bot - bar_top), theme.Q_TL_SEL)
            p.setPen(QPen(theme.Q_RED_HOVER, 2))
            p.drawRect(QRectF(xa, bar_top, xb - xa, bar_bot - bar_top))
            # grip
            cx = (xa + xb) / 2
            cy = (bar_top + bar_bot) / 2
            if xb - xa > 18:
                p.setPen(QPen(QColor(255, 255, 255), 1))
                for d in (-4, 0, 4):
                    p.drawLine(QPointF(cx + d, cy - 4), QPointF(cx + d, cy + 4))
        elif self.mark_in is not None or self.mark_out is not None:
            a = self.mark_in if self.mark_in is not None else self.start
            b = self.mark_out if self.mark_out is not None else self.end
            if b > a:
                p.fillRect(QRectF(self._x(a), bar_top, self._x(b) - self._x(a), bar_bot - bar_top),
                           theme.Q_TL_INOUT)

        # clip list entries: a strip just above the bar, solid while a clip waits, outlined once saved
        if self.clips:
            p.drawPixmap(QPointF(0, 0), self._clip_strip(bar_top))

        ticks = self._tick_lines(bar_top)
        if ticks:
            p.setPen(QPen(theme.Q_TL_TICK, 1))
            p.drawLines(ticks)

        # scene cuts: a line across the bar at the first frame of each new scene (one per 2 px)
        if self.scene_cuts:
            p.setPen(QPen(theme.Q_TL_SCENE, 2))
            p.drawLines(self._scene_lines(bar_top, bar_bot))

        # in/out markers (hidden in fixed-length mode)
        if not self.selection:
            if self.mark_in is not None:
                p.setPen(QPen(theme.Q_TL_MARK, 2))
                x = self._x(self.mark_in)
                p.drawLine(QPointF(x, bar_top - 6), QPointF(x, bar_bot + 4))
                p.drawText(QPointF(x + 3, bar_bot + 12), "IN")
            if self.mark_out is not None:
                p.setPen(QPen(theme.Q_RED_HOVER, 2))
                x = self._x(self.mark_out)
                p.drawLine(QPointF(x, bar_top - 6), QPointF(x, bar_bot + 4))
                p.drawText(QPointF(x - 24, bar_bot + 12), "OUT")

        # playhead
        x = self._x(self.position)
        p.setPen(QPen(theme.Q_TL_MARK, 2))
        p.drawLine(QPointF(x, bar_top - 10), QPointF(x, bar_bot + 6))
        p.end()
