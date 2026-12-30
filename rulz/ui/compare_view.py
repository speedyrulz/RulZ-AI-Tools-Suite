"""Before/after viewer: side-by-side panes or a draggable split slider, with shared zoom and pan.

In paint mode, left-dragging paints (or erases) with the chosen brush, Shadow or Remove; right- or middle-dragging
still pans. The areas painted with it show as a red tint on the original. Those of the Remove brush also show on the
processed picture: as a tint for as long as they aren't filled there, then only as an outline.
"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor, QFont, QImage, QPainter, QPainterPath, QPainterPathStroker, QPen, QPixmap, QPolygonF, QTransform,
)
from PySide6.QtWidgets import QWidget

from ..remove import RemoveEdit
from ..shadows import ShadowEdit, Stroke, _draw
from .theme import C

SIDE, SLIDER = "side", "slider"
PAINT, ERASE = "paint", "erase"
SHADOW, REMOVE = "shadow", "remove"  # the two brushes
GAP = 6
MIN_ZOOM, MAX_ZOOM = 0.02, 32.0
OVERLAY_MAX_SIDE = 1024
UNDO_MASKS = 8  # strokes that Undo takes back without drawing all the others again (at most 1 MB each)


class _Tint:
    """The areas painted with one brush, as a tint at a modest size that is scaled up."""

    def __init__(self):
        self.pixmap: QPixmap | None = None
        self._key = None  # (strokes, picture size) it was drawn for
        self._mask: np.ndarray | None = None  # its painted area (uint8), kept to add strokes to
        self._before: list[tuple] = []  # (key, mask) before each of the last strokes, for Undo
        self._outline: QPainterPath | None = None

    def draw(self, strokes: tuple[Stroke, ...], size: tuple[int, int] | None) -> None:
        """size: the picture's (width, height). Only draws when the strokes or the size changed."""
        key = strokes, size
        if key == self._key:
            return
        old_key, old_mask = self._key, self._mask
        self._key = key
        self.pixmap = self._mask = self._outline = None
        if not strokes or size is None:
            self._before.clear()
            return
        w, h = size
        f = min(1.0, OVERLAY_MAX_SIDE / max(w, h))
        ow, oh = max(1, round(w * f)), max(1, round(h * f))
        old = old_key[0] if old_key is not None else ()
        n = len(old)
        if old_mask is not None and old_key[1] == size and 0 < n < len(strokes) and strokes[:n] == old:
            # The same picture with strokes added at the end (the usual case: one more stroke): draw only
            # those onto the mask kept from last time. Redrawing every stroke took 0.5 s with 300 of them.
            m = old_mask
            self._before.append((old_key, m.copy()))
            del self._before[:-UNDO_MASKS]
            _draw(m, strokes[n:])
        elif self._before and self._before[-1][0] == key:
            m = self._before.pop()[1]  # Undo: the mask from before that stroke
        else:
            self._before.clear()
            # Drawn at the overlay size, as render_mask(feather=False) does (its own limit is larger).
            m = np.zeros((oh, ow), np.uint8)
            _draw(m, strokes)
        self._mask = m
        rgba = np.zeros((oh, ow, 4), np.uint8)
        rgba[..., 0] = 237
        rgba[..., 3] = ((m.astype(np.float32) / 255.0) * 110).astype(np.uint8)
        q = QImage(rgba.data, ow, oh, rgba.strides[0], QImage.Format_RGBA8888)
        self.pixmap = QPixmap.fromImage(q.copy())

    def outline(self) -> QPainterPath:
        """The areas' edges, in fractions of the picture's width and height."""
        if self._outline is None:
            self._outline = path = QPainterPath()
            if self._mask is not None:
                h, w = self._mask.shape
                edges, _ = cv2.findContours((self._mask > 127).view(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                for edge in edges:
                    path.addPolygon(QPolygonF([QPointF((x + 0.5) / w, (y + 0.5) / h) for x, y in edge[:, 0].tolist()]))
                    path.closeSubpath()
        return self._outline


class CompareView(QWidget):
    zoomChanged = Signal(float)  # current scale (1.0 = 100%)
    stroked = Signal(object)  # a finished shadows.Stroke

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Before and after")
        self.setAccessibleDescription("In Slider view, Shift+Left and Shift+Right move the divider.")
        self.setMinimumSize(200, 200)
        self._orig: QPixmap | None = None
        self._proc: QPixmap | None = None
        self._busy = False
        self.mode = SIDE
        self._zoom: float | None = None  # None = fit to window
        self._center = QPointF()  # image coordinates shown at each pane's center
        self._split = 0.5  # slider position, fraction of the width
        self._drag: str | None = None  # "pan", "split" or "paint"
        self._last = QPointF()
        self.tool: str | None = None  # PAINT, ERASE or None
        self.brush = 0.05  # radius as a fraction of the picture's longer side
        self.show_areas = False
        self.kind = SHADOW  # the brush: SHADOW or REMOVE
        self._edit: ShadowEdit | None = None
        self._removed: RemoveEdit | None = None
        self._tints = {SHADOW: _Tint(), REMOVE: _Tint()}
        self._note, self._note_warns = "", False  # see set_note()
        # Fractions of the picture's width and height, not pixels: the full-size picture can replace the
        # thumbnail in the middle of a stroke, which put the points painted before it in the top-left corner.
        self._stroke: list[QPointF] = []
        self._stroke_pane = 0  # the pane the stroke started in, used for all of it
        self._mouse: QPointF | None = None

    # ---- content ---------------------------------------------------------
    def set_images(self, orig: QPixmap | None, proc: QPixmap | None):
        self._orig, self._proc = orig, proc
        self._zoom = None
        if orig is not None:
            self._center = QPointF(orig.width() / 2, orig.height() / 2)
        self._draw_tints()  # they follow the new picture size
        self._emit_zoom()
        self.update()

    def set_processed(self, proc: QPixmap | None):
        self._proc = proc
        self.update()

    def set_busy(self, busy: bool):
        self._busy = busy
        self.update()

    def set_mode(self, mode: str):
        self.mode = mode
        self._emit_zoom()
        self.update()

    def set_note(self, text: str, warn: bool = False):
        """The Remove areas aren't filled in the processed picture, and why (short); "" when they are. While there is a
        note, it takes the place of "Processed" and the areas are tinted there too."""
        if (text, warn) != (self._note, self._note_warns):
            self._note, self._note_warns = text, warn
            self.update()

    # ---- painted areas ---------------------------------------------------
    def set_tool(self, tool: str | None):
        self.tool = tool
        self.setCursor(Qt.BlankCursor if tool else Qt.OpenHandCursor)
        self.cancel_stroke()

    def set_kind(self, kind: str):
        """Which brush paints from now on. A stroke being painted belongs to the other one."""
        self.kind = kind
        self.cancel_stroke()

    def set_brush(self, fraction: float):
        self.brush = fraction
        self.update()

    def set_show_areas(self, on: bool):
        self.show_areas = on
        self.update()

    def set_shadow(self, edit: ShadowEdit | None):
        """The painted shadow areas to show."""
        self._edit = edit
        self._draw_tints()
        self.update()

    def set_removed(self, edit: RemoveEdit | None):
        """The areas painted with the Remove brush."""
        self._removed = edit
        self._draw_tints()
        self.update()

    def _draw_tints(self):
        size = None if self._orig is None else (self._orig.width(), self._orig.height())
        for kind, edit in ((SHADOW, self._edit), (REMOVE, self._removed)):
            self._tints[kind].draw(edit.strokes if edit is not None else (), size)

    # The Shadow brush's, as the tests look at them
    _overlay = property(lambda self: self._tints[SHADOW].pixmap)
    _overlay_mask = property(lambda self: self._tints[SHADOW]._mask)
    _overlay_before = property(lambda self: self._tints[SHADOW]._before)

    @property
    def painting(self) -> bool:
        """In the middle of a stroke."""
        return self._drag == "paint"

    def _stroke_target(self) -> QRectF:
        """Where the picture lands in the pane the stroke started in. In Side by side, a stroke dragged on
        into the other pane jumped across the picture when each point was measured in its own pane."""
        panes = self._panes()
        return self._target(panes[min(self._stroke_pane, len(panes) - 1)])

    def _to_picture(self, pos: QPointF) -> QPointF:
        """pos as fractions of the picture's width and height."""
        t = self._stroke_target()
        return QPointF((pos.x() - t.left()) / t.width(), (pos.y() - t.top()) / t.height())

    def _brush_px(self) -> float:
        """Brush radius in picture pixels."""
        return self.brush * max(self._orig.width(), self._orig.height())

    def cancel_stroke(self):
        """Forget a stroke still being painted: another picture is opened, and it isn't that one's."""
        self._stroke = []
        if self._drag == "paint":
            self._drag = None
        self.update()

    def _missed(self) -> bool:
        """The brush never touched the picture. Moved to the picture's edge as other points outside are, such a
        stroke painted there all the same."""
        r, w, h = self._brush_px(), self._orig.width(), self._orig.height()
        pts = [QPointF(p.x() * w, p.y() * h) for p in self._stroke]
        area = QPainterPath()
        area.addEllipse(pts[0], r, r)
        if len(pts) > 1:
            line = QPainterPath(pts[0])
            for p in pts[1:]:
                line.lineTo(p)
            area = QPainterPathStroker(QPen(Qt.black, 2 * r, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)).createStroke(line)
        return not area.intersects(QRectF(0, 0, w, h))

    def _finish_stroke(self):
        if self._stroke and self._orig is not None and not self._missed():
            pts = tuple((min(1.0, max(0.0, p.x())), min(1.0, max(0.0, p.y()))) for p in self._stroke)
            self.stroked.emit(Stroke(pts, self.brush, self.tool == ERASE))
        self._stroke = []

    # ---- geometry --------------------------------------------------------
    def _panes(self) -> list[QRectF]:
        r = QRectF(self.rect())
        if self.mode == SIDE:
            w = (r.width() - GAP) / 2
            return [QRectF(r.left(), r.top(), w, r.height()), QRectF(r.left() + w + GAP, r.top(), w, r.height())]
        return [r]

    def _fit_scale(self) -> float:
        if self._orig is None:
            return 1.0
        pane = self._panes()[0]
        return max(MIN_ZOOM, min(pane.width() / self._orig.width(), pane.height() / self._orig.height()))

    def scale(self) -> float:
        return self._fit_scale() if self._zoom is None else self._zoom

    def _emit_zoom(self):
        self.zoomChanged.emit(self.scale())

    def _target(self, pane: QRectF) -> QRectF:
        """Where the whole image lands inside a pane."""
        s = self.scale()
        c = self._center if self._zoom is not None else QPointF(self._orig.width() / 2, self._orig.height() / 2)
        x = pane.center().x() - c.x() * s
        y = pane.center().y() - c.y() * s
        return QRectF(x, y, self._orig.width() * s, self._orig.height() * s)

    def _pane_at(self, pos: QPointF) -> QRectF:
        for p in self._panes():
            if p.contains(pos):
                return p
        return self._panes()[0]

    def _split_x(self) -> float:
        return self.width() * self._split

    # ---- zoom control ----------------------------------------------------
    def fit(self):
        self._zoom = None
        if self._orig is not None:
            self._center = QPointF(self._orig.width() / 2, self._orig.height() / 2)
        self._emit_zoom()
        self.update()

    def set_zoom(self, zoom: float, anchor: QPointF | None = None):
        if self._orig is None:
            return
        zoom = max(MIN_ZOOM, min(MAX_ZOOM, zoom))
        if anchor is None:
            anchor = self._pane_at(QPointF(self.width() / 2, self.height() / 2)).center()
        pane = self._pane_at(anchor)
        old_s = self.scale()
        if self._zoom is None:
            self._center = QPointF(self._orig.width() / 2, self._orig.height() / 2)
        # keep the image point under the anchor fixed
        img_pt = self._center + (anchor - pane.center()) / old_s
        self._zoom = zoom
        self._center = img_pt - (anchor - pane.center()) / zoom
        self._clamp()
        self._emit_zoom()
        self.update()

    def _clamp(self):
        if self._orig is None:
            return
        self._center.setX(max(0.0, min(float(self._orig.width()), self._center.x())))
        self._center.setY(max(0.0, min(float(self._orig.height()), self._center.y())))

    # ---- painting --------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#060607"))
        if self._orig is None:
            p.end()
            return
        smooth = self.scale() < 1.0
        p.setRenderHint(QPainter.SmoothPixmapTransform, smooth)
        proc = self._proc or self._orig
        if self.mode == SIDE:
            left, right = self._panes()
            self._draw(p, left, self._orig)
            self._areas(p, left)
            self._draw(p, right, proc)
            self._processed_areas(p, right)
            self._label(p, left, "Original", Qt.AlignLeft)
            self._processed_label(p, right, Qt.AlignLeft)
        else:
            pane = self._panes()[0]
            sx = self._split_x()
            self._draw(p, pane, proc)
            self._processed_areas(p, pane)  # the original goes over its left part
            orig_clip = QRectF(pane.left(), pane.top(), sx - pane.left(), pane.height())
            self._draw(p, orig_clip, self._orig, pane)
            self._areas(p, orig_clip, pane)
            self._label(p, pane, "Original", Qt.AlignLeft)
            self._processed_label(p, pane, Qt.AlignRight)
            self._divider(p, sx)
        self._brush_cursor(p)
        p.end()

    def _areas(self, p: QPainter, clip: QRectF, pane: QRectF | None = None):
        """The areas painted with the chosen brush (and the stroke being painted) as a red tint over the original."""
        if self.show_areas or self.tool:
            self._tinted(p, clip, pane, self._tints[self.kind].pixmap)

    def _processed_areas(self, p: QPainter, pane: QRectF):
        """The Remove areas over the processed picture. As a tint while the mark is still there, else only as an outline
        and only to somebody who paints there or asked for it: what matters then is how the fill looks."""
        chosen = self.kind == REMOVE
        tint = self._tints[REMOVE]
        if self._note or chosen and self._stroke:
            self._tinted(p, pane, None, tint.pixmap if self._note else None, chosen)
        if not self._note and chosen and (self.show_areas or self.tool and self._mouse is not None):
            target = self._target(pane)
            path = QTransform(target.width(), 0, 0, target.height(), target.left(), target.top()).map(tint.outline())
            p.save()
            p.setClipRect(pane)
            p.setRenderHint(QPainter.Antialiasing, True)
            for color, width in ((QColor(0, 0, 0, 160), 3), (QColor(C["accent"]), 1.5)):
                p.setPen(QPen(color, width))
                p.drawPath(path)
            p.restore()

    def _tinted(self, p: QPainter, clip: QRectF, pane: QRectF | None, tint: QPixmap | None, stroke: bool = True):
        """This tint and, with `stroke`, the stroke being painted."""
        target = self._target(pane or clip)
        p.save()
        p.setClipRect(clip)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        if tint is not None:
            p.drawPixmap(target, tint, QRectF(tint.rect()))
        if self._stroke and stroke:
            s = self.scale()
            pts = [QPointF(target.left() + q.x() * target.width(), target.top() + q.y() * target.height())
                   for q in self._stroke]
            color = QColor(0, 0, 0, 150) if self.tool == ERASE else QColor(237, 0, 13, 110)
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setPen(QPen(color, 2 * self._brush_px() * s, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            if len(pts) == 1:
                p.drawPoint(pts[0])
            else:
                p.drawPolyline(pts)
        p.restore()

    def _brush_cursor(self, p: QPainter):
        if not self.tool or self._mouse is None or self._orig is None:
            return
        r = self._brush_px() * self.scale()
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setBrush(Qt.NoBrush)
        for color, width in ((QColor(0, 0, 0, 160), 3), (QColor("#ffffff"), 1.2)):
            p.setPen(QPen(color, width, Qt.DashLine if self.tool == ERASE else Qt.SolidLine))
            p.drawEllipse(self._mouse, r, r)

    def _draw(self, p: QPainter, clip: QRectF, pm: QPixmap, pane: QRectF | None = None):
        target = self._target(pane or clip)
        p.save()
        p.setClipRect(clip)
        visible = target.intersected(clip)
        if not visible.isEmpty():
            s = self.scale()
            # A pixmap smaller than the original (the editor's quick draft of a big photo) covers the same
            # picture: its source rectangle is the original's, shrunk by the size ratio, so it lines up.
            fx, fy = pm.width() / self._orig.width(), pm.height() / self._orig.height()
            src = QRectF(
                (visible.left() - target.left()) / s * fx, (visible.top() - target.top()) / s * fy,
                visible.width() / s * fx, visible.height() / s * fy,
            )
            p.drawPixmap(visible, pm, src)
        p.restore()

    def _processed_label(self, p: QPainter, pane: QRectF, align):
        self._label(p, pane, self._note or ("Processing…" if self._busy else "Processed"), align,
                    bool(self._note) and self._note_warns)

    def _label(self, p: QPainter, pane: QRectF, text: str, align, warn: bool = False):
        f = QFont(self.font())
        f.setPixelSize(12)
        f.setBold(True)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text) + 20
        x = pane.left() + 12 if align == Qt.AlignLeft else pane.right() - 12 - w
        r = QRectF(x, pane.top() + 12, w, 24)
        path = QPainterPath()
        path.addRoundedRect(r, 12, 12)
        p.fillPath(path, QColor(C["warn_bg"]) if warn else QColor(0, 0, 0, 170))
        p.setPen(QColor(C["warn_text"] if warn else "#ffffff"))
        p.drawText(r, Qt.AlignCenter, text)

    def _divider(self, p: QPainter, x: float):
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        c = QPointF(x, self.height() / 2)
        p.setBrush(QColor(C["accent"]))
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawEllipse(c, 15, 15)
        p.setPen(QPen(QColor("#ffffff"), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for d in (-1, 1):  # little arrows
            tip = QPointF(x + d * 9, c.y())
            p.drawPolyline([QPointF(x + d * 4, c.y() - 5), tip, QPointF(x + d * 4, c.y() + 5)])

    # ---- keys ------------------------------------------------------------
    def keyPressEvent(self, e):
        # plain Left and Right open the previous and next picture (editor_page.py)
        if self.mode == SLIDER and e.modifiers() == Qt.ShiftModifier and e.key() in (Qt.Key_Left, Qt.Key_Right):
            self._split = max(0.0, min(1.0, self._split + (0.05 if e.key() == Qt.Key_Right else -0.05)))
            self.update()
            return
        super().keyPressEvent(e)

    # ---- mouse -----------------------------------------------------------
    def _near_split(self, pos: QPointF) -> bool:
        return self.mode == SLIDER and abs(pos.x() - self._split_x()) <= 12

    def mousePressEvent(self, e):
        pos = e.position()
        if self._drag == "paint" and e.button() != Qt.LeftButton:
            return  # another button in the middle of a stroke: it goes on (it was lost, its tint left behind)
        if e.button() == Qt.LeftButton and self.tool and self._orig is not None:
            self._drag = "paint"
            self._stroke_pane = self._panes().index(self._pane_at(pos))
            self._stroke = [self._to_picture(pos)]
            self.update()
        elif e.button() == Qt.LeftButton and self._near_split(pos):
            self._drag = "split"
        elif e.button() in (Qt.LeftButton, Qt.MiddleButton, Qt.RightButton):
            self._drag = "pan"
            self.setCursor(Qt.ClosedHandCursor)
        self._last = pos

    def _update_brush(self, *points: QPointF | None):
        """Repaint only around these points, as far as the brush reaches. A mouse move with the brush changes no more
        than that, and a repaint of the whole view took 10-60 ms, longer the longer the stroke."""
        r = self._brush_px() * self.scale() + 4  # its outline's width, and rounding at fractional screen scaling
        area = QRectF()
        for q in points:
            if q is not None:
                area = area.united(QRectF(q.x() - r, q.y() - r, 2 * r, 2 * r))
        self.update(area.toAlignedRect())

    def mouseMoveEvent(self, e):
        pos = e.position()
        old, self._mouse = self._mouse, pos
        if old is None and self.kind == REMOVE:
            self.update()  # the outline of what is filled shows while the mouse is here
        if self._drag == "paint":
            q = self._to_picture(pos)
            # keep points a few screen pixels apart so long strokes stay light
            t, last = self._stroke_target(), self._stroke[-1]
            if abs(q.x() - last.x()) * t.width() + abs(q.y() - last.y()) * t.height() >= 3:
                self._stroke.append(q)
                # The tint is painted over the original, in the first pane, whichever pane the stroke is made in, and
                # the Remove brush's in both
                self._update_brush(old, pos)
                for pane in self._panes()[:2 if self.kind == REMOVE else 1]:
                    t = self._target(pane)
                    self._update_brush(*(QPointF(t.left() + s.x() * t.width(), t.top() + s.y() * t.height())
                                         for s in (last, q)))
            else:
                self._update_brush(old, pos)
        elif self._drag == "split":
            before = self._split_x()
            self._split = max(0.0, min(1.0, pos.x() / max(1, self.width())))
            x0, x1 = sorted((before, self._split_x()))  # only what the divider and its handle passed over
            self.update(QRectF(x0 - 20, 0, x1 - x0 + 40, self.height()).toAlignedRect())
            if self.tool:  # picked with its key during the drag: its circle is drawn at the mouse too
                self._update_brush(old, pos)
        elif self._drag == "pan" and self._orig is not None:
            if self._zoom is None:  # start panning from the fitted view
                self._zoom = self._fit_scale()
                self._center = QPointF(self._orig.width() / 2, self._orig.height() / 2)
            self._center -= (pos - self._last) / self.scale()
            self._clamp()
            self.update()
        elif self.tool:
            self.setCursor(Qt.BlankCursor)
            if self._orig is not None:
                self._update_brush(old, pos)
        else:
            self.setCursor(Qt.SplitHCursor if self._near_split(pos) else Qt.OpenHandCursor)
        self._last = pos

    def mouseReleaseEvent(self, e):
        if self._drag == "paint" and e.button() != Qt.LeftButton:
            return  # the stroke ends with the button that paints it
        if self._drag == "paint":
            self._finish_stroke()
        self._drag = None
        if self.tool:
            self.setCursor(Qt.BlankCursor)
            self.update()
        else:
            self.setCursor(Qt.SplitHCursor if self._near_split(e.position()) else Qt.OpenHandCursor)

    def leaveEvent(self, e):
        self._mouse = None
        self.update()
        super().leaveEvent(e)

    def mouseDoubleClickEvent(self, e):
        if self.tool and e.button() == Qt.LeftButton:
            self.mousePressEvent(e)  # a quick second dab, not a zoom
            return
        if self._near_split(e.position()):
            self._split = 0.5
            self.update()
        elif self._zoom is None or abs(self._zoom - 1.0) > 1e-3:
            self.set_zoom(1.0, e.position())
        else:
            self.fit()

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120.0
        if steps:
            self.set_zoom(self.scale() * (1.25 ** steps), e.position())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._emit_zoom()
