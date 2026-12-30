"""Video preview widget with an interactive crop rectangle.

The crop is kept in *frame* pixel coordinates of the displayed (rotated) frame,
so it maps 1:1 onto ffmpeg's crop filter after the same rotation is applied.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QPixmap, QImage, QBrush
from PySide6.QtWidgets import QWidget, QSizePolicy

from . import theme

MIN_SIZE = 16.0      # smallest crop edge, in frame px
HANDLE = 8           # handle half-size in widget px
DRAG_THRESHOLD = 3
KEY_STEP, KEY_STEP_HELD = 2, 16     # frame px per arrow press, and per repeat while the key is held down
ARROWS = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}


def even(v: float) -> int:
    return max(int(v) & ~1, 2)


def explains(aspect: float, w: int, h: int) -> bool:
    """A box (or an output) of this shape can have come out as w x h once both sides were cut down to
    even pixels."""
    return w / (h + 2) < aspect < (w + 2) / h


def carry_box(box: QRectF, old: tuple[int, int], new: tuple[int, int], aspect: float | None) -> QRectF | None:
    """A crop box of a frame of size `old` for one of size `new`: the same shape (`aspect`, or the box's own
    when it is free), the same share of the largest box of that shape that fits, and its centre at the same
    relative place, as far as the frame allows. None when that is too small to be a box (the default one
    is then the better start)."""
    if old == new:
        return QRectF(box)
    (W0, H0), (W, H) = old, new
    # (not quite the whole frame: a listed clip's box is cut down to even pixels)
    if not aspect and box.width() > W0 - 2 and box.height() > H0 - 2:
        return QRectF(0, 0, W, H)
    a = aspect or box.width() / box.height()

    def largest(fw, fh):   # (the side that spans the frame is exactly the frame's)
        return (fw, fw / a) if fw / a <= fh else (fh * a, fh)

    w0, h0 = largest(W0, H0)
    # (of both sides: a box on even pixels has lost up to two of them on one side only)
    share = min(max(box.width() / w0, box.height() / h0), 1.0)

    def whole(v):   # 599.9999999 must not lose two pixels when it is cut down to an even number
        return float(round(v)) if abs(v - round(v)) < 1e-6 else v

    w, h = (whole(v * share) for v in largest(W, H))
    if w < MIN_SIZE or h < MIN_SIZE:
        return None
    x = min(max(box.center().x() / W0 * W - w / 2, 0.0), W - w)
    y = min(max(box.center().y() / H0 * H - h / 2, 0.0), H - h)
    return QRectF(x, y, w, h)


class VideoView(QWidget):
    """Shows a frame letterboxed in the widget, with an optional crop overlay."""

    cropChanged = Signal()

    def __init__(self, interactive: bool = True):
        """interactive=False is a second, look-only view (the clip's last frame beside the main
        view in fixed-length mode): it shows the crop box it is given with mirror_crop(), but the
        mouse does nothing on it, and it stays blank instead of showing the "Open a video" hint."""
        super().__init__()
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.interactive = interactive
        self.caption = ""               # a short label painted in the frame's bottom-left corner
        self.setMouseTracking(interactive)
        self._pix: QPixmap | None = None
        self._frame_w = 0
        self._frame_h = 0
        self._disp = QRectF()          # where the frame is painted, widget coords
        self.crop_enabled = False
        self.crop: QRectF | None = None  # frame px
        self.aspect: float | None = None  # width / height, None = free
        self._drag = None               # (mode, press_frame_pt, orig_rect)
        self._hover_mode = None

    # ------------------------------------------------------------ frames
    def set_frame(self, img: QImage, frame_w: int, frame_h: int):
        """img is a (possibly downscaled) preview; frame_w/h is the full logical size."""
        self._pix = QPixmap.fromImage(img)
        if (frame_w, frame_h) != (self._frame_w, self._frame_h):
            self._frame_w, self._frame_h = frame_w, frame_h
            self._drag = None   # (it holds the box and the press point in the old frame's pixels)
            if self.crop is not None:
                self.crop = self._fit_free(self.crop)
        self._layout()
        self.update()

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._frame_w, self._frame_h

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._layout()

    def _layout(self):
        if not self._pix or self._frame_w == 0:
            self._disp = QRectF()
            return
        self._disp = self._disp_for(self._frame_w, self._frame_h)

    def _disp_for(self, frame_w: int, frame_h: int) -> QRectF:
        """Where a frame of this size is painted, widget coords (letterboxed, centred)."""
        W, H = self.width(), self.height()
        s = min(W / frame_w, H / frame_h)
        w, h = frame_w * s, frame_h * s
        return QRectF((W - w) / 2, (H - h) / 2, w, h)

    def paint_size(self, frame_w: int, frame_h: int) -> tuple[int, int]:
        """The size in device pixels that paintEvent draws a frame of this (full) size at: a
        preview rendered at exactly this size is drawn 1:1, not stretched by Qt. (At a
        fractional display scale the device rectangle can be a fraction of a pixel off.)"""
        r = self._disp_for(frame_w, frame_h).toRect()
        dpr = self.devicePixelRatioF()
        return max(round(r.width() * dpr), 1), max(round(r.height() * dpr), 1)

    # ------------------------------------------------------- coordinates
    def _scale(self) -> float:
        return self._disp.width() / self._frame_w if self._frame_w else 1.0

    def _to_frame(self, p: QPointF) -> QPointF:
        s = self._scale()
        return QPointF((p.x() - self._disp.x()) / s, (p.y() - self._disp.y()) / s)

    def _to_widget(self, r: QRectF) -> QRectF:
        s = self._scale()
        return QRectF(self._disp.x() + r.x() * s, self._disp.y() + r.y() * s,
                      r.width() * s, r.height() * s)

    # --------------------------------------------------------- crop API
    def set_crop_enabled(self, on: bool):
        self.crop_enabled = on
        self._drag = None
        if on and self.crop is None and self._frame_w:
            self.crop = self._default_crop()
        self.setCursor(Qt.ArrowCursor)
        self.update()
        self.cropChanged.emit()

    def put_crop(self, box: QRectF | None, aspect: float | None):
        """Show exactly this box, locked to this shape: nothing is refitted. None: the crop is off and has no
        box, so that the next one is a fresh one. The view has to show the frame the box is for already:
        set_frame refits the box when the frame's size changes."""
        self._drag = self._hover_mode = None
        self.crop = QRectF(box) if box is not None else None
        self.crop_enabled = box is not None
        self.aspect = aspect
        self.setCursor(Qt.ArrowCursor)
        self.update()
        self.cropChanged.emit()

    def reset_crop(self):
        self.crop = self._default_crop() if self._frame_w else None
        self.update()
        self.cropChanged.emit()

    def set_aspect(self, aspect: float | None, expand: bool = False):
        """Lock the crop to width/height = aspect (None = free) and refit the current box.

        expand=True is for a ratio the user just picked: a box of another shape becomes the
        largest box of the new shape that fits the frame, placed as near as it can be to where
        the old box was. Without it the box keeps its width, so 9:16 -> 16:9 on a 1920x1080
        frame left a 607x342 box that had to be dragged back out by hand. A box that already
        has the picked shape is left alone, and so is every refit that isn't a pick (an output
        size typed with a preset on only nudges the ratio by its even-pixel rounding)."""
        self.aspect = aspect
        if self.crop is not None and aspect and self._frame_w:
            r = self.crop
            same_shape = r.height() > 0 and abs(r.width() / r.height() - aspect) <= 1e-6 * aspect
            if expand and not same_shape:
                self.crop = self._largest_box(aspect, r.center().x(), r.center().y())
            else:
                self.crop = self._refit_aspect(r, aspect)
        self.update()
        self.cropChanged.emit()

    def crop_rect_int(self) -> tuple[int, int, int, int] | None:
        """(x, y, w, h) as even integers inside the frame, or None if crop is off."""
        if not self.crop_enabled or self.crop is None or not self._frame_w:
            return None
        r = self.crop
        w, h = even(r.width()), even(r.height())
        x = int(round(r.x())) & ~1
        y = int(round(r.y())) & ~1
        x = max(0, min(x, self._frame_w - w))
        y = max(0, min(y, self._frame_h - h))
        return x, y, w, h

    def flip_crop_h(self):
        """Mirror the crop box so it stays over the same content after a horizontal flip."""
        self._drag = None   # (a drag going on would put the box back where it was grabbed)
        if self.crop is not None and self._frame_w:
            r = self.crop
            self.crop = QRectF(self._frame_w - (r.x() + r.width()), r.y(), r.width(), r.height())

    def set_caption(self, text: str):
        if text != self.caption:
            self.caption = text
            self.update()

    def mirror_crop(self, other: "VideoView"):
        """Show the other view's crop box (for the look-only view; both show the same frame size)."""
        self.crop_enabled = other.crop_enabled
        self.aspect = other.aspect
        self.crop = QRectF(other.crop) if other.crop is not None else None
        self.update()

    def clear(self):
        self._pix = None
        self._frame_w = self._frame_h = 0
        self._disp = QRectF()
        self.crop = None
        self.crop_enabled = False
        self._drag = None
        self.setCursor(Qt.ArrowCursor)
        self.update()

    def rotate_crop_cw(self, old_frame_h: int):
        """Carry the crop along when the frame is rotated 90 deg clockwise."""
        self._drag = None   # (its box and press point are those of the frame before the turn)
        if self.crop is None:
            return
        r = self.crop
        self.crop = QRectF(old_frame_h - (r.y() + r.height()), r.x(), r.height(), r.width())
        if self.aspect:
            self.aspect = 1.0 / self.aspect

    # ---------------------------------------------------------- geometry
    def _default_crop(self) -> QRectF:
        W, H = self._frame_w, self._frame_h
        if not self.aspect:
            return QRectF(0, 0, W, H)
        return self._largest_box(self.aspect, W / 2, H / 2)

    def _largest_box(self, aspect: float, cx: float, cy: float) -> QRectF:
        """The largest box of this aspect that fits the frame, centred on (cx, cy) as far as the
        frame allows. It always spans the frame in one direction and slides along the other."""
        W, H = self._frame_w, self._frame_h
        w, h = W, W / aspect
        if h > H:
            h, w = H, H * aspect
        x = min(max(cx - w / 2, 0), W - w)
        y = min(max(cy - h / 2, 0), H - h)
        return QRectF(x, y, w, h)

    def _refit_aspect(self, r: QRectF, aspect: float) -> QRectF:
        W, H = self._frame_w, self._frame_h
        cx, cy = r.center().x(), r.center().y()
        w = r.width()
        h = w / aspect
        if h > H:
            h, w = H, H * aspect
        if w > W:
            w, h = W, W / aspect
        x = min(max(cx - w / 2, 0), W - w)
        y = min(max(cy - h / 2, 0), H - h)
        return QRectF(x, y, w, h)

    def _fit_free(self, r: QRectF) -> QRectF:
        """Bring the box inside a frame whose size changed (a repair's auto-crop, say).
        Clipping changes the box's shape, so with a locked aspect the clipped box is refitted to
        it: a 9:16 box must stay 9:16 or "Scale to 1080x1920" stretches the export unevenly."""
        W, H = self._frame_w, self._frame_h
        r = r.intersected(QRectF(0, 0, W, H))
        if self.aspect and not r.isEmpty():
            r = self._refit_aspect(r, self.aspect)
        if r.width() < MIN_SIZE or r.height() < MIN_SIZE:
            return self._default_crop()
        return r

    def _hit(self, p: QPointF) -> str | None:
        if not self.interactive or not self.crop_enabled or not self._frame_w:
            return None
        if self.crop is None:
            return "new"
        wr = self._to_widget(self.crop)
        x, y = p.x(), p.y()
        near = lambda a, b: abs(a - b) <= HANDLE
        on_l, on_r = near(x, wr.left()), near(x, wr.right())
        on_t, on_b = near(y, wr.top()), near(y, wr.bottom())
        in_x = wr.left() - HANDLE <= x <= wr.right() + HANDLE
        in_y = wr.top() - HANDLE <= y <= wr.bottom() + HANDLE
        if in_x and in_y:
            v = "n" if on_t else "s" if on_b else ""
            hz = "w" if on_l else "e" if on_r else ""
            if v or hz:
                return v + hz
            return "move"
        return "new"

    _CURSORS = {
        "move": Qt.SizeAllCursor, "n": Qt.SizeVerCursor, "s": Qt.SizeVerCursor,
        "e": Qt.SizeHorCursor, "w": Qt.SizeHorCursor, "ne": Qt.SizeBDiagCursor,
        "sw": Qt.SizeBDiagCursor, "nw": Qt.SizeFDiagCursor, "se": Qt.SizeFDiagCursor,
        "new": Qt.CrossCursor,
    }

    def _apply_drag(self, cur: QPointF):
        mode, p0, orig = self._drag
        W, H = self._frame_w, self._frame_h
        dx, dy = cur.x() - p0.x(), cur.y() - p0.y()
        a = self.aspect

        if mode == "move":
            x = min(max(orig.x() + dx, 0), W - orig.width())
            y = min(max(orig.y() + dy, 0), H - orig.height())
            self.crop = QRectF(x, y, orig.width(), orig.height())
            return

        if mode == "new":
            # anchor at press point; grow toward the cursor
            ax, ay = min(max(p0.x(), 0), W), min(max(p0.y(), 0), H)
            sx = 1 if dx >= 0 else -1
            sy = 1 if dy >= 0 else -1
            w, h = abs(dx), abs(dy)
            self.crop = self._grow_from_anchor(ax, ay, sx, sy, w, h, a)
            return

        # resize modes: anchor is the opposite edge / corner
        left, top, right, bottom = orig.left(), orig.top(), orig.right(), orig.bottom()
        if mode in ("e", "w", "n", "s"):
            if mode in ("e", "w"):
                sx = 1 if mode == "e" else -1
                ax = left if mode == "e" else right
                w = max((right - left) + sx * dx, MIN_SIZE)
                if a:
                    cy = (top + bottom) / 2
                    h = w / a
                    h = min(h, 2 * cy, 2 * (H - cy))
                    w = h * a
                    w = min(w, W - ax if sx > 0 else ax)
                    h = w / a
                    self.crop = QRectF(ax if sx > 0 else ax - w, cy - h / 2, w, h)
                else:
                    w = min(w, W - ax if sx > 0 else ax)
                    self.crop = QRectF(ax if sx > 0 else ax - w, top, w, bottom - top)
            else:
                sy = 1 if mode == "s" else -1
                ay = top if mode == "s" else bottom
                h = max((bottom - top) + sy * dy, MIN_SIZE)
                if a:
                    cx = (left + right) / 2
                    w = h * a
                    w = min(w, 2 * cx, 2 * (W - cx))
                    h = w / a
                    h = min(h, H - ay if sy > 0 else ay)
                    w = h * a
                    self.crop = QRectF(cx - w / 2, ay if sy > 0 else ay - h, w, h)
                else:
                    h = min(h, H - ay if sy > 0 else ay)
                    self.crop = QRectF(left, ay if sy > 0 else ay - h, right - left, h)
            return

        # corner
        sx = 1 if "e" in mode else -1
        sy = 1 if "s" in mode else -1
        ax = left if sx > 0 else right
        ay = top if sy > 0 else bottom
        w = max((right - left) + sx * dx, MIN_SIZE)
        h = max((bottom - top) + sy * dy, MIN_SIZE)
        self.crop = self._grow_from_anchor(ax, ay, sx, sy, w, h, a)

    def _grow_from_anchor(self, ax, ay, sx, sy, w, h, a) -> QRectF:
        W, H = self._frame_w, self._frame_h
        max_w = W - ax if sx > 0 else ax
        max_h = H - ay if sy > 0 else ay
        if a:
            # let the dominant drag axis lead, then derive the other
            if w >= h * a:
                h = w / a
            else:
                w = h * a
            w = min(w, max_w, max_h * a)
            h = w / a
            if w < MIN_SIZE or h < MIN_SIZE:
                w = max(MIN_SIZE, MIN_SIZE * a)
                h = w / a
                k = min(1.0, W / w, H / h)   # (a very wide or tall aspect: never larger than the frame)
                w, h = w * k, h * k
        else:
            w = min(max(w, MIN_SIZE), max_w)
            h = min(max(h, MIN_SIZE), max_h)
        x = ax if sx > 0 else ax - w
        y = ay if sy > 0 else ay - h
        # The MIN_SIZE box above can be bigger than the room left past the anchor (a press a few
        # px from an edge): shift it back inside, or crop_rect_int would export another place
        # than the one drawn. A no-op for every box that already fits.
        x = min(max(x, 0.0), max(W - w, 0.0))
        y = min(max(y, 0.0), max(H - h, 0.0))
        return QRectF(x, y, w, h)

    # ------------------------------------------------------------- events
    def keyPressEvent(self, e):
        """Alt+arrows move the crop box, Alt+Shift+arrows resize it (right and down make it larger)."""
        step = ARROWS.get(e.key())
        mods = e.modifiers() & ~Qt.KeypadModifier
        if (step is None or mods not in (Qt.AltModifier, Qt.AltModifier | Qt.ShiftModifier) or not self.interactive
                or not self.crop_enabled or self.crop is None or not self._frame_w):
            return super().keyPressEvent(e)
        if self._drag:   # (the mouse has the box)
            return
        px = KEY_STEP_HELD if e.isAutoRepeat() else KEY_STEP
        dx, dy = step[0] * px, step[1] * px
        mode = "move" if not mods & Qt.ShiftModifier else "e" if dx else "s"
        self._drag = (mode, QPointF(0, 0), QRectF(self.crop))   # as a drag of that edge by so much
        self._apply_drag(QPointF(dx, dy))
        self._drag = None
        self.update()
        self.cropChanged.emit()

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        mode = self._hit(e.position())
        if mode is None:
            return
        self._drag = (mode, self._to_frame(e.position()),
                      QRectF(self.crop) if self.crop is not None else QRectF())
        self._press_pos = e.position()

    def mouseMoveEvent(self, e):
        if self._drag:
            if (e.position() - self._press_pos).manhattanLength() < DRAG_THRESHOLD and self._drag[0] == "new":
                return
            self._apply_drag(self._to_frame(e.position()))
            self.update()
            self.cropChanged.emit()
            return
        mode = self._hit(e.position())
        if mode != self._hover_mode:
            self._hover_mode = mode
            self.setCursor(self._CURSORS.get(mode, Qt.ArrowCursor))

    def mouseReleaseEvent(self, e):
        if self._drag and e.button() == Qt.LeftButton:
            mode = self._drag[0]
            self._drag = None
            if mode == "new" and self.crop is not None and (
                    self.crop.width() < MIN_SIZE or self.crop.height() < MIN_SIZE):
                self.crop = self._default_crop()
            self.update()
            self.cropChanged.emit()

    # ------------------------------------------------------------- paint
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), theme.Q_BG)
        if not self._pix and not self.interactive:
            p.end()
            return
        if not self._pix:
            # empty state: the RulZ logo with a hint underneath
            logo = theme.logo_pixmap(max(40, min(120, self.height() // 5)))
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            total_h = logo.height() + 40
            y = (self.height() - total_h) // 2
            if not logo.isNull():
                p.drawPixmap((self.width() - logo.width()) // 2, y, logo)
            p.setPen(theme.Q_MUTED)
            p.drawText(QRectF(0, y + logo.height() + 16, self.width(), 24), Qt.AlignCenter,
                       "Open a video (Ctrl+O) or drop a file here")
            p.end()
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawPixmap(self._disp.toRect(), self._pix)

        if self.crop_enabled and self.crop is not None:
            wr = self._to_widget(self.crop)
            # darken outside the crop
            p.setClipRect(self._disp.toRect())
            shade = QColor(0, 0, 0, 130)
            d = self._disp
            p.fillRect(QRectF(d.left(), d.top(), d.width(), wr.top() - d.top()), shade)
            p.fillRect(QRectF(d.left(), wr.bottom(), d.width(), d.bottom() - wr.bottom()), shade)
            p.fillRect(QRectF(d.left(), wr.top(), wr.left() - d.left(), wr.height()), shade)
            p.fillRect(QRectF(wr.right(), wr.top(), d.right() - wr.right(), wr.height()), shade)
            p.setClipping(False)
            # border + thirds
            p.setPen(QPen(QColor(255, 255, 255, 230), 1.5))
            p.drawRect(wr)
            p.setPen(QPen(QColor(255, 255, 255, 70), 1))
            for i in (1, 2):
                x = wr.left() + wr.width() * i / 3
                y = wr.top() + wr.height() * i / 3
                p.drawLine(QPointF(x, wr.top()), QPointF(x, wr.bottom()))
                p.drawLine(QPointF(wr.left(), y), QPointF(wr.right(), y))
            # handles
            p.setPen(QPen(QColor(255, 255, 255), 1))
            p.setBrush(QBrush(theme.Q_RED))
            cx, cy = wr.center().x(), wr.center().y()
            handles = ((wr.left(), wr.top()), (cx, wr.top()), (wr.right(), wr.top()),
                       (wr.left(), cy), (wr.right(), cy),
                       (wr.left(), wr.bottom()), (cx, wr.bottom()), (wr.right(), wr.bottom()))
            for hx, hy in handles if self.interactive else ():   # (nothing to grab on a look-only view)
                p.drawRect(QRectF(hx - 4, hy - 4, 8, 8))
            # size label
            r = self.crop_rect_int() if self.interactive else None
            if r:
                txt = f"{r[2]}×{r[3]}  @ {r[0]},{r[1]}"
                p.setPen(QColor(255, 255, 255))
                p.setBrush(QBrush(QColor(theme.OVERLAY_LABEL_BG)))
                fm = p.fontMetrics()
                tw = fm.horizontalAdvance(txt) + 10
                ty = wr.top() - 22 if wr.top() > 24 else wr.top() + 4
                p.drawRect(QRectF(wr.left(), ty, tw, 18))
                p.drawText(QRectF(wr.left() + 5, ty, tw, 18), Qt.AlignVCenter, txt)
        if self.caption:
            # In the picture's bottom-left corner. A portrait picture is narrower than the text:
            # the label then moves left into the empty side (and is shortened if even the widget
            # is too narrow), so it is never cut off at the widget's right edge.
            d, fm = self._disp, p.fontMetrics()
            text = fm.elidedText(self.caption, Qt.ElideRight, max(int(self.width()) - 24, 20))
            tw = fm.horizontalAdvance(text) + 12
            x = min(d.left() + 6, self.width() - 6 - tw)
            box = QRectF(max(x, 6.0), d.bottom() - 26, tw, 20)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(QColor(theme.OVERLAY_LABEL_BG)))
            p.drawRect(box)
            p.setPen(QColor(255, 255, 255))
            p.drawText(box, Qt.AlignCenter, text)
        p.end()
