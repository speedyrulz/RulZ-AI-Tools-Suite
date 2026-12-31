"""Full-window photo and video viewer with face boxes, face corrections and manual face tagging."""
from __future__ import annotations

import errno
import html
import math
import os
import re
import sqlite3
import threading
from datetime import datetime

import numpy as np
from PySide6.QtCore import (QEvent, QObject, QPoint, QPointF, QRect, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer,
                            Signal)
from PySide6.QtGui import (QColor, QContextMenuEvent, QFont, QFontMetrics, QGuiApplication, QImage, QKeySequence,
                           QPainter, QPen, QPixmap, QTextDocument, QTextDocumentFragment)
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QMenu, QScrollArea, QSizePolicy, QSlider, QToolButton,
                               QVBoxLayout, QWidget)

from .. import config, dates, imaging, places, search, video
from ..ai import settings as ai_settings
from ..db import Face
from ..duplicates import size_text
from ..scanner import unparked
from . import dialogs, player as player_module, theme
from .common import (button, circle_pixmap, date_mark, face_image, menu_action, open_default, show_in_explorer,
                     show_menu)
from .date_dialog import change_date
from .dragout import drag_files
from .thumbs import ThumbLoader

# A frame is where a face's box belongs when its time is this close to the face's own (the times of a frame are
# whole milliseconds, found two ways that can differ by one).
FRAME_TOLERANCE_MS = 2
JUMP_LEAD_MS = 1   # a jump to a frame goes this far into it: asked for its exact start, the player can show the one before
SKIP_MS = 5000     # what the , and . keys move by
ZOOM_STEP = 1.2    # one notch of the wheel, or one press of + or -
BIG_PIXELS = 50_000_000  # the most that is decoded for a close look
BIG_IDLE_MS = 30_000     # fitted this long, the large picture is let go of
FACE_MIN_PX = 24         # zoomed in, a drawn face needs this many pixels of the picture that faces are read from


def _int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class _LoadSignals(QObject):
    done = Signal(int, object, object, str)  # generation, PIL image, QImage, error


VIEW_SIDE = 2560  # the long side of the picture that is shown


class _LoadJob(QRunnable):
    """Decodes a photo on a pool thread so stepping through photos never freezes the window."""

    def __init__(self, gen: int, path: str, sig: _LoadSignals):
        super().__init__()
        self.gen, self.path, self.sig = gen, path, sig

    def run(self):
        try:
            li = imaging.load(self.path, VIEW_SIDE, quick=True)
            w, h = li.image.size
            data = li.image.tobytes()  # QImage only borrows this buffer until copy()
            img = QImage(data, w, h, 3 * w, QImage.Format_RGB888).copy()
            self.sig.done.emit(self.gen, li.image, img, "")
        except Exception as e:
            was = unparked(self.path)
            if was != self.path:  # said as for any missing photo; Windows calls the made-up path an invalid one
                e = FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), was)
            self.sig.done.emit(self.gen, None, None, str(e))


def _half(pm):
    """A picture (QImage or QPixmap) at half its size, every pixel counted."""
    return pm.scaled((pm.width() + 1) // 2, (pm.height() + 1) // 2, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)


def _big_side(long: int, size: QSize) -> int:
    """The long side to decode for a close look at a photo of this long side and the shape of ``size``."""
    ratio = min(size.width(), size.height()) / max(size.width(), size.height())
    side = min(long, int(math.sqrt(BIG_PIXELS / ratio)))
    while side * max(1, round(side * ratio)) > BIG_PIXELS:  # the short side is rounded, maybe upwards
        side -= 1
    return side


class _BigJob(QRunnable):
    """Decodes the photo on screen again, larger, for a zoom that shows more pixels than the usual picture has."""

    def __init__(self, gen: int, path: str, side: int, sig: _LoadSignals):
        super().__init__()
        self.gen, self.path, self.side, self.sig = gen, path, side, sig

    def run(self):
        try:
            li = imaging.load(self.path, self.side, quick=True)
            w, h = li.image.size
            data = li.image.tobytes()
            del li
            # The format the screen takes, made here: converting 50 megapixels would hold up the window.
            img = QImage(data, w, h, 3 * w, QImage.Format_RGB888).convertToFormat(QImage.Format_RGB32)
            # The half size is drawn while the zoom shows less than it has: made here too, for the same reason.
            result = (_half(img) if max(w, h) > 2 * VIEW_SIDE else None, img, "")
        except Exception as e:  # noqa: BLE001 - the usual picture stays
            result = (None, None, str(e) or type(e).__name__)
        try:
            self.sig.done.emit(self.gen, *result)
        except RuntimeError:  # the viewer was destroyed meanwhile
            pass


class _EmbedSignals(QObject):
    done = Signal(int, object, str)  # generation, DetectedFace (or None), error


# FaceEngine is not thread-safe: one drawn box is embedded at a time, and nothing else may use it meanwhile.
ENGINE_LOCK = threading.Lock()
ENGINE_IDLE_MS = 120_000


class _Shot:
    """The picture that drawn faces are read from. A big photo is shown from a quick decode; what is stored about a
    face comes from the usual one, so it is decoded again (once, on the embed thread)."""

    def __init__(self, photo, pil):
        self.photo, self.pil = photo, pil
        self._again = not 0 < max(photo.width, photo.height) < 2 * VIEW_SIDE  # (0: not known yet)

    def read(self):
        if self._again:
            self._again = False
            try:
                pil = imaging.load(self.photo.path, VIEW_SIDE).image
                if pil.size == self.pil.size:  # else the file is another picture by now: the box is not for that one
                    self.pil = pil
            except Exception:  # noqa: BLE001 - the file is away now: the picture on screen is nearly the same
                pass
        return self.pil


class _EmbedJob(QRunnable):
    """Embeds a drawn face box on a pool thread: loading the model and the first embed took seconds."""

    def __init__(self, gen: int, ctx, shot: _Shot, box, sig: _EmbedSignals):
        super().__init__()
        self.gen, self.ctx, self.shot, self.box, self.sig = gen, ctx, shot, box, sig

    def run(self):
        try:
            bgr = np.ascontiguousarray(np.asarray(self.shot.read())[:, :, ::-1])
            with ENGINE_LOCK:
                found = self.ctx.face_engine().embed_region(bgr, self.box)
            result = (found, "")
        except Exception as e:  # noqa: BLE001
            result = (None, str(e) or type(e).__name__)
        try:
            self.sig.done.emit(self.gen, *result)
        except RuntimeError:  # the viewer was destroyed meanwhile
            pass


class ImageCanvas(QWidget):
    faceClicked = Signal(object, QPoint)   # Face, global pos
    boxDrawn = Signal(QRectF)              # normalized box
    draggedOut = Signal()                  # the photo is being dragged to another program
    navigate = Signal(int)
    resized = Signal()
    viewChanged = Signal()                 # zoomed, panned or fitted again

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = QPixmap()  # converted once per photo; drawing a QImage converted it on every repaint
        self._scaled = QPixmap()  # self.image at its on-screen size, so hover repaints are just a blit
        self.faces: list[Face] = []
        self.show_faces = True
        self.add_mode = False
        self.highlight: int | None = None
        self.highlight_person: int | None = None  # a video: every box of this person is marked
        self.video = False   # a video's picture always fits the window (a photo is shown at most twice its size)
        self.hover: int | None = None
        self.message = ""
        self._drag_start: QPointF | None = None
        self._drag_now: QPointF | None = None
        self._grab: QPointF | None = None  # the left button went down here on the photo (not on a face)
        self.zoom = 1.0    # times the fitted size; 1.0 is fitted
        self._center = QPointF(0.5, 0.5)  # the point of the picture in the middle of a zoomed view, as fractions of it
        self._photo_long = 0   # the photo's real long side; 0: what is shown can't be zoomed
        self.large = QPixmap()     # the same photo decoded larger, for a close look
        # The two at half their size, a quarter and so on, made when the zoom first draws from them.
        self._halves: list[QPixmap] = []
        self._large_halves: list[QPixmap] = []
        self._face_press: Face | None = None  # zoomed in, the left button went down on this face
        self._pointer: QPointF | None = None  # where the mouse is over the canvas
        self._pan_button = None    # the button that is moving a zoomed picture
        self._pan_last = QPointF()
        self.prev_btn = self._nav_button("prev", -1)
        self.next_btn = self._nav_button("next", 1)

    def _nav_button(self, glyph: str, step: int) -> QToolButton:
        b = QToolButton(self)
        b.setToolTip("Previous" if step < 0 else "Next")
        b.setAccessibleName(b.toolTip())
        b.setIcon(theme.icon(glyph, "#ffffff", 22))
        b.setFixedSize(48, 48)
        b.setCursor(Qt.PointingHandCursor)
        b.setStyleSheet("QToolButton { background: rgba(0,0,0,0.45); border-radius: 24px; }"
                        "QToolButton:hover { background: rgba(0,0,0,0.7); }")
        b.clicked.connect(lambda: self.navigate.emit(step))
        return b

    def set_nav(self, has_prev: bool, has_next: bool):
        self.prev_btn.setVisible(has_prev)
        self.next_btn.setVisible(has_next)

    def resizeEvent(self, e):
        self.prev_btn.move(16, self.height() // 2 - 24)
        self.next_btn.move(self.width() - 64, self.height() // 2 - 24)
        self._settle()
        self.resized.emit()

    def event(self, e):
        if e.type() == QEvent.DevicePixelRatioChange:  # moved to another screen: the percentage is another one
            self._settle()
        return super().event(e)

    def fit_size(self) -> QSize:
        """The size, in pixels of the screen, that the picture is shown at when it fills the window."""
        area = self.rect().adjusted(12, 12, -12, -12)
        dpr = self.devicePixelRatioF()
        return QSize(max(16, round(area.width() * dpr)), max(16, round(area.height() * dpr)))

    def set_image(self, pm: QPixmap) -> None:
        self.image = pm
        self._scaled = QPixmap()
        self._halves = []
        self.no_zoom()
        self.update()

    def set_large(self, pm: QPixmap, half: QPixmap | None = None) -> None:
        self.large = pm
        self._large_halves = [] if half is None else [half]

    # ---- zoom and pan ---------------------------------------------------------
    def allow_zoom(self, photo_long: int = 0) -> None:
        """The picture is a photo and can be zoomed. ``photo_long``: its real long side (0: not known)."""
        self._photo_long = photo_long or max(self.image.width(), self.image.height())

    def no_zoom(self) -> None:
        """Fitted, and nothing to zoom until ``allow_zoom``: a video, or a photo that is still being decoded."""
        was = self.zoom > 1.0 or not self.large.isNull()
        self._photo_long = 0
        self.zoom = 1.0
        self._center = QPointF(0.5, 0.5)
        self.set_large(QPixmap())
        self._pan_button = None
        self._face_press = None  # a face of the photo before
        if was:  # else nothing changes: a video sends this for every frame
            if self.cursor().shape() in (Qt.OpenHandCursor, Qt.ClosedHandCursor):
                self.unsetCursor()  # not an arrow: the viewer's busy cursor shows while the next photo loads
            self.viewChanged.emit()

    @property
    def zoomable(self) -> bool:
        return bool(self._photo_long) and not self.video and not self.image.isNull()

    def _area(self) -> QRectF:
        return QRectF(self.rect()).adjusted(12, 12, -12, -12)

    def _fitted_rect(self) -> QRectF:
        area = self._area()
        iw, ih = self.image.width(), self.image.height()
        scale = min(area.width() / iw, area.height() / ih, 1e9 if self.video else 2.0)
        w, h = iw * scale, ih * scale
        return QRectF(area.center().x() - w / 2, area.center().y() - h / 2, w, h)

    def image_rect(self) -> QRectF:
        if self.image.isNull():
            return QRectF()
        r = self._fitted_rect()
        if self.zoom <= 1.0:
            return r
        area = self._area()

        def place(size, low, high, middle, center):  # larger than the view: no gap at an edge; smaller: centred
            if size <= high - low:
                return middle - size / 2
            return max(high - size, min(low, middle - center * size))

        w, h = r.width() * self.zoom, r.height() * self.zoom
        return QRectF(place(w, area.left(), area.right(), area.center().x(), self._center.x()),
                      place(h, area.top(), area.bottom(), area.center().y(), self._center.y()), w, h)

    def _full_zoom(self) -> float:
        """The zoom at which one pixel of the photo is one pixel of the screen."""
        r = self._fitted_rect()
        return self._photo_long / self.devicePixelRatioF() / max(1.0, r.width(), r.height())

    def max_zoom(self) -> float:
        return max(4.0 * self._full_zoom(), 4.0)

    def percent(self) -> int:
        return round(100 * self.zoom / self._full_zoom())

    def zoom_to(self, zoom: float, at: QPointF | None = None) -> None:
        """Zoom so that the point of the picture at ``at`` (the middle of the view if not given) stays there."""
        if not self.zoomable:
            return
        area = self._area()
        at = area.center() if at is None else at
        old = self.image_rect()
        zoom = min(zoom, self.max_zoom())
        self.zoom = 1.0 if zoom < 1.001 else zoom  # steps in and back out don't add up to exactly 1
        fitted = self._fitted_rect()
        w, h = fitted.width() * self.zoom, fitted.height() * self.zoom
        self._center = QPointF((area.center().x() - at.x()) / w + (at.x() - old.left()) / old.width(),
                               (area.center().y() - at.y()) / h + (at.y() - old.top()) / old.height())
        self._moved(old)

    def _pan(self, delta: QPointF) -> None:
        if self.zoom <= 1.0:
            return
        old = self.image_rect()
        self._center = QPointF(self._center.x() - delta.x() / old.width(), self._center.y() - delta.y() / old.height())
        self._moved(old)

    def _settle(self) -> None:
        """Keep the zoom and the middle of the view within what the window and the screen allow now."""
        if self.zoom > 1.0 and self.zoomable:
            zoom = min(self.zoom, self.max_zoom())
            self.zoom = 1.0 if zoom < 1.001 else zoom
            self._moved(None)
        else:
            self.viewChanged.emit()

    def _moved(self, old: QRectF | None) -> None:
        """The zoom or the pan changed: hold the picture inside its bounds and let everything on it follow."""
        r, middle = self.image_rect(), self._area().center()
        if self.zoom <= 1.0:
            self._center = QPointF(0.5, 0.5)
        else:
            self._center = QPointF((middle.x() - r.left()) / r.width(), (middle.y() - r.top()) / r.height())
        if old is not None and self._drag_start is not None:  # a box being drawn stays on its spot of the picture
            self._drag_start = QPointF(r.left() + (self._drag_start.x() - old.left()) / old.width() * r.width(),
                                       r.top() + (self._drag_start.y() - old.top()) / old.height() * r.height())
        self._follow()
        self.update()

    def _follow(self) -> None:
        if self.zoom <= 1.0:
            self._pan_button = None
        if not self.add_mode and self._pan_button is None and self._grab is None:
            if self._pointer is not None:
                self._point(self._pointer)
            elif self.cursor().shape() == Qt.OpenHandCursor:
                self.unsetCursor()
        elif self.add_mode and self._pan_button is None:
            self.setCursor(Qt.CrossCursor)
        self.viewChanged.emit()

    def wants_large(self) -> bool:
        """The zoom shows more pixels than the picture has, and the photo has more."""
        have = max(self.image.width(), self.image.height())
        r = self.image_rect()
        return (self.zoom > 1.0 and self.zoomable and self.large.isNull() and self._photo_long > have
                and max(r.width(), r.height()) * self.devicePixelRatioF() > have + 1)

    def wheelEvent(self, e):
        dy = e.angleDelta().y()
        if not self.zoomable or not dy:
            e.ignore()
            return
        self._pointer = e.position()
        self.zoom_to(self.zoom * ZOOM_STEP ** (dy / 120), e.position())  # a touchpad sends parts of a notch
        e.accept()

    def mouseDoubleClickEvent(self, e):
        if e.button() != Qt.LeftButton or self.add_mode or not self.zoomable:
            self.mousePressEvent(e)
            return
        if self._face_at(e.position()) is not None:
            return  # the first click has opened its menu
        self._grab = None
        self._pointer = e.position()
        if self.zoom > 1.0:
            self.zoom_to(1.0)
        elif self.image_rect().contains(e.position()):
            full = self._full_zoom()
            self.zoom_to(full if full >= 1.25 else 2.5, e.position())

    def face_rect(self, f: Face) -> QRectF:
        r = self.image_rect()
        return QRectF(r.left() + f.x * r.width(), r.top() + f.y * r.height(), f.w * r.width(), f.h * r.height())

    def reset_pointer(self) -> None:
        """No face is under the mouse any more, or tagging was switched on or off: the cursor and tooltip follow."""
        self.hover = None
        self.setToolTip("")
        if self._pan_button is not None:
            self.setCursor(Qt.ClosedHandCursor)
        elif self.add_mode:
            self.setCursor(Qt.CrossCursor)
        elif self.zoom > 1.0 and self._pointer is not None and self.image_rect().contains(self._pointer):
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.unsetCursor()  # not an arrow: the viewer's busy cursor shows here while a photo loads
        if not self.add_mode:
            self._drag_start = self._drag_now = None  # a box being drawn when tagging ends is dropped

    def _face_at(self, pos: QPointF) -> int | None:
        if not self.show_faces:
            return None
        best = None
        for i, f in enumerate(self.faces):
            fr = self.face_rect(f).adjusted(-4, -4, 4, 4)
            if fr.contains(pos) and (best is None or fr.width() < self.face_rect(self.faces[best]).width()):
                best = i
        return best

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        p.fillRect(self.rect(), QColor("#0a0a0b"))
        if self.image.isNull():
            p.setPen(QColor("#9aa0b0"))
            # clear of the arrows at both sides, on as many lines as it needs
            p.drawText(self.rect().adjusted(80, 0, -80, 0), Qt.AlignCenter | Qt.TextWordWrap,
                       _breakable(self.message or ""))
            return
        ir = self.image_rect()
        dpr = self.devicePixelRatioF()
        if self.zoom > 1.0:
            self._paint_visible(p, ir, dpr)
        else:
            size = QSize(max(1, round(ir.width() * dpr)), max(1, round(ir.height() * dpr)))
            if self._scaled.size() != size:
                self._scaled = self.image.scaled(size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
                self._scaled.setDevicePixelRatio(dpr)
            p.drawPixmap(ir.topLeft(), self._scaled)
        accent = QColor(theme.BRAND_RED)
        if self.show_faces and not self.add_mode:
            f = QFont(self.font())
            f.setPixelSize(12)
            f.setWeight(QFont.DemiBold)
            p.setFont(f)
            fm = QFontMetrics(f)
            for i, face in enumerate(self.faces):
                r = self.face_rect(face)
                hot = i == self.hover or face.id == self.highlight or (
                    self.highlight_person is not None and face.person_id == self.highlight_person)
                color = accent if hot else QColor(255, 255, 255, 210)
                p.setPen(QPen(QColor(0, 0, 0, 90), 4))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r, 6, 6)
                p.setPen(QPen(color, 2.5 if hot else 1.8))
                p.drawRoundedRect(r, 6, 6)
                text = face.person_name or ("Unnamed" if face.person_id else "Who's this?")
                tw = fm.horizontalAdvance(text) + 14
                left = r.center().x() - tw / 2
                if r.right() > 0 and r.left() < self.width():  # a face in view: its whole name is in view too
                    tw = min(tw, self.width() - 8)
                    left = max(4.0, min(r.center().x() - tw / 2, self.width() - tw - 4))
                    text = fm.elidedText(text, Qt.ElideRight, int(tw) - 14)
                tag = QRectF(left, r.bottom() + 6, tw, 22)
                p.setPen(Qt.NoPen)
                p.setBrush(accent if hot else QColor(0, 0, 0, 170))
                p.drawRoundedRect(tag, 11, 11)
                p.setPen(QColor("white"))
                p.drawText(tag, Qt.AlignCenter, text)
        if self.add_mode:
            p.fillRect(self.rect(), QColor(0, 0, 0, 60))
            p.setPen(QColor("white"))
            p.drawText(QRect(0, 14, self.width(), 24), Qt.AlignCenter, "Drag a box around the face to tag it · Esc to cancel")
            if self._drag_start and self._drag_now:
                r = QRectF(self._drag_start, self._drag_now).normalized()
                p.setPen(QPen(accent, 2, Qt.DashLine))
                p.setBrush(QColor(238, 1, 13, 45))
                p.drawRoundedRect(r, 6, 6)

    def _paint_visible(self, p: QPainter, ir: QRectF, dpr: float) -> None:
        """Zoomed in: only the part in the window, straight from the source pixels. A scaled copy of the whole
        picture would be many times the window."""
        shown = ir.width() * dpr
        pm, halves = self.image, self._halves
        if not self.large.isNull() and shown > pm.width():
            pm, halves = self.large, self._large_halves
        # Drawing takes four source pixels for each one on screen: more than twice the size shown would be grainy and
        # shimmer while panning. So it is drawn from the smallest half that still has all the pixels that are shown.
        level = 0
        while (pm.width() + 1) // 2 >= shown and pm.width() > 1:
            if level == len(halves):
                halves.append(_half(pm))
            pm, level = halves[level], level + 1
        seen = ir.intersected(QRectF(self.rect()))
        sx, sy = ir.width() / pm.width(), ir.height() / pm.height()
        # Whole source pixels, so that the picture lies exactly under the face boxes.
        left, top = math.floor((seen.left() - ir.left()) / sx), math.floor((seen.top() - ir.top()) / sy)
        right = min(pm.width(), math.ceil((seen.right() - ir.left()) / sx))
        bottom = min(pm.height(), math.ceil((seen.bottom() - ir.top()) / sy))
        p.drawPixmap(QRectF(ir.left() + left * sx, ir.top() + top * sy, (right - left) * sx, (bottom - top) * sy), pm,
                     QRectF(left, top, right - left, bottom - top))

    def _point(self, pos: QPointF) -> None:
        """The cursor, the tooltip and the marked face for the mouse at ``pos``."""
        h = self._face_at(pos)
        changed = h != self.hover
        if changed:
            self.hover = h
            self.setToolTip("Click to change who this is" if h is not None else "")
            self.update()
        if h is not None:
            shape = Qt.PointingHandCursor
        elif self.zoom > 1.0 and self.image_rect().contains(pos):
            shape = Qt.OpenHandCursor
        else:
            shape = Qt.ArrowCursor
        now = self.cursor().shape()
        if changed or shape == Qt.OpenHandCursor or now in (Qt.OpenHandCursor, Qt.ClosedHandCursor):
            self.setCursor(shape)

    def _start_pan(self, button, pos: QPointF) -> None:
        self._pan_button, self._pan_last = button, pos
        self._grab = self._face_press = None
        self.hover = None
        self.setToolTip("")
        self.setCursor(Qt.ClosedHandCursor)
        self.update()

    def _end_pan(self) -> None:
        self._pan_button = None
        if self.add_mode:
            self.setCursor(Qt.CrossCursor)
        elif self._pointer is not None:
            self._point(self._pointer)

    def mouseMoveEvent(self, e):
        pos = self._pointer = e.position()
        if self._pan_button is not None and not e.buttons() & self._pan_button:
            self._end_pan()  # let go of where the release didn't reach the canvas
        if self._pan_button is not None:
            delta, self._pan_last = pos - self._pan_last, pos
            self._pan(delta)
        if self.add_mode:
            if self._drag_start is not None:
                self._drag_now = pos
                self.update()
            return
        if self._pan_button is not None:
            return
        if self._grab is not None and e.buttons() & Qt.LeftButton:
            if (pos - self._grab).manhattanLength() >= QApplication.startDragDistance():
                if self.zoom > 1.0:
                    delta = pos - self._grab
                    self._start_pan(Qt.LeftButton, pos)
                    self._pan(delta)
                elif self._face_press is None:  # a press on a face never drags the photo out
                    self._grab = None
                    self.draggedOut.emit()
            return
        self._point(pos)

    def mousePressEvent(self, e):
        self._pointer = e.position()
        if e.button() == Qt.MiddleButton and self.zoom > 1.0 and self._pan_button is None:
            self._start_pan(Qt.MiddleButton, e.position())
        if e.button() != Qt.LeftButton:
            return
        if self.add_mode:
            self._drag_start = self._drag_now = e.position()
            return
        self._face_press = None
        h = self._face_at(e.position())
        if h is not None:
            if self.zoom > 1.0:  # one face can fill the view: a drag from it pans, the menu waits for the release
                self._face_press, self._grab = self.faces[h], e.position()
            else:
                self.faceClicked.emit(self.faces[h], e.globalPosition().toPoint())
        elif self.image_rect().contains(e.position()):
            self._grab = e.position()

    def mouseReleaseEvent(self, e):
        self._pointer = e.position()
        if e.button() == self._pan_button:
            self._end_pan()
        if e.button() != Qt.LeftButton:
            return
        self._grab = None
        face, self._face_press = self._face_press, None
        if face is not None and not self.add_mode:
            self.faceClicked.emit(face, e.globalPosition().toPoint())
        if not self.add_mode or self._drag_start is None:
            return
        r = QRectF(self._drag_start, e.position()).normalized()
        self._drag_start = self._drag_now = None
        self.update()
        ir = self.image_rect()
        r = r.intersected(ir)
        if self.zoom > 1.0:  # the picture goes on beyond the window: only what can be seen is tagged
            r = r.intersected(QRectF(self.rect()))
        if r.width() < 12 or r.height() < 12:
            return
        self.boxDrawn.emit(QRectF((r.left() - ir.left()) / ir.width(), (r.top() - ir.top()) / ir.height(),
                                  r.width() / ir.width(), r.height() / ir.height()))

    def leaveEvent(self, e):
        self._pointer = None
        self.reset_pointer()
        self.update()


def _age_line(born: str | None, photo) -> str:
    """What a person's row says about how old they are on this photo; "" when that can't be told."""
    if not born or photo is None or not photo.dated:  # the date of the file on disk says nothing about an age
        return ""
    said = dates.age_text(dates.photo_age(born, photo))
    if said is None:
        return "Before their birthday"
    if said == "newborn":
        return "Newborn"
    return f"{said[0].upper()}{said[1:]} old" if "month" in said else f"Age {said}"


class _PersonRow(QFrame):
    """What a row of the People list shows: the face, who it is, their age, a second line and what was estimated about
    them. A subclass adds what stands at the end of ``self.lay``."""

    def __init__(self, face: Face, second_line: str):
        super().__init__()
        self.face = face
        self.setObjectName("FaceRow")
        self.setCursor(Qt.PointingHandCursor)
        # Reachable with Tab but not by a click: a click must leave the arrow keys with the viewer.
        self.setFocusPolicy(Qt.TabFocus)
        self.setAttribute(Qt.WA_StyledBackground, True)
        theme.set_style(self, "#FaceRow:focus { border: 2px solid %(accent)s; }")
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(8, 6, 8, 6)
        av = QLabel()
        av.setPixmap(circle_pixmap(face_image(face.id), 40))
        self.lay.addWidget(av)
        col = QVBoxLayout()
        col.setSpacing(0)
        self.name = QLabel(face.person_name or ("Unnamed person" if face.person_id else "Unknown"))
        self.name.setTextFormat(Qt.PlainText)
        self.name.setStyleSheet("font-weight: 600;")
        self.name.setWordWrap(True)  # a long name would be cut off
        self.age = QLabel()
        self.age.setStyleSheet("font-size: 12px;")
        self.age.hide()
        sub = QLabel(second_line)
        sub.setProperty("muted", True)
        sub.setStyleSheet(f"color: {theme.C['muted']}; font-size: 12px;")
        col.addWidget(self.name)
        col.addWidget(self.age)
        col.addWidget(sub)
        tags = face.tags()
        if tags:
            t = QLabel(" · ".join(tags))
            t.setWordWrap(True)
            t.setStyleSheet(f"color: {theme.C['muted']}; font-size: 12px; font-weight: 600;")
            t.setToolTip("Estimated automatically")
            col.addWidget(t)
        self.lay.addLayout(col, 1)
        self._said = (second_line, " · ".join(tags))
        self._name_for_readers("")

    def _name_for_readers(self, age: str) -> None:
        self.setAccessibleName(", ".join(x for x in (self.name.text(), age, *self._said) if x))

    def set_age(self, age: str) -> None:
        """Say how old they are here ("": nothing to say)."""
        self.age.setText(age)
        self.age.setVisible(bool(age))
        self._name_for_readers(age)


class FaceRow(_PersonRow):
    clicked = Signal(object, QPoint)

    def __init__(self, face: Face):
        super().__init__(face, "Confirmed by you" if face.assigned_by == "user" and face.person_id
                         else "Grouped automatically" if face.person_id else "Click to say who this is")
        more = QLabel()
        more.setPixmap(theme.icon_pixmap("more", theme.C["muted"], 16))
        self.lay.addWidget(more)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit(self.face, e.globalPosition().toPoint())

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space) and not e.modifiers():
            self.clicked.emit(self.face, self.mapToGlobal(self.rect().center()))  # same as a click
            return
        super().keyPressEvent(e)


class _PosterJob(QRunnable):
    """Reads one frame of a video with OpenCV on a pool thread: the picture of a video that Qt can't play, or a
    frame to jump to when it can't."""

    def __init__(self, gen: int, path: str, ms: int, sig: _LoadSignals):
        super().__init__()
        self.gen, self.path, self.ms, self.sig = gen, path, ms, sig

    def run(self):
        try:
            pil = video.frame_at(self.path, self.ms, 1600)
            if pil is None:
                self.sig.done.emit(self.gen, None, None, "no picture")
                return
            w, h = pil.size
            img = QImage(pil.tobytes(), w, h, 3 * w, QImage.Format_RGB888).copy()
            self.sig.done.emit(self.gen, pil, img, "")
        except Exception as e:  # noqa: BLE001 - a picture that can't be read is a missing picture
            try:
                self.sig.done.emit(self.gen, None, None, str(e))
            except RuntimeError:  # the viewer was destroyed meanwhile
                pass


ZW = "\u200b"  # a place where a line may break, drawn as nothing


def _breakable(text: str) -> str:
    """A path with places to break it: it has no spaces, and ran past the edge of what shows it. A name can hold a ZW
    of its own (rare): that one is doubled, so ``_unbroken`` can tell it from a place to break."""
    text = text.replace(ZW, ZW * 2)
    text = re.sub(r"([\\/_.])", "\\1" + ZW, text)
    return re.sub("([^ \\\\/_.\\-\u200b]{20})(?=[^ ])", "\\1" + ZW, text)


def _unbroken(text: str) -> str:
    return re.sub(ZW + "+", lambda m: ZW * (len(m[0]) // 2), text)


class _DetailsLabel(QLabel):
    """The facts about the photo. Its path can break anywhere it needs to; ``text()`` and what is copied have none
    of the marks that allow it. A date that doesn't fit on one line is written short; the tooltip and screen
    readers then have it in full."""

    _facts = None  # (the date, the date written short, everything after it)

    def text(self) -> str:
        return _unbroken(super().text())

    def set_facts(self, full: str, short: str, rest: str) -> None:
        self._facts = full, short, rest
        self._write()

    def clear(self) -> None:
        self._facts = None
        self.setText("")
        self.setToolTip("")
        self.setAccessibleName("")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._facts and e.size().width() != e.oldSize().width():
            self._write()

    def _write(self) -> None:
        full, short, rest = self._facts
        self.ensurePolished()  # the font of the theme
        line = QTextDocument()
        line.setDefaultFont(self.font())
        line.setDocumentMargin(0)
        line.setHtml(f"<b>{full}</b>")
        cut = line.idealWidth() > self.contentsRect().width()
        self.setText(f"<b>{short if cut else full}</b>{rest}")
        self.setToolTip(full if cut else "")
        said = QTextDocumentFragment.fromHtml(f"<b>{full}</b>{rest}").toPlainText() if cut else ""
        self.setAccessibleName(_unbroken(said))

    def _select_all(self) -> None:
        shown = QTextDocumentFragment.fromHtml(super().text()).toPlainText()
        self.setSelection(0, len(shown))

    def _copy(self) -> None:
        picked = _unbroken(self.selectedText()).replace("\u2028", "\n").replace("\u2029", "\n")
        QApplication.clipboard().setText(picked.replace("\xa0", " "))

    def keyPressEvent(self, e):
        if e.matches(QKeySequence.Copy):
            self._copy()
            return
        if e.matches(QKeySequence.SelectAll):
            self._select_all()
            return
        super().keyPressEvent(e)

    def contextMenuEvent(self, e):
        menu = QMenu(self)
        menu.addAction("Copy", self._copy).setEnabled(self.hasSelectedText())
        menu.addAction("Select all", self._select_all)
        show_menu(menu, e.globalPos())


class SeekBar(QWidget):
    """Where a video is: click or drag to go to a time. The stretches where the chosen person is on screen are marked."""

    seeked = Signal(int)   # a time, in ms

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFocusPolicy(Qt.TabFocus)  # a click must leave the arrow keys with the viewer
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAccessibleName("Position in the video")
        self.duration = 0
        self.position = 0
        self.marks: list[tuple[int, int]] = []
        self._drag = False

    def set_state(self, duration: int | None = None, position: int | None = None) -> None:
        if duration is not None:
            self.duration = max(0, duration)
        if position is not None:
            self.position = max(0, position)
        self.update()

    def set_marks(self, marks: list[tuple[int, int]]) -> None:
        self.marks = list(marks)
        self.update()

    def _groove(self) -> QRectF:
        return QRectF(8, self.height() / 2 - 2, max(1, self.width() - 16), 4)

    def time_at(self, x: float) -> int:
        g = self._groove()
        return round(max(0.0, min(1.0, (x - g.left()) / g.width())) * self.duration)

    def _x(self, ms: float) -> float:
        g = self._groove()
        return g.left() + g.width() * (min(ms, self.duration) / self.duration if self.duration else 0.0)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing)
        g = self._groove()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 64))
        p.drawRoundedRect(g, 2, 2)
        if self.duration:
            p.setBrush(QColor(255, 255, 255, 217))
            p.drawRoundedRect(QRectF(g.left(), g.top(), max(0.0, self._x(self.position) - g.left()), g.height()), 2, 2)
            p.setBrush(QColor(theme.BRAND_RED))
            for a, b in self.marks:  # a little taller than the groove, and over the played part: always seen
                x1, x2 = self._x(a), self._x(b)
                p.drawRoundedRect(QRectF(x1, g.top() - 2, max(3.0, x2 - x1), g.height() + 4), 2, 2)
            p.setBrush(QColor("white"))
            hot = self._drag or self.underMouse()
            r = 7 if hot else 5
            p.drawEllipse(QPointF(self._x(self.position), g.center().y()), r, r)
        if self.hasFocus():
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(theme.BRAND_RED), 2))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 8, 8)

    def _go(self, e) -> None:
        if self.duration:
            ms = self.time_at(e.position().x())
            self.position = ms
            self.update()
            self.seeked.emit(ms)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.duration:
            self._drag = True
            self._go(e)

    def mouseMoveEvent(self, e):
        if self._drag:
            self._go(e)
        elif self.duration:
            self.setToolTip(video.clock(self.time_at(e.position().x())))

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._drag:
            self._drag = False
            self.update()

    def leaveEvent(self, e):
        self.update()

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.update()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.update()


class AppearanceRow(_PersonRow):
    """A person in a video, and from when to when they are on screen. A click (or Enter) goes to that moment; the
    "more" button, a right-click and the menu key open the corrections a photo's face row opens on a click."""

    jumped = Signal(object)            # Face
    menu_wanted = Signal(object, QPoint)

    def __init__(self, face: Face):
        self._key_menu = False
        when = f"{video.clock(face.from_ms)} – {video.clock(face.to_ms)}"
        super().__init__(face, when)
        self.more = QToolButton()
        self.more.setIcon(theme.icon("more", theme.C["muted"], 16))
        self.more.setFixedSize(30, 30)
        self.more.setFocusPolicy(Qt.NoFocus)
        self.more.setCursor(Qt.PointingHandCursor)
        self.more.setToolTip("Correct who this is (or right-click, or the menu key)")
        self.more.setAccessibleName("Correct who this is")
        self.more.clicked.connect(lambda: self.menu_wanted.emit(self.face, self.more.mapToGlobal(
            self.more.rect().bottomLeft())))
        self.lay.addWidget(self.more)
        self.setToolTip("Go to where they appear (Enter)")
        self.setAccessibleName(f"{self.name.text()}, {when}")

    def set_age(self, age: str) -> None:
        super().set_age(age)
        when = f"{video.clock(self.face.from_ms)} – {video.clock(self.face.to_ms)}"
        self.setAccessibleName(", ".join(x for x in (self.name.text(), age, when) if x))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.jumped.emit(self.face)

    def contextMenuEvent(self, e):
        if e.reason() == QContextMenuEvent.Reason.Keyboard and self._key_menu:
            self._key_menu = False  # the key press already opened it
            return
        pos = e.globalPos() if e.reason() != QContextMenuEvent.Reason.Keyboard else self.mapToGlobal(self.rect().center())
        self.menu_wanted.emit(self.face, pos)

    def keyPressEvent(self, e):
        k = e.key()
        if k in (Qt.Key_Return, Qt.Key_Enter) and not e.modifiers():
            self.jumped.emit(self.face)
        elif k == Qt.Key_Menu or (k == Qt.Key_F10 and e.modifiers() & Qt.ShiftModifier):
            self._key_menu = True
            QTimer.singleShot(300, lambda: setattr(self, "_key_menu", False))
            self.menu_wanted.emit(self.face, self.mapToGlobal(self.rect().center()))
        else:
            e.ignore()  # Space and the arrow keys are the viewer's


class ViewerPage(QWidget):
    closed = Signal()

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.setObjectName("Viewer")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.ids: list[int] = []
        self.index = 0
        self.pil = None
        self.changed = False
        # Each _load bumps this; a decode that finishes after the user moved on is thrown away.
        self._gen = 0
        self._loading = False
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        self._sig = _LoadSignals(self)
        self._sig.done.connect(self._loaded)
        self._big_pool = QThreadPool(self)  # its own: a large decode must not hold up the next photo
        self._big_pool.setMaxThreadCount(1)
        self._big_sig = _LoadSignals(self)
        self._big_sig.done.connect(self._big_loaded)
        self._big_busy = False
        self._big_failed = 0   # the generation whose large decode was of no use: not tried again
        self._big_timer = QTimer(self, singleShot=True, interval=BIG_IDLE_MS)
        self._big_timer.timeout.connect(self._drop_large)
        self._embed_pool = QThreadPool(self)
        self._embed_pool.setMaxThreadCount(1)  # one embed at a time (the engine is not thread-safe)
        self._embed_sig = _EmbedSignals(self)
        self._embed_sig.done.connect(self._face_embedded)
        self._embeds = 0       # drawn boxes still being embedded (busy cursor while > 0)
        self._engine_timer = QTimer(self)  # the face models are let go of when no box was drawn for a while
        self._engine_timer.setSingleShot(True)
        self._engine_timer.setInterval(ENGINE_IDLE_MS)
        self._engine_timer.timeout.connect(self._engine_idle)
        self._embed_ctx: dict[int, _Shot] = {}
        # Drawn faces read and waiting for their "Who is this?": one dialog at a time, each face its own step.
        self._tag_queue: list[tuple] = []
        self._tagging = False
        self._tag_timer = QTimer(self)
        self._tag_timer.setSingleShot(True)
        self._tag_timer.setInterval(200)
        self._tag_timer.timeout.connect(self._next_tag)
        self._faces: list[Face] = []
        self._ai_mode = "off"
        self._hl_person: int | None = None  # whose face to mark in every photo (a person's timeline)
        self._hl_merged: list[int] = []      # who was marked before being merged into someone here (undo)
        # A video: what plays it (made on the first video, by a factory the tests replace) and where it is.
        self.player_factory = player_module.create_player
        self._player = None
        self._player_problem = ""      # why videos can't be played here (no Qt Multimedia), once that was found out
        self._video = None             # the video shown now (its Photo), or None for a photo
        self._playing = False
        self._frame_ms: int | None = None   # the time of the frame on the canvas, when that is known
        self._duration = 0
        self._shown_by_player = False   # the player's own picture is up: a poster that comes late must not replace it
        self._poster_ms = 0
        self._poster_no = 0             # the newest request for such a picture: the answer to an older one is dropped
        self._unplayable = False
        self._pending_seek: int | None = None
        self._seek_timer = QTimer(self, singleShot=True, interval=30)  # a drag asks for a new frame at most this often
        self._seek_timer.timeout.connect(self._do_seek)
        self._poster_sig = _LoadSignals(self)
        self._poster_sig.done.connect(self._poster_loaded)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(0)

        bar = QWidget()
        bar.setObjectName("ViewerBar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(10, 8, 10, 8)
        self.back_btn = self._tool("back", "Back (Esc)", self.close_viewer)
        bl.addWidget(self.back_btn)
        self.title = QLabel()
        self.title.setStyleSheet("font-size: 14px; font-weight: 600; padding-left: 6px;")
        bl.addWidget(self.title)
        self.position = QLabel()
        self.position.setStyleSheet("color: #9aa0b0; padding-left: 8px;")
        bl.addWidget(self.position)
        self.zoom_label = QLabel()  # empty while the photo is fitted
        self.zoom_label.setStyleSheet("color: #9aa0b0; padding-left: 8px;")
        self.zoom_label.setToolTip("Zoom (+ and − change it, 0 fits the photo)")
        self.zoom_label.setAccessibleName("Zoom")
        bl.addWidget(self.zoom_label)
        bl.addStretch(1)
        self.faces_btn = self._tool("face", "Show faces (F)", self._toggle_faces, checkable=True)
        self.faces_btn.setChecked(True)
        self.add_btn = self._tool("add_person", "Tag a face that wasn't found (drag a box)", self._toggle_add,
                                  checkable=True)
        self.add_btn.setAccessibleName("Tag face")
        self.info_btn = self._tool("info", "Info (I)", self._toggle_info, checkable=True)
        self.info_btn.setChecked(True)
        self.fav_btn = self._tool("heart", "Favourite (H)", self._toggle_favorite, checkable=True)
        self.album_btn = self._tool("album", "Add to album…", self._add_to_album)
        bl.addWidget(self.faces_btn)
        bl.addWidget(self.add_btn)
        bl.addWidget(self.fav_btn)
        bl.addWidget(self.album_btn)
        bl.addWidget(self._tool("open_folder", "Show in folder", self._show_in_folder))
        bl.addWidget(self._tool("photos", "Open with default app", self._open_default))
        bl.addWidget(self.info_btn)
        left.addWidget(bar)

        self.canvas = ImageCanvas()
        self.canvas.faceClicked.connect(self._face_menu)
        self.canvas.boxDrawn.connect(self._add_face)
        self.canvas.draggedOut.connect(self._drag_out)
        self.canvas.navigate.connect(self.step)
        self.canvas.resized.connect(self._canvas_resized)
        self.canvas.viewChanged.connect(self._view_changed)
        self.canvas.setContextMenuPolicy(Qt.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(lambda at: self._photo_menu(self.canvas.mapToGlobal(at)))
        left.addWidget(self.canvas, 1)
        self._build_video_bar(left)
        root.addLayout(left, 1)

        self.info = QFrame()
        self.info.setObjectName("InfoPanel")
        self.info.setFixedWidth(320)
        il = QVBoxLayout(self.info)
        il.setContentsMargins(20, 20, 16, 16)
        il.setSpacing(6)
        h = QLabel("Info")
        h.setObjectName("H2")
        il.addWidget(h)
        self.details = _DetailsLabel()
        self.details.setWordWrap(True)
        self.details.setTextFormat(Qt.RichText)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
        self.details.linkActivated.connect(self._open_place)
        self.details.setStyleSheet("line-height: 150%;")
        self.details.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        dl = QHBoxLayout()
        dl.setSpacing(2)
        dl.addWidget(self.details, 1)
        self.date_btn = QToolButton()  # beside the date, the first line of the details
        theme.set_icon(self.date_btn, "edit", "muted", 16)
        self.date_btn.setFixedSize(30, 30)
        self.date_btn.setFocusPolicy(Qt.TabFocus)  # a click leaves the arrow keys with the viewer
        self.date_btn.setCursor(Qt.PointingHandCursor)
        self.date_btn.setToolTip("Change date…")
        self.date_btn.setAccessibleName("Change date")
        self.date_btn.clicked.connect(self._change_date)
        dl.addWidget(self.date_btn, 0, Qt.AlignTop)
        il.addLayout(dl)
        il.addSpacing(10)

        # AI tags and Look for answers (hidden while AI is off and the photo has none)
        self.ai_section = QWidget()
        al = QVBoxLayout(self.ai_section)
        al.setContentsMargins(0, 0, 0, 10)
        al.setSpacing(4)
        ah = QLabel("AI")
        ah.setObjectName("H2")
        al.addWidget(ah)
        self.ai_tags = QLabel()
        self.ai_tags.setWordWrap(True)
        self.ai_tags.setTextFormat(Qt.RichText)
        self.ai_tags.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.ai_tags.setFocusPolicy(Qt.NoFocus)  # the arrow keys keep browsing photos
        self.ai_tags.linkActivated.connect(self._search_tag)
        al.addWidget(self.ai_tags)
        self.ai_answers = QLabel()
        self.ai_answers.setWordWrap(True)
        self.ai_answers.setTextFormat(Qt.RichText)
        al.addWidget(self.ai_answers)
        arow = QHBoxLayout()
        arow.setSpacing(4)
        self.ai_tag_btn = button("Tag with AI", "tag", flat=True)
        self.ai_tag_btn.setFocusPolicy(Qt.NoFocus)
        self.ai_tag_btn.clicked.connect(lambda: self._ai("tag"))
        self.ai_look_btn = button("Look for…", "search", flat=True)
        self.ai_look_btn.setFocusPolicy(Qt.NoFocus)
        self.ai_look_btn.clicked.connect(lambda: self._ai("look"))
        arow.addWidget(self.ai_tag_btn)
        arow.addWidget(self.ai_look_btn)
        arow.addStretch(1)
        al.addLayout(arow)
        il.addWidget(self.ai_section)
        ph = QLabel("People")
        ph.setObjectName("H2")
        il.addWidget(ph)
        self.people_hint = QLabel()
        self.people_hint.setWordWrap(True)
        theme.set_style(self.people_hint, "color: %(muted)s; font-size: 12px;")
        il.addWidget(self.people_hint)
        scroll = QScrollArea()
        scroll.setFocusPolicy(Qt.NoFocus)  # clicking a face row must not take the arrow keys from the viewer
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: transparent;")
        self.rows_host = QWidget()
        self.rows = QVBoxLayout(self.rows_host)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(2)
        self.rows.addStretch(1)
        scroll.setWidget(self.rows_host)
        il.addWidget(scroll, 1)
        root.addWidget(self.info)

    def _tool(self, glyph, tip, slot, checkable=False) -> QToolButton:
        b = QToolButton()
        b.setIcon(theme.icon(glyph, "#f2f3f7", 18))
        b.setToolTip(tip)
        b.setAccessibleName(tip.split(" (")[0])  # without the shortcut
        b.setCheckable(checkable)
        b.setFixedSize(38, 38)
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(slot)
        return b

    def _build_video_bar(self, left: QVBoxLayout) -> None:
        """Under the canvas: play and pause, the position, the time, the sound. Shown for a video only. A video that
        can't be played gets a notice with a button in its place."""
        bar = QFrame()
        bar.setObjectName("VideoBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        h = QHBoxLayout(bar)
        h.setContentsMargins(14, 6, 14, 10)
        h.setSpacing(8)
        self.play_btn = self._tool("play", "Play (Space)", self._toggle_play)
        self.play_btn.setObjectName("PlayButton")  # the one accent-coloured action of the bar
        self.play_btn.setIcon(theme.icon("play", "#ffffff", 18))
        h.addWidget(self.play_btn)
        self.seek = SeekBar()
        self.seek.seeked.connect(self._seek_request)
        h.addWidget(self.seek, 1)
        self.clock_label = QLabel("0:00 / 0:00")
        self.clock_label.setMinimumWidth(96)
        self.clock_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        h.addWidget(self.clock_label)
        self.mute_btn = self._tool("volume", "Mute (M)", self._toggle_mute)
        h.addWidget(self.mute_btn)
        self.volume = QSlider(Qt.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(100)
        self.volume.setFixedWidth(90)
        self.volume.setFocusPolicy(Qt.TabFocus)
        self.volume.setToolTip("Volume")
        self.volume.setAccessibleName("Volume")
        self.volume.valueChanged.connect(self._volume_changed)
        h.addWidget(self.volume)
        bar.hide()
        self.controls = bar
        left.addWidget(bar)

        note = QFrame()
        note.setObjectName("VideoBar")
        note.setAttribute(Qt.WA_StyledBackground, True)
        nl = QHBoxLayout(note)
        nl.setContentsMargins(18, 10, 18, 14)
        nl.setSpacing(12)
        self.notice_text = QLabel()
        self.notice_text.setWordWrap(True)
        nl.addWidget(self.notice_text, 1)
        self.notice_btn = button("Open with default app", "photos", primary=True)
        self.notice_btn.setFocusPolicy(Qt.TabFocus)  # a click must leave the arrow keys with the viewer
        self.notice_btn.clicked.connect(self._open_default)
        nl.addWidget(self.notice_btn)
        note.hide()
        self.notice = note
        left.addWidget(note)

    # ---- navigation -----------------------------------------------------------
    def open(self, photo_ids: list[int], index: int, highlight_face: int | None = None,
             highlight_person: int | None = None):
        self.ids = list(photo_ids)
        self.index = max(0, min(index, len(self.ids) - 1))
        self.changed = False
        self._hl_person = highlight_person
        self._hl_merged.clear()
        self.canvas.highlight = highlight_face
        self.add_btn.setChecked(False)
        self.canvas.add_mode = False
        self.canvas.reset_pointer()
        self._ai_mode = ai_settings.load()["mode"]  # read once here, not on every photo step
        self._load()
        self.setFocus()

    def _drag_out(self):
        ph = self._photo() if self.ids else None
        if ph is not None and not self._loading:  # what is on screen is this photo, not the one before
            drag_files(self.canvas, [ph.path], self.canvas.image)

    def _photo(self):
        if not self.ids:
            return None
        return self.ctx.db.photo(self.ids[self.index])

    def _show_in_folder(self):
        ph = self._photo()
        if ph is not None:  # the photo may be gone from the library
            show_in_explorer(ph.path)

    def _open_default(self):
        ph = self._photo()
        if ph is not None:
            open_default(ph.path)

    def step(self, delta: int):
        n = self.index + delta
        if 0 <= n < len(self.ids):
            self.index = n
            self.canvas.highlight = None
            self._load()

    def _load(self):
        ph = self._photo()
        self.canvas.set_nav(self.index > 0, self.index < len(self.ids) - 1)
        self._gen += 1
        self._embed_ctx.clear()
        self.pil = None
        self.canvas.no_zoom()  # another item starts fitted
        self._leave_video()  # playback of the item before ends, and its file is let go of
        if ph is None:
            self._loading = False
            self.unsetCursor()
            self.canvas.message = "This photo is no longer in your library."
            self.canvas.faces = []
            self.canvas.reset_pointer()
            self._faces = []
            self.canvas.set_image(QPixmap())
            # nothing of the previous photo may stay in the info panel
            self.title.setText("")
            self.position.setText("")
            self.details.clear()
            self.date_btn.setVisible(False)
            self._clear_rows()
            self.people_hint.setText("")
            self._show_favorite(False, enabled=False)
            self.refresh_ai()
            return
        self._show_favorite(ph.favorite)
        self.title.setText(os.path.basename(ph.path))
        self.position.setText(f"{self.index + 1:,} of {len(self.ids):,}" if len(self.ids) > 1 else "")
        if ph.is_video:
            self._load_video(ph)
            return
        # The previous photo stays up (without its face boxes) until this one is decoded.
        self._loading = True
        self.canvas.message = ""
        self.setCursor(Qt.BusyCursor)
        # Decodes still queued are for photos the user already stepped past: drop them, or holding an arrow
        # key leaves a backlog of full-size decodes before the photo they stopped on.
        self._pool.clear()
        self._pool.start(_LoadJob(self._gen, ph.path, self._sig))
        self._load_faces()
        self._set_details(ph)
        self.refresh_ai()

    def _loaded(self, gen: int, pil, img, err: str):
        if gen != self._gen:
            return  # the user already moved on to another photo
        self._loading = False
        self.unsetCursor()
        self.pil = pil
        if img is None:
            ph = self._photo()
            why = ("The file is missing. It may have been moved or deleted, or its drive is not connected."
                   if err.startswith("[Errno 2]") else
                   "The file could not be read. It may be damaged, or Windows won't let it be opened.")
            self.canvas.message = "\n".join(x for x in ("Can't open this photo", why,
                                                        unparked(ph.path) if ph is not None else "") if x)
            self.canvas.set_image(QPixmap())
        else:
            self.canvas.message = ""
            self.canvas.set_image(QPixmap.fromImage(img))
            ph = self._photo()
            if ph is not None and not ph.is_video:
                self.canvas.allow_zoom(max(ph.width or 0, ph.height or 0))
        self.canvas.faces = self._faces
        self.canvas.update()
        self._show_rows()

    # ---- zoom -----------------------------------------------------------------
    def _view_changed(self) -> None:
        c = self.canvas
        self.zoom_label.setText(f"{c.percent()}%" if c.zoom > 1.0 and c.zoomable else "")
        if c.zoom > 1.0:
            self._big_timer.stop()
            self._load_large()
        elif c.large.isNull():
            self._big_timer.stop()
        elif not self._big_timer.isActive():
            self._big_timer.start()

    def _load_large(self) -> None:
        """Decode the photo larger when the zoom asks for it: one such decode at a time."""
        if self._big_busy or self._big_failed == self._gen or not self.canvas.wants_large():
            return
        ph = self._photo()
        if ph is None:
            return
        side = _big_side(max(ph.width, ph.height), self.canvas.image.size())
        if side <= max(self.canvas.image.width(), self.canvas.image.height()):
            return
        self._big_busy = True
        self._big_pool.start(_BigJob(self._gen, ph.path, side, self._big_sig))

    def _big_loaded(self, gen: int, half, img, err: str) -> None:
        self._big_busy = False
        if gen != self._gen:
            self._load_large()  # the photo on screen may be waiting for its turn
            return
        c = self.canvas
        if not c.zoomable:
            return
        if img is not None:
            have = c.image.size()
            off = img.width() * have.height() / (img.height() * have.width()) - 1
            if abs(off) * min(have.width(), have.height()) > 1.5:  # more than rounding: the file is another picture
                img = None
        if img is None:
            self._big_failed = gen
            return
        c.set_large(QPixmap.fromImage(img), None if half is None else QPixmap.fromImage(half))
        c.update()
        self._view_changed()  # fitted again meanwhile: it is let go of after a while

    def _drop_large(self) -> None:
        self.canvas.set_large(QPixmap())

    # ---- videos ---------------------------------------------------------------
    def _get_player(self):
        """The player, made when the first video is opened (None when this install can't play videos)."""
        if self._player is None and not self._player_problem:
            try:
                p = self.player_factory()
            except player_module.PlayerUnavailable as e:
                self._player_problem = str(e)
                return None
            except Exception as e:  # noqa: BLE001 - whatever is wrong with Qt Multimedia, photos still work
                self._player_problem = f"Video playback could not start ({type(e).__name__}: {e})."
                return None
            p.frame.connect(self._player_frame)
            p.position_changed.connect(self._player_position)
            p.duration_changed.connect(self._player_duration)
            p.state_changed.connect(self._player_state)
            p.failed.connect(self._player_failed)
            s = config.settings()
            volume = _int(s.value("video_volume", 100), 100)
            self.volume.blockSignals(True)
            self.volume.setValue(max(0, min(100, volume)))
            self.volume.blockSignals(False)
            p.set_volume(self.volume.value() / 100)
            p.set_muted(str(s.value("video_muted", "0")).lower() in ("1", "true"))
            self._player = p
            self._show_mute()
        return self._player

    def _load_video(self, ph) -> None:
        """Show a video: its picture first (the thumbnail), the control bar, and the people in it. It never plays by
        itself. Opened at a face, it waits at the frame that face was found in."""
        self._video = ph
        c = self.canvas
        c.video = True
        c.highlight_person = self._hl_person
        c.message = ""
        c.faces = []
        c.add_mode = False
        c.reset_pointer()
        c.set_image(QPixmap())
        self.add_btn.setChecked(False)
        self.add_btn.setEnabled(False)
        self.add_btn.setToolTip("Tagging a face by hand isn't available for videos")
        self._frame_ms = None
        self._shown_by_player = False
        self._duration = ph.duration_ms or 0
        self._set_clock(0)
        self.seek.set_state(self._duration, 0)
        face = self.ctx.db.face(c.highlight) if c.highlight else None
        start = face.frame_ms if face is not None and face.photo_id == ph.id else None
        self._poster_ms = start or 0  # not the time of a jump in the video before
        self._load_faces()
        self._set_details(ph)
        self.refresh_ai()
        thumb = QPixmap(config.thumb_file(ph.id))
        self._pool.clear()  # decodes still queued are for items the user already stepped past
        self._loading = thumb.isNull()
        if not thumb.isNull():
            c.set_image(thumb)
        if self._loading:
            self.setCursor(Qt.BusyCursor)
        else:
            self.unsetCursor()  # a photo stepped past while it was loading had set it
        if not os.path.exists(ph.path):
            if self._loading:  # no picture is on its way either
                self._loading = False
                self.unsetCursor()
                c.message = "No picture could be read from this video."
                c.update()
            self._cannot_play("This video's file isn't there any more. Is the drive it was on connected?")
            return
        player = self._get_player()
        if player is None:
            self._cannot_play(self._player_problem)
            self._start_poster(ph, start or 0)
            return
        self.controls.show()
        self.notice.hide()
        self._show_play_state()
        player.set_target_size(*self._fit())
        player.load(ph.path, self._gen, start + JUMP_LEAD_MS if start is not None else 0)

    def _fit(self) -> tuple[int, int]:
        s = self.canvas.fit_size()
        return s.width(), s.height()

    def _canvas_resized(self) -> None:
        if self._video is not None and self._player is not None:
            self._player.set_target_size(*self._fit())

    def _leave_video(self) -> None:
        """Playback ends and the file is let go of (Windows would not move or rename a file that is still open)."""
        if self._player is not None:
            self._player.release()
        self._poster_no += 1
        self._seek_timer.stop()
        self._pending_seek = None
        self._video = None
        self._playing = False
        self._frame_ms = None
        self._unplayable = False
        self._duration = 0
        c = self.canvas
        c.video = False
        c.highlight_person = None
        self.controls.hide()
        self.notice.hide()
        self.seek.set_marks([])
        self.add_btn.setEnabled(True)
        self.add_btn.setToolTip("Tag a face that wasn't found (drag a box)")

    def release_video(self) -> None:
        """Let go of the video file now (a copy or move of files is about to start)."""
        if self._video is None:
            return
        self._gen += 1
        self._leave_video()

    def shutdown(self) -> None:
        """The app is closing."""
        self._leave_video()
        if self._player is not None:
            self._player.close()
            self._player = None

    def hideEvent(self, e):
        if e.spontaneous():  # the window was minimized: it goes on from here when it is back
            self.pause_video()
        else:
            self._leave_video()
        super().hideEvent(e)

    def pause_video(self) -> None:
        if self._video is not None and self._player is not None and self._playing:
            self._player.pause()

    def _cannot_play(self, why: str) -> None:
        """This video can't be played here: say why, offer the default app, and keep whatever picture there is."""
        self._unplayable = True
        self._shown_by_player = self._playing = False  # frames read with OpenCV are shown from now on
        self.controls.hide()
        self.notice_text.setText(f"RulZ can't play this video here. {why}".strip()
                                 + " You can open it with the app Windows uses for videos instead.")
        self.notice.show()

    def _start_poster(self, ph, ms: int) -> None:
        """A frame read with OpenCV: the picture when Qt can't play the video, and a jump's frame then."""
        self._poster_ms = ms
        self._pool.clear()
        self._poster_no += 1
        self._pool.start(_PosterJob(self._poster_no, ph.path, ms, self._poster_sig))

    def _poster_loaded(self, no: int, pil, img, err: str) -> None:
        if no != self._poster_no or self._video is None or self._shown_by_player:
            return
        self._loading = False
        self.unsetCursor()
        if img is None:
            if self.canvas.image.isNull():
                self.canvas.message = "No picture could be read from this video."
                self.canvas.update()
            return
        self.canvas.set_image(QPixmap.fromImage(img))
        self._frame_ms = self._poster_ms
        self._update_boxes()

    def _player_frame(self, gen: int, img, ms: int) -> None:
        if gen != self._gen or self._video is None or self._unplayable:  # (a late frame of a player that failed)
            return
        self._shown_by_player = True
        self._frame_ms = ms
        if self._loading:
            self._loading = False
            self.unsetCursor()
        self.canvas.set_image(QPixmap.fromImage(img))
        self._update_boxes()

    def _player_position(self, gen: int, ms: int) -> None:
        if gen != self._gen or self._video is None:
            return
        if self._pending_seek is None and not self.seek._drag:
            self.seek.set_state(position=ms)
        self._set_clock(ms)

    def _player_duration(self, gen: int, ms: int) -> None:
        if gen != self._gen or self._video is None or ms <= 0:
            return
        self._duration = ms
        self.seek.set_state(duration=ms)
        self._set_clock(self.seek.position)

    def _player_state(self, gen: int, state: str) -> None:
        if gen != self._gen or self._video is None:
            return
        self._playing = state == "playing"
        if state == "ended":
            self.seek.set_state(position=self._duration)
            self._set_clock(self._duration)
        self._show_play_state()
        self._update_boxes()

    def _player_failed(self, gen: int, why: str) -> None:
        if gen != self._gen or self._video is None or self._unplayable:  # the first reason stands
            return
        ph, shown = self._video, self._shown_by_player
        self._cannot_play(f"({why})" if why else "")
        # A thumbnail is not the frame of the face the video was opened at; a frame the player got to show stays.
        if self.canvas.image.isNull() or (self._poster_ms and not shown):
            self._start_poster(ph, self._poster_ms)

    def _show_play_state(self) -> None:
        playing = self._playing
        self.play_btn.setIcon(theme.icon("pause" if playing else "play", "#ffffff", 18))
        self.play_btn.setToolTip("Pause (Space)" if playing else "Play (Space)")
        self.play_btn.setAccessibleName("Pause" if playing else "Play")

    def _set_clock(self, ms: int) -> None:
        total = self._duration
        self.clock_label.setText(f"{video.clock(ms)} / {video.clock(total) if total else '–:––'}")

    def _toggle_play(self) -> None:
        p = self._player
        if self._video is None or p is None or self._unplayable:
            return
        if self._playing:
            p.pause()
        else:
            p.play()  # at the end of the video this starts it over

    def _seek_request(self, ms: int) -> None:
        """The slider or a key asks for a time: the first is done at once, the ones during a drag at most every 30 ms
        (the last always)."""
        if self._video is None:
            return
        self.seek.set_state(position=ms)
        self._set_clock(ms)
        self._pending_seek = ms
        if not self._seek_timer.isActive():
            self._do_seek()
            self._seek_timer.start()

    def _do_seek(self) -> None:
        ms, self._pending_seek = self._pending_seek, None
        if ms is None or self._video is None:
            return
        if self._player is not None and not self._unplayable:
            self._player.seek(ms)
        else:  # no player: a frame read with OpenCV
            self._start_poster(self._video, ms)

    def _skip(self, delta: int) -> None:
        if self._video is None or self._unplayable or self._player is None:
            return
        at = self._pending_seek if self._pending_seek is not None else self._player.position()
        self._seek_request(max(0, min(max(0, self._duration - 1), at + delta)))

    def _jump(self, face: Face) -> None:
        """A person's row was clicked: go to the frame their box is on and stay there, paused, with the box shown."""
        if self._video is None or face.frame_ms is None:
            return
        self.canvas.highlight = face.id
        self._poster_ms = face.frame_ms
        if self._player is not None and not self._unplayable:
            self._player.pause()
            self._seek_timer.stop()
            self._pending_seek = face.frame_ms + JUMP_LEAD_MS
            self.seek.set_state(position=face.frame_ms)
            self._set_clock(face.frame_ms)
            self._do_seek()
        else:
            self._start_poster(self._video, face.frame_ms)
        self._update_boxes()

    def _update_boxes(self) -> None:
        """A video shows face boxes only while it is paused on the frame they were found in."""
        if self._video is None:
            return
        shown = [] if self._playing or self._frame_ms is None else [
            f for f in self._faces if f.frame_ms is not None and abs(f.frame_ms - self._frame_ms) <= FRAME_TOLERANCE_MS]
        self.canvas.faces = shown
        if self.canvas.hover is not None:  # this runs for every frame
            self.canvas.reset_pointer()
        self.canvas.update()

    def _marks(self) -> list[tuple[int, int]]:
        """Where the person the viewer was opened for is on screen, for the slider."""
        person = self._hl_person
        if person is None:
            return []
        return [(f.from_ms, f.to_ms) for f in self._faces
                if f.person_id == person and f.from_ms is not None and f.to_ms is not None]

    def _volume_changed(self, v: int) -> None:
        if self._player is not None:
            self._player.set_volume(v / 100)
            if v and self._player.muted():
                self._player.set_muted(False)
                config.settings().setValue("video_muted", "0")
        config.settings().setValue("video_volume", v)
        self._show_mute()

    def _toggle_mute(self) -> None:
        if self._player is None:
            return
        self._player.set_muted(not self._player.muted())
        config.settings().setValue("video_muted", "1" if self._player.muted() else "0")
        self._show_mute()

    def _show_mute(self) -> None:
        off = self._player is not None and (self._player.muted() or self.volume.value() == 0)
        self.mute_btn.setIcon(theme.icon("mute" if off else "volume", "#f2f3f7", 18))
        self.mute_btn.setToolTip("Unmute (M)" if off else "Mute (M)")
        self.mute_btn.setAccessibleName("Unmute" if off else "Mute")

    def _video_people_hint(self, ph, faces: list) -> str:
        if faces:
            return ("Click a person to go to where they appear. Right-click, or the “more” button, corrects who it is.")
        row = self.ctx.db.one("SELECT faces_done, error FROM photos WHERE id=?", (ph.id,))
        if row is not None and row["error"]:
            return f"People couldn't be looked for in this video: {row['error']}"
        if row is not None and not row["faces_done"]:
            if not self.ctx.db.video_faces_on():
                return "“Find people in videos” is switched off, so nobody was looked for in this video. Turn it on in Library."
            return ("People haven't been looked for in this video yet. RulZ does that after your photos are done; it "
                    "can take a while for a long video.")
        return "No people were found in this video."

    # ---- favourites and albums ----------------------------------------------------
    def _show_favorite(self, on: bool, enabled: bool = True) -> None:
        self.fav_btn.setChecked(on)
        self.fav_btn.setEnabled(enabled)
        self.album_btn.setEnabled(enabled)
        self.fav_btn.setIcon(theme.icon("heart_fill" if on else "heart", "#f2f3f7", 18))
        self.fav_btn.setToolTip("Remove from favourites (H)" if on else "Add to favourites (H)")
        self.fav_btn.setAccessibleName("Remove from favourites" if on else "Add to favourites")

    def _toggle_favorite(self):
        ph = self._photo()
        if ph is None:
            return
        try:
            on = self.ctx.toggle_favorites([ph.id], quiet=True)
        except Exception:
            self._show_favorite(ph.favorite)  # the click has turned the heart already, but nothing was saved
            raise
        self.changed = True
        self._show_favorite(on)

    def _add_to_album(self):
        ph = self._photo()
        if ph is None:
            return
        self.ctx.add_to_album([ph.id])
        if self.isVisible():
            self.setFocus()  # ← / → browse again after the dialog

    def _set_details(self, ph):
        self.date_btn.setVisible(True)
        taken = dates.known(ph)  # only what is known of it
        mark = date_mark(ph)
        if mark:  # kept in one piece when the line wraps
            mark = f" <span style='color:{theme.C['muted']}'>({mark.replace(' ', '&nbsp;')})</span>"
        dims = f"{ph.width} × {ph.height}" if ph.width else ""
        mp = f" · {ph.width * ph.height / 1e6:.1f} MP" if ph.width else ""
        facts = f"{dims}{mp} · {size_text(ph.size)}"
        if ph.is_video:  # the length first; a size in megapixels means little for a video
            facts = " · ".join(x for x in (video.clock(ph.duration_ms), dims, size_text(ph.size)) if x)
        where = self._place_html(ph)
        self.details.set_facts(
            taken, dates.known(ph, short=True),
            f"{mark}<br>"
            f"<span style='color:{theme.C['muted']}'>{facts}</span><br>{where}<br>"
            # as they are on disk: "&amp;" in a name is no "&", and two spaces stay two
            f"<span style='white-space:pre-wrap'>{html.escape(_breakable(os.path.basename(ph.path)))}</span><br>"
            f"<span style='color:{theme.C['muted']}; white-space:pre-wrap'>"
            f"{html.escape(_breakable(os.path.dirname(unparked(ph.path))))}</span>")

    def _place_html(self, ph) -> str:
        """Where the photo was taken, as a link to that place on the Places page ("" when it has no position, or the
        places aren't loaded yet: the window loads them in the background and calls refresh_place when they are)."""
        if not places.loaded():
            return ""
        try:
            row = self.ctx.db.one("SELECT lat, lon FROM photos WHERE id=?", (ph.id,))
        except sqlite3.Error:
            return ""
        if row is None or row[0] is None or row[1] is None:
            return ""
        place = places.place_at(row[0], row[1])
        if place is None:
            return ""
        return (f"<a href='place:{html.escape(place.key, quote=True)}' "
                f"style='color:{theme.C['accent_text']}; text-decoration:none'>"
                f"{html.escape(places.place_line(place))}</a><br>")

    def _open_place(self, href: str):
        place = places.Place.from_key(href.removeprefix("place:"))
        if place is not None:
            self.ctx.open_place(place)

    def refresh_place(self):
        """The places finished loading while a photo is open: show its place."""
        ph = self._photo() if self.ids else None
        if ph is not None:
            self._set_details(ph)

    def retheme(self):
        """Redo the palette-colored parts of the info panel after a theme switch."""
        ph = self._photo() if self.ids else None
        if ph is not None:
            self._set_details(ph)
            self._load_faces()
            self.refresh_ai()

    # ---- AI ------------------------------------------------------------------
    def refresh_ai(self):
        """Show the AI tags and Look for answers of the current photo."""
        ph = self._photo() if self.ids else None
        if ph is not None and ph.is_video:  # the AI is only given pictures: say so where its buttons are
            self.ai_section.setVisible(self._ai_mode != "off")
            self.ai_tags.setText(f"<span style='color:{theme.C['muted']}'>The AI works on photos, not videos.</span>")
            self.ai_tags.setToolTip("")
            self.ai_answers.setVisible(False)
            for b in (self.ai_tag_btn, self.ai_look_btn):
                b.setEnabled(False)
                b.setToolTip("The AI tags and searches photos, not videos")
            return
        for b in (self.ai_tag_btn, self.ai_look_btn):
            b.setEnabled(True)
            b.setToolTip("")
        info = self.ctx.db.ai_photo(ph.id) if ph else None
        has = bool(info and (info["tags"] is not None or info["answers"]))
        self.ai_section.setVisible(ph is not None and (has or self._ai_mode != "off"))
        if not self.ai_section.isVisibleTo(self.info):
            return
        accent, muted = theme.C["accent_text"], theme.C["muted"]
        tags = info["tags"]
        if tags is None:
            self.ai_tags.setText(f"<span style='color:{muted}'>Not tagged yet.</span>")
            self.ai_tags.setToolTip("")
        else:
            links = ", ".join(f"<a href='{html.escape(t, quote=True)}' style='color:{accent}; text-decoration:none'>"
                              f"{html.escape(t)}</a>" for t in tags)
            stale = (f"<i style='color:{muted}'>The photo changed since it was tagged; tag it again to update."
                     "</i><br>") if info["stale"] else ""
            self.ai_tags.setText(stale + (links or f"<span style='color:{muted}'>No tags.</span>"))
            when = ""
            try:
                when = datetime.fromtimestamp(info["at"]).strftime(" on %B %d, %Y") if info["at"] else ""
            except (OSError, OverflowError, ValueError):
                pass
            self.ai_tags.setToolTip(f"Tagged by {info['model'] or 'the AI'}{when}. Click a tag to search for it.")
        answers = info["answers"]
        if answers:
            parts = [f"<span style='color:{accent if found else muted}'>{'✓' if found else '✗'} {html.escape(text)}"
                     "</span>" for text, found in answers]
            self.ai_answers.setText("Look for: " + " · ".join(parts))
        self.ai_answers.setVisible(bool(answers))
        self.ai_tag_btn.setText("Tag again" if tags is not None else "Tag with AI")

    def _search_tag(self, tag: str):
        self.ctx.search_photos(search.quote(html.unescape(tag)))  # the tag itself, not a name or expression

    def _ai(self, kind: str):
        ph = self._photo() if self.ids else None
        if ph is None:
            return
        tagged = kind == "tag" and self.ctx.db.ai_photo(ph.id)["tags"] is not None
        self.ctx.ai_dialog(kind, current=ph.id, shown=list(self.ids) if len(self.ids) > 1 else None,
                           force=tagged)  # "Tag again" means again
        self._ai_mode = ai_settings.load()["mode"]
        if self.isVisible():
            self.setFocus()

    def _load_faces(self):
        ph = self._photo()
        faces = self.ctx.db.faces_in_photo(ph.id) if ph else []
        self._faces = faces
        if ph is not None and ph.is_video:
            self._load_appearances(ph, faces)
            return
        if self._hl_person is not None:  # a person's timeline: their face (the biggest, if two) in each photo
            mine = [f for f in faces if f.person_id == self._hl_person]
            self.canvas.highlight = max(mine, key=lambda f: f.w * f.h).id if mine else None
        self.canvas.faces = [] if self._loading else faces  # boxes only over the photo they belong to
        self.canvas.reset_pointer()
        self.canvas.update()
        self._clear_rows()
        self.people_hint.setText("")
        if not self._loading:
            self._show_rows()

    def _show_rows(self):
        """The rows of a photo's faces, once it is decoded: those of a photo only stepped past are never made."""
        faces = self._faces
        for f, age in zip(faces, self._ages(self._photo(), faces)):
            row = FaceRow(f)
            row.set_age(age)
            row.clicked.connect(self._face_menu)
            self.rows.insertWidget(self.rows.count() - 1, row)
        self.people_hint.setText(
            "Click a face to correct who it is." if faces else
            "No faces found. Use the “Tag a face” button above to add one that was missed.")

    def _load_appearances(self, ph, faces: list) -> None:
        """The people of a video: one row for each time someone comes on screen, in the order they come."""
        self._clear_rows()
        for f, age in zip(faces, self._ages(ph, faces)):
            row = AppearanceRow(f)
            row.set_age(age)
            row.jumped.connect(self._jump)
            row.menu_wanted.connect(self._face_menu)
            self.rows.insertWidget(self.rows.count() - 1, row)
        self.people_hint.setText(self._video_people_hint(ph, faces))
        self.seek.set_marks(self._marks())
        self._update_boxes()

    def _ages(self, ph, faces: list) -> list[str]:
        """The age line of each of these faces on this photo."""
        born = self.ctx.db.birthdays() if faces else {}
        return [_age_line(born.get(f.person_id), ph) for f in faces]

    def _clear_rows(self):
        while self.rows.count() > 1:
            w = self.rows.takeAt(0).widget()
            if w:
                w.hide()  # said outright: the layout's own late show would open it as a window of its own
                w.setParent(None)
                w.deleteLater()

    # ---- corrections ----------------------------------------------------------
    def _face_menu(self, face: Face, pos: QPoint):
        db = self.ctx.db
        m = QMenu(self)
        # "&" would make the next letter a shortcut: "Tom & Anna" must show as it is.
        shown = (face.person_name or "this person").replace("&", "&&")
        title = m.addAction(shown if face.person_name else ("Unnamed person" if face.person_id else "Unknown face"))
        title.setEnabled(False)
        m.addSeparator()
        m.addAction(theme.icon("person"), "This is someone else…" if face.person_id else "Who is this?…",
                    lambda: self._assign(face))
        if face.person_id and not face.person_name:
            m.addAction(theme.icon("edit"), "Name this person…", lambda: self._name(face))
        who = face.person_name or "this person"
        if face.person_id:
            if face.assigned_by != "user":
                m.addAction(theme.icon("check"), f"Confirm it's {shown}",
                            lambda: self._apply(lambda: db.assign_faces([face.id], face.person_id),
                                                f"Confirm a face is {who}"))
            m.addAction(theme.icon("block"), f"Not {shown}",
                        lambda: self._apply(lambda: db.unassign_faces([face.id]), f"Take a face away from {who}"))
            m.addAction(theme.icon("people"), f"Go to {shown}",
                        lambda: self.ctx.open_person(face.person_id))
        m.addSeparator()
        if face.manual:
            m.addAction(theme.icon("delete"), "Remove this face tag", lambda: self._apply(
                lambda: (db.delete_faces([face.id]), db.cleanup_people()), "Remove a face tag"))
        else:
            m.addAction(theme.icon("close"), "Not a face / ignore", lambda: self._apply(
                lambda: db.ignore_faces([face.id]), "Mark a face as not a face"))
        show_menu(m, pos)
        if self.isVisible():
            self.setFocus()  # ← / → browse again after a choice made from the info panel

    # ---- the date -------------------------------------------------------------
    def _change_date(self):
        ph = self._photo() if self.ids else None
        if ph is None:
            return
        if change_date(self, self.ctx, [ph.id]):
            self.changed = True
            now = self._photo()
            if now is None:  # gone while the dialog was open
                self._load()
            else:
                self._set_details(now)
                self._load_faces()  # the ages
        if self.isVisible():
            self.setFocus()

    def _photo_menu(self, pos: QPoint):
        if not self.ids or self._photo() is None:
            return
        m = QMenu(self)
        menu_action(m, "edit", "Change date…", self._change_date)
        m.addSeparator()
        menu_action(m, "open_folder", "Show in folder", self._show_in_folder)
        menu_action(m, "photos", "Open with default app", self._open_default)
        show_menu(m, pos)
        if self.isVisible():
            self.setFocus()

    def reload_after_undo(self):
        """An undo changed this photo's faces, favourite or date: show them as they are now."""
        ph = self._photo()
        if ph is None:
            self._load()  # says the photo is gone
            return
        self._show_favorite(ph.favorite)
        self._set_details(ph)
        if self._hl_merged and self.ctx.db.person(self._hl_merged[-1]) is not None:  # their merge was undone
            self._hl_person = self._hl_merged.pop()
            if self._video is not None:
                self.canvas.highlight_person = self._hl_person
        self._load_faces()

    def _apply(self, fn, label: str | None = None):
        with self.ctx.db.undoable(label):
            fn()
        self.changed = True
        self.ctx.data_changed(quiet=True, photos=False)  # faces and people only: the timeline stays as it is
        self._load_faces()

    def _assign(self, face: Face):
        db = self.ctx.db
        with db.undoable("Tag a face") as step:  # a new name makes the person first: one step with the tag
            pid = dialogs.pick_person(self, db, title="Who is this?",
                                      exclude={face.person_id} if face.person_id else None)
            if pid is not None:
                p = db.person(pid)
                step.label = f"Tag a face as {p.display_name if p else 'someone'}"
                self._apply(lambda: db.assign_faces([face.id], pid))

    def _name(self, face: Face):
        pid = dialogs.rename_person(self, self.ctx.db, face.person_id)
        if pid is not None:
            if self._hl_person == face.person_id != pid:  # merged into someone: that is who is marked from now on
                self._hl_merged.append(face.person_id)
                self._hl_person = pid
                if self._video is not None:
                    self.canvas.highlight_person = pid
            self._apply(lambda: None)

    def _too_small(self, box: QRectF) -> bool:
        """A box drawn zoomed in can look large and cover a few pixels of the picture the face is read from: the tag
        would hold a blur. It needs FACE_MIN_PX of them, or what the smallest box of the fitted photo covers."""
        c = self.canvas
        if c.zoom <= 1.0 or self.pil is None:
            return False
        w, h = self.pil.size
        need = min(FACE_MIN_PX, 12 * w / c._fitted_rect().width())
        return min(box.width() * w, box.height() * h) < need

    def _add_face(self, box: QRectF):
        if self._too_small(box):  # tagging stays on, for another box
            dialogs.info(self, "Face too small", "This box holds too few pixels of the photo to read a face from. "
                         "Draw it around the whole head, or tag a larger face.")
            return
        self.add_btn.setChecked(False)
        self.canvas.add_mode = False
        self.canvas.reset_pointer()
        self.canvas.update()
        ph = self._photo()
        if ph is None or self.pil is None or ph.is_video:
            return
        self._embeds += 1
        QGuiApplication.setOverrideCursor(Qt.BusyCursor)
        shot = self._embed_ctx.setdefault(self._gen, _Shot(ph, self.pil))
        self._embed_pool.start(_EmbedJob(self._gen, self.ctx, shot, (box.x(), box.y(), box.width(), box.height()),
                                         self._embed_sig))

    def _face_embedded(self, gen: int, found, err: str):
        self._embeds -= 1
        self._engine_timer.start()
        QGuiApplication.restoreOverrideCursor()
        self._tag_queue.append((gen, found, err))
        self._next_tag()

    def _engine_idle(self):
        if not self._embeds:  # else the one that is being read starts the timer again
            self.ctx.release_engine()

    def _next_tag(self):
        """Ask about the next drawn face, unless a naming dialog (or another edit's dialog) is open: a second box
        read meanwhile waits for it, so each tag is its own undo step and a cancel takes back only its own face."""
        if self._tagging or not self._tag_queue:
            return
        if self.ctx.db._undo_depth:
            self._tag_timer.start()  # after that edit's dialog has closed
            return
        gen, found, err = self._tag_queue.pop(0)
        self._tagging = True
        try:
            self._tag_face(gen, found, err)
        finally:
            self._tagging = False
            if self._tag_queue:  # also after a failed tag: the boxes drawn meanwhile still get asked about
                self._tag_timer.start()

    def _tag_face(self, gen: int, found, err: str):
        if gen != self._gen:
            return  # the user left that photo while the face was being read
        shot = self._embed_ctx.get(gen)
        if shot is None or found is None:
            if err:
                dialogs.info(self, "Couldn't read that face", f"The face in that box couldn't be read.\n{err}")
            return
        ph, pil = shot.photo, shot.pil
        db = self.ctx.db
        now = db.photo(ph.id)
        if now is None or now.path != ph.path:  # a scan removed the photo (or gave its id to another) meanwhile
            dialogs.info(self, "Photo removed", "This photo was removed from your library while the face was "
                                                "being read, so the face wasn't added.")
            return
        # One step: the new face, a new person if a new name is typed, and the tag (never inside another edit's
        # step: _next_tag waits for that one to close). Each part is saved on its own, so a part that fails after
        # the face was added says so plainly.
        pid = None
        added = False
        unnamed = False
        try:
            with db.undoable("Tag a face") as step:
                face_id = db.insert_face(ph.id, found, manual=True)
                added = True
                try:
                    imaging.save_face_crop(pil, found.box, config.face_crop_path(face_id))
                except OSError:
                    pass
                ThumbLoader.instance().invalidate(config.face_crop_file(face_id))
                try:
                    pid = dialogs.pick_person(self, db, title="Who is this?")
                    if pid is None:
                        # Made in this same step: nothing to keep aside for an undo.
                        with db.transaction():
                            db.delete_faces([face_id], keep_for_undo=False)
                            # A scan may have grouped the face meanwhile and made it someone's profile photo.
                            db.cleanup_people()
                        added = False
                        step.drop()  # nothing is left of it
                    else:
                        p = db.person(pid)
                        step.label = f"Tag a face as {p.display_name if p else 'someone'}"
                        db.assign_faces([face_id], pid)
                        added = False
                except sqlite3.Error:
                    pid = None
                    step.label = "Add a face"
                    unnamed = True
        finally:
            if pid is not None or added:
                self.changed = True
                self.ctx.data_changed(quiet=True, photos=False)
            self._load_faces()
        if unnamed:
            dialogs.info(self, "Face not named", "The face was added but not named."
                         + (" Press Ctrl+Z to remove it." if dialogs.undo_hint(self) else ""))

    # ---- toggles / keys -------------------------------------------------------
    def _toggle_faces(self):
        self.canvas.show_faces = self.faces_btn.isChecked()
        self.canvas.update()

    def _toggle_add(self):
        self.canvas.add_mode = self.add_btn.isChecked()
        self.canvas.reset_pointer()
        self.canvas.update()

    def _toggle_info(self):
        self.info.setVisible(self.info_btn.isChecked())

    def close_viewer(self):
        self._gen += 1  # ignore a decode (and a face read) still in flight
        self._leave_video()
        self._embed_ctx.clear()
        self._tag_queue.clear()
        self._loading = False
        self.unsetCursor()
        self.pil = None
        self.canvas.set_image(QPixmap())
        self.closed.emit()

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key_Escape:
            if self.canvas.add_mode:
                self.add_btn.setChecked(False)
                self._toggle_add()
            else:
                self.close_viewer()
        elif k in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus, Qt.Key_0) and self._video is None \
                and not e.modifiers() & Qt.AltModifier:
            c = self.canvas
            c.zoom_to(1.0 if k == Qt.Key_0 else c.zoom / ZOOM_STEP if k == Qt.Key_Minus else c.zoom * ZOOM_STEP)
        elif k in (Qt.Key_Left, Qt.Key_PageUp):
            self.step(-1)
        elif k == Qt.Key_Space and self._video is not None:
            self._toggle_play()
        elif k in (Qt.Key_Right, Qt.Key_PageDown, Qt.Key_Space):
            self.step(1)
        elif k == Qt.Key_M and self._video is not None:
            self._toggle_mute()
        elif k in (Qt.Key_Comma, Qt.Key_Period) and self._video is not None:
            self._skip(SKIP_MS if k == Qt.Key_Period else -SKIP_MS)
        elif k == Qt.Key_I:
            self.info_btn.toggle()
            self._toggle_info()
        elif k == Qt.Key_F:
            self.faces_btn.toggle()
            self._toggle_faces()
        elif k == Qt.Key_H:
            self._toggle_favorite()
        elif k == Qt.Key_Menu or (k == Qt.Key_F10 and e.modifiers() & Qt.ShiftModifier):
            self._photo_menu(self.canvas.mapToGlobal(self.canvas.rect().center()))
        else:
            super().keyPressEvent(e)
