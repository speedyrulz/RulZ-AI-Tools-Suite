"""The "On this day" row above the timeline: photos taken on today's date in earlier years."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QVBoxLayout, QWidget

from .. import config
from . import theme
from .common import button, h_scroll, label, media_count
from .tilegrid import paint_play_mark
from .thumbs import ThumbLoader

THUMB = 72           # px, square
PER_YEAR = 4         # thumbnails shown for each year


def years_ago(today: date, year: int) -> str:
    n = max(1, today.year - year)
    return f"{n} year{'s' if n != 1 else ''} ago · {year}"


class Thumb(QWidget):
    """One small clickable photo (cover-cropped, rounded)."""

    clicked = Signal()

    def __init__(self, photo_id: int, path: str, video: bool = False):
        super().__init__()
        self.photo_id = photo_id
        self.video = video
        self.image, self.fallback = config.thumb_file(photo_id), "" if video else path  # a video is no picture
        self.setFixedSize(THUMB, THUMB)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)  # Tab reaches it, a click doesn't ring it
        ThumbLoader.instance().loaded.connect(self._loaded)

    def _loaded(self, key: str) -> None:
        if key == self.image:
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(r, 6, 6)
        p.setClipPath(path)
        pm = ThumbLoader.instance().get(self.image, self.fallback)  # the size the grids use: they share the cache
        if pm is None or pm.isNull():
            p.fillRect(r, QColor(theme.C["placeholder"]))
        else:
            scale = max(r.width() / pm.width(), r.height() / pm.height())
            sw, sh = r.width() / scale, r.height() / scale
            p.drawPixmap(r, pm, QRectF((pm.width() - sw) / 2, (pm.height() - sh) / 2, sw, sh))
        if self.video:
            paint_play_mark(p, QRectF(r.left() + 4, r.bottom() - 22, 18, 18))
        if self.hasFocus():
            p.setClipping(False)
            p.setPen(QPen(QColor(theme.C["border_strong"]), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 6, 6)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space) and not e.modifiers():
            self.clicked.emit()
            return
        super().keyPressEvent(e)


class OnThisDayRow(QFrame):
    """A compact card: one group per year, a few thumbnails each. Clicking a photo opens the viewer on all of
    them; See all searches for ``on this day``; the close button hides the row until tomorrow (the page that
    owns the row decides when it is shown)."""

    seeAll = Signal()
    dismissed = Signal()
    opened = Signal(list, int)   # photo ids (every year, latest first), index of the one clicked

    def __init__(self):
        super().__init__()
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 10, 10, 10)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.title = label("On this day", "H2")
        self.count = label("", "Muted")
        head.addWidget(self.title)
        head.addWidget(self.count)
        head.addStretch(1)
        see = button("See all", flat=True, tooltip="Search for the photos taken on this day in earlier years")
        see.clicked.connect(self.seeAll.emit)
        close = button("", "close", flat=True, tooltip="Hide until tomorrow")
        close.clicked.connect(self.dismissed.emit)
        self.see_btn, self.close_btn = see, close
        head.addWidget(see)
        head.addWidget(close)
        lay.addLayout(head)
        self.host = QWidget()
        self.groups = QHBoxLayout(self.host)
        self.groups.setContentsMargins(0, 0, 0, 0)
        self.groups.setSpacing(20)
        self.groups.addStretch(1)
        lay.addWidget(h_scroll(self.host, THUMB + 24 + 12))
        self.ids: list[int] = []

    def set_groups(self, groups: list[tuple[int, list[tuple[int, str]]]], today: date,
                   videos: frozenset | set = frozenset()) -> None:
        """``groups``: [(year, [(photo id, path)])], the latest year first (db.on_this_day). ``videos``: the ids
        among them that are videos."""
        while self.groups.count() > 1:
            item = self.groups.takeAt(0)
            w = item.widget()  # (read once: after setParent the item no longer knows it)
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self.ids = [pid for _, photos in groups for pid, _ in photos]
        self.count.setText(media_count(len(self.ids), len(videos & set(self.ids))))
        index = 0
        for year, photos in groups:
            col = QVBoxLayout()
            col.setSpacing(4)
            col.addWidget(label(years_ago(today, year), "Muted"))
            row = QHBoxLayout()
            row.setSpacing(4)
            more = len(photos) - PER_YEAR
            for k, (pid, path) in enumerate(photos[:PER_YEAR]):
                t = Thumb(pid, path, pid in videos)
                t.setToolTip(years_ago(today, year) + (f" · and {more:,} more" if k == PER_YEAR - 1 and more > 0 else ""))
                t.setAccessibleName(f"Open {Path(path).name}, {years_ago(today, year)}")
                t.clicked.connect(lambda at=index + k: self.opened.emit(list(self.ids), at))
                row.addWidget(t)
            row.addStretch(1)
            col.addLayout(row)
            holder = QWidget()
            holder.setLayout(col)
            self.groups.insertWidget(self.groups.count() - 1, holder)
            index += len(photos)
