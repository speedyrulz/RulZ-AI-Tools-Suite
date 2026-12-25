"""Dragging photos out of RulZ into other programs (Explorer, a chat, an editor): they get the files to copy."""
from __future__ import annotations

from PySide6.QtCore import QMimeData, QPoint, QRect, Qt, QUrl
from PySide6.QtGui import QColor, QDrag, QFont, QFontMetrics, QPainter, QPixmap
from PySide6.QtWidgets import QWidget

from ..scanner import unparked
from . import theme

SIZE = 96


def drag_files(source: QWidget, paths: list[str], picture: QPixmap | None = None) -> None:
    """Start dragging these files; returns when they were dropped or the drag was given up. Only a copy is offered,
    never a move, so no program can take a photo out of its folder. A missing photo whose name another file has now
    (scanner.parked) has no file to give."""
    paths = [p for p in paths if unparked(p) == p]
    if not paths:
        return
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(p) for p in paths])
    drag = QDrag(source)
    drag.setMimeData(mime)
    drag.setPixmap(_drag_picture(picture, len(paths)))
    drag.setHotSpot(QPoint(12, 12))
    drag.exec(Qt.CopyAction, Qt.CopyAction)


def _drag_picture(picture: QPixmap | None, count: int) -> QPixmap:
    """What hangs on the mouse: the photo, small, with how many there are when it is more than one."""
    if picture is None or picture.isNull():
        out = QPixmap(SIZE, SIZE)
        out.fill(QColor(theme.C["placeholder"]))
    else:
        out = picture.scaled(SIZE, SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        out.setDevicePixelRatio(1)
    if count > 1:
        p = QPainter(out)
        p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        f = QFont()
        f.setPixelSize(13)
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        text = f"{count:,}"
        r = QRect(0, 0, max(24, QFontMetrics(f).horizontalAdvance(text) + 14), 24)
        r.moveBottomRight(out.rect().bottomRight())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.C["accent"]))
        p.drawRoundedRect(r, 12, 12)
        p.setPen(QColor(theme.C["on_accent"]))
        p.drawText(r, Qt.AlignCenter, text)
        p.end()
    return out
