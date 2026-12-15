"""Small shared widgets and helpers."""
from __future__ import annotations

import os
import subprocess
from datetime import datetime

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QImageReader, QKeySequence, QPainter, QPainterPath, QPixmap,
                           QShortcut)
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
                               QWidget)

from .. import config
from ..db import Photo
from ..imaging import local_datetime
from . import theme
from .tilegrid import Section, Tile


def button(text: str = "", icon: str | None = None, *, primary=False, flat=False, danger=False,
           tooltip: str | None = None) -> QPushButton:
    b = QPushButton(text)
    b.setCursor(Qt.PointingHandCursor)
    if icon:
        theme.set_icon(b, icon, "on_accent" if primary else "danger" if danger else "text", 16)
    for prop, on in (("primary", primary), ("flat", flat), ("danger", danger)):
        if on:
            b.setProperty(prop, True)
    if tooltip:
        b.setToolTip(tooltip)
    return b


def menu_action(menu, icon_name: str, text: str, slot=None, token: str = "text", size: int = 20):
    """A menu entry whose icon follows the theme: a plain theme.icon() keeps its colour after a Dark/Light switch."""
    a = menu.addAction(theme.icon(icon_name, theme.C[token], size), text, slot) if slot is not None \
        else menu.addAction(theme.icon(icon_name, theme.C[token], size), text)
    a.setProperty("_rulzThemeIcon", f"{icon_name}|{token}|{size}")  # theme.retheme_widgets() reads this
    return a


def label(text: str = "", name: str | None = None, wrap=False) -> QLabel:
    lb = QLabel(text)
    if name:
        lb.setObjectName(name)
    lb.setWordWrap(wrap)
    return lb


class SelectionBar(QFrame):
    """Shown above a grid while items are selected."""

    cleared = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("SelectionBar")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 6, 12, 6)
        lay.setSpacing(6)
        self.close_btn = QPushButton()
        self.close_btn.setProperty("flat", True)
        theme.set_icon(self.close_btn, "close", "text", 16)
        self.close_btn.setToolTip("Clear selection (Esc)")
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.clicked.connect(self.cleared.emit)
        # Esc works wherever the focus is while the bar is shown (after a click on one of its buttons the
        # focus is on that button, not the grid). A shortcut of a hidden widget never fires.
        self._esc = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self._esc.activated.connect(self.cleared.emit)
        self.text = QLabel()
        lay.addWidget(self.close_btn)
        lay.addWidget(self.text)
        lay.addStretch(1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(6)
        lay.addLayout(self.actions)
        self.hide()

    def add(self, b: QPushButton) -> QPushButton:
        self.actions.addWidget(b)
        return b

    def update_count(self, n: int, noun: str = "selected") -> None:
        self.text.setText(f"{n:,} {noun}")
        self.setVisible(n > 0)


class Segmented(QFrame):
    changed = Signal(int)

    def __init__(self, labels: list[str], parent=None):
        super().__init__(parent)
        self.setObjectName("Segment")
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self.group = QButtonGroup(self)
        self.buttons: list[QPushButton] = []
        for i, text in enumerate(labels):
            b = QPushButton()
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            self.group.addButton(b, i)
            lay.addWidget(b)
            self.buttons.append(b)
            self.set_text(i, text)
        self.buttons[0].setChecked(True)
        self.group.idClicked.connect(self.changed.emit)

    def set_text(self, i: int, text: str) -> None:
        b = self.buttons[i]
        b.setText(text)
        # The checked segment is bold: size for that, or a longer label is clipped when picked.
        bold = b.font()
        bold.setWeight(QFont.DemiBold)
        b.setMinimumWidth(QFontMetrics(bold).horizontalAdvance(text) + 40)

    def current(self) -> int:
        return self.group.checkedId()

    def set_current(self, i: int) -> None:
        self.buttons[i].setChecked(True)


def circle_pixmap(path: str | None, size: int) -> QPixmap:
    dpr = 2
    out = QPixmap(size * dpr, size * dpr)
    out.setDevicePixelRatio(dpr)
    out.fill(Qt.transparent)
    p = QPainter(out)
    p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
    clip = QPainterPath()
    clip.addEllipse(QRectF(0, 0, size, size))
    p.setClipPath(clip)
    src = QPixmap()
    if path and os.path.exists(path):
        reader = QImageReader(path)
        src = QPixmap.fromImage(reader.read())
    if src.isNull():
        p.fillRect(QRectF(0, 0, size, size), QColor(theme.C["placeholder"]))
        ic = theme.icon_pixmap("person", theme.C["muted"], int(size * 0.55))
        p.drawPixmap(int(size * 0.225), int(size * 0.225), ic)
    else:
        s = min(src.width(), src.height())
        p.drawPixmap(QRectF(0, 0, size, size), src,
                     QRectF((src.width() - s) / 2, (src.height() - s) / 2, s, s))
    p.end()
    return out


def face_image(face_id: int | None) -> str:
    return config.face_crop_file(face_id) if face_id else ""


def photo_tile(ph: Photo) -> Tile:
    return Tile(key=ph.id, image=config.thumb_file(ph.id), fallback=ph.path, data=ph, fav=ph.favorite)


def month_sections(photos: list[Photo], make_tile=photo_tile) -> list[Section]:
    """Photos (newest first) grouped by the month they were taken: "June 2019"."""
    return _dated_sections(photos, make_tile, "%B %Y", lambda dt: (dt.year, dt.month))


def year_sections(photos: list[Photo], make_tile=photo_tile) -> list[Section]:
    """Photos (newest first) grouped by the year they were taken: "2019"."""
    return _dated_sections(photos, make_tile, "%Y", lambda dt: dt.year)


def _dated_sections(photos: list[Photo], make_tile, fmt: str, group) -> list[Section]:
    sections: list[Section] = []
    current = None
    labels: dict = {}  # strftime is slow; format each group once
    for ph in photos:
        try:
            dt = local_datetime(ph.taken_at) if ph.taken_at else None
        except (OSError, OverflowError, ValueError):
            dt = None
        if dt is None:
            key = "Unknown date"
        else:
            g = group(dt)
            key = labels.get(g)
            if key is None:
                key = labels[g] = dt.strftime(fmt)
        if key != current:
            sections.append(Section(key))
            current = key
        sections[-1].tiles.append(make_tile(ph))
    for s in sections:
        s.subtitle = f"{len(s.tiles):,} photo{'s' if len(s.tiles) != 1 else ''}"
    return sections


def plural(n: int, word: str) -> str:
    if n == 1:
        return f"1 {word}"
    return f"{n:,} {'people' if word == 'person' else word + 's'}"


def show_in_explorer(path: str) -> None:
    if os.path.exists(path):
        subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
    elif os.path.isdir(os.path.dirname(path)):
        os.startfile(os.path.dirname(path))


def open_default(path: str) -> None:
    try:
        os.startfile(path)
    except OSError:
        pass


def h_scroll(content: QWidget, height: int) -> QScrollArea:
    """A strip that scrolls sideways (the theme hides horizontal scroll bars; this one keeps a thin one)."""
    area = QScrollArea()
    area.setWidget(content)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setFixedHeight(height)
    area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    theme.set_style(area, "QScrollArea { background: transparent; } QScrollArea > QWidget > QWidget "
                          "{ background: transparent; } QScrollBar:horizontal { height: 8px; margin: 0 2px; } "
                          "QScrollBar::handle:horizontal { background: %(border_strong)s; border-radius: 4px; "
                          "min-width: 40px; } QScrollBar::handle:horizontal:hover { background: %(muted)s; }")
    return area


def hline() -> QFrame:
    f = QFrame()
    f.setFixedHeight(1)
    theme.set_style(f, "background: %(border)s;")
    return f


def spacer_widget() -> QWidget:
    w = QWidget()
    w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    return w
