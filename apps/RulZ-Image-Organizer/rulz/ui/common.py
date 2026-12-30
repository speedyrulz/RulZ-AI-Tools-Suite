"""Small shared widgets and helpers."""
from __future__ import annotations

import html
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

from PySide6.QtCore import QEvent, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QImageReader, QKeySequence, QPainter, QPainterPath, QPixmap,
                           QShortcut)
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QLayout, QPushButton, QScrollArea,
                               QSizePolicy, QStyle, QStyleOptionButton, QStylePainter, QWidget)

from .. import config
from ..dates import month_key
from ..db import Photo
from ..scanner import unparked
from ..video import clock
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
        if not text:
            b.setAccessibleName(tooltip)  # a button with only an icon
    return b


def button_text(name: str) -> str:
    """A name as the text of a button or menu entry, where a single "&" would vanish and make an Alt shortcut."""
    return name.replace("&", "&&")


def back_key(page: QWidget, e, back) -> bool:
    """Esc on a page under another page goes back. In full screen it leaves full screen first (the window does
    that)."""
    if e.key() != Qt.Key_Escape or e.modifiers() or page.window().windowState() & Qt.WindowFullScreen:
        return False
    back()
    return True


def alt_left_goes_back(page: QWidget, back) -> None:
    """Alt+Left on the page or anything in it: a shortcut, as a focused button keeps the arrow keys for itself."""
    QShortcut(QKeySequence("Alt+Left"), page, context=Qt.WidgetWithChildrenShortcut).activated.connect(back)


class TitleButton(QPushButton):
    """The name at the top of a person's or an album's page; a click renames. A long name is shortened on screen
    (``text()`` keeps all of it, and the tooltip shows it), so it never makes the window wider."""

    STYLE = "font-size: 24px; font-weight: 600; text-align: left; padding: 2px 6px; min-height: 32px;"

    def __init__(self):
        super().__init__()
        self.setProperty("flat", True)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.set_title("")

    def set_title(self, text: str, muted: bool = False) -> None:
        self.setText(button_text(text))
        theme.set_style(self, "QPushButton { %s color: %%(%s)s; }" % (self.STYLE, "muted" if muted else "text")
                        + " QPushButton:focus { padding: 0 4px; }")
        self._tip()

    def _shown(self) -> str:
        return self.fontMetrics().elidedText(self.text(), Qt.ElideRight, max(0, self.width() - 12),  # the padding
                                             Qt.TextShowMnemonic)

    def _tip(self) -> None:
        full = self.text().replace("&&", "&")
        cut = self._shown() != self.text()
        self.setToolTip(f"<qt>{html.escape(full)}<br>Click to rename</qt>" if cut else "Click to rename")

    def minimumSizeHint(self):
        return QSize(80, super().minimumSizeHint().height())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._tip()

    def paintEvent(self, e):
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = self._shown()
        QStylePainter(self).drawControl(QStyle.CE_PushButton, option)


def menu_action(menu, icon_name: str, text: str, slot=None, token: str = "text", size: int = 20):
    """A menu entry whose icon follows the theme: a plain theme.icon() keeps its colour after a Dark/Light switch."""
    a = menu.addAction(theme.icon(icon_name, theme.C[token], size), text, slot) if slot is not None \
        else menu.addAction(theme.icon(icon_name, theme.C[token], size), text)
    a.setProperty("_rulzThemeIcon", f"{icon_name}|{token}|{size}")  # theme.retheme_widgets() reads this
    return a


def show_menu(menu, pos) -> None:
    """Run a menu that was made for this one click, then delete it: its parent, a page, would keep it for good."""
    try:
        menu.exec(pos)
    finally:
        menu.deleteLater()


def label(text: str = "", name: str | None = None, wrap=False) -> QLabel:
    lb = QLabel(text)
    lb.setTextFormat(Qt.PlainText)  # a name like "Tom <b>" is text, not formatting
    if name:
        lb.setObjectName(name)
    lb.setWordWrap(wrap)
    return lb


class ElidedLabel(QLabel):
    """One line that never makes its window wider: what doesn't fit is cut in the middle, and the tooltip has it all."""

    def __init__(self, text: str, name: str | None = None):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        if name:
            self.setObjectName(name)
        self.full = text
        self.setAccessibleName(text)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._cut()

    def _cut(self) -> None:
        shown = self.fontMetrics().elidedText(self.full, Qt.ElideMiddle, max(0, self.contentsRect().width()))
        self.setText(shown)
        self.setToolTip(f"<qt>{html.escape(self.full)}</qt>" if shown != self.full else "")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._cut()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() in (QEvent.FontChange, QEvent.StyleChange):
            self._cut()


class _Flow(QLayout):
    """Widgets in a row, or in as many rows as the width needs, each row ending at the right edge."""

    def __init__(self, spacing: int):
        super().__init__()
        self._items: list = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._arrange(QRect(0, 0, width, 0), False)

    def sizeHint(self):
        sizes = [i.sizeHint() for i in self._items if not i.isEmpty()]
        return QSize(sum(s.width() for s in sizes) + self.spacing() * max(0, len(sizes) - 1),
                     max((s.height() for s in sizes), default=0))

    def minimumSize(self):
        sizes = [i.sizeHint() for i in self._items if not i.isEmpty()]
        return QSize(max((s.width() for s in sizes), default=0), max((s.height() for s in sizes), default=0))

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, True)

    def _arrange(self, rect: QRect, place: bool) -> int:
        """Lay the widgets out in ``rect`` (only when ``place``); returns the height they need."""
        gap, rows, used = self.spacing(), [[]], 0
        for item in self._items:
            if item.isEmpty():  # a hidden button takes no room
                continue
            width = item.sizeHint().width()
            if rows[-1] and used + gap + width > rect.width():
                rows.append([])
                used = 0
            used += width + (gap if rows[-1] else 0)
            rows[-1].append(item)
        y = rect.y()
        for row in rows:
            height = max((i.sizeHint().height() for i in row), default=0)
            x = rect.x() + rect.width() - sum(i.sizeHint().width() for i in row) - gap * max(0, len(row) - 1)
            for item in row:
                size = item.sizeHint()
                if place:
                    item.setGeometry(QRect(x, y + (height - size.height()) // 2, size.width(), size.height()))
                x += size.width() + gap
            y += height + gap
        return max(0, y - gap - rect.y())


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
        self.actions = _Flow(6)  # a second row in a narrow window, where one row would cut the buttons off
        lay.addLayout(self.actions, 1)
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


def photo_tile(ph: Photo, thumb=config.thumb_file) -> Tile:
    """``thumb``: config.thumb_namer(), for a whole list of photos."""
    if ph.is_video:  # no fallback to the file: it is not a picture. The scan makes the thumbnail.
        return Tile(key=ph.id, image=thumb(ph.id), data=ph, fav=ph.favorite, video=True,
                    length=clock(ph.duration_ms) or None)
    return Tile(key=ph.id, image=thumb(ph.id), fallback=ph.path, data=ph, fav=ph.favorite)


def month_sections(photos: list[Photo], make_tile=photo_tile) -> list[Section]:
    """Photos (newest first) grouped by the month they were taken: "June 2019". Those of which only the year is known
    follow that year's months, as "2019, month unknown". The tiles' order is the one to browse them in."""
    return _dated_sections(photos, make_tile, by_month=True)


def year_sections(photos: list[Photo], make_tile=photo_tile) -> list[Section]:
    """Photos (newest first) grouped by the year they were taken: "2019"."""
    return _dated_sections(photos, make_tile, by_month=False)


def _dated_sections(photos: list[Photo], make_tile, by_month: bool) -> list[Section]:
    sections: list[Section] = []
    videos: list[int] = []  # how many of each section's
    current = None
    labels: dict = {}  # strftime is slow; format each month once
    # A year without a month sorts as January 1 00:00, where January's photos can share that moment: they are held
    # back until the year is over, so they stay together after its months.
    held: list[Photo] = []
    held_year = None

    def add(title: str, ph: Photo) -> None:
        nonlocal current
        if title != current:
            sections.append(Section(title))
            videos.append(0)
            current = title
        sections[-1].tiles.append(make_tile(ph))
        videos[-1] += ph.is_video

    def flush() -> None:
        for ph in held:
            add(f"{held_year}, month unknown", ph)
        held.clear()

    for ph in photos:
        key = month_key(ph)
        if held and (key is None or key[0] != held_year):
            flush()
        if key is None:
            add("Unknown date", ph)
        elif not by_month:
            add(str(key[0]), ph)
        elif key[1] is None:
            held.append(ph)
            held_year = key[0]
        else:
            title = labels.get(key)
            if title is None:
                title = labels[key] = date(*key, 1).strftime("%B %Y")
            add(title, ph)
    flush()
    for s, n in zip(sections, videos):
        s.subtitle = media_count(len(s.tiles), n)
    return sections


def date_mark(photo: Photo) -> str:
    """What to say beside a photo's date: the user gave it, or it is only the date of the file on disk."""
    if photo.date_user:
        return "corrected"
    return "file date" if photo.taken_at and not photo.dated else ""


def only_tiles(sections: list[Section], keys: set) -> list[Section]:
    """The same sections with only these tiles: what ``month_sections`` makes of just those photos."""
    out: list[Section] = []
    for s in sections:
        tiles = [t for t in s.tiles if t.key in keys]
        if tiles and out and out[-1].title == s.title:  # "Unknown date" on both sides of what was left out
            out[-1].tiles += tiles
        elif tiles:
            out.append(Section(s.title, tiles))
    for s in out:
        s.subtitle = media_count(len(s.tiles), sum(t.video for t in s.tiles))
    return out


def plural(n: int, word: str) -> str:
    if n == 1:
        return f"1 {word}"
    return f"{n:,} {'people' if word == 'person' else word + 's'}"


def media_count(n: int, videos: int = 0) -> str:
    """"1,204 photos"; with videos among the ``n`` items: "1,166 photos and 38 videos"."""
    if not videos:
        return plural(n, "photo")
    return plural(videos, "video") if videos >= n else f"{plural(n - videos, 'photo')} and {plural(videos, 'video')}"


def item_count(n: int, has_videos: bool) -> str:
    """"12 photos", or "12 items" in a library that has videos (a count there includes them)."""
    return plural(n, "item" if has_videos else "photo")


def ctx_items(ctx, n: int) -> str:
    """``item_count`` for a page that has the main window (or a stand-in without the question) as ``ctx``."""
    asks = getattr(ctx, "has_videos", None)
    return item_count(n, bool(asks()) if asks else False)


def show_in_explorer(path: str) -> None:
    # A missing photo whose name another file has now is under a made-up path in the library (scanner.parked): the user
    # sees the folder and name it had. The file there is another photo, so it is never selected or opened for this one.
    was = unparked(path)
    folder = os.path.dirname(was)
    if os.path.exists(path):
        # One command line, the path always in quotes: a list quotes it only when it has a space, and Explorer
        # splits an unquoted path at its commas. A Windows path can't hold a quote.
        subprocess.Popen(f'explorer /select,"{os.path.normpath(path)}"')
    elif os.path.isdir(folder):
        try:
            os.startfile(folder)
        except OSError as e:
            _tell_gone("Couldn't show the file", f"Windows couldn't open this folder:\n{folder}\n\n{e.strerror or e}")
    else:
        _tell_gone("Couldn't show the file", f"The file and its folder can't be found right now:\n{was}\n\nIt may "
                   "have been moved or deleted, or its drive isn't connected.")


def _tell_gone(title: str, text: str) -> None:
    from PySide6.QtWidgets import QApplication

    from . import dialogs  # dialogs imports this module

    dialogs.info(QApplication.activeWindow(), title, text)


def launcher_env(environ=None, frozen: bool | None = None, bundle: str | None = None) -> dict:
    """The environment a program that this app starts for Send to gets. In the packaged app (PyInstaller) the process
    environment carries the bundle's own variables (`_MEIPASS2`, `_PYI_*`) and its folders on PATH; none of that is
    handed on, so the program that opens the launcher never looks for DLLs or Python files in this app's bundle. A
    source run hands on its environment as it is."""
    env = dict(os.environ if environ is None else environ)
    if getattr(sys, "frozen", False) if frozen is None else frozen:
        for key in [k for k in env if k.upper() == "_MEIPASS2" or k.upper().startswith("_PYI_")]:
            del env[key]
        ours = {os.path.normcase(os.path.abspath(x)) for x in (
            bundle if bundle is not None else getattr(sys, "_MEIPASS", None), os.path.dirname(sys.executable)) if x}
        for key in [k for k in env if k.upper() == "PATH"]:
            keep = [d for d in env[key].split(os.pathsep)
                    if d and not any(os.path.normcase(os.path.abspath(d)) == o
                                     or os.path.normcase(os.path.abspath(d)).startswith(o + os.sep) for o in ours)]
            env[key] = os.pathsep.join(keep)
    return env


def _set_dll_directory(path) -> None:
    """Win32 SetDllDirectoryW (None resets it). Does nothing off Windows."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetDllDirectoryW(path)


def run_explorer(link, popen=None, set_dll_directory=None) -> None:
    """Open the launcher's shortcut through Explorer, never the launcher itself (a launcher started by this app would be
    its child, and quitting the app could end the launcher and everything the launcher started). Explorer gets the
    cleaned environment and the Windows folder as its working folder, not this app's bundle. In the packaged app
    PyInstaller's bootloader has set the process's DLL search folder to the bundle, and programs it starts inherit
    that; it is reset for the moment of the start and put back at once (PyInstaller's own advice for subprocesses)."""
    root = os.environ.get("SystemRoot") or os.environ.get("windir") or ""
    explorer = Path(root) / "explorer.exe"
    if sys.platform != "win32" or not root or not explorer.is_file():
        raise OSError("explorer.exe not found")
    flags = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED_PROCESS, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW
    bundle = getattr(sys, "_MEIPASS", None) if getattr(sys, "frozen", False) else None
    dll = set_dll_directory or _set_dll_directory
    if bundle:
        dll(None)
    try:
        (popen or subprocess.Popen)([str(explorer), str(link)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, close_fds=True, creationflags=flags,
                                    env=launcher_env(), cwd=root)
    finally:
        if bundle:
            dll(bundle)


def start_explorer(link) -> None:
    """What Send to uses to open the launcher's shortcut (the tests replace this, and the window can be given its own)."""
    run_explorer(link)


def open_default(path: str) -> None:
    try:
        os.startfile(path)
    except OSError as e:
        if os.path.exists(path):
            _tell_gone("Couldn't open the file", f"Windows couldn't open this file:\n{path}\n\n{e.strerror or e}")
        else:
            _tell_gone("Couldn't open the file", f"This file can't be found right now:\n{unparked(path)}\n\nIt may "
                       "have been moved or deleted, or its drive isn't connected.")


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
