"""Main window: image grid with the global adjustment sliders, plus the per-image editor page."""
from __future__ import annotations

import math
import os
import stat
import time
from collections import deque
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QRunnable, QSize, QThread, QThreadPool, QTimer, Qt
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QListView, QListWidget, QListWidgetItem,
    QMainWindow, QMenu, QMessageBox, QProgressDialog, QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

from .. import ai_jpeg, ai_mask, config, heif, imageio, remove, rulz_sendto
from ..filters import ADJUSTMENTS, BALANCED, BEST, process
from . import receive, theme
from .ai_setup import cpu_warning, ensure_ready, ensure_remove_ready, finish_downloads
from .auto_crop import AutoCropDialog, finish_searches
from .cards import CARD_H, CARD_W, ITEM_ROLE, PIC_H, PIC_W, SHORT, CardDelegate, CardGrid
from .controls import AdjustRow, ModeSwitch, hide_bar_text, percent_text
from .editor_page import EditorPage
from .filling import ThumbFills
from .naming import saved_as_png
from .remember import Remember, edited_text
from .saving import (FileTypesBox, confirm_replace, hidden_too_text, left_out_text, say_none_there,
                     stored_file_types)
from .showing import FILTER_NOTE, Showing
from .workers import (CLOSE_WAIT_MS, MISSING, ImageItem, NextThumb, SaveAll, Unread, make_emitter, output_paths,
                      path_key, plan_captions, problem_list)

JPEG_MODE_KEY = "jpeg_mode"
OPEN_DIR_KEY = "last_open_dir"
SAVE_DIR_KEY = "last_save_dir"
FILE_FILTER = "Images (" + " ".join(f"*{e}" for e in sorted(imageio.IMAGE_EXTS)) + ")"


def _thumb_side() -> int:
    """Longest side a grid thumbnail needs: a card's picture area in the sharpest screen's pixels. At 100%
    scaling that's under half of THUMB_MAX_SIDE, so a long list takes about a quarter of the memory."""
    from PySide6.QtWidgets import QApplication

    dpr = max((s.devicePixelRatio() for s in QApplication.screens()), default=1.0)
    return max(64, min(config.THUMB_MAX_SIDE, math.ceil(max(PIC_W, PIC_H) * dpr)))


NEAR_SCREENS = 2  # cards this many screens above and below the visible ones keep their preview picture
MANY_ROWS = 20  # removing more cards than this at once is sped up while a filter is on
THUMB_KEYS = ("color",)  # thumbnails are too small to show JPEG blocks or fine detail (see _thumb_key)


def _is_junction(entry: os.DirEntry) -> bool:
    """True when the folder `entry` is a Windows junction. Python does not call a junction a symlink, so a walk
    follows it, and has to look out for one that leads back to a parent folder (_leads_back). Only folders are asked. Other reparse points (OneDrive placeholders) are not junctions."""
    try:
        return entry.is_junction()  # Python 3.12 and later
    except AttributeError:
        # Before 3.12: the reparse tag comes with the listing on Windows, so no extra look at the disk
        return getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0) == stat.IO_REPARSE_TAG_MOUNT_POINT


def _leads_back(entry: os.DirEntry, folder: str, followed: set[str]) -> bool:
    """True when the junction `entry` in `folder` must not be walked: it leads to a folder around it or to one that was
    walked already (`followed`, real paths), so the walk would go round until the path is too long. Else its target is
    noted in `followed`."""
    target = os.path.normcase(os.path.realpath(entry.path))
    here = os.path.normcase(os.path.realpath(folder))
    if target in followed or here == target or here.startswith(os.path.join(target, "")):
        return True
    followed.add(target)
    return False


def _images_in(folder: Path, stop=None) -> list[Path]:
    """Every picture file in the folder and its subfolders (not following folder symlinks; junctions are followed
    unless they lead back). The folder listing
    already says what is a file (rglob plus a look at each file took seconds for a few thousand pictures);
    a link counts when it leads to a file, as before. `stop`, an Event, ends the listing early (with what was
    found so far) when it is set: it is looked at between folders and between files."""
    found, todo = [], [folder]
    followed = {os.path.normcase(os.path.realpath(folder))}
    while todo:
        if stop is not None and stop.is_set():
            break
        folder_now = todo.pop()
        try:
            entries = list(os.scandir(folder_now))
        except OSError:  # unreadable subfolder: skipped, like rglob did
            continue
        for e in entries:
            if stop is not None and stop.is_set():
                return found
            try:
                if e.is_dir() and not e.is_symlink() and not (_is_junction(e) and _leads_back(e, folder_now, followed)):
                    todo.append(e.path)
                elif imageio.is_image(e.name) and e.is_file():
                    found.append(Path(e.path))
            except OSError:
                pass
    return found


def _thumb_key(it: ImageItem, globals_: dict) -> tuple:
    # Thumbnails are too small to show JPEG blocks or fine detail, so only color noise and painted areas affect them.
    key = "color", it.value("color", globals_), it.shadow_edit()
    edit = it.remove_edit()
    return key if edit is None else (*key, edit, it.fill_pending())


class RenderThumb(QRunnable):
    """One card's preview, made on a worker thread. It gets copies of what it needs (the thumbnail array is
    never changed in place, the settings are a new dict, a shadow edit can't change), so the window can go on
    changing the item. Emits ((item, key), QImage); the picture is made on the GUI thread, as QPixmap needs."""

    def __init__(self, it: ImageItem, key: tuple, settings: dict, emitter):
        super().__init__()
        self.it, self.key, self.settings, self.emitter = it, key, settings, emitter
        self.thumb, self.shadow = it.shown_thumb(), it.shadow_edit()

    def run(self):
        try:
            if self.it.removed:
                result = None
            else:
                result = imageio.to_qimage(process(self.thumb, self.settings, full_size=False, shadow=self.shadow))
        except Exception as e:  # noqa: BLE001 - the card keeps its old picture
            result = e
        self.thumb = None
        self.emitter.done.emit((self.it, self.key), result)
        # PySide6 now and then never frees a job that ends quickly, and with it went the picture taken off the list
        self.it = self.key = self.settings = self.shadow = self.emitter = None


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(config.APP_NAME)
        self.resize(1320, 900)
        self.setAcceptDrops(True)
        self.items: list[ImageItem] = []
        s = config.settings()
        self.globals = {k: config.stored_int(f"global/{k}", d, 0, 100) for k, (_, d) in ADJUSTMENTS.items()}
        self.mode = BEST if s.value(JPEG_MODE_KEY, BALANCED) == BEST and ai_jpeg.status() == ai_jpeg.READY \
            else BALANCED
        if self.mode == BEST:
            QThreadPool.globalInstance().start(ai_jpeg.warm_up_task())
        self._cards: dict[int, QListWidgetItem] = {}  # id(item) -> its grid entry
        self._known: dict[str, ImageItem] = {}  # resolved, lower-case path -> its picture, to skip repeats
        self._render_queue: deque[ImageItem] = deque()
        self._queued: set[int] = set()  # id()s in _render_queue
        self._render_timer = QTimer(self, interval=0, timeout=self._render_some)
        # Previews are made on threads of their own, so the window isn't held up by them (a painted shadow takes
        # ~70 ms a card) and loading thumbnails isn't kept waiting behind them. Only as many jobs as threads
        # are out at a time, so dragging a slider doesn't queue thousands of jobs that are out of date at once.
        self._render_pool = QThreadPool(self)
        self._render_pool.setMaxThreadCount(max(1, min(3, QThread.idealThreadCount() - 1)))
        self._in_flight: dict[int, tuple] = {}  # id(item) -> the key its running job makes
        self._render_emitter = make_emitter(self)
        self._render_emitter.done.connect(self._on_rendered)
        self.fills = ThumbFills(self)
        self._pool = QThreadPool(self)
        # Decoding is memory-bound: more threads than this mostly fight over memory and the disk.
        self._pool.setMaxThreadCount(max(1, min(4, QThread.idealThreadCount())))
        self._unread = Unread()  # one for each job in _pool
        self._emitter = make_emitter(self)
        self._emitter.done.connect(self._on_thumb)
        self._thumb_side = _thumb_side()
        self._saver: SaveAll | None = None
        self._crop_screen: AutoCropDialog | None = None  # while Auto crop is open
        self._copied: dict[str, int] | None = None  # the values Copy settings took, for Paste settings
        self._closing = False
        # Send to (see start_receiving): what other apps hand over is taken on a thread of its own, held here until
        # nothing is in the way, then added a few hundred pictures per turn of the event loop.
        self._recv_timer: QTimer | None = None
        self._intake = receive.Intake(lambda folder, stop: _images_in(folder, stop))
        self._intake.listed.connect(self._on_listed)
        self._arrived: list[receive.Incoming] = []
        self._adding: list[list] = []  # [what arrived, pictures still to add, how many were added]
        self._notes: list[str] = []
        self._add_timer = QTimer(self, interval=0, timeout=self._add_chunk)
        self._dialogs = 0  # system dialogs open: Qt does not always list those as modal windows
        self.remember = Remember(self)  # the list from last time: nothing until open_session()
        self._send_start = None  # opens the launcher's shortcut for Send to; None is Explorer (tests give their own)
        # Only the cards on screen and a couple of screens either side keep their preview picture (3,000 of
        # them took ~300 MB); the others are made again when they come near. Scrolling starts this, at most
        # every 40 ms (a timer that restarts on every scroll step would wait until the scrolling stops).
        self._near_timer = QTimer(self, singleShot=True, interval=40, timeout=self._update_near)

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.stack.addWidget(self._build_library())
        self.editor = EditorPage()
        self.editor.back.connect(self._show_library)
        self.editor.navigate.connect(self._navigate)
        self.editor.itemChanged.connect(self._on_item_changed)
        self.editor.modeRequested.connect(self._request_mode)
        self.editor.looked.connect(self.remember.looked)
        self.editor.filled.connect(lambda it: self._queue_render([it]))  # also when it was left meanwhile
        self.stack.addWidget(self.editor)
        self.filter_changed()  # the buttons and the counts as they start
        for b in self.findChildren(QPushButton):  # a click doesn't ring a button; Tab still reaches it
            b.setFocusPolicy(Qt.TabFocus)
        self.stack.currentWidget().setFocus()  # start on the content, not on the first button
        self.grid.verticalScrollBar().valueChanged.connect(self._near_changed)

    # ---- layout ----------------------------------------------------------
    def _build_library(self) -> QWidget:
        page = QWidget(objectName="Page")

        top = QFrame(objectName="TopBar")
        top.setProperty("compact", True)  # narrower buttons, so the bar fits a narrow window
        tl = QHBoxLayout(top)
        tl.setContentsMargins(16, 6, 16, 6)
        tl.setSpacing(6)
        self.logo = QLabel()
        self._update_logo()
        tl.addWidget(self.logo)
        tl.addWidget(QLabel("Image Preparer", objectName="PageTitle"))
        tl.addStretch(1)
        self.theme_btn = QPushButton(clicked=lambda: self.set_theme(not theme.is_dark()))
        self.theme_btn.setProperty("flat", True)
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.setToolTip("Switch between dark and light (Ctrl+Shift+L)")
        self._update_theme_button()
        QShortcut(QKeySequence("Ctrl+Shift+L"), self, lambda: self.set_theme(not theme.is_dark()))
        tl.addWidget(self.theme_btn)
        add =QPushButton(theme.icon("add"), "  Add images", clicked=self._browse)
        add.setToolTip("Pick photos to add (you can also drag photos or folders onto the window)")
        self.clear_btn = QPushButton(theme.icon("clear"), "  Clear", clicked=self._clear)
        self.save_btn = QPushButton(theme.icon("save", "#ffffff"), "  Save all…", clicked=self._save_all)
        self.save_btn.setProperty("primary", True)
        self.crop_btn = QPushButton(theme.icon("crop"), "  Auto crop…", clicked=self._auto_crop)
        self.crop_btn.setToolTip("Find something you describe (e.g. a face) in the selected pictures with AI, and crop "
                                 "them to it, or set the crop box yourself.\nCtrl+click or Shift+click to select; with "
                                 "none selected, every picture shown is used.")
        tl.addWidget(add)
        tl.addWidget(self.clear_btn)
        self.file_types = FileTypesBox()
        label = QLabel("File types", objectName="FieldLabel")  # above the box: beside it, the bar got too wide
        label.setBuddy(self.file_types)
        choice = QVBoxLayout()
        choice.setSpacing(1)
        choice.addWidget(label)
        choice.addWidget(self.file_types)
        tl.addLayout(choice)
        tl.addWidget(self.crop_btn)
        tl.addWidget(self.save_btn)

        tools = QFrame(objectName="ToolBar")
        grid = QGridLayout(tools)
        grid.setContentsMargins(16, 10, 16, 10)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(6)
        self.global_rows: dict[str, AdjustRow] = {}
        for r, key in enumerate(ADJUSTMENTS):
            row = AdjustRow(key)
            row.label.setText(f"{ADJUSTMENTS[key][0]}")
            row.set_value(self.globals[key])
            row.slider.setToolTip(row.slider.toolTip() + "\n\nApplies to every image that doesn't have its own value.")
            row.changed.connect(self._on_global)
            self.global_rows[key] = row
            grid.addWidget(row, r, 0)
        self.count_label = QLabel(objectName="Muted")
        self.mode_switch = ModeSwitch()
        self.mode_switch.set_mode(self.mode)
        self.mode_switch.requested.connect(self._request_mode)
        self.reset_all = QPushButton(theme.icon("reset"), "  Reset shown to global", clicked=self._reset_all)
        self.reset_all.setMinimumWidth(self.reset_all.sizeHint().width())  # its longest text (see filter_changed)
        self.zero_all = QPushButton(theme.icon("reset"), "  Set all to 0", clicked=self._zero_globals)
        self.zero_all.setToolTip("Move every global slider back to 0")
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.zero_all)
        buttons.addWidget(self.reset_all)
        grid.addWidget(self.count_label, 0, 1)
        grid.addWidget(self.mode_switch, list(ADJUSTMENTS).index("jpeg"), 1)
        grid.addLayout(buttons, len(ADJUSTMENTS) - 1, 1)
        self.showing = Showing(self)
        grid.addWidget(self.showing, len(ADJUSTMENTS), 0, 1, 2)
        grid.setColumnStretch(0, 1)

        self.grid = CardGrid()
        self.grid.setAccessibleName("Pictures")
        self.grid.setViewMode(QListView.IconMode)
        self.grid.setResizeMode(QListView.Adjust)
        self.grid.setMovement(QListView.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setGridSize(QSize(CARD_W, CARD_H))
        self.grid.setSpacing(0)
        self.grid.setSelectionMode(QListWidget.ExtendedSelection)
        self.grid.setMouseTracking(True)
        self.grid.setItemDelegate(CardDelegate(self))
        self.grid.setAcceptDrops(False)
        self.grid.viewport().setAcceptDrops(False)
        self.grid.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.grid.itemActivated.connect(lambda li: self._open(self.grid.row(li)))
        self.grid.itemClicked.connect(lambda li: self._open(self.grid.row(li)) if not self._modifiers() else None)
        self.grid.setContextMenuPolicy(Qt.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._grid_menu)
        for keys, do in ((QKeySequence.Delete, self._remove_selected), (QKeySequence.Copy, self._copy_settings),
                         (QKeySequence.Paste, self._paste_settings)):
            QShortcut(keys, self.grid, do, context=Qt.WidgetShortcut)

        self.drop_hint = QLabel(
            "Drag photos or folders here\n\nor click  Add images", objectName="DropHint", alignment=Qt.AlignCenter
        )
        self.body = QStackedWidget()
        hint_wrap = QWidget()
        hw = QVBoxLayout(hint_wrap)
        hw.setContentsMargins(40, 40, 40, 40)
        hw.addWidget(self.drop_hint)
        self.body.addWidget(hint_wrap)
        self.body.addWidget(self.grid)

        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(top)
        lay.addWidget(tools)
        lay.addWidget(self.body, 1)
        return page

    def _update_logo(self):
        pm = QPixmap(theme.logo_file())
        if not pm.isNull():
            self.logo.setPixmap(pm.scaledToHeight(30, Qt.SmoothTransformation))
        else:
            self.logo.setText("RulZ")

    def _update_theme_button(self):
        dark = theme.is_dark()
        self.theme_btn.setText("  Light mode" if dark else "  Dark mode")
        self.theme_btn.setIcon(theme.icon("sun" if dark else "moon", None, 16))

    def set_theme(self, dark: bool):
        """Switch dark/light right away and remember it."""
        from PySide6.QtWidgets import QApplication

        theme.save_choice(dark)
        if dark == theme.is_dark():
            return
        theme.apply(QApplication.instance(), dark)
        self._update_logo()
        self._update_theme_button()
        self.grid.viewport().update()
        self.editor.update()

    @staticmethod
    def _modifiers() -> bool:
        from PySide6.QtWidgets import QApplication

        return bool(QApplication.keyboardModifiers() & (Qt.ControlModifier | Qt.ShiftModifier))

    # ---- adding images ---------------------------------------------------
    def _browse(self):
        start = str(config.settings().value(OPEN_DIR_KEY, str(Path.home() / "Pictures")))
        self._dialogs += 1
        try:
            files, _ = QFileDialog.getOpenFileNames(self, "Add images", start, FILE_FILTER)
        finally:
            self._dialogs -= 1
        if files:
            config.settings().setValue(OPEN_DIR_KEY, str(Path(files[0]).parent))
            self.add_paths(files)

    def add_paths(self, paths, listed=False):
        """Add pictures, and the pictures in folders, to the list; how many were new. `listed`: `paths` are picture
        files already checked and listed (what another app handed over), so they are neither expanded nor asked of
        the disk again."""
        new, known, again = [], 0, []
        folders: dict = {}
        for path in (map(Path, paths) if listed else self._expand(paths)):
            key = path_key(path, folders)  # resolving each file would take ~2 ms a picture on Windows
            it = ImageItem(path, key=key)
            if not self.add_item(it):
                known += 1
                if self._known[key].absent:  # not found at the last look, and here it is given again
                    again.append(self._known[key])
                continue
            new.append(it)
        # Only now: thumbnails loading meanwhile kept this loop waiting for Python's lock, and the window with it (four
        # times as long for 5,000 pictures).
        self.load_thumbs(new)
        added = len(new)
        if again:
            self.remember.look(again)
        if added:
            self.list_changed()
            self.remember.changed()
        if not listed and (added or known):
            self.remember.acted()
            if added and self.showing.on:
                self.statusBar().showMessage(f"Added {receive.plural(added, 'picture')}. {FILTER_NOTE}", 10000)
        return added

    def add_item(self, it: ImageItem) -> bool:
        """Put a picture at the end of the list; False when it is in there already. Asks no disk, loads nothing."""
        if it.key in self._known:
            return False
        self.items.append(it)
        self._known[it.key] = it
        li = QListWidgetItem()
        li.setData(ITEM_ROLE, it)
        li.setData(Qt.AccessibleTextRole, it.path.name)  # the card is painted: it has no text of its own
        li.setToolTip(str(it.path))
        self.grid.addItem(li)
        self._cards[id(it)] = li
        self.showing.added(len(self.items) - 1, it)
        return True

    def load_thumbs(self, items):
        for it in items:
            self._unread.add(it)
            self._pool.start(NextThumb(self._unread, self._emitter, self._thumb_side))
        self._near_changed()  # those on screen may be the last in line

    def list_changed(self):
        """Pictures came or went, or turned out to be there or not: what the window says about them follows."""
        self._update_counts()
        self._update_position()
        self.grid.viewport().update()

    def _update_position(self):
        """The editor's "i / total", and Next and Previous."""
        if self.stack.currentWidget() is self.editor and self.editor.item is not None:
            row = self.grid.currentRow()
            self.editor.set_position(self.showing.place(row), self.showing.total())
            self.editor.prev_btn.setEnabled(self._row_beside(row, -1) is not None)
            self.editor.next_btn.setEnabled(self._row_beside(row, 1) is not None)

    # ---- the remembered list (remember.py) ----------------------------------------------------------------
    def open_session(self):
        """Bring the list from last time back and remember this one from now on. Called by the app before anything is
        added, never by the constructor: a window made by a test or a script reads and writes nothing."""
        self.remember.open()

    def item_of(self, key: str) -> ImageItem | None:
        return self._known.get(key)

    def set_key(self, it: ImageItem, key: str):
        if self._known.get(it.key) is it:
            del self._known[it.key]
        it.key = key
        self._known[key] = it

    def set_tip(self, it: ImageItem, text: str):
        li = self._cards.get(id(it))
        if li is not None and li.toolTip() != text:
            li.setToolTip(text)

    def drop_items(self, items):
        self._remove_rows([self.grid.row(self._cards[id(it)]) for it in items if id(it) in self._cards])

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == QEvent.ActivationChange and self.isActiveWindow() and hasattr(self, "remember"):
            self.remember.look_again()

    @staticmethod
    def _expand(paths):
        for raw in paths:
            p = Path(raw)
            if imageio.is_image(p) and p.is_file():  # first, so the disk is asked once about a picture, not twice
                yield p
            elif p.is_dir():
                yield from sorted(_images_in(p))

    # ---- Send to: pictures handed over by other RulZ apps -------------------------------------------------
    def start_receiving(self, interval_ms: int = 2000) -> bool:
        """Look in this app's inbox now and every 2 seconds (docs/send-to-contract.md). Called by the app once the
        window is up, never by the constructor: a window made by a test or a script looks nowhere. False when this
        process has no send folder."""
        if self._recv_timer is not None or not rulz_sendto.can_receive():
            return self._recv_timer is not None
        self._recv_timer = QTimer(self, interval=interval_ms, timeout=self._recv_tick)
        self._recv_timer.start()
        QTimer.singleShot(0, self._recv_tick)
        return True

    def _recv_tick(self):
        if self._closing:
            return
        if self._adding and not self._add_timer.isActive() and not self._busy():
            self._add_timer.start()  # paused by a dialog or a save: go on now
        self._apply_arrivals()
        if self.remember.may_receive():  # else the window that keeps the list takes them
            self._intake.look()  # takes what is there at once, busy or not, and never waits for a listing

    def _on_listed(self, inc):
        if self._closing:
            return  # taken, but the window is going: closeEvent has its pictures from unheard()
        self._intake.heard(inc)
        self._arrived.append(inc)
        self._apply_arrivals()

    def _busy(self) -> bool:
        """Something is going on that what arrived must not break into: a save, a dialog, a menu."""
        from PySide6.QtWidgets import QApplication

        return (self._saver is not None or self._dialogs > 0 or QApplication.activeModalWidget() is not None
                or QApplication.activePopupWidget() is not None)

    def _apply_arrivals(self):
        if self._closing or not self._arrived or self._busy():
            return
        forward = not all(inc.background for inc in self._arrived)  # all sent by apps an agent is testing: stay behind
        if self.remember.must_ask(self._arrived):
            self._bring_forward()
            forward = False
            self._dialogs += 1  # what comes in meanwhile waits, and goes the same way: one question for all
            try:
                fresh = self.remember.ask_start_fresh(self._arrived)
            finally:
                self._dialogs -= 1
            if self._closing:
                return
            if fresh:
                if self.stack.currentWidget() is self.editor:
                    self._show_library()
                self._adding.clear()  # what is left of an earlier one goes with the old list
                self._clear_list()
        batch, self._arrived = self._arrived, []
        for inc in batch:
            if inc.problem:
                self._notes.append(inc.problem)
            else:
                self._adding.append([inc, list(inc.paths), 0])
        if forward:
            self._bring_forward()
        if self._adding:
            self._add_timer.start()
        else:
            self._flush_notes()

    def _add_chunk(self):
        if self._closing or not self._adding or self._busy():
            self._add_timer.stop()  # nothing left, or a dialog or a save came up: the next look goes on
            return
        job = self._adding[0]
        chunk, job[1] = job[1][:receive.ADD_CHUNK], job[1][receive.ADD_CHUNK:]
        job[2] += self.add_paths(chunk, listed=True)
        if job[1]:
            return
        self._adding.pop(0)
        self._notes.append(receive.message(job[0], job[2]))
        if not self._adding:
            self._add_timer.stop()
            self._flush_notes()

    def _flush_notes(self):
        if self._notes:
            if self.showing.on:
                self._notes.append(FILTER_NOTE)
            self.statusBar().showMessage("  ".join(self._notes), 20000)
            self._notes = []

    def _bring_forward(self):
        """Raise the window; Windows may only flash its taskbar button instead of taking the focus. Whether to is decided by
        the hand-over (`background`), not by this copy's own RULZ_BACKGROUND: a copy the launcher started for an agent's
        test still comes forward for a send of the user's own."""
        from PySide6.QtWidgets import QApplication

        if self.isMinimized():
            self.setWindowState(self.windowState() & ~Qt.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
        QApplication.alert(self, 0)

    def _on_thumb(self, it: ImageItem, result):
        if isinstance(result, Exception):
            it.error = str(result)
            it.why = result.why if isinstance(result, heif.Missing) else ""
        else:
            it.thumb, it.error, it.why = result, None, ""
            it.filled = it.unfilled = None  # that was of the file as it was
            if it.remove is not None:
                it.preview_key = None
            self._queue_render([it])
            if it.drop_misfit():
                self.remember.box_dropped()
                self._update_counts()
                if self._crop_screen is not None:
                    self._crop_screen.box_gone(it)
        self.remember.stamp_learnt(it)
        self.showing.learnt(it)
        self._refresh_card(it)

    # ---- drag & drop -----------------------------------------------------
    def _drop_paths(self, e) -> list[str]:
        if not e.mimeData().hasUrls():
            return []
        out = []
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            # the name first: asking the disk about each of thousands of dragged pictures held the window up
            if p and (imageio.is_image(p) or Path(p).is_dir()):
                out.append(p)
        return out

    def _set_drop_active(self, on: bool):
        self.drop_hint.setProperty("active", on)
        self.drop_hint.style().unpolish(self.drop_hint)
        self.drop_hint.style().polish(self.drop_hint)

    def dragEnterEvent(self, e):
        if self._drop_paths(e):
            e.acceptProposedAction()
            self._set_drop_active(True)

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dragLeaveEvent(self, e):
        self._set_drop_active(False)

    def dropEvent(self, e):
        self._set_drop_active(False)
        paths = self._drop_paths(e)
        if paths:
            e.acceptProposedAction()
            if not self.add_paths(paths):
                self.statusBar().showMessage("No new images in what you dropped", 4000)

    def showEvent(self, e):
        super().showEvent(e)
        self._near_changed()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._near_changed()

    # ---- previews --------------------------------------------------------
    def _near_changed(self, *_):
        if not self._closing and not self._near_timer.isActive():
            self._near_timer.start()

    def _near_items(self) -> set[int] | None:
        """id()s of the cards that keep a preview picture: those on screen and NEAR_SCREENS screens either side,
        and the picture open in the editor. None when the grid can't say yet (not laid out): every card then, or with
        a filter on those it shows, never the hidden ones."""
        rows = self._visible_rows(self.grid.viewport().rect())
        if rows is None:
            if not self.showing.on:
                return None
            near = set(map(id, self.showing.items()))
        else:
            lo, hi = rows
            margin = (hi - lo + 1) * NEAR_SCREENS
            near = set(map(id, self.showing.between(lo - margin, hi + margin)))
        if self.editor.item is not None:
            near.add(id(self.editor.item))
        return near

    def _update_near(self):
        """After the view moved: let go of the preview pictures of cards that are far away (preview_key goes
        too, or the card would never be made again) and make those that came near and aren't up to date."""
        near = self._near_items()
        if near is None or self._closing:
            return
        due, unread = [], []
        for it in self.items:
            if id(it) in near:
                if it.thumb is None:
                    unread.append(it)
                elif it.preview_key != _thumb_key(it, self.globals):
                    due.append(it)
                if it.remove is not None:
                    self.fills.want(it)
            elif it.preview is not None:
                it.preview = it.preview_key = None
        if unread:  # in list order, a card far down a list of thousands stayed empty for up to a minute
            self._unread.first(unread)
            self._unread.first(self._on_screen(unread))
        if due:
            self._queue_render(due)

    def _queue_render(self, items):
        items = [it for it in items if it.thumb is not None and id(it) in self._cards]
        if len(items) > 1:
            # The cards on screen first, also ones still waiting further back from an earlier change: while a
            # slider was dragged they went to the end of the queue and showed the old value the longest.
            shown = self._on_screen(items)
            if shown:
                ids = set(map(id, shown))
                if ids & self._queued:
                    self._render_queue = deque(it for it in self._render_queue if id(it) not in ids)
                self._render_queue.extendleft(reversed(shown))
                self._queued |= ids
        new = [it for it in items if id(it) not in self._queued]
        self._render_queue.extend(new)
        self._queued.update(map(id, new))
        if self._render_queue:
            self._render_timer.start()

    def _on_screen(self, items) -> list[ImageItem]:
        """Those of `items` whose card shows in the grid, in the order given. visualItemRect for each of 3,000
        queued cards took ~20 ms a slider step, so the rows on screen are found once (the cards at the
        viewport's left edge) and only the cards in them are asked."""
        view = self.grid.viewport().rect()
        rows = self._visible_rows(view)
        if rows is None:  # not found (no card at the edges): ask every card, as before
            return [it for it in items if view.intersects(self.grid.visualItemRect(self._cards[id(it)]))]
        lo, hi = rows
        wanted = {id(it) for it in items}
        on_screen = {id(it) for it in self.showing.between(lo, hi)
                     if id(it) in wanted and view.intersects(self.grid.visualItemRect(self._cards[id(it)]))}
        return [it for it in items if id(it) in on_screen]

    def _visible_rows(self, view) -> tuple[int, int] | None:
        """(first, last) card that can show in the viewport, counted among the shown ones (Showing.between), or None.
        The first card on screen is the leftmost one in the top row, the last is at most a row's width after the
        leftmost card of the bottom row; a point can fall below the last card (a short list, or the end of the list),
        so the bottom probe moves up a card height at a time."""
        grid, n = self.grid, self.showing.total()
        top = grid.indexAt(view.topLeft())
        if not top.isValid():
            return None
        y = view.bottom()  # the last pixel row counts: a card can show only by its edge
        while y >= view.top():
            bottom = grid.indexAt(QPoint(view.left(), y))
            if bottom.isValid():
                break
            y -= CARD_H // 2
        else:
            return None
        per_row = view.width() // CARD_W + 1  # one more than fits: the margin only costs a few asks
        return self.showing.place(top.row()), min(n - 1, self.showing.place(bottom.row()) + per_row)

    def _render_some(self):
        """Hand the next cards in the queue to the worker threads, as many as there are free. A card stays in
        the queue until its picture has arrived (so a result that is out of date by then just leaves it
        there for the next round)."""
        deadline = time.perf_counter() + 0.025
        free = self._render_pool.maxThreadCount() - len(self._in_flight)
        near = self._near_items()
        waiting = []  # in the queue's order: running ones, and those started now
        while self._render_queue and free > 0 and time.perf_counter() < deadline:
            it = self._render_queue.popleft()
            if id(it) in self._in_flight:
                waiting.append(it)
                continue
            key = _thumb_key(it, self.globals)
            gone = it.removed or id(it) not in self._cards or near is not None and id(it) not in near
            if it.remove is not None and not gone:
                self.fills.want(it)
            if gone or it.preview_key == key:
                self._queued.discard(id(it))  # gone, showing the right picture already, or far from the view
                continue
            self._in_flight[id(it)] = key
            self._render_pool.start(RenderThumb(it, key, it.settings(self.globals), self._render_emitter))
            waiting.append(it)
            free -= 1
        self._render_queue.extendleft(reversed(waiting))
        if free <= 0 or not self._render_queue or all(id(it) in self._in_flight for it in self._render_queue):
            self._render_timer.stop()  # a finished job starts it again

    def _on_rendered(self, ident, result):
        it, key = ident
        if self._in_flight.get(id(it)) == key:
            del self._in_flight[id(it)]
        if self._closing:
            return
        current = not it.removed and id(it) in self._cards and _thumb_key(it, self.globals) == key
        if current:
            near = self._near_items()
            if near is not None and id(it) not in near:
                current = False  # scrolled far away while it was made: made again when it comes near
        if current and isinstance(result, Exception):
            # the card keeps its old picture; marked done for this value, or it would be tried again forever
            it.preview_key = key
            self._queued.discard(id(it))
            try:
                self._render_queue.remove(it)
            except ValueError:
                pass
        elif current and result is not None:  # not changed again meanwhile
            it.preview = QPixmap.fromImage(result)
            it.preview_key = key
            if id(it) in self._queued:
                self._queued.discard(id(it))
                try:
                    self._render_queue.remove(it)
                except ValueError:
                    pass
            self._refresh_card(it)
        if self._render_queue:
            self._render_timer.start()

    def _refresh_card(self, it: ImageItem):
        li = self._cards.get(id(it))
        if li is not None:
            self.grid.update(self.grid.indexFromItem(li))

    # ---- settings --------------------------------------------------------
    def _on_global(self, key: str, v: int):
        self.globals[key] = v
        config.settings().setValue(f"global/{key}", v)
        self.remember.acted()
        if key in THUMB_KEYS:  # the others only change the cards' badges
            self._queue_render([it for it in self.items if key not in it.custom])
        self.grid.viewport().update()
        self.editor.set_globals(self.globals, self.mode)

    def _zero_globals(self):
        changed = [key for key in ADJUSTMENTS if self.globals[key] != 0]
        if not changed:
            return
        for key in changed:
            self.globals[key] = 0
            self.global_rows[key].set_value(0)
            config.settings().setValue(f"global/{key}", 0)
        self.remember.acted()
        changed = [k for k in changed if k in THUMB_KEYS]
        self._queue_render([it for it in self.items if any(k not in it.custom for k in changed)])
        self.grid.viewport().update()
        self.editor.set_globals(self.globals, self.mode)

    def _request_mode(self, mode: str):
        if mode == BEST:
            if not ensure_ready(self):
                mode = BALANCED
            elif self.mode != BEST:
                QThreadPool.globalInstance().start(ai_jpeg.warm_up_task())  # load the model before it's needed
        if mode == BALANCED:
            ai_jpeg.release()  # hand its GPU memory back; switching back loads it again
        self.mode = mode
        config.settings().setValue(JPEG_MODE_KEY, mode)
        self.mode_switch.set_mode(mode)
        self.editor.set_globals(self.globals, mode)

    def _on_item_changed(self, it: ImageItem):
        self._queue_render([it])
        self._refresh_card(it)
        self._update_counts()
        self._edited()

    def _edited(self):
        """The user changed pictures or the list: it is written down, and it is theirs again (see Remember)."""
        self.remember.changed()
        self.remember.acted()

    def _reset_all(self):
        """Every picture that shows: what a filter hides is never changed unseen."""
        items = list(self.showing.items())
        for it in items:
            it.custom.clear()
        self._edited()
        self._queue_render(items)
        self.grid.viewport().update()
        self._update_counts()

    def _update_counts(self):
        n = len(self.items)
        custom = sum(1 for it in self.items if it.custom)
        gone = sum(1 for it in self.items if it.state == MISSING)
        self.body.setCurrentIndex(1 if n else 0)
        self.count_label.setText(f"{n} image{'s' * (n != 1)}" + (f"  ·  {custom} custom" if custom else "")
                                 + (f"  ·  {gone} not found" if gone else ""))
        self.save_btn.setEnabled(n > 0)
        self.crop_btn.setEnabled(n > 0)
        self.clear_btn.setEnabled(n > 0)
        self.showing.update_count()
        self.showing.soon()  # after any change of the list or of a value: something may match its filter now

    def filter_changed(self):
        """Another filter was chosen: the buttons that go by it say so."""
        on = self.showing.on
        self.reset_all.setText("  Reset shown to global" if on else "  Reset all to global")
        self.reset_all.setToolTip("Clear the own settings of the images shown, so they follow the global sliders. The "
                                  "hidden ones keep theirs." if on else
                                  "Clear every image's own settings so all follow the global sliders")
        self._update_counts()

    def shown_changed(self):
        """Cards were hidden or shown: the previews and the editor's "i / total" follow."""
        self._near_changed()
        self._update_position()

    def editing(self) -> bool:
        return self.stack.currentWidget() is self.editor

    # ---- the cards' menu -------------------------------------------------
    def _selected(self) -> list[ImageItem]:
        """The selected pictures that show, in the list's order."""
        rows = sorted(i.row() for i in self.grid.selectionModel().selectedIndexes())
        return [self.items[row] for row in rows if not self.items[row].hidden]

    def _grid_menu(self, pos):
        li = self.grid.itemAt(pos)
        if li is None:
            return
        if not li.isSelected():
            self.grid.setCurrentItem(li)
        m = self._card_menu(li)
        m.exec(self.grid.viewport().mapToGlobal(pos))
        m.deleteLater()  # a child of the window: kept until it closed otherwise, one more per right-click

    def _card_menu(self, li: QListWidgetItem) -> QMenu:
        m = QMenu(self)
        m.addAction("Open", lambda: self._open(self.grid.row(li)))
        rows = self.grid.selectedItems()
        n = len(rows)
        m.addSeparator()
        # The keys are text only: they belong to the grid's own shortcuts
        m.addAction("Copy settings\tCtrl+C", self._copy_settings).setEnabled(n == 1)
        m.addAction(f"Paste settings ({n})\tCtrl+V", self._paste_settings).setEnabled(self._copied is not None)
        if any(r.data(ITEM_ROLE).custom for r in rows):
            m.addAction("Use global settings", lambda: self._reset_rows(rows))
        m.addSeparator()
        m.addAction(theme.icon("crop"), f"Auto crop ({n})…", self._auto_crop)
        m.addAction(theme.icon("save"), f"Save selected ({n})…", self._save_selected)
        m.addSeparator()
        m.addAction(theme.icon("delete"), f"Remove from list ({n})", self._remove_selected)
        return m

    def _copy_settings(self):
        """Take the values one picture has now, its own or the global ones. Painted areas and the crop box belong to
        their picture. The copy is kept in the window: the clipboard stays as it is."""
        items = self._selected()
        if len(items) != 1:
            self.statusBar().showMessage("Select one picture to copy its settings.", 6000)
            return
        it, = items
        self._copied = it.settings(self.globals)
        text = f"Copied the settings of {it.path.name}: {self._copied_text()}."
        painted = it.painted
        if painted and it.box:
            text += " Its painted areas and its crop box are not copied: they stay with their picture."
        elif painted:
            text += " Its painted areas are not copied: they stay with their picture."
        elif it.box:
            text += " Its crop box is not copied: it stays with its picture."
        self.statusBar().showMessage(text, 10000)

    def _copied_text(self) -> str:
        return ", ".join(f"{SHORT[k]} {v}" for k, v in self._copied.items())

    def _paste_settings(self):
        items = self._selected()
        if self._copied is None or not items:
            self.statusBar().showMessage("Copy the settings of a picture first (Ctrl+C)." if self._copied is None else
                                         "Select the pictures to paste the settings on.", 6000)
            return
        for it in items:
            it.custom.update(self._copied)
        self._edited()
        self._queue_render(items)
        self.grid.viewport().update()
        self._update_counts()
        text = f"Pasted on {receive.plural(len(items), 'picture')}: {self._copied_text()}."
        self.statusBar().showMessage(text, 10000)

    def _reset_rows(self, rows):
        # The menu was open: the look-alikes can have come in meanwhile and hidden some
        items = [it for it in (li.data(ITEM_ROLE) for li in rows) if not it.hidden]
        for it in items:
            it.custom.clear()
        self._edited()
        self._queue_render(items)
        self.grid.viewport().update()
        self._update_counts()

    # ---- removing --------------------------------------------------------
    def _remove_selected(self):
        items = self._selected()
        edited = sum(1 for it in items if it.edited)
        if edited and QMessageBox.question(
                self, "Remove from list", f"Remove {receive.plural(len(items), 'picture')} from the list?\n"
                f"(Files on disk are not touched.)\n\n{edited_text(edited)}",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        # asked after the question: the list can have changed while it was open
        rows = [self.grid.row(self._cards[id(it)]) for it in items if id(it) in self._cards]
        if rows:
            self.grid.clearSelection()  # all of it goes, and Qt is slow in taking a scattered one apart
            self._remove_rows(rows)
            self._edited()

    def _remove_rows(self, rows):
        # Qt takes each card out about 30 times slower while many are hidden: all show for a moment, unseen
        unhide = self.showing.on and len(rows) > MANY_ROWS
        if unhide:
            for row in range(len(self.items)):
                self.grid.setRowHidden(row, False)
        for row in sorted(rows, reverse=True):
            it = self.grid.takeItem(row).data(ITEM_ROLE)
            it.removed = True  # its thumbnail, if still waiting to load, isn't loaded
            del self.items[row]  # the grid and self.items keep the same order
            self._cards.pop(id(it), None)
        if unhide:
            for row, it in enumerate(self.items):
                self.grid.setRowHidden(row, it.hidden)
        self._known = {k: it for k, it in self._known.items() if id(it) in self._cards}
        self._render_queue = deque(it for it in self._render_queue if id(it) in self._cards)
        self._queued = set(map(id, self._render_queue))
        self.showing.removed()
        self._update_counts()
        self._near_changed()  # cards that were far away may have moved into view without a scroll

    def _clear(self):
        if not self.items:
            return
        text = "Remove all images from the list?\n(Files on disk are not touched.)"
        hidden = self.showing.hidden_among(self.items)
        if hidden:
            text += f"\n\nAlso the {f'{hidden} ' if hidden > 1 else 'one '}the filter hides."
        edited = sum(1 for it in self.items if it.edited)
        if edited:
            text += "\n\n" + edited_text(edited)
        if QMessageBox.question(self, "Clear list", text, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return
        self._clear_list()

    def _clear_list(self):
        # Thumbnails still waiting to load are dropped: with thousands queued, the pictures added next waited
        # for all of them.
        self._pool.clear()
        self._unread.clear()
        self._render_pool.clear()
        self._in_flight.clear()  # cleared jobs never report; the running ones do, and are ignored
        for it in self.items:
            it.removed = True
        self.grid.clear()
        self.items.clear()
        self._cards.clear()
        self._known.clear()
        self._render_queue.clear()
        self._queued.clear()
        self.fills.clear()
        self.remember.forget_checks()
        self.showing.cleared()  # updates the counts
        self._edited()

    # ---- editor ----------------------------------------------------------
    def _open(self, row: int):
        if not 0 <= row < len(self.items):
            return
        it = self.grid.item(row).data(ITEM_ROLE)
        if self.stack.currentWidget() is self.editor and self.editor.item is it:
            return  # a double-click lands here twice
        if it.absent:
            text = "{} isn't there now. Looking for it again…" if it.state == MISSING else "Still looking for {}…"
            self.statusBar().showMessage(text.format(it.path.name), 6000)
            self.remember.look([it])
            return
        self.grid.setCurrentRow(row)
        self.fills.rest()
        self.editor.open(it, self.showing.place(row), self.showing.total(), self.globals, self.mode)
        self.stack.setCurrentWidget(self.editor)
        self._update_position()

    def _row_beside(self, row: int, delta: int) -> int | None:
        """The next shown row in that direction whose picture is there, or None."""
        row += delta
        while 0 <= row < len(self.items):
            if not self.items[row].absent and not self.items[row].hidden:
                return row
            row += delta
        return None

    def _navigate(self, delta: int):
        row = self._row_beside(self.grid.currentRow(), delta)
        if row is not None:
            self._open(row)

    def _show_library(self):
        # Opening a picture selects it (the click that opens it, and the arrow keys in the editor). Left that
        # way, Auto crop would only take that one picture instead of all of them with nothing selected.
        selected = self.grid.selectedItems()
        if len(selected) == 1 and selected[0].data(ITEM_ROLE) is self.editor.item:
            self.grid.clearSelection()
        self.editor.close_image()
        self.stack.setCurrentIndex(0)
        self.showing.editor_left()
        self.grid.setFocus()
        self.fills.try_again()  # the brush may have been set up there
        self.fills.go()
        self._near_changed()  # the window may have been resized while the grid was hidden

    # ---- auto crop -------------------------------------------------------
    def _auto_crop(self):
        asked = self._selected() or list(self.showing.items())
        if not asked:
            self.statusBar().showMessage("No picture shows with this filter. Set Show to All first.", 6000)
            return
        items = self._there(asked, "Auto crop")
        if not items:
            return
        # Load the model while the screen opens, when it is there and there is something to look for in a picture
        if any(it.box is None for it in items) and ai_mask.status() == ai_mask.READY:
            QThreadPool.globalInstance().start(ai_mask.warm_up_task())
        dlg = AutoCropDialog(items, self.globals, self.mode, self, library=self.items,
                             left_out=len(asked) - len(items))
        dlg.boxChanged.connect(self._on_box)
        self._crop_screen = dlg
        self.fills.rest()
        try:
            dlg.exec()
        finally:
            self._crop_screen = None
        self.fills.try_again(all_=dlg.cropped)
        self.fills.go()
        self._near_changed()
        if dlg.cropped:
            self.remember.acted()
        self.file_types.refresh()  # it may have been changed on that screen
        dlg.deleteLater()  # it's the window's child: kept, with every picture's mask, until the app closed

    def _on_box(self, it: ImageItem):
        """A picture's crop box was set, changed or removed in Auto crop."""
        self._refresh_card(it)
        self._update_counts()
        self._edited()

    # ---- saving ----------------------------------------------------------
    def _still_saving(self) -> bool:
        """True (and says so) while a cancelled save finishes its last picture. Cancel closes the progress window
        at once; a second save then took the place of the running thread, and Qt ended the whole app."""
        if self._saver is None or not self._saver.isRunning():
            return False
        self.statusBar().showMessage("The save you cancelled is still finishing its last picture. Try again in a "
                                     "moment.", 6000)
        return True

    def _there(self, asked: list[ImageItem], title: str) -> list[ImageItem]:
        """Those of `asked` whose files are there now. When none is, that is said, and they are looked for again."""
        items = [it for it in asked if not it.absent]
        if asked and not items:
            self.remember.look(asked)
            say_none_there(self, title)
        return items

    def _needs_ai(self, items) -> bool:
        return self.mode == BEST and any(it.value("jpeg", self.globals) for it in items)

    def _set_up_for(self, items, asked=()) -> bool:
        """Before a save: whether the AI that these pictures need is there. If not, its setup is offered, unless it was
        for the pictures `asked`. Declined: nothing is saved, as a picture with its watermark must not pass for done."""
        if self._needs_ai(items) and not self._needs_ai(asked) and not ensure_ready(self):
            return False
        if any(it.remove_edit() for it in items) and not any(it.remove_edit() for it in asked):
            if not ensure_remove_ready(self):
                return False
            self.fills.try_again()  # it may be there only now
        return True

    def _save_all(self):
        """Every picture of the list, also those a filter hides (which is said first)."""
        self._save("Save all", "Save all processed images to…", lambda: self.items)

    def _save_selected(self):
        picked = self._selected()
        n = len(picked)
        self._save("Save selected", f"Save {f'the {n} selected images' if n > 1 else 'the selected image'} to…",
                   lambda: [it for it in picked if not it.removed])

    def _save(self, title: str, ask: str, wanted):
        """Save the pictures `wanted()` gives, asked again after the folder was picked. The names of the others in the
        list are kept free: none of their files is written over."""
        if not wanted() or self._still_saving():
            return
        items = self._there(wanted(), title)
        if not items:
            return
        if not self._set_up_for(items):
            return
        start = str(config.settings().value(SAVE_DIR_KEY, "") or items[0].path.parent)
        self._dialogs += 1
        try:
            out = QFileDialog.getExistingDirectory(self, ask, start)
        finally:
            self._dialogs -= 1
        if not out:
            return
        config.settings().setValue(SAVE_DIR_KEY, out)
        out_dir = Path(out)
        asked, items = items, self._there(wanted(), title)  # one can have come back while the folder was picked
        if not items or not self._set_up_for(items, asked):
            return
        self._dialogs += 1  # what another app sends meanwhile waits
        try:
            as_png = saved_as_png(self, title, items)
        finally:
            self._dialogs -= 1
        if as_png is None or self._closing:  # nothing would wait for the save, or could cancel it
            return
        saving = set(map(id, items))
        left_out = len(wanted()) - len(items)
        others = [it for it in self.items if id(it) not in saving]  # also those not there now: they may come back
        dests = output_paths(items, out_dir, others, stored_file_types(), as_png)
        # The folder of one that isn't there now isn't listed (its drive may be dead); output_paths keeps its name free
        captions = plan_captions(items, dests, out_dir, [it.path for it in others if not it.absent])
        if not confirm_replace(self, dests, captions, hidden_too_text(len(items), self.showing.hidden_among(items))):
            return
        if self._still_saving():
            return
        jobs = [(it.path, d, it.settings(self.globals), it.shadow_edit()) for it, d in zip(items, dests)]

        dlg = QProgressDialog("Saving…", "Cancel", 0, len(jobs), self)
        dlg.setWindowTitle(title)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setMinimumWidth(420)
        hide_bar_text(dlg)
        saver = SaveAll(jobs, self.mode)
        saver.captions = captions
        saver.as_png = {d for it, d in zip(items, dests) if it in as_png}
        saver.removed = {d: edit for it, d in zip(items, dests) if (edit := it.remove_edit())}

        current = {"name": "", "done": 0}

        def label() -> str:
            # Best quality on the CPU takes minutes a picture; without a word the batch looks stuck.
            warning = cpu_warning() if self._needs_ai(items) else ""
            return (f"Saving {current['name']}…{percent_text(current['done'], len(jobs))}"
                    + (f"\n{warning}" if warning else ""))

        def progress(i: int, name: str):
            dlg.setValue(i)
            current["done"] = i
            if name:
                current["name"] = name
                dlg.setLabelText(label())

        saver.progress.connect(progress)
        # The model's device is known only once it has loaded, which can be after the first picture was announced.
        relabel = QTimer(dlg, interval=1000, timeout=lambda: current["name"] and dlg.setLabelText(label()))
        relabel.start()
        dlg.canceled.connect(saver.cancel)
        cancelled = {"yes": False}  # the dialog forgets it was cancelled once the saver's last progress resets it
        dlg.canceled.connect(lambda: cancelled.update(yes=True))

        def finished(saved, errors):
            saver.wait()  # its last signal came from inside run(): the thread must have ended before it is let go
            relabel.stop()
            dlg.reset()
            for part in (ai_jpeg, remove):  # their models, if they were used; the editor loads them again when needed
                part.release()
            if saved:
                self.remember.acted()
            if self._closing:  # queued before the application's quit: no message after the window has gone
                return
            msg = f"Saved {saved} of {receive.plural(len(jobs), 'picture')} to\n{out_dir}" + captions.summary()
            msg += left_out_text(left_out)
            if errors:
                msg += problem_list(errors)
            if cancelled["yes"]:
                msg += "\n\nYou cancelled, so the pictures after the last one saved are not in the folder."
            # Send to: only when something was saved, and only when the suite launcher is there
            can_send = saved > 0 and rulz_sendto.available()
            if can_send and (errors or cancelled["yes"] or left_out):
                msg += "\n\nThe folder is incomplete. Send to Training Captioner sends the whole folder."
            box = QMessageBox(QMessageBox.Warning if errors else QMessageBox.Information, title, msg, parent=self)
            open_btn = box.addButton("Open folder", QMessageBox.ActionRole)
            send_btn = box.addButton("Send to Training Captioner", QMessageBox.ActionRole) if can_send else None
            if send_btn is not None:
                send_btn.setToolTip("Opens the whole folder in RulZ Training Captioner: also files that were "
                                    "already in it before this save.")
            box.addButton(QMessageBox.Ok)
            box.setDefaultButton(QMessageBox.Ok)  # Enter closes the box; sending is always a deliberate click
            box.exec()
            clicked = box.clickedButton()
            opened = clicked is open_btn
            box.deleteLater()
            dlg.deleteLater()
            if send_btn is not None and clicked is send_btn:
                self._send_to_captioner(out_dir)
            if opened:
                from PySide6.QtCore import QUrl
                from PySide6.QtGui import QDesktopServices

                QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_dir)))
            if self._saver is saver:
                self._saver = None
            self.fills.try_again(all_=True)
            self.fills.go()
            saver.deleteLater()  # its signals hold this function, which holds it: never freed, one more per save

        saver.finished_all.connect(finished)
        self._saver = saver
        self.fills.rest()  # a save uses the memory and the model; it fills the same pictures anyway
        saver.start()

    def _send_to_captioner(self, folder: Path):
        """Ask the launcher to open the folder in Training Captioner: it asks first, and nothing is moved or copied."""
        try:
            rulz_sendto.send(receive.APP_ID, "training-captioner", "folder", [str(Path(folder))], start=self._send_start)
        except rulz_sendto.SendError as e:
            QMessageBox.warning(self, "Send to Training Captioner", str(e))
            return
        self.statusBar().showMessage("Asked the launcher to open this in Training Captioner", 10000)

    def closeEvent(self, e):
        self._closing = True  # Save all's "Saved…" message, even one already queued, isn't shown any more
        if self._recv_timer is not None:
            self._recv_timer.stop()
        self._add_timer.stop()
        # Taken from the inbox but not in the list yet: remembered with it, so they are there at the next start
        waiting = [p for job in self._adding for p in job[1]]
        waiting += [p for inc in self._arrived if not inc.problem for p in inc.paths]
        self._arrived.clear()
        self._adding.clear()
        self.remember.closing(waiting)  # before anything that can take long
        if self._saver is not None and self._saver.isRunning():
            self._saver.cancel()
            self._saver.wait()
        # The inbox workers are told to stop and given about a second: one stuck on a disconnected drive is left
        # behind (a daemon thread that emits nothing), so closing never hangs on it.
        self._intake.stop()
        self.remember.close(waiting, self._intake.unheard())
        self.showing.stop()
        self.editor.close_image()  # what is filled there stops too, while the others are waited for
        self.fills.stop()
        finish_searches()  # Auto crop searches still ending after their screen closed
        finish_downloads()  # and AI downloads cancelled a moment ago
        self._render_timer.stop()
        self._pool.clear()
        self._unread.clear()
        self._render_pool.clear()
        self._pool.waitForDone(CLOSE_WAIT_MS)  # running thumbnail loads, but not one that hangs
        self._render_pool.waitForDone()
        self.editor.shutdown()
        # A warm-up still waiting on the global thread pool then does nothing, and one that is running drops its
        # model as soon as it is done, instead of keeping it for the rest of the exit. (A running warm-up can't
        # be cut short: PyTorch's import, most of the wait, isn't interruptible.)
        for release in (ai_jpeg.release, ai_mask.release, remove.release):
            try:
                release()
            except Exception:  # noqa: BLE001 - while PyTorch is half imported (a warm-up under way) its
                pass  # cuda module isn't there yet; closing must still go on
        super().closeEvent(e)
