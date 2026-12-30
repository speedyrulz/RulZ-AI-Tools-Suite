"""Main window: sidebar navigation, pages, viewer and background scanning."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from urllib.parse import urlsplit

from PySide6.QtCore import QByteArray, QEvent, QObject, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QFontMetrics, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QButtonGroup, QDialog, QFileDialog, QFrame,
                               QGraphicsOpacityEffect, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu,
                               QPlainTextEdit, QProgressBar, QPushButton, QStackedWidget, QTextEdit, QVBoxLayout,
                               QWidget)
from shiboken6 import isValid

from .. import backup, config, duplicates, recycle, remove, rulz_sendto, search
from .. import places as place_data
from .. import scanner as folder_scan
from ..ai import settings as ai_settings
from ..ai.jobs import AIController, Job
from ..db import Database
from ..faces import FaceEngine
from . import common, dialogs, import_names, library_page, theme
from .ai_panel import AIJobDialog
from .albums_page import AlbumsPage
from .bgquery import BackgroundQuery
from .common import item_count, media_count, plural, show_menu
from .duplicates_page import DuplicatesPage
from .library_page import LibraryPage
from .people_page import PeoplePage
from .photos_page import PhotosPage
from .places_page import PlacesPage
from .slideshow import MOVING_JOBS, SlideshowWindow
from .thumbs import ThumbLoader
from .toast import Toast, past_tense
from .viewer import ViewerPage
from .worker import FILE_JOBS, ScanController

UI_DB_TIMEOUT = 5          # seconds a UI write waits for the scanner before saying the library is busy
REFRESH_MS = 350           # refresh delay after a change
SCAN_REFRESH_MS = 10_000   # at most this often while a scan is running
AI_REFRESH_MS = 3_000      # at most this often while AI results come in
BACKUP_CHECK_MS = 3_600_000     # is the weekly backup due? (also asked once after the start)
BACKUP_EVERY = 7 * 24 * 3600    # seconds between two weekly backups
DIALOG_WAIT_MS = 1_500          # a question waits while another dialog is open
# Library setting: the "at" of the restored_from whose first scan has been started. Until it is, a restored library is
# not scanned by itself: the user may have to say first where a folder is now.
RESTORE_SCANNED_KEY = "restore_scanned"
# The sidebar's Cancel: these jobs keep nothing when stopped, the others keep what they have done.
ALL_OR_NOTHING_JOBS = ("backup", "check", "restore", "names")
CANCEL_KEEPS_TIP = "Stop after the photo being worked on; what is done stays"
CANCEL_DROPS_TIP = "Stop. Nothing is saved or changed."


class _SendBridge(QObject):
    """Carries the answer of a look at files (made on a thread of its own) back to the window's thread."""
    checked = Signal(object)  # (photos that are there, how many are gone, how many Send to cannot take)


class MainWindow(QMainWindow):
    PHOTOS, PEOPLE, ALBUMS, PLACES, LIBRARY, DUPLICATES = range(6)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(config.APP_NAME)
        icon_file = config.resource_path("assets", "icon.ico")
        if icon_file.exists():
            self.setWindowIcon(QIcon(str(icon_file)))
        self.setMinimumSize(980, 640)
        self.db = Database(timeout=UI_DB_TIMEOUT)
        self.db.enable_undo()  # this connection only: the scanner's and the jobs' writes are never recorded
        self.db.on_step_recorded = self._step_recorded
        self.scanner = ScanController(self)
        self.ai = AIController(self)  # before the pages: they listen to it
        self._remote_ok: set[str] = set()  # AI servers on other computers the user agreed to send photos to
        self._ai_job: Job | None = None  # the last AI job shown in the sidebar
        self._engine: FaceEngine | None = None
        # Bumped whenever library data changes; pages use it to know when cached results are stale.
        self.data_version = 0
        self.undo_seq = 0  # bumped by every undo that changed something
        self._closing = False
        self._scan_stats: dict | None = None  # library counts at the last refresh during a scan
        self._note = ""  # how the last copy / move went, shown under the library counts for a while
        self._send_start = None  # opens the launcher's shortcut for Send to; None is Explorer (tests give their own)
        self._send_checking = False  # the selected files are being looked at before Send to asks the launcher
        self._closed = False  # the window was closed: what a look at files finds is dropped
        self._send_bridge = _SendBridge()
        self._send_bridge.checked.connect(self._send_checked)
        self.place_names: list[str] = []  # the places the library has photos from, for the search box's list
        self._has_videos = False           # the library has a video (counts then say "items"), as of _videos_at
        self._videos_at = -1
        self._send_videos_left = 0         # videos left out of the Send to that is being looked at
        self._place_stop = threading.Event()  # ends the background work that fills the places cache
        self._place_query = BackgroundQuery(self, lambda: self.db.path)
        self._place_busy = False  # the background work for places is running
        self.restart_requested = False  # app.py starts RulZ again after the window has closed (to finish a restore)
        self.restore_outcome = None  # set by app.py after the window is made: what became of a waiting restore
        self.slideshow: SlideshowWindow | None = None
        self.slide_pool = QThreadPool(self)  # its decodes: the window's, so closing a slideshow never waits for one
        self.slide_pool.setMaxThreadCount(2)
        self._before_full: QByteArray | None = None  # the geometry to save while the window is full screen
        self._restore_at: str | None = None  # a restored library whose first scan hasn't been started yet
        self._ask_pending = False  # a scan ended: ask about kept photos, once nothing else is open
        self._names = None  # what a reading of names found (or why it failed), until the user is free to see it
        self._names_told = False  # said once that the list waits for the viewer to close
        self._asking = False
        self._weekly_checked = False  # asked once after the start; then every hour
        self._weekly_skip = False  # the user cancelled a weekly backup: the next one waits for the next start

        self.root = QStackedWidget()
        self.setCentralWidget(self.root)
        shell = QWidget()
        shell_lay = QHBoxLayout(shell)
        shell_lay.setContentsMargins(0, 0, 0, 0)
        shell_lay.setSpacing(0)
        shell_lay.addWidget(self._build_sidebar())
        self.pages = QStackedWidget()
        self.pages.setObjectName("Content")
        self.photos = PhotosPage(self)
        self.people = PeoplePage(self)
        self.albums = AlbumsPage(self)
        self.places = PlacesPage(self)
        self.library = LibraryPage(self)
        self.duplicates = DuplicatesPage(self)
        # In the order of the sidebar buttons; Duplicates has none: it opens from Library.
        self.all_pages = (self.photos, self.people, self.albums, self.places, self.library, self.duplicates)
        for p in self.all_pages:
            self.pages.addWidget(p)
        shell_lay.addWidget(self.pages, 1)
        self.root.addWidget(shell)
        self.viewer = ViewerPage(self)
        self.viewer.closed.connect(self._viewer_closed)
        self.root.addWidget(self.viewer)

        self._refresh_timer = QTimer(self, singleShot=True, interval=REFRESH_MS)
        self._refresh_timer.timeout.connect(self._scheduled_refresh)
        self.scanner.changed.connect(self._schedule_refresh)
        self.scanner.rewritten.connect(self._files_rewritten)
        self.scanner.progress.connect(self._progress)
        self.scanner.transferred.connect(self._transferred)
        self.scanner.reported.connect(self._reported)
        self.scanner.started.connect(self._scan_started)
        self.scanner.finished.connect(self._scan_finished)
        self.scanner.checked.connect(self._checked)
        self.scanner.relocated.connect(self._relocated)
        self.scanner.backed_up.connect(self._backed_up)
        self.scanner.staged.connect(self._staged)
        self.scanner.names_found.connect(self._names_found)
        self._backup_timer = QTimer(self, interval=BACKUP_CHECK_MS)
        self._backup_timer.timeout.connect(self.check_weekly_backup)
        self._backup_timer.start()
        self._ask_timer = QTimer(self, singleShot=True, interval=DIALOG_WAIT_MS)
        self._ask_timer.timeout.connect(self._ask_held)
        self._names_timer = QTimer(self, singleShot=True, interval=DIALOG_WAIT_MS)
        self._names_timer.timeout.connect(self._show_names)
        self._weekly_look = dialogs.FolderCheck(self)  # an unreachable backup drive must not freeze the window
        self._restore_look = dialogs.FolderCheck(self)
        self._note_timer = QTimer(self, singleShot=True, interval=20_000)
        self._note_timer.timeout.connect(self._clear_note)
        self._ai_timer = QTimer(self, singleShot=True, interval=AI_REFRESH_MS)
        self._ai_timer.timeout.connect(self._ai_refresh)
        self.ai.started.connect(self._ai_started)
        self.ai.progress.connect(self._ai_progress)
        self.ai.saved.connect(self._ai_saved)
        self.ai.finished.connect(self._ai_finished)
        self.toast = Toast(self)
        self._toast_step: int | None = None  # the step the toast's Undo button undoes
        self.toast.undo_clicked.connect(self._toast_undo)

        QShortcut(QKeySequence("Ctrl+1"), self, lambda: self.navigate(self.PHOTOS))
        QShortcut(QKeySequence("Ctrl+2"), self, lambda: self.navigate(self.PEOPLE))
        QShortcut(QKeySequence("Ctrl+3"), self, lambda: self.navigate(self.ALBUMS))
        QShortcut(QKeySequence("Ctrl+4"), self, lambda: self.navigate(self.PLACES))
        QShortcut(QKeySequence("Ctrl+5"), self, lambda: self.navigate(self.LIBRARY))
        QShortcut(QKeySequence("F5"), self, self.scanner.scan)
        QShortcut(QKeySequence("Ctrl+Shift+L"), self, lambda: self.set_theme(not theme.is_dark()))
        QShortcut(QKeySequence("F11"), self, self.toggle_full_screen)
        # This window only (not a dialog that is part of an edit), and not while a text field has the focus: it
        # keeps its own Ctrl+Z for the text.
        QShortcut(QKeySequence.Undo, self, self._undo_key)

        geo = config.settings().value("geometry")
        if geo is None and not os.environ.get("RULZ_DATA_DIR"):
            geo = QSettings("RulZ", config.APP_NAME).value("geometry")  # where v1.1 kept it (read only)
        # A damaged settings file gives something else than bytes, which raises: RulZ then never started again.
        if not (isinstance(geo, QByteArray) and self.restoreGeometry(geo)):
            self.resize(1360, 860)

        self._refresh_visible()
        had_folders = bool(self.db.folders())
        self.navigate(self.PHOTOS if had_folders else self.LIBRARY)
        # After app.py has set restore_outcome: it decides whether there is a startup scan.
        QTimer.singleShot(300, self, lambda: self._start_up(had_folders))
        self.pages.currentWidget().setFocus()  # start on the content, not on a sidebar button
        QTimer.singleShot(0, self._warm_places)  # after the window is up: the places of the photos, ready for a search

    # ---- sidebar -----------------------------------------------------------
    def _build_sidebar(self) -> QWidget:
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(232)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(12, 18, 12, 16)
        lay.setSpacing(4)
        self.logo = QLabel()
        self.logo.setContentsMargins(8, 2, 0, 0)
        self._update_logo()
        lay.addWidget(self.logo)
        sub = QLabel("IMAGE ORGANIZER")
        sub.setObjectName("BrandSub")
        sub.setContentsMargins(10, 4, 0, 0)
        lay.addWidget(sub)
        lay.addSpacing(22)

        self.nav = QButtonGroup(self)
        self.nav_buttons = []
        for i, (text, glyph) in enumerate((("Photos", "photos"), ("People", "people"), ("Albums", "album"),
                                       ("Places", "place"), ("Library", "library"))):
            btn = QPushButton(f"  {text}")
            btn.setObjectName("NavButton")
            btn.setFocusPolicy(Qt.TabFocus)  # a click doesn't ring it; Tab still reaches it
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setIconSize(btn.iconSize() * 1.1)
            btn.setProperty("glyph", glyph)
            self.nav.addButton(btn, i)
            lay.addWidget(btn)
            self.nav_buttons.append(btn)
        self.nav.idClicked.connect(self.navigate)
        lay.addStretch(1)

        # AI job status: separate from the scan's, both can run at once
        self.ai_box = QWidget()
        al = QVBoxLayout(self.ai_box)
        al.setContentsMargins(0, 0, 0, 8)
        al.setSpacing(4)
        self.ai_status = QLabel()
        self.ai_status.setWordWrap(True)
        self.ai_status.setObjectName("SideStatus")
        self.ai_status.setTextFormat(Qt.PlainText)  # messages quote model replies and server errors
        self.ai_progress = QProgressBar()
        self.ai_progress.setTextVisible(False)
        arow = QHBoxLayout()
        arow.setContentsMargins(0, 0, 0, 0)
        arow.setSpacing(2)
        self.ai_show_btn = self._side_button("Show results", self._ai_show_results)
        self.ai_stop_btn = self._side_button("Stop", self._ai_stop)
        self.ai_close_btn = self._side_button("Dismiss", self.ai_box.hide)
        for b in (self.ai_show_btn, self.ai_stop_btn, self.ai_close_btn):
            arow.addWidget(b)
        arow.addStretch(1)
        al.addWidget(self.ai_status)
        al.addWidget(self.ai_progress)
        al.addLayout(arow)
        self.ai_box.hide()
        lay.addWidget(self.ai_box)

        self.side_status = QLabel()
        self.side_status.setWordWrap(True)
        self.side_status.setObjectName("SideStatus")
        self.side_progress = QProgressBar()
        self.side_progress.setTextVisible(False)
        self.side_progress.hide()
        lay.addWidget(self.side_status)
        lay.addWidget(self.side_progress)
        # Cancel for an export or a sidecar job (a scan has Pause on the Library page)
        crow = QHBoxLayout()
        crow.setContentsMargins(0, 0, 0, 0)
        self.job_cancel_btn = self._side_button("Cancel", self._cancel_job)
        self.job_cancel_btn.setToolTip(CANCEL_KEEPS_TIP)
        self.job_cancel_btn.hide()
        crow.addWidget(self.job_cancel_btn)
        crow.addStretch(1)
        lay.addLayout(crow)
        lay.addSpacing(6)
        urow = QHBoxLayout()
        urow.setContentsMargins(0, 0, 0, 0)
        urow.setSpacing(2)
        self.undo_btn = self._side_button("  Undo", lambda: self.undo())
        theme.set_icon(self.undo_btn, "undo", "side_muted", 16)
        self.undo_btn.setMinimumWidth(0)
        self.undo_btn.setStyleSheet("#ThemeButton { padding-right: 2px; }")  # more room for the label
        self.undo_menu_btn = self._side_button("", self._undo_menu)
        theme.set_icon(self.undo_menu_btn, "chevron_down", "side_muted", 12)
        self.undo_menu_btn.setToolTip("Undo several steps")
        self.undo_menu_btn.setAccessibleName("Undo several steps")
        self.undo_menu_btn.setFixedWidth(34)
        self.undo_menu_btn.setStyleSheet("#ThemeButton { padding-left: 0; padding-right: 0; }")
        urow.addWidget(self.undo_btn, 1)
        urow.addWidget(self.undo_menu_btn)
        lay.addLayout(urow)
        self.theme_btn = QPushButton()
        self.theme_btn.setObjectName("ThemeButton")
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.setFocusPolicy(Qt.TabFocus)
        self.theme_btn.setToolTip("Switch between dark and light (Ctrl+Shift+L)")
        self.theme_btn.clicked.connect(lambda: self.set_theme(not theme.is_dark()))
        lay.addWidget(self.theme_btn)
        self._update_theme_button()
        self._update_undo_button()
        return side

    @staticmethod
    def _side_button(text: str, slot) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("ThemeButton")  # the sidebar's quiet button look
        b.setFocusPolicy(Qt.TabFocus)
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(slot)
        return b

    # ---- undo ------------------------------------------------------------------
    def toast_left(self) -> int:
        """Where the content area starts: the toast is centered over it."""
        return 0 if self.root.currentWidget() is self.viewer else 232

    def _undo_blocked(self) -> str | None:
        """Why Undo can't be used right now, or None."""
        if self.db.undo_unavailable:
            return self.db.undo_unavailable
        t = self.scanner.thread
        if t is not None and t.job == "regroup":
            return "Undo is paused while faces are regrouped."
        if t is not None and t.job == "remove":
            return "Undo is paused while a folder is removed."
        if t is not None and t.job == "duplicates":
            return "Undo is paused while duplicates are removed."
        if t is not None and t.job == "recycle":
            return "Undo is paused while photos are moved to the Recycle Bin."
        if t is not None and t.job == "relocate":
            return "Undo is paused while a folder is moved."
        if self.scanner.restoring:
            return "Undo is paused while a backup is restored."
        return None

    def _update_undo_button(self):
        blocked = self._undo_blocked()
        try:
            steps = [] if blocked else self.db.undo_steps(1)
        except sqlite3.Error:
            return
        label = steps[0][1] if steps else ""
        self.undo_btn.setEnabled(bool(steps))
        self.undo_menu_btn.setEnabled(bool(steps))
        for btn in (self.undo_btn, self.undo_menu_btn):  # disabled: 45% opacity, as the design guide says
            fx = btn.graphicsEffect()
            if fx is None:
                fx = QGraphicsOpacityEffect(btn)
                btn.setGraphicsEffect(fx)
            fx.setOpacity(1.0 if steps else 0.45)
        width = 232 - 24 - 34 - 2 - 40  # the sidebar, its margins, the menu arrow, the icon and padding
        text = f"Undo: {label}" if steps else "Undo"
        # "&" would make the next letter an Alt shortcut: "Tom & Anna" must show as it is.
        self.undo_btn.setText("  " + QFontMetrics(self.undo_btn.font()).elidedText(text, Qt.ElideRight, width)
                              .replace("&", "&&"))
        self.undo_btn.setToolTip(blocked or (f"Undo “{label}” (Ctrl+Z)" if steps else "Nothing to undo"))

    def _undo_menu(self):
        if self._undo_blocked():
            return
        try:
            steps = self.db.undo_steps()
        except sqlite3.Error:
            return
        if not steps:
            return
        m = QMenu(self)
        fm = QFontMetrics(m.font())
        for i, (step_id, label) in enumerate(steps):
            text = fm.elidedText(label, Qt.ElideRight, 360)
            if i:
                text += f"   ({i + 1} steps)"
            a = m.addAction(text.replace("&", "&&"))
            a.setToolTip(label)
            # The steps this entry undoes, as the menu shows them: undone only if the history is still that.
            a.triggered.connect(lambda _=False, s=step_id, ids=[st[0] for st in steps[:i + 1]]: self.undo(s, ids))
        show_menu(m, self.undo_menu_btn.mapToGlobal(self.undo_menu_btn.rect().topRight()))

    def _undo_key(self):
        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
            return  # the text field's own undo
        self.undo()

    def _step_recorded(self, step_id: int, label: str):
        self._update_undo_button()
        self._toast_step = step_id
        # past_tense() has no word for an import
        done = "Imported " + label.removeprefix("Import ") if label.startswith("Import ") else past_tense(label)
        self.toast.show_message(done, undo=self._undo_blocked() is None)

    def _toast_undo(self):
        """The toast's Undo: only the step it named, and only while that is still the newest."""
        if self._toast_step is not None:
            self.undo(self._toast_step, [self._toast_step])

    def undo(self, step_id: int | None = None, expected: list[int] | None = None):
        """Undo the latest step, or ``step_id`` and every newer one (``expected``: exactly these step ids, newest
        first, or nothing is undone)."""
        if self.db._undo_depth:
            self.toast.show_message("Finish the open dialog first.")  # an edit's dialog is still open
            return
        blocked = self._undo_blocked()
        if blocked:
            self._update_undo_button()
            self.toast.show_message(blocked)
            return
        try:
            if not self.db.undo_steps(1):
                self._update_undo_button()  # cleared on the scan thread
                self.toast.show_message("Nothing to undo.")
                return
        except sqlite3.Error:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)  # a merge of thousands of faces takes a moment
        try:
            results = [self.db.undo_last()] if step_id is None else self.db.undo_to(step_id, expected)
        finally:
            QApplication.restoreOverrideCursor()
        done = [r for r in results if r.status == "done"]
        loader = ThumbLoader.instance()
        for r in done:
            for fid in r.faces:
                loader.invalidate(config.face_crop_file(fid))
        if done:
            self.undo_seq += 1  # suggestions are worked out again, even while a scan runs
            if self.root.currentWidget() is self.viewer:
                self.data_changed(quiet=True)
                self.viewer.changed = True
                self.viewer.reload_after_undo()
            else:
                self.data_changed()  # a person or album page that is gone goes back to its overview
        self._update_undo_button()
        last = results[-1] if results else None
        # Steps undone before the one that stopped stay undone: say which.
        if not done:
            undone, nothing = "", "nothing was undone"
        elif len(done) == 1:
            undone, nothing = f"“{done[0].label}” was undone. ", "the older steps weren't undone"
        else:
            undone, nothing = (f"{len(done)} steps were undone, back to “{done[-1].label}”. ",
                               "the older steps weren't undone")
        if last is not None and last.status == "refused":
            self.toast.hide()
            dialogs.info(self, "Couldn't undo", f"{undone}Couldn't undo “{last.label}”: the library changed since "
                                                f"then ({last.reason})." + (" Older steps were cleared too."
                                                                             if last.cleared else ""))
        elif last is not None and last.status == "busy":
            self.toast.hide()
            dialogs.info(self, "Library is busy", f"{undone}RulZ is saving scan results right now, so {nothing}. "
                                                  "Please try again in a moment.")
        elif last is not None and last.status == "empty" and not done:
            self.toast.show_message("Nothing to undo.")
        elif last is not None and last.status == "changed":
            self.toast.show_message(f"{undone}History changed; {nothing}.")
        elif done:
            self.toast.show_message(f"Undone: {done[0].label}" if len(done) == 1 else
                                    f"Undone: {len(done)} steps, back to “{done[-1].label}”")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.toast.isVisible():
            self.toast.place()

    def _update_logo(self):
        pm = QPixmap(theme.logo_file())
        if not pm.isNull():
            dpr = 2
            pm = pm.scaledToWidth(168 * dpr, Qt.SmoothTransformation)
            pm.setDevicePixelRatio(dpr)
            self.logo.setPixmap(pm)
        else:
            self.logo.setText("RulZ")

    def _update_theme_button(self):
        dark = theme.is_dark()
        self.theme_btn.setText("  Light mode" if dark else "  Dark mode")
        self.theme_btn.setIcon(theme.icon("sun" if dark else "moon", theme.C["side_muted"], 16))

    # ---- theme -----------------------------------------------------------------
    def set_theme(self, dark: bool):
        """Switch Dark/Light right away and remember it."""
        theme.save_choice(dark)
        if dark == theme.is_dark():
            return
        theme.apply(QApplication.instance(), dark)
        theme.retheme_widgets(self)
        self._update_logo()
        self._update_theme_button()
        self._update_nav_icons()
        self.library.update_theme()
        # The timeline's grid paints from the palette, so retheme_widgets() above already repainted it: no
        # rebuild (50,000 photos took about a second). The other pages build colored icons and pictures.
        for p in self.all_pages[1:]:
            p.dirty = True
        if self.root.currentWidget() is self.viewer:
            self.photos.dirty = True
            self.viewer.retheme()
        elif self.pages.currentWidget() is not self.photos:
            self.pages.currentWidget().refresh()

    def _update_nav_icons(self):
        for i, btn in enumerate(self.nav_buttons):
            color = theme.C["side_select_text"] if btn.isChecked() else theme.C["side_text"]
            btn.setIcon(theme.icon(btn.property("glyph"), color, 20))

    # ---- navigation ----------------------------------------------------------
    def navigate(self, index: int, *, refresh: bool = True):
        """Show a page. ``refresh=False`` leaves the page as it is: the caller is about to fill it itself."""
        if self.root.currentWidget() is self.viewer:
            self.viewer.close_viewer()
        self.nav_buttons[self.LIBRARY if index == self.DUPLICATES else index].setChecked(True)
        self._update_nav_icons()
        page = self.pages.widget(index)
        if refresh and index == self.PEOPLE and self.pages.currentWidget() is self.people:
            self.people.back()  # clicking People again returns to the overview
        if refresh and index == self.ALBUMS and self.pages.currentWidget() is self.albums:
            self.albums.back()
        if refresh and index == self.PLACES and self.pages.currentWidget() is self.places:
            self.places.back()
        self.pages.setCurrentWidget(page)
        if refresh and (page.dirty or index == self.LIBRARY):
            page.refresh()
        if refresh:
            self._focus_grid(index)

    def _focus_grid(self, index: int) -> None:
        """The arrow keys work in the page's grid at once; else its first button had the focus."""
        grid = (self.photos.grid if index == self.PHOTOS else self.people.overview.grid if index == self.PEOPLE
                else self.albums.overview.grid if index == self.ALBUMS else None)
        if grid is not None and grid.isVisible():
            grid.setFocus()

    def open_viewer(self, photo_ids: list[int], index: int, highlight_face: int | None = None,
                    highlight_person: int | None = None):
        """``highlight_person``: mark that person's face in every photo (a person's timeline)."""
        if not photo_ids:
            return
        self.root.setCurrentWidget(self.viewer)
        self.viewer.open(photo_ids, index, highlight_face, highlight_person)

    def has_videos(self) -> bool:
        """The library has a video. Counts that include videos then say "items"; looked at once for each version of
        the data."""
        if self._videos_at != self.data_version:
            try:
                self._has_videos = self.db.one("SELECT 1 FROM photos WHERE kind=1 LIMIT 1") is not None
                self._videos_at = self.data_version
            except sqlite3.Error:
                pass  # a busy library: the answer of before stands
        return self._has_videos

    def count_of(self, n: int, photo_ids) -> str:
        """"3 photos", or "3 items" when some of the photos are videos."""
        try:
            has = self.has_videos() and bool(self.db.video_ids() & set(photo_ids))
        except sqlite3.Error:
            has = False
        return item_count(n, has)

    def _viewer_closed(self):
        self.root.setCurrentIndex(0)
        page = self.pages.currentWidget()
        if page.dirty:
            if not self.scanner.running:  # the sidebar shows the scan's progress then
                self._refresh_status()  # corrections made in the viewer can change the number of people
            page.refresh()

    def open_person(self, person_id: int):
        self.navigate(self.PEOPLE, refresh=False)  # the overview would be rebuilt just before the person opens
        self.people.open_person(person_id)

    def open_album(self, album_id: int):
        self.navigate(self.ALBUMS, refresh=False)
        self.albums.open_album(album_id)

    def open_place(self, place: place_data.Place):
        """Open the Places page at one place (a tile, the viewer's place line)."""
        self.navigate(self.PLACES, refresh=False)
        self.places.open_place(place)

    def _warm_places(self):
        """Work out where the photos were taken on a pool thread, so that a search finds the places ready, and
        make the list of place names for the search box. Started when the window opens and after a scan."""
        if self._closing or self._closed:
            return
        self._place_stop.set()  # work for an older state of the library is not needed any more
        stop = self._place_stop = threading.Event()
        self._place_busy = True
        self._place_query.start(lambda db: place_data.warm(db, stop.is_set), self._places_warm,
                                on_error=self._places_failed)

    def ensure_places(self):
        """Make sure the background work for places is running (a search waits for it)."""
        if not self._place_busy:
            self._warm_places()

    def _places_failed(self):
        self._place_busy = False
        self.photos.places_failed()

    def _places_warm(self, names):
        self._place_busy = False
        if names is None:
            self.photos.places_ready()  # no place list (or stopped): the search says what it can
            return
        self.place_names = names
        # The search that was waiting is redone first: nothing after it may keep the waiting message on screen.
        redone = self.photos.places_ready()
        if not redone:
            try:
                self.photos.update_names()
            except sqlite3.Error:
                pass  # a busy library: the list is made at the next refresh
        if self.root.currentWidget() is self.viewer:
            self.viewer.refresh_place()  # the photo open now can show its place

    def show_search(self, text: str):
        """Open the timeline on this search: one refresh, not one for the old search and one for the new."""
        box = self.photos.search
        box.blockSignals(True)
        box.setText(text)
        box.blockSignals(False)
        self.photos._search_timer.stop()
        self.photos.dirty = True
        self.navigate(self.PHOTOS)  # refreshes the page (it is dirty) with the new text

    def search_photos(self, name: str | None):
        if not name:
            return
        self.show_search(name)

    # ---- full screen and slideshow -----------------------------------------------
    def toggle_full_screen(self) -> None:
        """F11: full screen, and back to what the window was (maximized or not: that flag stays as it is)."""
        if not self.windowState() & Qt.WindowFullScreen:
            self._before_full = self.saveGeometry()
        self.setWindowState(self.windowState() ^ Qt.WindowFullScreen)

    def _geometry_to_save(self) -> QByteArray:
        """Never the full-screen one: RulZ would start like that."""
        if self.windowState() & Qt.WindowFullScreen and self._before_full is not None:
            return self._before_full
        return self.saveGeometry()

    def keyPressEvent(self, e):
        # Esc that nothing else wanted (a selection, a popup, the viewer come first) leaves full screen.
        if (e.key() == Qt.Key_Escape and not e.modifiers() and self.windowState() & Qt.WindowFullScreen
                and self.root.currentWidget() is not self.viewer):
            self.toggle_full_screen()
            return
        super().keyPressEvent(e)

    def open_slideshow(self, photo_ids: list[int], start: int = 0) -> None:
        """The one way into a slideshow. One that is running is closed first."""
        if not photo_ids or self._closing or self._closed:
            return
        back = self.slideshow.back_to if self.slideshow is not None else QApplication.focusWidget()
        self.close_slideshow()
        self.viewer.release_video()
        show = self.slideshow = SlideshowWindow(self, photo_ids, start)
        show.back_to = back
        show.closed.connect(lambda: self._slideshow_closed(show))
        show.open()

    def close_slideshow(self) -> None:
        if self.slideshow is not None:
            self.slideshow.close()

    def _slideshow_closed(self, show: SlideshowWindow) -> None:
        if self.slideshow is not show:
            return
        self.slideshow = None
        if self._closing or self._closed:
            return
        player = self.viewer._player  # M in the slideshow changed the sound setting the viewer's player was given
        if player is not None:
            player.set_muted(str(config.settings().value("video_muted", "0")).lower() in ("1", "true"))
            self.viewer._show_mute()
        if self.root.currentWidget() is not self.viewer and self.pages.currentWidget().dirty:
            self.pages.currentWidget().refresh()  # a favourite set with H
        if not config.background_mode():
            self.activateWindow()
        back = show.back_to
        if back is not None and isValid(back) and back.isVisible():
            back.setFocus()

    def _slideshow_up(self) -> bool:
        return self.slideshow is not None and not self.slideshow.isMinimized()

    def release_video(self) -> None:
        """Files are about to be copied or moved: no video may be held open."""
        self.viewer.release_video()
        if self.slideshow is not None:
            self.slideshow.release_video()

    def _info(self, title: str, text: str, **kwargs) -> None:
        """A message RulZ shows by itself (a job has ended): not behind a full-screen slideshow, but after it."""
        if self._slideshow_up():
            self._later(DIALOG_WAIT_MS, lambda: self._info(title, text, **kwargs))
        else:
            dialogs.info(self, title, text, **kwargs)

    # ---- favourites and albums ---------------------------------------------------
    def toggle_favorites(self, photo_ids: list[int], quiet: bool = False) -> bool:
        """Favourite these photos, or un-favourite them when every one already is. ``quiet`` (the viewer):
        the pages refresh when it closes. Returns True when they are favourites now."""
        with self.db.undoable() as step:  # a step that changed nothing is not kept (and not announced)
            on, n = self.db.toggle_favorites_counted(photo_ids)
            what = self.count_of(n, photo_ids)
            step.label = f"Add {what} to favourites" if on else f"Remove {what} from favourites"
        self.photos.mark_favorites(photo_ids, on)
        self.data_changed(quiet=quiet, photos=False)
        return on

    def add_to_album(self, photo_ids: list[int]) -> bool:
        """Ask which album (or a new one), then add the photos. False if the user cancelled."""
        ids = list(dict.fromkeys(photo_ids))
        if not ids:
            return False
        with self.db.undoable() as step:  # a new album and the photos added to it are one step
            album_id = dialogs.pick_album(self, self.db, len(ids))
            if album_id is None:
                return False
            album = self.db.album(album_id)
            if album is None:
                dialogs.info(self, "Add to album", "That album was deleted, so nothing was added.")
                self.data_changed(photos=False)
                return False
            step.label = f"Add {self.count_of(len(ids), ids)} to “{album.name}”"
            added = self.db.add_to_album(album_id, ids)
            # The photos actually added (some may be in it already). None added: if the album was made just now
            # the step is that album alone; otherwise nothing changed and there is no step.
            step.label = (f"Add {self.count_of(added, ids)} to “{album.name}”" if added
                          else f"Create album “{album.name}”")
        if added == len(ids):
            self._note = f"Added {self.count_of(added, ids)} to “{album.name}”."
        elif added:
            self._note = f"Added {self.count_of(added, ids)} to “{album.name}”; {len(ids) - added:,} already in it."
        else:
            self._note = f"{self.count_of(len(ids), ids)} already in “{album.name}”."
        self._note_timer.start()
        self.data_changed(quiet=self.root.currentWidget() is self.viewer, photos=False)
        if not self.scanner.running:
            self._refresh_status()
        return True

    def face_engine(self) -> FaceEngine:
        if self._engine is None:
            self._engine = FaceEngine()
        return self._engine

    def release_engine(self) -> None:
        """Let go of the face models (over 200 MB); the next drawn face loads them again. Only while none is read."""
        self._engine = None

    # ---- copy / move to a folder -------------------------------------------------
    def copy_photos(self, photo_ids: list[int], paths: dict[int, str] | None = None) -> bool:
        """Ask where to copy or move these photos, then start the job. False if the user cancelled.
        ``paths`` (id -> path shown) makes the job skip an id that names another file by the time it runs."""
        if self.refused_while_restoring():
            return False
        chosen = dialogs.ask_transfer(self, self.db, len(photo_ids), self.has_videos())
        if chosen is None:
            return False
        dest, keep = chosen
        self.release_video()  # a video that is still open could not be moved
        self.scanner.transfer(photo_ids, dest, keep, paths)
        return True

    def recycle_photos(self, tiles: list) -> bool:
        """Ask, then send the photos of these tiles to the Recycle Bin in the background. False when nothing was
        started."""
        title = "Move to Recycle Bin"
        if self.refused_while_restoring():
            return False
        off = recycle.available()
        if off:
            dialogs.info(self, title, off)
            return False
        doomed = remove.requests(self.db, {t.key: t.data.path for t in tiles})
        if not doomed:
            return False
        n = len(doomed)
        what = self.count_of(n, [d.photo_id for d in doomed])
        size = duplicates.size_text(sum(d.version[0] or 0 for d in doomed))
        them, their = ("it", "its") if n == 1 else ("them", "their")
        if not dialogs.confirm(
                self, title,
                f"Move {what} ({size}) to the Recycle Bin? RulZ also forgets {their} names, favourites and albums.\n\n"
                "Undo in RulZ doesn't cover this, and the steps before it can't be undone any more. Until you empty "
                f"the Recycle Bin you can restore {them} from there.",
                ok_text=title, danger=True):
            return False
        self.release_video()  # a video that is still open could not be moved
        self.scanner.recycle_photos(doomed)
        return True

    def _transferred(self, summary: str, problems: list):
        """A copy or move ended: keep its message next to the library counts, and list what was skipped."""
        self._note = summary
        self._note_timer.start()
        if self._closing:
            return
        if problems:
            lines = [f"{os.path.basename(p) or p}: {why}" for p, why in problems[:10]]
            more = len(problems) - len(lines)
            if more > 0:
                lines.append(f"…and {more:,} more")
            self._info("Copy to folder", f"{summary}\n\n" + "\n".join(lines))

    # ---- Send to (docs/send-to-contract.md): hand photos or a finished training set to the Image Preparer ---------
    def send_to_preparer(self, paths: list[str], videos_left_out: int = 0) -> bool:
        """Ask the launcher to open these photos in the Image Preparer: it asks first, and nothing is moved or copied.
        Files that are gone are left out, and so are those the launcher would refuse (a network path, a name Windows
        does not allow, a type the contract does not list); the message says how many. ``videos_left_out``: videos
        of the selection that the caller did not pass (the Image Preparer takes pictures), said in the message.
        False when nothing was asked."""
        paths = list(dict.fromkeys(paths))
        if not paths or self._send_checking:  # a second click while the files are looked at does nothing
            return False
        self._send_videos_left = videos_left_out
        # The text rule and the count come first: they ask no drive anything. Only then the files are looked at, on a
        # thread of their own (a sleeping or dead drive would hang the window), and the rest goes on in _send_checked.
        # A photo that is missing and has lost its name (scanner.parked) is gone, not one Send to can't take.
        sendable = [p for p in paths if rulz_sendto.path_problem("pictures", folder_scan.unparked(p)) is None]
        refused = len(paths) - len(sendable)
        if len(sendable) > rulz_sendto.MAX_PICTURES:
            dialogs.info(self, "Send to Image Preparer", f"Send to takes up to {rulz_sendto.MAX_PICTURES:,} photos at a "
                                                         "time. Select fewer photos.")
            return False
        if not sendable:
            return self._send_checked(([], 0, refused))
        self._send_checking = True
        self._say(f"Looking at {plural(len(sendable), 'photo')} before asking the launcher…")

        def look():
            here = [p for p in sendable if os.path.isfile(p)]
            try:
                self._send_bridge.checked.emit((here, len(sendable) - len(here), refused))
            except RuntimeError:  # the window is gone: nobody is waiting
                pass
        threading.Thread(target=look, daemon=True).start()
        return True

    def _send_checked(self, result) -> bool:
        """What the look at the files found: (photos that are there, how many are gone, how many Send to cannot take).
        Asks the launcher with the photos that are there. False when nothing was asked."""
        self._send_checking = False
        videos, self._send_videos_left = self._send_videos_left, 0
        if self._closing or self._closed:
            return False
        sendable, gone, refused = result
        left = []
        if videos:
            left.append(f"{plural(videos, 'video')} left out because the Image Preparer takes pictures only")
        if gone:
            left.append(f"{plural(gone, 'photo')} left out because the file is gone")
        if refused:
            left.append(f"{plural(refused, 'photo')} left out because Send to cannot take that file")
        if not sendable:
            self._clear_note()  # "Looking at ..." is over
            dialogs.info(self, "Send to Image Preparer", "None of these photos can be sent."
                         + ("\n\n" + "; ".join(left) + "." if left else ""))
            return False
        self._clear_note()
        told = self._send("pictures", sendable)
        if told is None:
            return False
        self._say(told + (f" ({'; '.join(left)})" if left else ""))
        return True

    def send_training_set(self, folder: str) -> str | None:
        """Ask the launcher to open a finished training set (the folder it was saved in) in the Image Preparer. Returns
        what to tell the user, or None when it could not be asked (the reason is shown)."""
        if not os.path.isdir(folder):
            dialogs.info(self, "Send to Image Preparer", f"The folder {folder} is not there any more.")
            return None
        told = self._send("folder", [folder])
        if told is not None:
            self._say(told)
        return told

    def _send(self, kind: str, paths: list[str]) -> str | None:
        try:
            rulz_sendto.send("image-organizer", "image-preparer", kind, paths,
                             start=self._send_start or (lambda link: common.start_explorer(link)))
        except rulz_sendto.SendError as e:
            dialogs.info(self, "Send to Image Preparer", str(e))
            return None
        return "Asked the launcher to open this in Image Preparer"

    def _say(self, text: str):
        self._note = text
        self._note_timer.start()
        if not self.scanner.running:
            self._refresh_status()

    # ---- exports and sidecar jobs ------------------------------------------------------------------
    def export_training(self, person_id: int) -> bool:
        """Ask for the folder and options, then export one picture per face of this person for LoRA training in
        the background. False if the user cancelled."""
        if self.refused_while_restoring():
            return False
        person = self.db.person(person_id)
        if person is None:
            dialogs.info(self, "Export training set", "That person is no longer in your library.")
            return False
        chosen = dialogs.ask_training_export(self, self.db, person)
        if chosen is None:
            return False
        dest, opts = chosen
        self.scanner.export_training(person_id, dest, opts)
        return True

    def export_family(self, person_id: int) -> bool:
        """Ask for the folder, then copy this person's photos there (with portrait.jpg and photos.csv) in the
        background. False if the user cancelled."""
        if self.refused_while_restoring():
            return False
        person = self.db.person(person_id)
        if person is None or not person.name:
            dialogs.info(self, "Export for family tree", "Give this person a name first.")
            return False
        dest = dialogs.ask_family_export(self, self.db, person)
        if dest is None:
            return False
        self.scanner.export_family(person_id, dest)
        return True

    def write_sidecars(self, photo_ids: list[int] | None = None, person_id: int | None = None) -> bool:
        """Write XMP sidecars in the background: for these photos, this person's photos, or (neither) the whole
        library. RulZ only ever replaces a sidecar it wrote itself and never deletes one (see xmp.py)."""
        if self.refused_while_restoring():
            return False
        if photo_ids is not None:
            if not photo_ids:
                return False
            scope = ("photos", list(photo_ids))
        elif person_id is not None:
            scope = ("person", person_id)
        else:
            scope = None
        self.scanner.write_sidecars(scope)
        return True

    def _cancel_job(self):
        self.scanner.cancel_job()
        self.job_cancel_btn.setEnabled(False)
        self.side_status.setText("Cancelling…")

    def _reported(self, title: str, summary: str, problems: list, saved_in: str):
        """A job of ``FILE_JOBS`` ended: keep its message next to the library counts, and say what it did, where
        (``saved_in``: the job's own folder, "" when nothing was written) and what was left out."""
        self._note = summary.split("\n")[0]
        self._note_timer.start()
        if self._closing:
            return
        lines = [f"{os.path.basename(p) or p}: {why}" if p else why for p, why in problems[:10]]
        if len(problems) > len(lines):
            lines.append(f"…and {len(problems) - len(lines):,} more")
        text = summary
        if saved_in:
            text += f"\n\nSaved in {saved_in}"
        if lines:
            text += "\n\n" + "\n".join(lines)
        if saved_in and title == FILE_JOBS["export_training"] and rulz_sendto.available():
            # a finished training set (something was written): it can go to the Image Preparer from here
            self._info(title, text, send=("Send to Image Preparer", lambda: self.send_training_set(saved_in)))
        else:
            self._info(title, text)

    def _clear_note(self):
        self._note = ""
        if not self.scanner.running:
            self._refresh_status()

    # ---- photos that are missing, and folders that moved ------------------------------------------
    def _noun(self) -> str:
        return "items" if self.has_videos() else "photos"

    def _later(self, ms: int, slot, *args) -> None:
        """Run ``slot(*args)`` soon, on this thread, if the window is still there."""
        QTimer.singleShot(ms, self, lambda: None if self._closing or self._closed else slot(*args))

    def _dialog_open(self) -> bool:
        return (QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None
                or self._slideshow_up())  # a question behind a full-screen slideshow would not be seen

    def _ask_held(self) -> None:
        """After a scan: ask about one folder with kept photos that the user hasn't answered about."""
        if self._closing or self._closed or self._asking or self.scanner.restoring:
            return
        if self._dialog_open():
            self._ask_timer.start()
            return
        if self.scanner.running:
            return  # asked when that has ended
        self._ask_pending = False
        finding = self.scanner.finding
        try:
            held = [h for h in folder_scan.held_folders(self.db) if not h.asked and h.folder_id not in finding]
        except sqlite3.Error:
            return  # a busy library: the next scan asks
        if held:
            self._ask_about(held[0])

    def decide_held(self, folder_id: int) -> None:
        """The Library page's Decide button: ask about this folder, also when it was asked before."""
        if self.refused_while_restoring():
            return
        held = next((h for h in folder_scan.held_folders(self.db) if h.folder_id == folder_id), None)
        if held is None:
            self.library.refresh()
        else:
            self._ask_about(held)

    def _ask_about(self, held) -> None:
        noun = self._noun()
        self._asking = True
        try:
            while True:
                choice = dialogs.ask_held(self, held.path, held.missing, held.total, noun)
                if self._closing or self.restart_requested:
                    return
                if choice != "remove" or dialogs.confirm_remove_missing(self, held.missing, noun):
                    break  # "No" to the second question goes back to the first one
            if choice == "remove":
                folder_scan.allow_removal(self.db, held.folder_id, held.ids)
                self.scanner.scan()  # the scan does the removing
            elif choice == "find":
                self.find_folder(held.folder_id)
            else:
                folder_scan.mark_asked(self.db, held.folder_id, held.ids)
                self._later(0, self._ask_held)  # perhaps another folder has some too
        finally:
            self._asking = False

    def find_folder(self, folder_id: int) -> bool:
        """Ask where a library folder is now and have a look there. False if nothing was started."""
        if self.refused_while_restoring():
            return False
        row = self.db.one("SELECT path FROM folders WHERE id=?", (folder_id,))
        if row is None:
            return False
        if folder_id in self.scanner.finding:
            self.toast.show_message("RulZ is already looking for that folder.")
            return False
        path = QFileDialog.getExistingDirectory(self, "Where is this folder now?", os.path.dirname(row["path"]))
        if not path:
            return False
        self.scanner.check_folder(folder_id, os.path.normpath(path))
        return True

    def _checked(self, result) -> None:
        """The look at a folder's new place has ended (see ScanController.checked)."""
        if self._closing:
            return
        if result is None:
            self._say("Stopped looking for the folder. Nothing was changed.")
        else:
            self._later(0, self._show_check, result)

    def _show_check(self, result) -> None:
        if self._dialog_open():
            self._later(DIALOG_WAIT_MS, self._show_check, result)
        elif self.scanner.restoring:
            return
        elif isinstance(result, str):
            dialogs.info(self, "Find folder", result)
        elif result.problem:
            dialogs.info(self, "Can't use that folder", result.problem)
        elif dialogs.ask_use_folder(self, result, self._noun()) and not self._closing:
            if not self.refused_while_restoring():
                self.scanner.move_folder(result)

    def _relocated(self, moved: bool, message: str) -> None:
        if self._closing:
            return  # it is saved; the next start scans
        if moved:
            self._paths_moved()
            self.scanner.scan()
            self._say(message)
        else:
            self._info("Couldn't move the folder", message)

    def _paths_moved(self) -> None:
        """A folder is somewhere else now: everything that remembers file paths forgets them."""
        self.library.forget_folder_state()
        self.duplicates.forget()  # its groups name the old files: look again
        self.data_changed()
        if self.root.currentWidget() is self.viewer:
            self.viewer.close_viewer()

    # ---- names from other photo programs -----------------------------------------------------------------
    def read_names(self) -> bool:
        """The Import names button: read what other programs stored with the photos, for the faces RulZ has found. It
        waits for a scan that runs; photos nobody scans are scanned first, if the user agrees. False if nothing was
        started."""
        if self.refused_while_restoring() or self.scanner.names_running or self.scanner.names_waiting:
            return False
        if not self.scanner.scanning:
            n = self.db.one("SELECT COUNT(*) FROM photos WHERE kind=0 AND faces_done=0")[0]
            if n:
                if not dialogs.confirm(self, "Import names",
                                       f"RulZ hasn't looked for faces in {plural(n, 'photo')} yet, and a name can "
                                       "only go to a face it has found. Scan first, then read the names?",
                                       ok_text="Scan, then read names"):
                    return False
                self.scanner.scan()
        self._names, self._names_told = None, False
        self.scanner.read_names()
        return True

    def _names_found(self, result) -> None:
        """The reading of names has ended (see ScanController.names_found)."""
        if self._closing:
            return
        if result is None:
            self._say("Stopped reading names. Nothing was changed.")
            return
        self._names, self._names_told = result, False
        self._later(0, self._show_names)

    def _show_names(self) -> None:
        """Show the list of names, once the user is free: not over another window, nor over the viewer."""
        if self._names is None:
            return
        if self.scanner.restoring:
            self._names = None  # the library it was read for is being replaced
            return
        viewing = self.root.currentWidget() is self.viewer
        if viewing or self._dialog_open():
            if viewing and not self._names_told:
                self._names_told = True
                self.toast.show_message("The names are read. Their list opens when you close the viewer.")
            self._names_timer.start()
            return
        found, self._names = self._names, None
        if isinstance(found, str):
            dialogs.info(self, "Import names", found)
        else:
            import_names.show(self, found)

    # ---- backup and restore --------------------------------------------------------------------------
    def refused_while_restoring(self) -> bool:
        """True (and says so) while a restore runs or waits: nothing may change the library that is being replaced."""
        if not self.scanner.restoring:
            return False
        dialogs.info(self, "A backup is being restored", "Wait until the restore has finished, or cancel it in the "
                                                         "sidebar.")
        return True

    def back_up(self) -> bool:
        """The Back up now button."""
        folder = library_page.backup_folder()
        if not folder or self.scanner.backing_up or self.refused_while_restoring():
            return False
        self.scanner.back_up(folder, library_page.backup_keep())
        self.library.refresh_backup()
        return True

    def check_weekly_backup(self) -> None:
        """Start the weekly backup when it is due. No dialog, whatever happens."""
        folder = library_page.backup_folder()
        if (self._closing or self._closed or self._weekly_skip or not library_page.backup_weekly() or not folder
                or self.scanner.backing_up or self.scanner.restoring):
            return
        last = library_page.last_backup()
        if last and 0 <= time.time() - last < BACKUP_EVERY:
            return
        try:
            if self.db.one("SELECT 1 FROM photos LIMIT 1") is None:
                return  # nothing to keep yet (or any more): a later check looks again
        except sqlite3.Error:
            return  # a busy library: the next check asks
        self._weekly_look.start(lambda: os.path.isdir(folder), lambda there: self._weekly_start(folder, there))

    def _weekly_start(self, folder: str, there) -> None:
        if (self._closing or self._closed or self.scanner.backing_up or self.scanner.restoring
                or not library_page.backup_weekly() or folder != library_page.backup_folder()):
            return
        if there:
            self.scanner.back_up(folder, library_page.backup_keep(), weekly=True)
            return
        problem = f"The weekly backup is waiting: the folder {folder} can't be reached. RulZ tries again later."
        if library_page.backup_problem() != problem:  # said once, not every hour
            library_page.save_backup_setting("problem", problem)
            self._say("The weekly backup didn't work. See Library, under Backup.")
        self.library.refresh_backup()

    def _backed_up(self, status: str, message: str, weekly: bool) -> None:
        if status == "done":
            library_page.save_backup_setting("last", time.time())
            library_page.save_backup_setting("problem", "")
        elif weekly and status == "failed":
            library_page.save_backup_setting("problem", f"The weekly backup didn't work: {message}")
        self.library.refresh_backup()
        if self._closing:
            return
        if not weekly:
            if status == "done":
                self._say("Library backed up.")
            self._info("Back up library", message)
        elif status == "done":
            self._say("Library backed up.")
        elif status == "failed":
            self._say("The weekly backup didn't work. See Library, under Backup.")
        else:
            self._weekly_skip = True
            self._say("The weekly backup was cancelled.")

    def restore_backup(self) -> bool:
        """Ask for a backup, show what is in it, and start the restore. False if nothing was started."""
        title = "Restore from backup"
        if not self._can_restore():
            return False
        path, _ = QFileDialog.getOpenFileName(self, title, library_page.backup_folder() or os.path.expanduser("~"),
                                              "RulZ backups (*.zip)")
        if not path:
            return False
        try:
            info = backup.inspect(path)
        except backup.BackupError as e:
            dialogs.info(self, title, str(e))
            return False
        if not dialogs.confirm_restore(self, info) or not self._can_restore():  # asked again: a backup may have begun
            return False
        self.scanner.restore(path)
        self.library.refresh_backup()
        self._update_undo_button()
        return True

    def _can_restore(self) -> bool:
        if self.refused_while_restoring():
            return False
        if self.scanner.busy_besides_scan or self.ai.running:
            dialogs.info(self, "Can't restore right now",
                         "RulZ is still busy with something else (see the sidebar). Restore when it has finished.")
            return False
        return True

    def _staged(self, status: str, message: str) -> None:
        """The backup is checked and unpacked: close now, and app.py starts RulZ again to put it in place."""
        if status == "done":
            if self._closing:
                return  # the user closed RulZ meanwhile: the next start puts the library in place
            self.restart_requested = True
            self.setEnabled(False)
            for w in QApplication.topLevelWidgets():
                if isinstance(w, QDialog) and w.isVisible():
                    w.reject()
            self.close()
        elif not self._closing:
            self._info("Restore from backup", message)

    # ---- after a restore -------------------------------------------------------------------------------
    def _start_up(self, had_folders: bool) -> None:
        """Once the window is up: the startup scan, or, after a restore, a look at what is there first."""
        if self._closing or self._closed:
            return
        try:
            restored = self._restored_waiting()
        except sqlite3.Error:
            restored = None
        if restored is None:
            if had_folders:
                self.scanner.scan()
            return
        self._restore_at = str(restored.get("at"))
        self.scanner.last_message = ("Your library was restored. Scan now to check your photos and make the "
                                     "thumbnails again.")
        self.library.status.setText(self.scanner.last_message)
        self._say("Checking your photos…")
        path = str(self.db.path)
        self._restore_look.start(lambda: _photos_on_disk(path), lambda rows: self._show_restored(restored, rows))

    def _restored_waiting(self) -> dict | None:
        """The restored_from of a restored library that hasn't been scanned yet, else None."""
        done = self.restore_outcome is not None and self.restore_outcome.status == "done"
        raw = self.db.get_setting(backup.RESTORED_KEY)
        try:
            restored = json.loads(raw) if raw else None
        except ValueError:
            restored = None
        if not isinstance(restored, dict):
            return {} if done else None
        if not done and self.db.get_setting(RESTORE_SCANNED_KEY) == str(restored.get("at")):
            return None
        return restored

    def _show_restored(self, restored: dict, rows) -> None:
        if self._closing or self._closed or self._restore_at is None:
            return  # a scan was started meanwhile
        self._clear_note()
        if self._dialog_open():
            self._later(DIALOG_WAIT_MS, self._show_restored, restored, rows)
            return
        outcome = self.restore_outcome
        if outcome is not None and outcome.status == "done":
            message = outcome.message
        else:
            made = restored.get("created")
            when = f" from the backup of {time.strftime('%Y-%m-%d %H:%M', time.localtime(made))}" if made else ""
            message = f"Your library was restored{when}."
        while True:
            choice = dialogs.ask_restored(self, message, rows or [], self._noun())
            if self._closing:
                return
            if choice == "scan":
                self.scanner.scan()
            elif isinstance(choice, int) and not self.find_folder(choice):
                continue  # no folder picked: back to the question
            return

    # ---- AI tagging and Look for -------------------------------------------------
    def _ai_ready(self) -> tuple[dict, ai_settings.Connection] | None:
        """The AI settings and the connection resolved from them if it is set up; otherwise says what's
        missing and shows Library."""
        s = ai_settings.load()
        conn = ai_settings.resolve(s)
        if conn.problem:
            dialogs.info(self, "Set up AI first", conn.problem)
            self.navigate(self.LIBRARY)
            self.library.show_ai_card()
            return None
        return s, conn

    def run_ai(self, job: Job) -> bool:
        """Start an AI job after the checks: one job at a time, set up, and OK to send photos off this PC."""
        if self.refused_while_restoring():
            return False
        if self.ai.running:
            dialogs.info(self, "AI is busy", f"{self.ai.job.title()} is still running. Stop it in the sidebar, or "
                                             "wait until it's done.")
            return False
        ready = self._ai_ready()
        if ready is None:
            return False
        s, conn = ready
        # Asked per server, so a server address that changes (in the Training Captioner too) is asked again.
        # A connection test sends only a red square, never a photo.
        hosts = sorted({urlsplit(ep["url"]).hostname or ep["url"] for ep in conn.endpoints
                        if not ai_settings.is_loopback(ep["url"])} - self._remote_ok)
        if hosts and job.kind != "test":
            if not dialogs.confirm(self, "Send photos to another computer?",
                                   f"The AI server ({', '.join(hosts)}) isn't on this PC. The photos you tag or "
                                   "search are sent to it over the network.\n\nRulZ asks once for each server "
                                   "each time it starts.", ok_text="Send photos", danger=True):
                return False
            self._remote_ok |= set(hosts)
        # The job uses exactly what the check above looked at: it must not load the settings again, or a
        # change made since (the Captioner's too) could send photos to a server the user never agreed to.
        job.settings = s
        job.conn = conn
        return self.ai.start(job)

    def ai_dialog(self, kind: str, *, current: int | None = None, selected: list[int] | None = None,
                  shown: list[int] | None = None, query: str = "", combine_with: str = "",
                  force: bool = False) -> None:
        """Ask what to look for (or confirm tagging) and for which photos, then start the job. A look for one
        thing over all photos or the photos shown, started from the Photos page, shows its matches there as
        they are found (combined with the current search when only the photos shown were checked)."""
        if self.ai.running:
            self.run_ai(Job(kind))  # says it's busy
            return
        if self._ai_ready() is None:
            return
        dlg = AIJobDialog(self, self, kind, current=current, selected=selected, shown=shown, query=query,
                          force=force)
        if dlg.exec() != QDialog.Accepted:
            return
        job = dlg.job()
        # Everything was checked before ("Show results"): no job, so no server start and nothing to send.
        if not dlg.nothing_to_do and not self.run_ai(job):
            return
        if kind == "look":
            for q in job.queries:  # now, so the search below knows them while the server is still starting
                self.db.ai_search_id(q, create=True)
            if dlg.nothing_to_do:
                self.data_changed(quiet=True, photos=False)
        on_shown = shown is not None and job.photo_ids == shown
        # One photo or a selection keeps the search as it is: the sidebar's Show results shows the matches.
        if kind == "look" and len(job.queries) == 1 and self.root.currentWidget() is not self.viewer \
                and (job.photo_ids is None or on_shown):
            q = search.quote(job.queries[0])
            if combine_with and on_shown:
                q = f"{combine_with}, {q}"
            self.show_search(q)

    def ai_settings_changed(self):
        self._remote_ok = set()  # another server: ask again before sending photos to it
        self.ai.stop_unused_server()

    def _ai_started(self, job: Job):
        if job.kind == "test":
            return  # its result shows on the Library page
        self._ai_job = job
        self.ai_box.show()
        self.ai_status.setText(f"{job.title()}…")
        self.ai_progress.setRange(0, 0)
        self.ai_progress.show()
        self.ai_stop_btn.show()
        self.ai_show_btn.hide()
        self.ai_close_btn.hide()

    def _ai_progress(self, done: int, total: int, msg: str):
        if self.ai.job is None or self.ai.job.kind == "test":
            return
        if self.ai.stopping:
            msg = "Stopping… (waiting for the replies already asked for)"
        self.ai_status.setText(msg)
        if total:
            self.ai_progress.setRange(0, total)
            self.ai_progress.setValue(done)
        else:
            self.ai_progress.setRange(0, 0)

    def _ai_stop(self):
        self.ai.stop()
        self.ai_status.setText("Stopping… (waiting for the replies already asked for)")

    def _ai_saved(self):
        self.data_version += 1
        self.photos.keep_photos()
        for p in self.all_pages:
            p.dirty = True
        if not self._ai_timer.isActive():
            self._ai_timer.start()

    def _ai_refresh(self):
        """Show new AI results, at most every few seconds: only views they can change are rebuilt."""
        if self.root.currentWidget() is self.viewer:
            self.viewer.refresh_ai()
        elif self.pages.currentWidget() is self.photos and self.photos.search.text().strip():
            self.photos.refresh()
        elif self.pages.currentWidget() is self.library:
            self.library.ai_card.refresh()

    def _ai_finished(self, job: Job, msg: str, ok: bool):
        self._ai_timer.stop()
        self._ai_refresh()
        self.ai.stop_unused_server()  # the settings may have changed while it ran
        if job.kind == "test":
            return
        self.ai_box.show()
        self.ai_status.setText(msg)
        self.ai_progress.hide()
        self.ai_stop_btn.hide()
        self.ai_close_btn.show()
        self.ai_show_btn.setVisible(job.kind == "look" and bool(job.queries))

    def _ai_show_results(self):
        job = self._ai_job
        if job is None or not job.queries:
            return
        self.show_search(search.quote(job.queries[0]))

    # ---- refresh -------------------------------------------------------------
    def data_changed(self, quiet: bool = False, photos: bool = True):
        """Called after the user edits something. ``quiet`` defers refresh (e.g. while in the viewer).
        ``photos=False``: no photo row changed (or PhotosPage knows how), so it needn't read them all again."""
        self.data_version += 1
        if not photos:
            self.photos.keep_photos()
        for p in self.all_pages:
            p.dirty = True
        if not quiet:
            self._refresh_visible()

    def reload_after_conflict(self):
        """An edit failed because a scan or regroup changed what it referred to: show the current state,
        in the viewer too (pages are refreshed when it closes)."""
        self.data_changed()
        if self.root.currentWidget() is self.viewer and self.viewer.ids:
            self.viewer._load_faces()

    def _schedule_refresh(self):
        self.data_version += 1  # the scanner changed something
        self._update_undo_button()  # a regroup or folder removal there clears the undo history
        ThumbLoader.instance().retry_failed()  # thumbnails that didn't exist yet may exist now
        # Rebuilding the timeline is O(photos): while a scan runs, do it every few seconds at most.
        # The first refresh of a scan stays quick so newly found photos show up right away.
        interval = SCAN_REFRESH_MS if self.scanner.running and self._scan_stats is not None else REFRESH_MS
        if not self._refresh_timer.isActive() or self._refresh_timer.remainingTime() > interval:
            self._refresh_timer.start(interval)

    @staticmethod
    def _files_rewritten(photo_ids: list, face_ids: list):
        """The scanner wrote new thumbnails / face crops: cached copies under the same name are stale (an
        edited or rotated photo keeps its id, and a new face can get a deleted face's id)."""
        loader = ThumbLoader.instance()
        for pid in photo_ids:
            loader.invalidate(config.thumb_file(pid))
        for fid in face_ids:
            loader.invalidate(config.face_crop_file(fid))

    def _scheduled_refresh(self):
        if self.scanner.running:
            s = self.db.stats()
            if s == self._scan_stats:
                return  # e.g. only expressions were filled in: nothing visible changed
            self._scan_stats = s
        else:
            self._scan_stats = None
        self._refresh_visible()

    def _refresh_visible(self):
        for p in self.all_pages:
            p.dirty = True
        if not self.scanner.running:
            self._refresh_status()
        if self.root.currentWidget() is self.viewer:
            return
        self.pages.currentWidget().refresh()

    def _refresh_status(self):
        self._update_undo_button()  # a regroup or folder removal on the scan thread clears the history
        s = self.db.stats()
        text = f"{media_count(s['photos'], s['videos'])} · {plural(s['people'], 'person')}"
        self.side_status.setText(f"{self._note}\n{text}" if self._note else text)

    # ---- scan status -----------------------------------------------------------
    def _scan_started(self):
        self._scan_stats = None
        self._update_undo_button()  # paused while a regroup or folder removal runs
        job = self.scanner.thread.job if self.scanner.thread is not None else None
        if job in MOVING_JOBS and self.slideshow is not None:
            self.slideshow.release_video()  # also for a job that another page started
        if job == "scan" and self._restore_at is not None:  # the user has asked for the first scan after a restore
            try:
                self.db.set_setting(RESTORE_SCANNED_KEY, self._restore_at)
                self._restore_at = None
            except sqlite3.Error:
                pass  # a busy library: it asks again at the next start
        if self._closing:
            return  # a confirmed folder removal still runs; keep saying "Finishing…"
        self.side_progress.show()
        self.side_progress.setRange(0, 0)
        cancel = self.scanner.cancelable  # an export, a backup, ...: Cancel stops it
        self.job_cancel_btn.setEnabled(True)
        self.job_cancel_btn.setVisible(cancel)
        self.job_cancel_btn.setToolTip(CANCEL_DROPS_TIP if job in ALL_OR_NOTHING_JOBS else CANCEL_KEEPS_TIP)
        self.side_status.setText("Working…" if cancel or job == "relocate" else "Scanning…")

    def _progress(self, done: int, total: int, msg: str):
        if self._closing:
            return
        self.side_status.setText(msg)
        if total:
            self.side_progress.setRange(0, total)
            self.side_progress.setValue(done)
        else:
            self.side_progress.setRange(0, 0)

    def _scan_finished(self, msg: str):
        if self._closing:
            self.close()  # the scan has wound down: now the window can really close
            return
        self.side_progress.hide()
        self.job_cancel_btn.hide()
        self._schedule_refresh()
        self._warm_places()  # the scan read the positions of new photos
        self._ask_pending = self.scanner.take_scanned() or self._ask_pending
        if self._ask_pending:
            self._later(0, self._ask_held)
        if not self._weekly_checked:  # once the startup scan has ended
            self._weekly_checked = True
            self._later(0, self.check_weekly_backup)

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == QEvent.WindowStateChange and self.isMinimized():
            self.viewer.pause_video()  # nobody is watching
            if self.slideshow is not None:  # Windows hides it with this window without telling it that it is minimized
                self.slideshow.set_aside()
            ThumbLoader.instance().trim()

    def closeEvent(self, e):
        # First: its video's file and its decodes are done with before anything else. It is forgotten before it is
        # closed, so no page is refreshed and no window brought forward on the way out.
        show, self.slideshow = self.slideshow, None
        if show is not None:
            show.close()
        self.slide_pool.clear()
        self.slide_pool.waitForDone()
        try:
            self.library.flush_settings()
        except sqlite3.Error:
            pass  # a busy library: the steps below must still run, or a running scan crashes the app as it ends
        self.viewer.shutdown()  # a playing video stops and its file is let go of
        # Stop AI work and the llama-server RulZ started (its threads end with the app; nothing to wait for).
        self.ai.shutdown()
        self.duplicates.stop_finding()  # the app waits for its pool threads when it ends
        self._place_stop.set()
        self._place_query.cancel()
        self.places.stop()
        self._backup_timer.stop()
        self._ask_timer.stop()
        self._names_timer.stop()
        self._names = None
        self._weekly_look.cancel()
        self._restore_look.cancel()
        if self.scanner.running:
            # Destroying a running QThread crashes, and cutting a scan off mid-write helps no one: ask it to
            # stop and close once it has (usually within a second or two).
            if not self._closing:
                self._closing = True
                config.settings().setValue("geometry", self._geometry_to_save())
                self.scanner.stop()
                self.setWindowTitle(f"{config.APP_NAME} – Finishing…")
                self.side_progress.setRange(0, 0)
                self.side_progress.show()
                self.side_status.setText("Finishing… RulZ closes as soon as the current step is saved.")
                self.setEnabled(False)
            e.ignore()
            return
        if not self._closing:
            config.settings().setValue("geometry", self._geometry_to_save())
        self._closed = True
        super().closeEvent(e)


def _photos_on_disk(db_path: str) -> list[tuple[int, str, int, int]]:
    """For each library folder (id, path, photos whose files are there, photos in the library). Runs on a thread of its
    own with its own connection: a drive can take long to answer."""
    db = Database(db_path, timeout=UI_DB_TIMEOUT)
    try:
        out = []
        for f in db.folders():
            paths = [r[0] for r in db.q("SELECT path FROM photos WHERE folder_id=?", (f["id"],))]
            found = sum(map(os.path.isfile, paths)) if os.path.isdir(f["path"]) else 0
            out.append((f["id"], f["path"], found, len(paths)))
        return out
    finally:
        db.close()
