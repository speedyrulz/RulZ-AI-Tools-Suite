import html
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

from PySide6.QtCore import (QCoreApplication, QDateTime, QEvent, QItemSelection, QItemSelectionModel, QLocale, QObject,
                            Qt, QTimer, Signal)
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QAbstractItemDelegate, QApplication, QBoxLayout, QCheckBox, QComboBox, QFileDialog,
                               QFormLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox,
                               QPlainTextEdit, QProgressBar, QProgressDialog, QPushButton, QSlider, QVBoxLayout,
                               QWidget, QHBoxLayout)

import rulz_events
from . import (backend, check, config, edits, export, folder_settings, ignore_ui, placeholders, receive, rulz_sendto,
               restore, theme, vast, video)
from .backend import CUT_OFF, CaptionEngine, ServerManager, StartCancelled, external_endpoints
from .bulk_dialog import BulkEditDialog
from .compare_dialog import CompareDialog
from .eta import Eta
from .export_dialog import ExportDialog
from .folder_dialog import FolderSettingsDialog
from .preview_window import PreviewWindow
from .prompt_dialogs import SECOND_LABELS, SET_LABELS, PreviewDialog, PromptCombo, RecaptionDialog, SaveAsDialog
from .restore_dialog import RestoreDialog
from .review_window import ReviewWindow
from .rules_dialog import RemoveBannedDialog
from .gridview import CaptionEditor, ImageGrid
from .model import (ADDED, BUSY, ERROR, IDLE, LENGTH, NAME, PROBLEM, QUEUED, FilterProxy, ImageModel, PathRole,
                    SaveAhead, WriteFailed, caption_clashes, _runs, caption_path, collect_images, load_entries, read_caption,
                    save_file, tidy, unique_new, write_caption)
from .settings_dialog import SettingsDialog
from .terms_panel import TermsPanel
from .vast_dialog import VastDialog
from .vast_engine import VastEngine
from .vision_dialog import SELECTED, SHOWN, UNCHECKED, Scope, VisionCheckDialog
from .wheel import guard_combo

MANAGED_KEYS = ("llama_server", "model", "mmproj", "gpus", "gpu_mode", "tensor_split", "ctx_size", "ngl",
                "slots_per_server", "extra_args", "base_port", "disable_thinking", "thinking_budget")
SEARCH_DELAY_MS = 200
IN_USE = ("{} in use by another open window of this app: go on there. If you see no other window, the app is still closing "
          "or left a process behind: try again in a moment, or end that process.")
OLD_CAPTION_KEPT = ". The file may be empty or cut short now: Restore points has the old caption"
MORE_RUNS = "\n\n{} more open run(s): Leave it shows the next one, Leave all asks again next time."
BIG_SELECTION = 500   # more selected images than this are put back by hand after a new filter (see _refilter)
PROGRESS_FROM = 500   # more captions than this written at once get a progress dialog
PROGRESS_EVERY = 25   # ...which is updated, and events let in, after this many; they are begun together (SaveAhead)
ETA_TICK_MS = 5000    # during a run the time left is worked out again this often, also when no caption arrives
FILTERS = [("all", "All"), ("missing", "Missing captions"), ("captioned", "Captioned"),
           ("review", "Needs review"), ("failed", "Failed"), ("unchecked", "Not checked")]
SORTS = [("As added", ADDED, False), ("Folder and name", NAME, False), ("Caption length", LENGTH, False),
         ("Caption length, longest first", LENGTH, True), ("Problem", PROBLEM, False)]
REVISE_TIP = ("The model is shown each image's caption as well as the image, and corrects it: what is wrong for the "
              "image is changed, what is right stays in the same words, names and style words included. Good for "
              "captions that name things the model can't tell apart by itself. An image with no caption yet is "
              "captioned from scratch. Every image is captioned (Skip is off), and the corrected caption replaces "
              "the old one (Undo brings it back).")

REVISE_OFF_TIP = "Not together with a second prompt. Set Second prompt to Off to use this."
SECOND_TIP = ("The model is asked about each image twice, first with the prompt above, then with this saved prompt (as it "
              "was last saved), and one caption is saved. {previous} in the second prompt stands for the first answer. "
              "Only its texts are used, not its remembered settings. A folder's own prompt replaces the first prompt "
              "only. Not for clips, Compare prompts or vast.ai.")
SECOND_OFF_TIP = "Not together with Revise. Turn Revise off to use a second prompt."
SECOND_MODE_TIP = ("Refine: only the second answer is saved. Its prompt should hold {previous}, where the first answer "
                   "goes.\nJoin: both answers are saved, on one line.")
# config.SECOND_MODES as the engine takes them (backend.check_second), and in words for the log and the preview
SECOND_JOBS = {"refine": {"mode": "refine"}, "join_first": {"mode": "join", "order": "first"},
               "join_second": {"mode": "join", "order": "second"}}
SECOND_WORDS = {"refine": "The second answer is the caption.",
                "join_first": "Both answers are joined, the first prompt's first.",
                "join_second": "Both answers are joined, the second prompt's first."}
CHECK_TITLE = "Check against image"
NOT_READ = "the model's answer couldn't be read"
OLD_EDIT_HEIGHT = 52  # the old look's prompt boxes can get this low (two lines): its panel does not scroll


class CheckRun:
    """A check against the images that is going (or waits for the model to load), and what it has found so far."""

    def __init__(self):
        self.texts = None  # path -> the caption the model is asked about, once the engine has the job
        self.done = 0     # answers that could be read, about captions that are still the same
        self.wrong = 0    # of these: the model thinks a detail doesn't match
        self.known = 0    # of those: the user marked the caption as checked with these very details
        self.chosen = ()  # the paths the user chose; `texts` lacks those without a caption by then
        self.changed = 0  # captions changed before their answer came: it was dropped
        self.over = set()  # images whose turn is over, however it went


class ServerBridge(QObject):
    log = Signal(str)
    ready = Signal(list)
    error = Signal(str)
    cancelled = Signal()


class AddBridge(QObject):
    progress = Signal(int)   # images read so far
    done = Signal(object)    # (generation, entries, unreadable folders, error or "", sender's name or None, files found)


_SIBLING_TRAINER = None  # where export.find_trainer looks next to this app, worked out once (see _near_trainer_datasets)


class SendBridge(QObject):
    scanned = Signal(object)  # (folder, normcase'd paths of the images in it, folders that could not be read)


class PointsBridge(QObject):
    found = Signal(object)  # (number of the look, restore.Info of the newest run or None)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rulz Training Captioner")
        self.resize(1400, 900)
        self.setAcceptDrops(True)
        self.s = config.load_settings()
        self.prompts = config.load_prompts()
        self._set_undo = None  # ({key: value before}, {key: value the pick gave}) of the settings a prompt replaced
        self.frame = None  # until _install_frame
        self._second_note = ""  # why the second prompt was set to Off, not said yet
        self._set_live = ""  # the prompt whose remembered settings were picked or saved last
        self.model = ImageModel()
        self.model.marks_problem.connect(self._marks_problem)  # before anything can ask for marks
        self.proxy = FilterProxy()
        self.proxy.setSourceModel(self.model)
        self.servers = ServerManager()
        self.server_sig = None
        self.engine = CaptionEngine()
        self.vast = VastEngine()  # Caption on vast.ai: the same signals as the local engine
        self.job_engine = self.engine  # the engine of the current (or last) job
        self.bridge = ServerBridge()
        self.adder = AddBridge()
        self.adding = 0    # folder scans running in the background
        self.add_gen = 0   # bumped by Clear List, so a scan that finishes afterwards adds nothing
        self.starting = False
        self.pending_job = None
        self.writing = False  # _apply_changes, _replay or put_many is saving captions
        self.failures = 0
        self.warnings = 0
        self.unread = 0  # of a check against the images: answers that couldn't be read
        self.check_run = None  # CheckRun while such a check is the current job. It writes no caption, whatever happens
        self.run_managed = False  # the current job runs on the app's own llama-servers
        self.snapshots = {}  # path -> caption when it was queued, to spot edits made meanwhile
        self.job_group = None  # the captions one job writes are undone together
        self.job_saved = set()  # images whose caption the current job saved
        # Restore points (restore.py): every caption a job writes is logged to job_point first.
        self.job_point = None  # None while no job runs, or when the user chose to go on without one (job_no_point)
        self.job_no_point = False
        self.job_started = False  # the engine took the job: its end is _on_finished (else the server start's end)
        self.job_wrote = 0  # captions the job changed
        self._last_run = None  # restore.Info of the run "Review last run" shows
        self._unlogged_run = 0  # when a run without a restore point ended: an older one is not "the last run" then
        self._review_new = 0  # captions the run that just ended changed: "Review changes (12)"
        self._put_point = self._put_group = None  # of the review window that is open (see put)
        self._row_keys = (None, 0, {})  # see _row_of
        self._points_gen = 0  # number of the latest look for the newest run: older answers are ignored
        self._points_bridge = PointsBridge()
        self._points_bridge.found.connect(self._points_found)
        self.job_note = None  # what the job note needs, set by _begin_job (None: no note for this end)
        # time left of the run that is going (eta.py)
        self._eta = Eta()
        self._eta_counts = (0, 0)  # (done, total) as the engine last reported them
        self._eta_fed = 0  # captions really made, what the speed is taken from
        self.progress_line = ""  # the run's line in the status bar, "" while no run reports
        self._eta_timer = QTimer(self, interval=ETA_TICK_MS)
        self._eta_timer.timeout.connect(self._tick_eta)

        self.grid = ImageGrid()
        self.grid.setModel(self.proxy)
        self.grid.set_thumb_size(self.s["thumb_size"])
        self.grid.setContextMenuPolicy(Qt.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._context_menu)
        self.grid.error.connect(self._save_failed)
        self.grid.preview_requested.connect(self._open_preview)
        self._preview = None
        self._export_dlg = None  # the Export dataset dialog while it is open
        # Send to (see start_receiving and send_folder_to_trainer): what other apps hand over is taken on threads of
        # their own and added here when no dialog or menu is open.
        self._closing = False
        self._dialogs = 0  # system dialogs open: Qt does not list those as modal windows
        self._send_start = None  # opens the launcher's shortcut for Send to; None is Explorer (tests give their own)
        self._receiver = receive.Receiver()
        self._recv_timer = None
        self._recv_drain = None
        self._arrived = []  # taken from the inbox, not shown yet
        self._recv_notes = []  # what to say about hand-overs that could not be used, with the next message
        self._save_errors = 0  # caption saves that failed (a Send to checks that none failed while it saved)
        self._send_bridge = SendBridge()
        self._send_bridge.scanned.connect(self._send_scanned)
        self._send_checking = False  # a folder is being looked at before Send folder to RulZ AI Trainer
        # after a fast scroll, don't decode every thumbnail scrolled past before the visible ones
        self.grid.verticalScrollBar().valueChanged.connect(lambda _: self.model.drop_queued_thumbs())
        self.setCentralWidget(self.grid)

        self._build_actions()
        self._build_controls()
        self._install_frame(theme.NEW)

        self.engine.started.connect(lambda p: self._show_turn(p, BUSY))
        self.engine.requeued.connect(lambda p: self._show_turn(p, QUEUED))
        self.engine.captioned.connect(self._on_captioned)
        self.engine.checked.connect(self._on_checked)
        self.engine.failed.connect(self._on_failed)
        self.engine.warning.connect(self._on_warning)
        self.engine.progress.connect(self._on_progress)
        self.engine.finished.connect(self._on_finished)
        self.vast.item.connect(self._on_vast_item)
        self.vast_job_run = None  # the vast.ai run whose results the window takes now
        self.vast.progress.connect(self._on_progress)
        self.vast.finished.connect(self._on_finished)
        self.vast.status.connect(self._on_vast_status)
        self.vast.log.connect(self._log)
        self.bridge.log.connect(self._log)
        self.bridge.ready.connect(self._servers_ready)
        self.bridge.error.connect(self._servers_error)
        self.bridge.cancelled.connect(self._servers_cancelled)
        self.adder.progress.connect(lambda n: self.statusBar().showMessage(f"Adding images… {n:,} read"))
        self.adder.done.connect(self._added)
        self.model.stats_changed.connect(self._update_stats)
        self.model.disk_replaced.connect(self._disk_replaced)
        self.model.stats_changed.connect(self._terms_timer.start)  # every caption change ends in this signal
        self.model.history_changed.connect(self._update_undo)
        self.suffix.editingFinished.connect(self._apply_review_options)
        self.prefix.editingFinished.connect(self._apply_review_options)
        self.trigger.editingFinished.connect(self._apply_review_options)
        self._apply_review_options()
        self._update_stats()
        self._update_undo()
        self._say_second_off()
        self.grid.setFocus()  # start on the content, not on a control
        if vast.open_runs():  # a vast.ai run the app was closed during (no box and no API call otherwise)
            QTimer.singleShot(0, lambda: self.open_vast_runs(at_start=True))
        QTimer.singleShot(0, lambda: self._look_for_points(prune=True))  # once the window is up, off this thread

    # ------------------------------------------------------------------ UI
    def _act(self, text, slot, shortcut=None):
        a = QAction(text, self)
        a.triggered.connect(slot)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        return a

    def _build_actions(self):
        self.a_add = self._act("Add Images…", self.add_images, "Ctrl+O")
        self.a_folder = self._act("Add Folder…", lambda: self.add_folder(False), "Ctrl+Shift+O")
        self.a_folder_r = self._act("Add Folder (with subfolders)…", lambda: self.add_folder(True))
        self.a_remove = self._act("Remove Selected", self.remove_selected, "Del")
        self.a_clear = self._act("Clear List", self.clear_list)
        self.a_cap_all = self._act("Caption All", lambda: self.caption("all"), "Ctrl+Return")
        self.a_cap_sel = self._act("Caption Selected", lambda: self.caption("selected"), "Ctrl+Shift+Return")
        self.a_recap = self._act("Re-caption flagged…", self.recaption_flagged)
        self.a_vision = self._act("Check against image…", self.check_against_image)
        self.a_vision.setToolTip("The model compares captions with their images and lists what it thinks doesn't match. "
                                 "No caption is changed.")
        self.a_review = self._act("Review last run…", self.review_last_run)
        self.a_restore = self._act("Restore points…", self.open_restore_points)
        self.a_compare = self._act("Compare prompts…", self.compare_prompts)
        self.a_folders = self._act("Folder settings…", self.open_folder_settings)
        self.a_export = self._act("Export dataset…", self.export_dataset)
        self.a_stop = self._act("Stop", self.stop_caption, "Esc")
        self.a_start_srv = self._act("Start Servers", self.start_servers_only)
        self.a_stop_srv = self._act("Stop Servers", self.stop_servers)
        self.a_settings = self._act("Settings…", self.open_settings, "Ctrl+,")
        self.a_vast = self._act("Caption on vast.ai…", self.caption_on_vast)
        self.a_vast_runs = self._act("vast.ai runs…", self.open_vast_runs)
        self.a_vast_fav = self._act("Favorite this vast.ai machine…", lambda: self.ignore_open_run_machine(True))
        self.a_vast_ignore = self._act("Ignore this vast.ai machine…", self.ignore_open_run_machine)
        self.a_stop.setEnabled(False)
        self.a_undo = self._act("Undo", self.undo, "Ctrl+Z")
        self.a_redo = self._act("Redo", self.redo, "Ctrl+Y")
        self.a_replace = self._act("Find and Replace…", lambda: self.edit_captions(edits.REPLACE), "Ctrl+H")
        self.a_add_text = self._act("Add Text to Captions…", lambda: self.edit_captions(edits.START))
        self.a_remove_banned = self._act("Remove banned words…", self.remove_banned_words)
        self.a_checked = self._act("Mark as checked", self.mark_checked, "Ctrl+M")
        self.a_unchecked = self._act("Remove checked mark", self.unmark_checked, "Ctrl+Shift+M")
        self.a_send = self._act("Send folder to RulZ AI Trainer…", self.send_folder_to_trainer)
        self.a_exit = self._act("Exit", self.close)
        self.a_preview = QAction("Preview", self)  # no shortcut: Space belongs to the grid
        self.a_preview.triggered.connect(lambda: self._open_preview())
        self.a_light = QAction("Light mode", self, checkable=True)
        self.a_light.setChecked(theme.current() == theme.LIGHT)
        self.a_light.toggled.connect(self.set_light_mode)
        self._update_send_action()

    def all_actions(self):
        """Every command of the window (the new look adds them to the window itself, so their shortcuts work with
        no menu bar)."""
        return [a for a in vars(self).values() if isinstance(a, QAction)]

    def _build_controls(self):
        """The controls both looks show, made once: a look switch moves them into the other frame, so what they hold
        (the prompt being edited, the search, the log) stays."""
        self.filter_box = QComboBox()
        self.filter_box.addItems([label for _, label in FILTERS])
        self.filter_box.currentIndexChanged.connect(self._filter_changed)
        # under Needs review: one problem only (filled by _update_reasons, hidden otherwise)
        self.reason_box = QComboBox()
        self.reason_box.setAccessibleName("Problem to show")
        self.reason_box.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        guard_combo(self.reason_box)
        self.reason_box.currentIndexChanged.connect(self._reason_changed)
        self._reasons = None  # the entries the box holds
        self.sort_box = QComboBox()
        self.sort_box.addItems([label for label, _, _ in SORTS])
        self.sort_box.setAccessibleName("Sort by")
        self.sort_box.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        guard_combo(self.sort_box)
        self.sort_box.currentIndexChanged.connect(self._sort_changed)
        self.sort_again_btn = QPushButton("Sort again")
        self.sort_again_btn.setToolTip("Cards stay where they are when captions change. This sorts them as they are now.")
        self.sort_again_btn.setAutoDefault(False)
        self.sort_again_btn.clicked.connect(lambda _=False: self._sort_changed(self.sort_box.currentIndex()))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search captions / names")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(220)
        # filter once typing pauses: each pass checks every image (tens of ms at 20,000, more when
        # many cards hide or show), which made typing a word stutter
        self.search_timer = QTimer(self, singleShot=True, interval=SEARCH_DELAY_MS)
        self.search_timer.timeout.connect(self._apply_search)
        self.search.textChanged.connect(lambda _: self.search_timer.start())
        self.thumb_slider = sl = QSlider(Qt.Horizontal)
        sl.setRange(96, 256)
        sl.setValue(self.s["thumb_size"])
        sl.setFixedWidth(130)
        sl.setAccessibleName("Thumbnail size")
        sl.valueChanged.connect(self._thumb_size)
        self._build_prompt_panel()
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("log")
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(3000)
        # the tags and words in the captions: count, filter the grid, rename, delete (hidden until asked for)
        self.terms_panel = TermsPanel(lambda: [(r, it["caption"]) for r, it in enumerate(self.model.items)],
                                      self._apply_changes, self)
        self.terms_panel.filter_requested.connect(self._term_filter)
        self._terms_timer = QTimer(self, singleShot=True, interval=400)  # recount after captions settle
        self._terms_timer.timeout.connect(self.terms_panel.refresh)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(260)
        self.progress.setVisible(False)
        self.stats = QLabel()

    def _build_prompt_panel(self):
        """The prompt, the output fields and the prompt buttons (a dock in the old look, a card in the new)."""
        w = self.prompt_widget = QWidget()
        v = QVBoxLayout(w)
        self.prompt_combo = PromptCombo()
        self.prompt_combo.view().setTextElideMode(Qt.ElideMiddle)  # a long name keeps its " + settings"
        guard_combo(self.prompt_combo)  # another entry replaces the prompt being typed
        # a long name must not push the panel wider
        self.prompt_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.prompt_combo.setMinimumContentsLength(16)
        self.prompt_combo.setAccessibleName("Saved prompts")
        self.prompt_combo.currentIndexChanged.connect(self._prompt_selected)
        # activated is the user's own pick only (mouse or keys): nothing the app selects changes a setting
        self.prompt_combo.activated.connect(self._prompt_picked)
        self._sections = []  # (label, the old look's text, the new look's)
        v.addWidget(self._section("SAVED PROMPTS", "Saved prompts"))
        v.addWidget(self.prompt_combo)
        v.addWidget(self._section("SYSTEM PROMPT", "System prompt"))
        self.sys_edit = QPlainTextEdit()
        self.sys_edit.setAccessibleName("System prompt")
        v.addWidget(self.sys_edit, 3)
        v.addWidget(self._section("USER MESSAGE (SENT WITH EACH IMAGE)", "User message (sent with each image)"))
        self.user_edit = QPlainTextEdit()
        self.user_edit.setAccessibleName("User message")
        v.addWidget(self.user_edit, 1)
        hint = QLabel(placeholders.HINT)
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        hint.setToolTip("Each image gets its own text: {folder} is the name of its folder, {filename} its file name "
                        "without the extension (underscores become spaces), {trigger} the Trigger word below. "
                        "They work in both prompts, the prefix and the suffix. Any other {text} stays as written.")
        v.addWidget(hint)
        row = QHBoxLayout()
        self.prompt_button = {}
        for text, slot in (("Save", self.save_prompt), ("Save As…", self.save_prompt_as), ("Delete", self.delete_prompt),
                           ("Preview", self.preview_prompt)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            if text == "Save":
                b.setObjectName("primary")
            row.addWidget(b)
            self.prompt_button[text] = b
        # the menu behind this button: in the new look Save as and Delete too
        self.prompt_more = QPushButton("…")
        self.prompt_more.setToolTip("More prompt actions")
        self.prompt_more.setAccessibleName("More prompt actions")
        more = QMenu(self.prompt_more)
        more.setToolTipsVisible(True)
        self.prompt_menu_new = [more.addAction("Save as…", self.save_prompt_as),
                                more.addAction("Delete", self.delete_prompt), more.addSeparator()]
        self.prompt_menu_builtins = more.addAction("Add built-in prompts", self.add_builtin_prompts)
        self.prompt_menu_put_back = more.addAction("Put back the settings from before", self.put_back_settings)
        self.prompt_menu_put_back.setToolTip("The settings as they were before picking a prompt changed them")
        self.prompt_menu_put_back.setVisible(False)
        more.aboutToShow.connect(self._update_prompt_menu)
        self.prompt_more.setMenu(more)
        row.addWidget(self.prompt_more)
        v.addLayout(row)
        self._build_second(v)
        v.addWidget(self._section("OUTPUT", "Output"))
        form = QFormLayout()
        self.trigger = QLineEdit(self.s["trigger"])
        self.trigger.setPlaceholderText("e.g. ohwx")
        self.trigger.setToolTip("Fills {trigger} in the prompts, the prefix and suffix, and the required words.")
        self.prefix = QLineEdit(self.s["prefix"])
        self.prefix.setPlaceholderText("e.g. ohwx person, ")
        self.suffix = QLineEdit(self.s["suffix"])
        form.addRow("Trigger word", self.trigger)
        form.addRow("Caption prefix", self.prefix)
        form.addRow("Caption suffix", self.suffix)
        v.addLayout(form)
        self.skip = QCheckBox("Skip images that already have a caption")
        self.skip.setChecked(self.s["skip_existing"])
        v.addWidget(self.skip)
        self.revise = QCheckBox("Revise existing captions")
        self.revise.setChecked(self.s.get("revise_existing", False))
        self.revise.setToolTip(REVISE_TIP)
        self.revise.toggled.connect(self._revise_toggled)
        self.skip.setEnabled(not self.revise.isChecked())
        v.addWidget(self.revise)
        self._reload_prompt_combo(self.s["last_prompt"])

    def _build_second(self, v):
        """Second prompt (2.13.0): which saved prompt, and below it, only while one is picked, how it is used."""
        self.second_combo = PromptCombo()
        self.second_mode = QComboBox()
        for key in config.SECOND_MODES:
            self.second_mode.addItem(SECOND_LABELS[key], key)
        self.second_mode.setCurrentIndex(self.second_mode.findData(self.s["second_mode"]))
        self.second_mode.setToolTip(SECOND_MODE_TIP)
        self.second_combo.setAccessibleName("Second prompt")
        self.second_mode.setAccessibleName("How the two answers are used")
        for box in (self.second_combo, self.second_mode):
            guard_combo(box)
            # a long name must not push the panel wider
            box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(12)
        self.second_combo.view().setTextElideMode(Qt.ElideMiddle)
        self.second_label, self.second_mode_label = QLabel("Second prompt"), QLabel("How")
        self._second_rows = []  # beside the box in the old look, whose panel is full; above it in the new, narrower one
        for label, box in ((self.second_label, self.second_combo), (self.second_mode_label, self.second_mode)):
            row = QBoxLayout(QBoxLayout.LeftToRight)
            row.addWidget(label)
            row.addWidget(box, 1)
            v.addLayout(row)
            self._second_rows.append(row)
        self.second_combo.currentIndexChanged.connect(self._second_changed)

    def _section(self, text, new_text=None):
        lbl = QLabel(text)
        lbl.setObjectName("section")
        self._sections.append((lbl, text, new_text or text))
        return lbl

    def prompt_look(self, new):
        """The prompt panel's words and buttons in one look or the other."""
        for lbl, old_text, new_text in self._sections:
            lbl.setText(new_text if new else old_text)
        self.prompt_button["Save"].setObjectName("" if new else "primary")  # the new look's one primary is Caption all
        self.prompt_button["Save As…"].setVisible(not new)
        self.prompt_button["Delete"].setVisible(not new)
        for a in self.prompt_menu_new:
            a.setVisible(new)
        self.prompt_more.setObjectName("more" if new else "")
        self.prompt_more.setText("" if new else "More")
        if new:
            from .ui.new import style
            side = style.size("icon-md")
            self.prompt_more.setIcon(style.icon("ellipsis", theme.colors()["MUTED"], side))
        else:
            from PySide6.QtGui import QIcon
            self.prompt_more.setIcon(QIcon())
        for box in (self.sys_edit, self.user_edit):  # 0: as Qt has it (the new look's panel scrolls)
            box.setMinimumHeight(0 if new else OLD_EDIT_HEIGHT)
        for row, label in zip(self._second_rows, (self.second_label, self.second_mode_label)):
            row.setDirection(QBoxLayout.TopToBottom if new else QBoxLayout.LeftToRight)
            label.setObjectName("section" if new else "")
        self._show_second()  # the frame gave Revise its own words
        self.search.setMaximumWidth(16777215 if new else 220)
        self.thumb_slider.setFixedWidth(160 if new else 130)
        for c in (self.prompt_button["Save"], self.prompt_more, self.skip, self.revise, self.second_label,
                  self.second_mode_label, self.prompt_widget):  # names changed
            c.style().unpolish(c)
            c.style().polish(c)

    # ------------------------------------------------------------------ the two looks
    def _install_frame(self, new):
        """Arrange the window in the old look (menu bar, toolbar, docks) or the new one (rail, page header, side
        panels). The grid and the controls are moved, not made again."""
        from .ui.new.frame import NewFrame
        from .ui.old_frame import OldFrame
        if self.frame is not None:
            self.frame.teardown()
        self.frame = NewFrame(self) if new else OldFrame(self)
        self.frame.build()
        self.prompt_look(new)
        self.grid.card.set_look(new)
        self._show_view_controls()
        self._update_stats()
        self._update_review()
        if self._eta_timer.isActive():  # the new status bar starts empty
            self._tick_eta()

    def switch_look(self, new, save=True):
        """Switch between the old and the new look, live: the list, the selection, the filter, the prompt, a caption
        being typed, a run and the servers all stay. ``save`` remembers the choice."""
        self._commit_open_editors()
        if save:
            self.s["ui"] = "new" if new else "old"
            config.save_settings(self.current_settings())
        if new == theme.NEW and self.frame is not None and self.frame.new == new:
            return
        theme.set_look(new, self.s["page_size"])
        theme.apply(QApplication.instance(), theme.current())
        self._install_frame(new)
        if self._preview is not None:
            self._preview.set_look(new)

    def set_page_size(self, percent):
        """The new look's page size (75% to 110% in 5% steps), applied at once; saved only when it is not 90%."""
        percent = config.clean_page_size(percent)
        if percent == self.s["page_size"] and (not theme.NEW or self.frame.page == percent):
            return
        self.s["page_size"] = percent
        config.save_settings(self.current_settings())
        if theme.NEW:
            theme.set_look(True, percent)
            self._rebuild_frame()  # every size of the frame is set when it is built
            if self._preview is not None:
                self._preview.set_look(True)

    def _rebuild_frame(self):
        """The new look's frame made again in the theme and page size set now. The old frame goes first: styling it once
        more on its way out was more than half of the wait. Never call this from a signal of the frame's own widgets."""
        old, root = self.frame, self.frame.root
        old.teardown()  # an open caption box is saved here, and a failed save shows a box: the frame is still there then
        self.frame = None
        self.setUpdatesEnabled(False)
        try:
            for gone in (old, root):  # deleted now, or the stylesheet below is worked out for them too
                QCoreApplication.sendPostedEvents(gone, QEvent.DeferredDelete)
            theme.apply(QApplication.instance(), theme.current())
            self._install_frame(True)
        finally:
            self.setUpdatesEnabled(True)

    def _show_log(self):
        """A run or a server start has something to say in the log."""
        self.frame.show_log()

    # ------------------------------------------------------------------ prompts
    def _reload_prompt_combo(self, select=None, texts=True):
        """Fill the box again and select `select` (else the first). The name is each entry's data: the shown text
        may say more. ``texts`` False keeps what is in the two prompt boxes."""
        self.prompt_combo.blockSignals(True)
        self.prompt_combo.clear()
        for p in self.prompts:
            self.prompt_combo.addItem(p["name"] + (" + settings" if p.get("settings") else ""), p["name"])
            self.prompt_combo.setItemData(self.prompt_combo.count() - 1, self._set_tip(p), Qt.ToolTipRole)
        i = max(0, self.prompt_combo.findData(select or ""))
        self.prompt_combo.setCurrentIndex(i)
        self.prompt_combo.blockSignals(False)
        if texts:
            self._prompt_selected(i)
        else:
            self.prompt_combo.setToolTip(self.prompt_combo.itemData(i, Qt.ToolTipRole) or "")
        self._reload_second_combo()

    # the second prompt: every image is asked about twice (backend.py). Never together with Revise: each switches the
    # other off, and what is off says why in its own text.
    def _reload_second_combo(self):
        """Fill the box again, keeping its choice. One that is gone (deleted, or saved under another name by another
        program) gives Off, and that is said: a run must not quietly ask once."""
        box = self.second_combo
        name = box.currentData() if box.count() else self.s["second_prompt"]
        box.blockSignals(True)
        box.clear()
        box.addItem("Off", "")
        for p in self.prompts:
            box.addItem(p["name"], p["name"])
        i = box.findData(name) if name else 0
        if i < 0:
            self._second_note = f"Second prompt set to Off: there is no saved prompt '{name}' any more"
        elif i and self.revise.isChecked():  # both in the settings file
            i, self._second_note = 0, f"Second prompt '{name}' set to Off: it can't be used together with Revise"
        box.setCurrentIndex(max(0, i))
        box.blockSignals(False)
        self._show_second()
        if self.frame is not None:
            self._say_second_off()

    def _say_second_off(self):
        note, self._second_note = self._second_note, ""
        if note:
            self.statusBar().showMessage(note, 12000)
            self._log(note)

    def second_prompt(self):
        """The saved prompt every image is also asked about, or None (Off)."""
        i = self.second_combo.currentIndex() - 1
        return self.prompts[i] if 0 <= i < len(self.prompts) else None

    def _second_changed(self, i):
        if i > 0 and self.revise.isChecked():
            self.revise.setChecked(False)
        self._show_second()

    def _revise_toggled(self, on):
        self.skip.setEnabled(not on)
        if on:
            self.second_combo.setCurrentIndex(0)
        self._show_second()

    def _show_second(self):
        """What the second prompt's boxes and Revise show for the choices made."""
        on, revise = self.second_prompt() is not None, self.revise.isChecked()
        self.second_mode_label.setVisible(on)
        self.second_mode.setVisible(on)
        self.second_combo.setEnabled(not revise)
        self.second_combo.setItemText(0, "Off (not with Revise)" if revise else "Off")
        name = self.second_combo.currentText() + "\n\n" if on else ""  # the box may be too narrow for it
        self.second_combo.setToolTip(SECOND_OFF_TIP if revise else name + SECOND_TIP)
        self.revise.setEnabled(not on)
        new = self.frame is not None and self.frame.new
        self.revise.setText("Revise (off: second prompt)" if on else
                            "Revise captions" if new else "Revise existing captions")
        self.revise.setToolTip(REVISE_OFF_TIP if on else REVISE_TIP)

    @staticmethod
    def _set_tip(prompt):
        keys = [SET_LABELS[k].lower() for k in config.SET_KEYS if k in prompt.get("settings", {})]
        return f"Has remembered settings. Picking it sets: {', '.join(keys)}." if keys else ""

    def prompt_name(self):
        """The name of the selected saved prompt ("" for none), without what the box shows after it."""
        return self.prompt_combo.currentData() or ""

    def _prompt_selected(self, i):
        if 0 <= i < len(self.prompts):
            self.sys_edit.setPlainText(self.prompts[i]["system"])
            self.user_edit.setPlainText(self.prompts[i]["user"])
            self.prompt_combo.setToolTip(self._set_tip(self.prompts[i]))

    def _prompt_picked(self, i):
        """The user picked an entry: a prompt with remembered settings sets them and says what changed."""
        if not 0 <= i < len(self.prompts):
            return
        wanted = self.prompts[i].get("settings") or {}
        self._set_live = self.prompts[i]["name"] if wanted else ""
        self.current_settings()
        changed = {k: v for k, v in wanted.items() if self.s[k] != v}
        if not changed:
            self.frame.show_settings(wanted)
            return
        # The way back holds the user's own values: a value an earlier pick put there, untouched since, keeps the
        # one from before that pick (the arrow keys go through several prompts).
        before, after = self._set_undo or ({}, {})
        before = {k: v for k, v in before.items() if self.s[k] == after[k]}
        after = {k: after[k] for k in before}
        for k, v in changed.items():
            before.setdefault(k, self.s[k])
            after[k] = v
        for k in [k for k in before if before[k] == after[k]]:
            del before[k], after[k]
        self._set_undo = (before, after) if before else None
        self.prompt_menu_put_back.setVisible(bool(before))
        self._change_settings(changed, f"Prompt '{self.prompts[i]['name']}'")
        self.frame.show_settings(wanted)  # an edit not applied yet, of a value the prompt has just as it was, too

    def _change_settings(self, values, lead):
        """Set, save and show some settings at once, and say which changed. A job that runs keeps its own copy."""
        parts = []
        for k in config.SET_KEYS:
            if k not in values:
                continue
            old, new, label = self.s[k], values[k], SET_LABELS[k]
            label = label[0].lower() + label[1:]
            if k in ("prefix", "suffix", "required_words"):
                label = label.replace("caption ", "")
                parts.append(f"{label} {'set' if new else 'cleared'}")
            elif k == "single_line":
                parts.append(f"one line {'on' if new else 'off'}")
            else:
                parts.append(f"{label} {old:g} to {new:g}")
        self.s.update(values)
        for k, box in (("prefix", self.prefix), ("suffix", self.suffix)):
            if k in values:
                box.setText(values[k])
                box.setCursorPosition(0)
        self._apply_review_options()
        self.frame.show_settings(values)
        self._save_settings()
        message = f"{lead}: {', '.join(parts)}. Trigger word unchanged."
        self.statusBar().showMessage(message, 12000)
        self._log(message)

    def put_back_settings(self):
        """The prompt menu: the settings as they were before picking a prompt replaced them."""
        if not self._set_undo:
            return
        before, after = self._set_undo
        self.current_settings()
        edited = [SET_LABELS[k].lower() for k in config.SET_KEYS if k in before and self.s[k] != after[k]]
        if edited and QMessageBox.question(
                self, "Put back the settings", f"Changed since the prompt was picked: {', '.join(edited)}. "
                "Replace with the settings from before?") != QMessageBox.Yes:
            return
        self._set_undo, self._set_live = None, ""
        self.prompt_menu_put_back.setVisible(False)
        values = {k: v for k, v in before.items() if self.s[k] != v}
        if values:
            self._change_settings(values, "Settings from before put back")

    def _update_prompt_menu(self):
        missing = config.missing_builtins(self.prompts)
        self.prompt_menu_builtins.setEnabled(bool(missing))
        self.prompt_menu_builtins.setToolTip("Adds " + ", ".join(p["name"] for p in missing) if missing
                                             else "All built-in prompts are in the list")

    def add_builtin_prompts(self):
        """The prompt menu: the built-in prompts that are not in the list (by name). What is typed stays."""
        missing = config.missing_builtins(self.prompts)
        if not missing:
            return
        name = self.prompt_name()
        self.prompts += missing
        saved = self._save_prompts()
        self._reload_prompt_combo(name, texts=False)
        if saved:
            message = "Added built-in prompts: " + ", ".join(p["name"] for p in missing)
            self.statusBar().showMessage(message, 6000)
            self._log(message)

    def _settings_now(self):
        """The settings a prompt would remember now."""
        s = self.current_settings()
        return config.prompt_settings({k: s[k] for k in config.SET_KEYS})

    def save_prompt(self):
        i = self.prompt_combo.currentIndex()
        if i < 0:
            return self.save_prompt_as()
        p = self.prompts[i]
        also, now = bool(p.get("settings")), self._settings_now()
        # selected but not picked (after a start, say): the settings in use have nothing to do with the prompt's own
        if also and p["name"] != self._set_live and any(now[k] != v for k, v in p["settings"].items()):
            answer = QMessageBox.question(
                self, "Save prompt", f"'{p['name']}' remembers other settings than the ones in use now. Replace them too?"
                "\n\nNo saves only the prompt's text.", QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                QMessageBox.No)
            if answer not in (QMessageBox.Yes, QMessageBox.No):
                return
            also = answer == QMessageBox.Yes
        p["system"] = self.sys_edit.toPlainText()
        p["user"] = self.user_edit.toPlainText().strip()
        if also:
            p["settings"], self._set_live = now, p["name"]
            self.prompt_combo.setItemData(i, self._set_tip(p), Qt.ToolTipRole)
            self.prompt_combo.setToolTip(self._set_tip(p))
        if self._save_prompts():
            self.statusBar().showMessage(f"Saved prompt '{p['name']}'" + (" and its settings" if also else ""), 3000)

    def save_prompt_as(self):
        current = self.prompt_name()
        values = self._settings_now()
        dlg = SaveAsDialog(self.prompts, current, values, self)
        ok = dlg.exec()
        name, remember = dlg.choice()
        dlg.deleteLater()
        if not ok or not name:
            return
        # the prompt that is selected may be saved over, as with Save; another one only after a question
        if name != current and any(p["name"] == name for p in self.prompts) and QMessageBox.question(
                self, "Save prompt", f"Replace the saved prompt '{name}'? This cannot be undone.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        entry = {"name": name, "system": self.sys_edit.toPlainText(), "user": self.user_edit.toPlainText().strip()}
        if remember:
            entry["settings"], self._set_live = values, name
        for i, p in enumerate(self.prompts):
            if p["name"] == name:
                self.prompts[i] = entry
                break
        else:
            self.prompts.append(entry)
        saved = self._save_prompts()
        self._reload_prompt_combo(name)
        if saved:
            self.statusBar().showMessage(f"Saved prompt '{name}'" + (" and its settings" if remember else ""), 3000)

    def delete_prompt(self):
        i = self.prompt_combo.currentIndex()
        if i < 0 or QMessageBox.question(
                self, "Delete prompt", f"Delete '{self.prompts[i]['name']}'? This cannot be undone.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        del self.prompts[i]
        self._save_prompts()
        self._reload_prompt_combo()

    def _save_prompts(self):
        if config.save_prompts(self.prompts):
            return True
        QMessageBox.warning(self, "Prompts not saved", f"{config.PROMPTS_FILE} couldn't be saved: it couldn't "
                            "be read when the app started, so it isn't overwritten, or another program "
                            "has it open or the disk is full. Your prompt change lasts until you close "
                            "the app.")
        return False

    # ------------------------------------------------------------------ images
    def add_images(self):
        self._dialogs += 1  # what other apps hand over waits while a file dialog is open
        try:
            files, _ = QFileDialog.getOpenFileNames(self, "Add images and clips", self.s["last_dir"],
                                                    "Images and clips (*.jpg *.jpeg *.png *.webp *.bmp *.gif *.tif *.tiff "
                                                    "*.mp4 *.mov *.webm *.mkv *.avi *.m4v);;"
                                                    "Images (*.jpg *.jpeg *.png *.webp *.bmp *.gif *.tif *.tiff);;"
                                                    "Video clips (*.mp4 *.mov *.webm *.mkv *.avi *.m4v)")
        finally:
            self._dialogs -= 1
        if files:
            self.s["last_dir"] = os.path.dirname(files[0])
            self._add(files)

    def add_folder(self, recursive):
        self._dialogs += 1
        try:
            d = QFileDialog.getExistingDirectory(self, "Add folder", self.s["last_dir"])
        finally:
            self._dialogs -= 1
        if d:
            self.s["last_dir"] = d
            self._add([d], recursive)

    def _add(self, paths, recursive=False, source=None):
        """List the images in `paths`. Finding them and reading their captions happens on a background
        thread, so a big folder (or a slow network drive) doesn't freeze the window. `source` is the name of the app
        that handed the folder over (Send to): the message then says where the images came from."""
        paths = [p for p in paths if p]
        if not paths:
            return
        gen, known = self.add_gen, self.model.known_keys()
        self.adding += 1
        self.statusBar().showMessage("Adding images…")

        def run():
            unreadable, listing = [], {}
            try:
                found = collect_images(paths, recursive, unreadable, listing)
                new = unique_new(found, known)
                result = (gen, load_entries(new, self.adder.progress.emit, listing), unreadable, "", source, len(found))
            except Exception as e:  # noqa: BLE001
                result = (gen, [], unreadable, str(e), source, 0)
            self.adder.done.emit(result)
        threading.Thread(target=run, daemon=True).start()

    def _added(self, result):
        gen, entries, unreadable, err, source, found = result
        self.adding -= 1
        if gen != self.add_gen:
            return  # the list was cleared while this was scanning
        known = set(self.model.index_of)
        n = self.model.add_entries(entries)
        clashes = [g for g in caption_clashes(self.model.index_of) if not known.issuperset(g)] if n else []
        clips = sum(1 for e in entries if video.is_video(e["path"]))
        msg = f"Added {n:,} image(s)" if not clips else f"Added {n:,} file(s), {clips:,} of them video clip(s)"
        if source:  # a hand-over from another app: say what came from whom, also when there was nothing to add
            if not found:
                msg = f"There were no images in the folder {source} sent"
            elif not n:
                msg = f"No new images from {source}: all {found:,} were in the list already"
            else:
                msg += f" from {source}"
        if unreadable:
            msg += f"; {len(unreadable)} folder(s) couldn't be read (see log)"
            for d in unreadable:
                self._log(f"Couldn't read folder: {d}")
        bad = [e for e in entries if e.get("unreadable")]
        if bad:
            msg += f"; {len(bad)} caption file(s) couldn't be read (see log)"
            for e in bad:
                self._log(f"Couldn't read {caption_path(e['path'])}, so it is left alone: {e['unreadable']}")
            self._show_log()
        if err:
            self._log(f"Adding images failed: {err}")
            QMessageBox.warning(self, "Add images", f"Adding images failed:\n\n{err}")
        if self._recv_notes:  # hand-overs that could not be used are told with this one, not hidden by it
            msg = "  ".join(self._recv_notes + [msg])
            self._recv_notes = []
        self.statusBar().showMessage(msg, 15000 if source else 4000)
        if clashes:
            self._warn_clashes(clashes)

    def _warn_clashes(self, groups):
        """photo.png and photo.jpg both read and write photo.txt: say so before one overwrites the other."""
        def line(g):
            return " + ".join(os.path.basename(p) for p in g) + "  →  " + os.path.basename(caption_path(g[0]))
        for g in groups:
            self._log("Shared caption file: " + " + ".join(g) + "  →  " + caption_path(g[0]))
        shown = "\n".join(line(g) for g in groups[:10])
        if len(groups) > 10:
            shown += f"\n…and {len(groups) - 10} more (see View ▸ Log)"
        QMessageBox.warning(
            self, "Files share a caption file",
            f"{len(groups)} set(s) of files (images or clips) have the same name with different extensions, so "
            f"each set shares one caption file:\n\n{shown}\n\nCaptioning or editing one file overwrites the "
            "caption of the other, and a trainer can't tell which file the caption belongs to. Rename or remove "
            "the duplicates.")

    # ------------------------------------------------------------------ Send to
    def start_receiving(self, interval_ms=2000):
        """Look in this app's inbox now and every 2 seconds (docs/send-to-contract.md). Called by the app once the
        window is up, never by the constructor: a window made by a test or a script looks nowhere. False when this
        process has no send folder."""
        if self._recv_timer is not None or not rulz_sendto.can_receive():
            return self._recv_timer is not None
        self._recv_timer = QTimer(self, interval=interval_ms, timeout=self._recv_tick)
        self._recv_timer.start()
        self._recv_drain = QTimer(self, interval=250, timeout=self._apply_arrivals)  # shows what a look has taken
        self._recv_drain.start()
        QTimer.singleShot(0, self._recv_tick)
        return True

    def _recv_tick(self):
        """Every 2 seconds: a look at the inbox on a thread of its own. It takes what is there at once, busy or not, and
        a look that is stuck on a dead drive does not hold the next one up."""
        if self._closing:
            return
        self._receiver.look()
        self._apply_arrivals()

    def _recv_busy(self):
        """A dialog or a menu is open, or a bulk edit is saving captions: what arrived waits (it is already taken, so the
        launcher is not kept waiting). Captioning running does not count: Add Folder is allowed then, and so is this."""
        return (self._dialogs > 0 or self.writing or QApplication.activeModalWidget() is not None
                or QApplication.activePopupWidget() is not None)

    def _apply_arrivals(self):
        if self._closing:
            return
        self._arrived.extend(self._receiver.take())
        if not self._arrived or self._recv_busy():
            return
        batch, self._arrived = self._arrived, []
        if not all(inc.background for inc in batch):  # all sent by apps an agent is testing: stay behind
            self._bring_forward()
        adds = 0
        for inc in batch:
            if inc.problem or not inc.folder:
                text = inc.problem or f"{inc.who} sent something that cannot be used."
                self._recv_notes.append(text)
                self._log(text)
            else:
                self._add([inc.folder], True, source=inc.who)  # lists the folder on a thread of its own
                adds += 1
        if not adds and self._recv_notes:
            self.statusBar().showMessage("  ".join(self._recv_notes), 15000)
            self._recv_notes = []

    def _bring_forward(self):
        """Raise the window; Windows may only flash its taskbar button instead of taking the focus. Whether to is decided by
        the hand-over (`background`), not by this copy's own RULZ_BACKGROUND: a copy the launcher started for an agent's
        test still comes forward for a send of the user's own."""
        if self.isMinimized():
            self.setWindowState(self.windowState() & ~Qt.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
        QApplication.alert(self, 0)

    def _send_folder(self):
        """(the folder File > Send folder to RulZ AI Trainer would send, None) or (None, why not). The folder is the
        one every listed image lies in, or under; never a whole drive."""
        if not self.model.items:
            return None, "Add images first."
        if self._busy():
            return None, f"{self._doing()}. Wait until it has finished, or stop it."
        if self._send_checking:
            return None, "The folder is being looked at."
        try:
            # (one image of each folder: this runs each time the menu opens, and 20,000 images took 0.2 s)
            one = {os.path.dirname(it["path"]): it["path"] for it in self.model.items}
            common = os.path.commonpath([os.path.dirname(os.path.abspath(p)) for p in one.values()])
        except ValueError:  # other drives
            common = ""
        if not common or not os.path.splitdrive(common)[1].strip("\\/"):
            return None, ("The images are not all in one folder of their own. Use Export dataset…, which puts them "
                          "in one dataset folder.")
        why = rulz_sendto.path_problem("folder", common)
        if why:
            return None, f"Send to cannot open {common} because {why}. Use Export dataset… instead."
        setting = self.s.get("trainer_dir") or ""
        if self._near_trainer_datasets(common, setting):  # only then is the disk asked where the Trainer is
            trainer = export.find_trainer(setting)
            if trainer and folder_settings.is_inside(folder_settings.key_of(export.datasets_dir(trainer)),
                                                     folder_settings.key_of(common)):
                return None, ("RulZ AI Trainer does not take its own datasets folder, or a folder that holds it. Use "
                              "Export dataset…, which puts the images in a dataset folder there.")
        return common, ""

    @staticmethod
    def _near_trainer_datasets(common, setting):
        """True when `common` lies in, or holds, the datasets folder of a place the Trainer may be (the trainer_dir
        setting, or the sibling folder export.find_trainer knows), by the text of the paths alone. This runs each time
        the File menu opens on the window's thread, and asking the disk (export.find_trainer) can hang on a dead or
        sleeping drive, so the disk is asked only when it can matter."""
        global _SIBLING_TRAINER
        places = []
        if setting:
            places.append(setting)
        if _SIBLING_TRAINER is None:
            _SIBLING_TRAINER = str(Path(export.__file__).resolve().parents[1].parent / "RulzTrainer")
        places.append(_SIBLING_TRAINER)
        here = folder_settings.key_of(common)
        for place in places:
            there = folder_settings.key_of(export.datasets_dir(place))
            if folder_settings.is_inside(there, here) or folder_settings.is_inside(here, there):
                return True
        return False

    def _update_send_action(self):
        """Looked at again whenever the File menu opens: the entry is hidden without the launcher, and says why it is
        off."""
        shown = rulz_sendto.available()
        self.a_send.setVisible(shown)
        if not shown:
            return
        folder, why = self._send_folder()
        self.a_send.setEnabled(folder is not None)
        self.a_send.setToolTip(why or f"Opens {folder} in RulZ AI Trainer. The launcher asks first; nothing is moved "
                                      "or copied.")

    def _save_open_editors(self, failed=None):
        """Save what is typed in the open caption boxes and the preview, as an export does. False when a save failed:
        nothing is sent then, and the box that failed stays open with its text. It stops at the first failure, or with
        a `failed` list (quitting) tries every box and adds the images whose text could not be saved to it."""
        before = self._save_errors
        w = self._preview
        if w is not None:
            try:
                if not w.save_typed() or self._save_errors != before:
                    if failed is None:
                        return False
                    failed.append(w.path)
            except RuntimeError:  # the window is already deleted
                self._preview = None
        for ed in self.grid.viewport().findChildren(CaptionEditor):
            if not ed.isHidden():
                before, path = self._save_errors, self.grid.indexAt(ed.geometry().center()).data(PathRole)
                self.grid.commitData(ed)
                if self._save_errors != before:
                    if failed is None:
                        return False
                    failed.append(path)
                    continue
                self.grid.closeEditor(ed, QAbstractItemDelegate.NoHint)
        return not failed

    def _save_kept(self, paths=None):
        """Try again to save the typed captions whose save failed before (their box said the text is kept), of these
        images or of all. Returns the images whose text still can't be saved."""
        left = []
        for row, it in enumerate(self.model.items):
            typed = it.get("unsaved")
            if typed is None or (paths is not None and it["path"] not in paths):
                continue
            if it.get("clash"):  # the file holds a caption found only after this was typed: the user decides
                left.append(it["path"])
                continue
            try:
                self.model.setData(self.model.index(row), typed)
            except RuntimeError as e:
                self._log(f"{e}\nThe caption you typed for it: {typed}")
                left.append(it["path"])
                if "unsaved" not in it:  # the file could be read again and its caption is shown now
                    it["unsaved"], it["clash"] = typed, True
        return left

    def _may_drop_typed(self, title, ask, paths=None):
        """True when no typed caption is lost by going on: all are saved now, or the user gives them up."""
        left = self._save_kept(paths)
        if not left:
            return True
        return self._ask_drop(title, ask, left)

    def _ask_drop(self, title, ask, left):
        names = "\n".join(os.path.basename(p) for p in left[:5]) + ("\n…" if len(left) > 5 else "")
        return QMessageBox.question(self, title, f"{len(left)} caption(s) you typed could not be saved:\n\n{names}"
                                    f"\n\n{ask}", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def send_folder_to_trainer(self):
        """File > Send folder to RulZ AI Trainer: the folder the listed images lie in. The Trainer reads the whole
        folder, so before asking the launcher this looks (on a thread of its own) for images in it that are not in the
        list, and asks first when there are some or when listed images have no caption."""
        folder, why = self._send_folder()
        if folder is None:
            self.statusBar().showMessage(why, 6000)
            return False
        if not self._save_open_editors():
            self.statusBar().showMessage("Not sent: a caption could not be saved", 6000)
            return False
        self._send_checking = True
        self.statusBar().showMessage("Looking at the folder…")
        # with a trigger word set, the captions of images that are not in the list are read too: they go along
        listed = self.model.known_keys() if self._any_trigger() else None

        def run():
            # What is found goes back as it is: the list may change while the folder is looked at, so what is not in
            # the list is counted against the list as it is when the answer arrives (_send_scanned).
            unreadable, found = [], []
            try:
                for p in collect_images([folder], True, unreadable):
                    found.append(os.path.normcase(os.path.normpath(p)))
            except Exception:  # noqa: BLE001
                unreadable.append(folder)
            others = {}  # path -> caption of an image outside the list
            for p in found if listed is not None else ():
                if p not in listed:
                    try:
                        others[p] = read_caption(p)[0]
                    except OSError:
                        pass  # it can't be counted; the Trainer has its own word about such a file
            self._send_bridge.scanned.emit((folder, found, unreadable, others))
        threading.Thread(target=run, daemon=True).start()
        return True

    def _send_scanned(self, result):
        self._send_checking = False
        folder, found, unreadable, others = result
        if self._closing:
            return
        again, _ = self._send_folder()
        if again is None or os.path.normcase(again) != os.path.normcase(folder):
            self.statusBar().showMessage("Not sent: the list or the captioning changed while the folder was looked at", 6000)
            return
        if any(os.path.normcase(u) == os.path.normcase(folder) for u in unreadable):
            QMessageBox.warning(self, "Send to RulZ AI Trainer", f"The folder {folder} could not be read, so it was "
                                "not sent.")
            return
        known = self.model.known_keys()  # the list as it is now, not as it was when the look started
        extra = sum(1 for k in found if k not in known)
        bare = sum(1 for it in self.model.items if not it["caption"].strip())
        lines = []
        if extra:
            lines.append(f"{extra:,} image(s) in the folder are not in the list.")
        if bare:
            lines.append(f"{bare:,} listed image(s) have no caption.")
        if unreadable:
            lines.append(f"{len(unreadable):,} folder(s) inside it could not be read.")
        n = self._captions_with_trigger(others, known)
        if n:
            lines.append(f"{n:,} caption{' starts' if n == 1 else 's start'} with the trigger word. The Trainer adds "
                         "the trigger word itself, so it would be there twice. To leave it out, use File ▸ Export "
                         "dataset… instead and tick \"Leave the trigger word out (RulZ Trainer adds it)\".")
        if lines and QMessageBox.question(
                self, "Send to RulZ AI Trainer",
                f"RulZ AI Trainer reads the whole folder {folder}, not only the list.\n\n" + "\n".join(lines)
                + "\n\nSend it anyway?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            self.statusBar().showMessage("Not sent", 4000)
            return
        self._send_to_trainer(folder)

    def _captions_with_trigger(self, others, known):
        """How many captions of the folder about to be sent start with their image's trigger word: those of the list
        and those of `others` ({path: caption}) that are still not in it. 0, at no cost, with no trigger set."""
        if not self._any_trigger():
            return 0
        trigger_of = self._trigger_of()
        captions = [(it["path"], it["caption"]) for it in self.model.items]
        captions += [(p, c) for p, c in others.items() if p not in known]
        return sum(export.starts_with_trigger(c, trigger_of(p)) for p, c in captions)

    def _send_to_trainer(self, folder):
        """Ask the launcher to open `folder` in RulZ AI Trainer: it asks the user first, and nothing is moved or
        copied. Returns what to tell the user, or None when it could not be asked (the reason is shown)."""
        try:
            rulz_sendto.send(receive.APP_ID, "rulz-trainer", "folder", [str(folder)], start=self._send_start)
        except rulz_sendto.SendError as e:
            QMessageBox.warning(self, "Send to RulZ AI Trainer", str(e))
            return None
        told = "Asked the launcher to open this in RulZ AI Trainer"
        self.statusBar().showMessage(told, 10000)
        return told

    def _export_live(self):
        """For the Export dataset dialog: (captioning is running now, images that failed to caption)."""
        return self._captioning_now(), sum(1 for it in self.model.items if it["status"] == ERROR)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self._add([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()],
                  recursive=True)

    def _selected_rows(self):
        # by the selection's ranges: selectedIndexes() asks the model for the flags of every image
        px = self.proxy
        return sorted({px.mapToSource(px.index(r, 0)).row() for g in self.grid.selectionModel().selection()
                       for r in range(g.top(), g.bottom() + 1)})

    def _selected_as_shown(self):
        """The selected rows in the order the grid shows them, which Caption Selected and Compare follow."""
        return self.proxy.in_shown_order(self._selected_rows())

    def remove_selected(self):
        # paths, taken first: a caption saved now may not pass the filter any more, which ends its selection
        gone = {self.model.items[r]["path"] for r in self._selected_rows()}
        if gone:
            if not self._save_open_editors():  # Qt drops an open box with its card, unsaved
                self.statusBar().showMessage("Nothing was removed: a caption could not be saved", 8000)
                return
            if not self._may_drop_typed("Remove images", "Remove the image(s) and drop that text?", gone):
                return
            rows = [self.model.index_of[p] for p in gone if p in self.model.index_of]
            # don't spend GPU time on images that are off the list
            if self.job_engine.active:
                self.job_engine.drop(gone)
            if self.pending_job:  # a job still waiting for the model
                paths, *rest = self.pending_job
                paths = [p for p in paths if p not in gone]
                self.pending_job = (paths, *rest) if paths else None
            self.model.remove_rows(rows)
            if self.terms_panel.active and not self.proxy.rowCount():
                self.terms_panel.clear_filter()  # nothing is left with that tag

    def clear_list(self):
        if (self.model.items or self.adding) and QMessageBox.question(
                self, "Clear list", "Remove all images from the list?\n(Files on disk are not touched.)",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            if not self._save_open_editors():  # the text typed there would go with the list
                self.statusBar().showMessage("The list was not cleared: a caption could not be saved", 8000)
                return
            if not self._may_drop_typed("Clear list", "Clear the list and drop that text?"):
                return
            self.add_gen += 1  # images still being scanned are dropped too
            self._no_job_note()
            if self.engine.active:
                self.engine.drop(list(self.model.index_of))  # replies on their way are unwanted too
                self.engine.cancel()  # nothing left to caption
            if self.vast.active:  # the rented instance finishes; its results are ignored
                self.vast.drop(list(self.model.index_of))
            self.pending_job = None  # nor for a job waiting for the model (which goes on loading)
            self.model.clear()
            self.terms_panel.clear_filter()
            self.proxy.set_term("")  # also when the panel never knew of a term
            self._update_stats()

    def _save_failed(self, msg):
        self._save_errors += 1
        self._log(msg)
        QMessageBox.warning(self, "Save failed", msg)

    def _disk_replaced(self, path):
        msg = (f"{os.path.basename(caption_path(path))} had been changed outside this list; your text was saved "
               "over it. Undo brings the other caption back.")
        self._log(msg)
        self.statusBar().showMessage(msg, 10000)

    def _term_filter(self, term, mode):
        self._refilter(lambda: self.proxy.set_term(term, mode))
        self._update_stats()

    def _open_preview(self, idx=None):
        """The large preview of the current (or given) image; a new one replaces the old."""
        if idx is None or not idx.isValid():
            idx = self.grid.currentIndex()
            if not idx.isValid():
                sel = self.grid.selectionModel().selectedIndexes()
                idx = sel[0] if sel else self.proxy.index(0, 0)
        if not idx.isValid():
            return
        if self._preview is not None:
            old, self._preview = self._preview, None
            try:
                old.close()
            except RuntimeError:  # already deleted
                pass
        w = PreviewWindow(self.model, self.proxy, idx.row(), on_error=self._save_failed, parent=self,
                          settings=self.current_settings, token_hint=self._token_hint)
        w.setAttribute(Qt.WA_DeleteOnClose)
        w.set_look(theme.NEW)
        self._preview = w
        w.show()

    def _token_hint(self, path, text):
        """The preview's line under the caption: how long `text` is for what is trained, "" with no limit set."""
        row = self.model.index_of.get(path)
        note = "" if row is None else self.model.token_note(row, text)
        return f"Length: {note} (estimate)" if note else ""

    def _preview_path(self, path):
        """The preview of this image, or a message when it is not shown any more (never another image)."""
        row = self.model.index_of.get(path)
        idx = self.proxy.mapFromSource(self.model.index(row)) if row is not None else None
        if idx is not None and idx.isValid():
            self._open_preview(idx)
        else:
            self.statusBar().showMessage(f"{os.path.basename(path)} is no longer shown in the grid", 4000)

    def _refilter(self, change):
        """Run `change`, which sets a new filter. A big selection is taken off meanwhile and what is still shown is
        selected again at once: Qt splits and joins the selection for every group of cards that goes or comes, which
        took seconds with thousands of them. The current image is Qt's to keep, as before."""
        sm = self.grid.selectionModel()
        if self.proxy.held or sum(g.height() for g in sm.selection()) <= BIG_SELECTION:
            return change()
        rows = self._selected_rows()
        sm.clearSelection()
        change()
        shown = [i.row() for i in (self.proxy.mapFromSource(self.model.index(r)) for r in rows) if i.isValid()]
        again = QItemSelection()
        for lo, hi in _runs(shown):  # (sorted there: a sorted grid gives them in any order)
            again.select(self.proxy.index(lo, 0), self.proxy.index(hi, 0))
        sm.select(again, QItemSelectionModel.Select)
        # Qt holds the newest select() as one still being made, and the next Shift+click would take its place
        sm.select(QItemSelection(), QItemSelectionModel.Select)

    def _filter_changed(self, i):
        mode = FILTERS[i][0]
        if mode == "review":
            self.model.recheck()  # the check trails captions by a moment: list what is true now
        self._refilter(lambda: self.proxy.set_filter(mode=mode))
        self._show_view_controls()
        self._update_stats()

    def _reason_changed(self, i):
        code = self.reason_box.itemData(i) or ""
        # before the check: it can fill the box anew, which then shows the problem the grid is filtered by
        self._refilter(lambda: self.proxy.set_filter(reason=code))
        self.model.recheck()  # as when Needs review is picked: list what is true now
        self._update_stats()

    def _sort_changed(self, i):
        """Sort the grid as the Sort box says, once: cards don't move when captions change afterwards."""
        _, order, reverse = SORTS[i]
        self._commit_open_editors()  # sorted by the captions as they are on screen
        QApplication.setOverrideCursor(Qt.WaitCursor)  # about a second for 20,000
        try:
            self._refilter(lambda: self.proxy.apply_order(order, reverse))
        finally:
            QApplication.restoreOverrideCursor()
        self._show_view_controls()
        self.grid.scrollToTop()

    def _update_reasons(self):
        """The problem box: "All problems" and each problem that occurs, with counts. A problem that is gone is no
        longer picked."""
        problems = self.model.problems
        if self.proxy.reason and self.proxy.reason not in problems:
            self._refilter(lambda: self.proxy.set_filter(reason=""))
        entries = [("", f"All problems ({self.model.review:,})")]
        entries += [(c, f"{check.TAGS[c].capitalize()} ({n:,})") for c, n in problems.items()]
        box = self.reason_box
        if entries != self._reasons and not box.view().isVisible():  # not under the user's mouse
            self._reasons = entries
            box.blockSignals(True)
            box.clear()
            for code, text in entries:
                box.addItem(text, code)
            box.setCurrentIndex(max(0, box.findData(self.proxy.reason)))
            box.blockSignals(False)
        self._show_view_controls()

    def _show_view_controls(self):
        """The problem box shows under Needs review only, Sort again only when the grid is sorted."""
        # without a parent (while a frame is taken down) "visible" would open a window of its own
        if self.reason_box.parent() is not None:
            self.reason_box.setVisible(self.proxy.mode == "review" and bool(self.model.problems))
        if self.sort_again_btn.parent() is not None:
            self.sort_again_btn.setVisible(self.proxy.order != ADDED)

    def _apply_search(self):
        self.search_timer.stop()
        if self.search.text().lower() != self.proxy.text:
            self._refilter(lambda: self.proxy.set_filter(text=self.search.text()))
            self._update_stats()

    def _thumb_size(self, v):
        self.s["thumb_size"] = v
        self.grid.set_thumb_size(v)

    def _update_stats(self):
        self._update_reasons()  # first: it may change what is shown
        n, c = len(self.model.items), self.model.captioned_count()
        shown = self.proxy.rowCount()
        checked = f" · {self.model.checked_count():,} of {c:,} checked" if c else ""
        self.a_export.setEnabled(n > 0)
        review = f" · {self.model.review} to review" if self.model.review else ""
        clips = self.model.clips
        what = f"{n} files ({clips} clips)" if clips else f"{n} images"
        self.stats.setText(f"{what} · {c} captioned · {n - c} missing{review}{checked}"
                           + (f" · showing {shown}" if shown != n else ""))
        if self.frame is not None:
            self.frame.stats_changed()

    def _context_menu(self, pos):
        idx = self.grid.indexAt(pos)
        if not idx.isValid():
            return
        if not self.grid.selectionModel().isSelected(idx):
            self.grid.setCurrentIndex(idx)
        path = self.proxy.data(idx, PathRole)  # not idx: captions arriving while the menu is open move the rows
        m = QMenu(self)
        m.addAction("Preview", lambda: self._preview_path(path))
        m.addAction("Caption selected", lambda: self.caption("selected"))
        m.addAction("Compare prompts…", self.compare_prompts)
        m.addAction("Check against image…", lambda: self.check_against_image(True))  # these, also when it is one
        m.addAction("Export selected…", lambda: self.export_dataset(True))
        m.addAction("Clear caption(s)", self._clear_selected_captions)
        can_mark, can_unmark = self._mark_choices()
        if can_mark:
            m.addAction(self.a_checked)
        if can_unmark:
            m.addAction(self.a_unchecked)
        # one string, quoted here: a list leaves a path with a comma and no space unquoted, and Explorer cuts it there
        m.addAction("Show in Explorer", lambda: subprocess.Popen(f'explorer /select,"{os.path.normpath(path)}"'))
        m.addAction("Remove from list", self.remove_selected)
        m.exec(self.grid.viewport().mapToGlobal(pos))
        m.deleteLater()

    def _clear_selected_captions(self):
        rows = self._selected_rows()
        if self._edit_refused():
            return
        if not rows or QMessageBox.question(
                self, "Clear captions", f"Empty the caption of {len(rows)} image(s)?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        result = self._apply_changes([(r, "") for r in rows], "clear captions")
        if result is None:
            return
        _, failed, skipped = result
        if failed or skipped:
            msg = (f"{len(failed)} caption file(s) couldn't be written (see View ▸ Log):\n\n"
                   + "\n".join(failed[:5])) if failed else ""
            if skipped:
                msg += (("\n\n" if msg else "") + f"{len(skipped)} caption file(s) were changed by another "
                        "program since they were loaded and are left as they are (now shown as they are on "
                        "disk):\n\n" + "\n".join(skipped[:5]))
            QMessageBox.warning(self, "Clear captions", msg)

    # ------------------------------------------------------------------ editing many captions, undo
    def _apply_changes(self, changes, label):
        """Save [(row, caption)] as one undo step. Returns (captions changed, error messages, skipped
        files); both lists are in the log too. One file that can't be written doesn't stop the rest.
        A caption file that another program changed since it was loaded is not written over: the new
        text is computed from the old one. It is skipped, and shown as it is on disk now. A caption with typed
        text that could not be saved yet is left alone too, with an error message: that text would be lost.

        All changes go into a restore point before the first is written. Returns None, with nothing changed, when that
        can't be saved and the user cancels.

        Thousands of files take a minute, so the cursor waits, and a dialog shows the progress for
        many. The dialog's events can reach the window (a folder scan adding images), so the row of each
        image is looked up when its turn comes, never trusted from the start."""
        if self.writing:
            return 0, [], []
        if self._edit_refused():  # also Tags and words, whose panel is open beside the window
            return None
        changed, failed, skipped = 0, [], []
        # with the caption each new text was planned from: one that changes during the loop (a job's
        # caption arriving while the progress dialog lets events in) is not written over
        items = self.model.items
        todo = [(items[r]["path"], text, items[r]["caption"], items[r]["has_file"]) for r, text in changes]
        go, point = self._open_point(restore.EDIT, label, len(todo), changes=[
            (items[r]["path"], items[r]["caption"], items[r]["has_file"], tidy(text), True) for r, text in changes])
        if not go:
            return None
        skip = point.skip if point else lambda path: None  # for each one that is not written after all
        group = self.model.history.group(label)
        progress, ahead = None, SaveAhead()
        self.writing = True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if len(todo) > PROGRESS_FROM:
                progress = self._saving_box(len(todo), label)
            for n, (path, text, planned_from, had_file) in enumerate(todo):
                if n % PROGRESS_EVERY == 0:
                    if progress:
                        progress.setValue(n)
                    ahead.start([(p, self._edit_work(p, new, old))
                                 for p, new, old, _ in todo[n:n + PROGRESS_EVERY]])
                saved = ahead.result(path)
                row = self.model.index_of.get(path)
                if row is None:  # taken off the list meanwhile
                    skip(path)
                    continue
                if self.model.items[row].get("unsaved") is not None:
                    skip(path)
                    failed.append(f"{os.path.basename(caption_path(path))} was left as it is: text typed for this "
                                  "caption isn't saved yet")
                    self._log(failed[-1])
                    continue
                if self.model.items[row]["caption"] != planned_from:
                    name = os.path.basename(caption_path(path))
                    skip(path)
                    skipped.append(name)
                    self._log(f"{name} got a new caption while the edit was saving, so it was left as it is")
                    continue
                try:
                    disk = self.model.changed_on_disk(row) if saved is None else None
                    if disk is not None:
                        name = os.path.basename(caption_path(path))
                        self.model.show_caption(row, disk, os.path.exists(caption_path(path)))
                        skip(path)
                        skipped.append(name)
                        self._log(f"{name} was changed by another program since it was loaded, so it was left as it is")
                        continue
                    if self.model.set_caption(row, text, stats=False, group=group, saved=saved):
                        changed += 1
                    else:
                        skip(path)  # it was so already
                except (RuntimeError, UnicodeEncodeError) as e:  # the second: a character no file can hold
                    why = str(e)
                    if isinstance(e, WriteFailed):
                        why += self._write_failed(point, path, planned_from, had_file)
                    else:  # nothing was written
                        skip(path)
                    failed.append(why)
                    self._log(why)
        finally:
            ahead.close()
            if point:
                point.close()
            if progress:
                progress.close()
                progress.deleteLater()
            QApplication.restoreOverrideCursor()
            self.writing = False
        self.model.stats_changed.emit()
        self._update_undo()  # "Undo find and replace (12)": the count, now that the step is whole
        return changed, failed, skipped

    def _edit_work(self, path, text, planned_from):
        """For SaveAhead: the write of one caption of a bulk edit, or None when that is for its turn to find out."""
        row = self.model.index_of.get(path)
        if row is None or self.model.items[row]["caption"] != planned_from:
            return None
        return self.model.save_work(path, text, lambda row: self.model.changed_on_disk(row) is None)

    def _saving_box(self, n, title):
        """The progress of saving `n` captions."""
        box = QProgressDialog(f"Saving {n:,} captions…", None, 0, n, self)
        box.setWindowTitle(title.capitalize())
        # the whole app: Window modality left the Find and Replace dialog (a sibling) clickable
        box.setWindowModality(Qt.ApplicationModal)
        box.setMinimumDuration(0)
        box.setAutoClose(False)
        box.setAutoReset(False)
        return box

    def _captions(self, scope):
        """[(row, caption)] of the selected images, or of the ones the grid shows. Captions that
        couldn't be read are left out: they are shown empty, not as what the file holds."""
        if scope == "selected":
            rows = self._selected_rows()
        else:
            rows = [self.proxy.mapToSource(self.proxy.index(i, 0)).row() for i in range(self.proxy.rowCount())]
        return [(r, self.model.items[r]["caption"]) for r in rows if not self.model.items[r].get("unreadable")]

    def _edit_refused(self):
        """True, and said, while captions are checked against the images: a bulk edit waits for that to end. (During a
        captioning run it is allowed. Typing in one caption is always.)"""
        if self.check_run is None:
            return False
        self.statusBar().showMessage(f"Nothing was changed: {self._doing(True)}. Wait for it or stop it first", 6000)
        return True

    def edit_captions(self, action):
        if self._edit_refused():
            return
        self._commit_open_editors()
        self._apply_search()  # "the images shown" is what the search box says now
        dlg = BulkEditDialog(self._captions, self._apply_changes, len(self._selected_rows()),
                             self.proxy.rowCount(), action, self)
        dlg.exec()
        dlg.deleteLater()  # its parent, the window, would keep it until the app closes (here and below)

    def _mark_choices(self):
        """(Mark as checked, Remove checked mark): which of the two has something to do for the selection. A checked
        caption with a new problem can be marked again."""
        items = [self.model.items[r] for r in self._selected_rows()]
        return (any(it["caption"].strip() and ("ok" not in it or it.get("issues")) for it in items),
                any("ok" in it for it in items))

    def mark_checked(self):
        """The selected captions are fine as they are, until they change. What is being typed is saved first, and when
        that fails nothing is marked."""
        paths = [self.model.items[r]["path"] for r in self._selected_rows()]  # a saved card may leave the filter
        if not paths:
            self.statusBar().showMessage("Select the images to mark as checked", 4000)
            return
        if not self._save_open_editors():
            self.statusBar().showMessage("Nothing was marked: a caption could not be saved", 8000)
            return
        rows = [self.model.index_of[p] for p in paths if p in self.model.index_of]
        marked = []
        self._refilter(lambda: marked.append(self.model.mark_checked(rows)))
        n, left = marked[0], len(rows) - marked[0]
        msg = f"{n:,} caption(s) marked as checked" if n else "Nothing was marked"
        if left:
            msg += f"; {left:,} left out (no caption, or typed text that isn't saved)"
        self.statusBar().showMessage(msg, 4000)

    def unmark_checked(self):
        rows = self._selected_rows()
        removed = []
        self._refilter(lambda: removed.append(self.model.unmark_checked(rows)))
        self.statusBar().showMessage(f"Checked mark removed from {removed[0]:,} caption(s)", 4000)

    def _marks_problem(self, msg):
        self._log(msg)
        self._show_log()
        # a moment later: this can come while images are being added, whose own message would replace it
        QTimer.singleShot(0, lambda: self.statusBar().showMessage(msg, 15000))

    def undo(self):
        if not self.a_stop.isEnabled():  # see _update_undo
            self._replay(self.model.undo, "Undid", "undo")

    def redo(self):
        if not self.a_stop.isEnabled():
            self._replay(self.model.redo, "Redid", "redo")

    def _replay(self, step, did, verb):
        if self.writing:  # a bulk edit is saving: its dialog's events must not start another job
            return
        self._commit_open_editors()  # what is being typed is the newest change
        steps = getattr(self.model.history, verb)
        n = len(steps[-1]["changes"]) if steps else 0
        progress = None
        self.writing = True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if n > PROGRESS_FROM:  # as in _apply_changes: a job of thousands of captions takes many seconds
                progress = self._saving_box(n, f"{verb} {steps[-1]['label']}")
            result = step(progress.setValue if progress else None, PROGRESS_EVERY)
        finally:
            if progress:
                progress.close()
                progress.deleteLater()
            QApplication.restoreOverrideCursor()
            self.writing = False
        if result is None:
            return self.statusBar().showMessage(f"Nothing to {verb}", 3000)
        label, done, left = result
        msg = f"{did} {label}: {done:,} caption(s)"
        if left:
            msg += (f"; {left:,} left as they are (changed since, couldn't be written, typed text isn't saved yet, "
                    "or the image is off the list)")
        self.statusBar().showMessage(msg, 8000 if left else 4000)

    def _update_undo(self):
        for a, steps, name in ((self.a_undo, self.model.history.undo, "Undo"),
                               (self.a_redo, self.model.history.redo, "Redo")):
            # not while a job runs: its next caption would wipe what Redo holds and split the job
            a.setEnabled(bool(steps) and not self.a_stop.isEnabled())
            n = len(steps[-1]["changes"]) if steps else 0
            label = steps[-1]["label"].replace("&", "&&") if steps else ""  # a prompt's name can hold an &
            a.setText(f"{name} {label}" + (f" ({n:,})" if n > 1 else "") if steps else name)
            a.setToolTip(self._not_while() if self.a_stop.isEnabled() else "")
        self._update_review()  # it changes with the start and the end of a run too

    # ------------------------------------------------------------------ restore points and review
    def _open_point(self, kind, label, total, run_id=None, changes=None):
        """(go on, restore point) for captions that are about to be written; `changes` are logged to it at once. When
        that can't be saved, a box asks whether to go on without: (True, None), or not: (False, None). Other things may
        have happened while the box was open, so look rows up again by path afterwards."""
        point = None
        try:
            point = restore.begin(kind, label, total, run_id)
            point.log(changes or [])
            return True, point
        except OSError as e:
            if point is not None:
                point.close()
            reason = str(e.strerror or e).rstrip(".")
        self._log(f"The restore point for {label} can't be saved: {reason}")
        box = QMessageBox(QApplication.activeModalWidget() or self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Restore point not saved")
        box.setText(f"The restore point can't be saved ({reason}). Without it these changes can only be undone while "
                    "the app is open.")
        go = box.addButton("Go on without it", QMessageBox.AcceptRole)
        cancel = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        box.deleteLater()
        return box.clickedButton() is go, None

    @staticmethod
    def _write_failed(point, path, before, had_file):
        """Writing the caption of `path` failed after `before` was logged to `point` (None: there is none). The write may
        have emptied the file or cut it short, so the logged line is only taken off when the file still holds `before`.
        Returns what to add to the error: where the old caption is, or ""."""
        if point is None:
            return ""
        if restore.holds(path, before, had_file):
            point.skip(path)
            return ""
        return OLD_CAPTION_KEPT

    def _open_job_point(self, kind, label, rows, run_id=None):
        """The restore point of a job that is about to begin. Returns the job's rows as they are now, or None when the
        job must not begin."""
        paths = [self.model.items[r]["path"] for r in rows]
        go, point = self._open_point(kind, label, len(paths), run_id)
        rows = [self.model.index_of[p] for p in paths if p in self.model.index_of]
        if not go or not rows or self._busy():
            if point:
                point.close()
            self.statusBar().showMessage("Captioning was not started", 4000)
            return None
        self._set_job_point(point)
        return rows

    def _set_job_point(self, point, asked=True):
        """Captions of the job that begins now go into `point` (None: the user goes on without one, when asked)."""
        self._end_job_point()  # of a job whose last signal is still on its way
        self.job_point, self.job_no_point = point, point is None and asked
        self._review_new = 0

    def _end_job_point(self):
        """The job is over (or never began): close its restore point, and offer the captions it wrote for review."""
        point, self.job_point = self.job_point, None
        wrote, self.job_wrote = self.job_wrote, 0
        self.job_no_point = self.job_started = False
        if point is not None:
            point.close()
        if wrote and (point is None or point.count):
            self._points_gen += 1  # newer than what a look that is still going will find
            self._last_run = point.info if point is not None else None
            self._review_new = point.count if point is not None else 0
            self._unlogged_run = time.time() if point is None else 0

    def _look_for_points(self, prune=False):
        """Find the newest run that can be reviewed (after a start, or when points were deleted), and with `prune`
        delete old points first. On a thread of its own: thousands of files on a slow drive must not hold the window."""
        self._points_gen += 1
        gen, bridge = self._points_gen, self._points_bridge

        def run():
            info = None
            try:
                if prune:
                    restore.prune()
                info = next((i for i in restore.points() if i.kind in (restore.RUN, restore.VAST) and not i.active),
                            None)
            except Exception:  # noqa: BLE001
                pass
            try:
                bridge.found.emit((gen, info))
            except RuntimeError:  # the window is gone
                pass
        threading.Thread(target=run, daemon=True).start()

    def _points_found(self, result):
        gen, info = result
        if gen != self._points_gen:
            return
        if info is not None and info.created <= self._unlogged_run:
            info = None  # older than the last run, which has no restore point
        if info is None or self._last_run is None or info.id != self._last_run.id:
            self._review_new = 0  # that run's point was deleted
        self._last_run = info
        self._update_review()

    def _update_review(self):
        running = self.a_stop.isEnabled()
        n = 0 if running else self._review_new
        self.a_review.setText(f"Review changes ({n:,})…" if n else "Review last run…")
        self.a_review.setEnabled(not running and self._last_run is not None)
        self.a_review.setToolTip(self._not_while() if running else "Step through the captions of a run: keep, "
                                 "revert or edit each" if self._last_run else "There is no run to review")
        self.a_restore.setEnabled(not running)
        self.a_restore.setToolTip(self._not_while() if running else "Bring back the captions from before a run or a "
                                  "bulk change")
        if self.frame is not None:
            self.frame.review_changed(n)

    def review_last_run(self):
        """Captions > Review last run: step through the captions the newest run wrote."""
        info = self._last_run
        if self.a_stop.isEnabled() or self.writing or info is None:
            return
        self._commit_open_editors()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            changes, why = restore.load(info.id), "Its restore point is no longer there."
        except OSError as e:
            changes, why = [], f"Its restore point can't be read ({e.strerror or e})."
        finally:
            QApplication.restoreOverrideCursor()
        if not changes:
            QMessageBox.information(self, "Review changes", f"This run can't be reviewed. {why}")
            self._look_for_points()
            return
        when = QLocale().toString(QDateTime.fromSecsSinceEpoch(int(info.created)), QLocale.ShortFormat)
        w = ReviewWindow(changes, f"Review changes: {info.label}, {when}", self, self)
        try:
            w.exec()
        finally:
            self.put_done()
            w.deleteLater()

    def open_restore_points(self):
        """Captions > Restore points: bring back captions from before a run or a bulk change."""
        if self.a_stop.isEnabled() or self.writing:
            return
        self._commit_open_editors()
        dlg = RestoreDialog(self, self)
        try:
            dlg.exec()
        finally:
            self.put_done()
            dlg.deleteLater()
        self._look_for_points()  # they may have been deleted there

    # what the review window and the restore points dialog write captions with (their `host`)
    def put(self, path, text, has_file, expect, expect_file, label):
        """Make `text` the caption of `path` (has_file=False: take its caption file away), but only while the caption is
        still `expect`. Returns "" when done, else why not. All that one review window writes is one undo step (a step
        for each would push the run out of what can be undone), until put_done(). It is one restore point too, but a
        caption changed a second time starts a new one."""
        why = self._put_refused()
        if why:
            return why
        if self._put_group is None:
            self._commit_open_editors()
            go, point = self._open_point(restore.RESTORE, label, 0)
            if not go:
                return "Nothing was changed, because the restore point can't be saved"
            self._put_point, self._put_group = point, self.model.history.group(label)
        elif self._put_point is not None and self._put_point.holds_change(path):
            # A second change of the same caption: load() joins the lines of one point, so should this write cut the
            # file, the caption it holds now would be hidden behind the older one. It gets a point of its own.
            go, point = self._open_point(restore.RESTORE, label, 0)
            if not go:
                return "Nothing was changed, because the restore point can't be saved"
            if self._put_point is not None:
                self._put_point.close()
            self._put_point = point
        if self._put_point is not None:
            try:
                self._put_point.log([(path, expect, expect_file, text, bool(has_file or tidy(text)))])
            except OSError as e:
                return f"Nothing was changed, because the restore point can't be written ({e.strerror or e})"
        why, tried = self._put_one(path, text, has_file, expect, expect_file, self._put_group)
        if tried:
            kept = self._write_failed(self._put_point, path, expect, expect_file)
            why += kept
            if kept:  # trying again logs what is left of the file: in this point that would hide the old caption
                self.put_done()
        elif why and self._put_point is not None:
            self._put_point.skip(path)
        self.model.stats_changed.emit()
        self._update_undo()
        return why

    def put_done(self):
        """The window that used put() is closed (or its next put() is to start a new restore point)."""
        point, self._put_point, self._put_group = self._put_point, None, None
        if point is not None:
            point.close()

    def put_many(self, items, label):
        """put() for many [(path, text, has_file, expect, expect_file)]: one undo step and one restore point. Returns
        (captions written, [why each other one was not]), or None when the user cancelled and nothing was changed."""
        why = self._put_refused()
        if why:
            return 0, [why]
        self._commit_open_editors()
        go, point = self._open_point(restore.RESTORE, label, len(items), changes=[
            (path, expect, expect_file, text, bool(has_file or tidy(text)))
            for path, text, has_file, expect, expect_file in items])
        if not go:
            return None
        group = self.model.history.group(label)
        done, problems, progress, ahead = 0, [], None, SaveAhead()
        self.writing = True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if len(items) > PROGRESS_FROM:
                progress = self._saving_box(len(items), label)
            for n, (path, *change) in enumerate(items):
                if n % PROGRESS_EVERY == 0:
                    if progress:
                        progress.setValue(n)
                    ahead.start([(it[0], self._put_work(*it)) for it in items[n:n + PROGRESS_EVERY]])
                why, tried = self._put_one(path, *change, group, ahead.result(path))
                if why:
                    if tried:
                        why += self._write_failed(point, path, *change[2:])
                    elif point:
                        point.skip(path)
                    problems.append(why)
                    self._log(why)
                else:
                    done += 1
        finally:
            ahead.close()
            if point:
                point.close()
            if progress:
                progress.close()
                progress.deleteLater()
            QApplication.restoreOverrideCursor()
            self.writing = False
        self.model.stats_changed.emit()
        self._update_undo()
        return done, problems

    def _put_refused(self):
        if self._closing:
            return "Nothing was changed: the app is closing"
        if self.a_stop.isEnabled():
            return f"Nothing was changed: {self._doing(True)}. Wait for it or stop it first"
        return "Nothing was changed: other captions are being saved" if self.writing else ""

    def _put_work(self, path, text, has_file, expect, expect_file):
        """For SaveAhead: what _put_one() does to the file, or None when that is for its turn to find out."""
        row = self._row_of(path)
        if row is not None:
            return self.model.put_back_work(self.model.items[row]["path"], text, has_file, expect, expect_file)
        change = restore.Change(path, expect, expect_file, text, has_file)
        return lambda: save_file(path, lambda: restore.put_file(path, text, has_file),
                                 lambda: restore.state(change)[0] == restore.SAME)

    def _put_one(self, path, text, has_file, expect, expect_file, group, saved=None):
        """Returns ("" when done, else why not; whether it failed while writing, not before). `saved`: what became of
        _put_work(), if anything."""
        row = self._row_of(path)
        if row is not None:
            why = "" if saved is not None else self.model.check_put_back(row, expect, expect_file)
            if why:
                return why, False
            why = self.model.put_back(row, text, has_file, expect, expect_file, group, checked=True, saved=saved)
            return why, bool(why)
        # not in the list: straight to its file, when that still holds `expect` (as the "before" of a change: SAME)
        name = os.path.basename(caption_path(path))
        if saved is None:
            state = restore.state(restore.Change(path, expect, expect_file, text, has_file))[0]
            if state != restore.SAME:
                return f"{name} was left as it is: " + {
                    restore.GONE: "its image is no longer there",
                    restore.UNREADABLE: "it couldn't be read"}.get(state, "its caption was changed since"), False
        try:
            if saved is None:
                restore.put_file(path, text, has_file)
            elif saved.error is not None:
                raise saved.error
        except OSError as e:
            return f"{name} couldn't be written: {e}", True
        return "", False

    def _row_of(self, path):
        """The row of the image, also when the list has its path in another case (one file on Windows), or None."""
        index = self.model.index_of
        if path in index:
            return index[path]
        if self._row_keys[0] is not index or self._row_keys[1] != len(index):  # the list changed since
            self._row_keys = (index, len(index), {os.path.normcase(p): p for p in index})
        return index.get(self._row_keys[2].get(os.path.normcase(path)))

    def _apply_review_options(self):
        self.model.set_review_options(check.flag_words(self.s["flag_words"]),
                                      [c for c in self.s["review_skip"].split(",") if c],
                                      self.suffix.text(), self.prefix.text(), self.trigger.text().strip(),
                                      check.flag_words(self.s["required_words"]),
                                      check.flag_words(self.s["banned_words"]),
                                      folders=self.s.get("folder_settings") or {}, limit=self.s["token_limit"])
        if self._preview is not None:
            try:
                self._preview.refresh_token_hint()
            except RuntimeError:  # the window is already deleted
                self._preview = None

    # ------------------------------------------------------------------ settings / servers
    def current_settings(self):
        self.s.update(prefix=self.prefix.text(), suffix=self.suffix.text(), trigger=self.trigger.text().strip(),
                      skip_existing=self.skip.isChecked(), revise_existing=self.revise.isChecked(),
                      last_prompt=self.prompt_name(), second_prompt=self.second_combo.currentData() or "",
                      second_mode=self.second_mode.currentData())
        return dict(self.s)

    def open_settings(self):
        if self.frame.open_side("settings"):  # the new look: a side panel
            return
        dlg = SettingsDialog(self.current_settings(), self)
        s = dlg.result_settings() if dlg.exec() else None
        dlg.deleteLater()
        if s is not None:
            self.apply_settings(s)

    def apply_settings(self, s):
        """Use and save the settings from Settings (the dialog, or the new look's side panel)."""
        self.s = s
        self._apply_review_options()
        self._save_settings()

    def _save_settings(self):
        if not config.save_settings(self.s):
            QMessageBox.warning(self, "Settings not saved", f"{config.SETTINGS_FILE} couldn't be saved: it "
                                "couldn't be read when the app started, so it isn't overwritten, or "
                                "another program has it open or the disk is full. The new settings last "
                                "until you close the app.")

    def open_folder_settings(self):
        """Captions > Folder settings: a prompt, prefix, suffix or trigger word for one folder of the list."""
        self._commit_open_editors()
        s = self.current_settings()
        folders = folder_settings.folders_of([it["path"] for it in self.model.items])
        main = {"system": self.sys_edit.toPlainText(), "user": self.user_edit.toPlainText().strip(),
                "prefix": s["prefix"], "suffix": s["suffix"], "trigger": s["trigger"]}
        dlg = FolderSettingsDialog(s.get("folder_settings") or {}, folders, main, self)
        table = dlg.result_table() if dlg.exec() else None
        dlg.deleteLater()
        if table is None or table == (self.s.get("folder_settings") or {}):
            return
        self.s["folder_settings"] = table  # a new object: a job already running keeps the table it started with
        self._apply_review_options()
        if not config.save_settings(self.s):
            QMessageBox.warning(self, "Settings not saved", f"{config.SETTINGS_FILE} couldn't be saved. The folder "
                                "settings last until you close the app.")

    def set_light_mode(self, on):
        """Switch the whole app between the dark and light theme right away and remember it."""
        mode = theme.LIGHT if on else theme.DARK
        if mode == theme.current():
            return
        if theme.NEW:
            theme.set_mode(mode)
            QTimer.singleShot(0, self._retheme_new)  # the switch that was clicked is in the frame made again
        else:
            theme.apply(QApplication.instance(), mode)
            self.frame.retheme()
        self.grid.empty_logo = None
        self.grid.viewport().update()
        self.s["theme"] = mode
        config.save_settings(self.current_settings())

    def _retheme_new(self):
        """The new look's half of set_light_mode, once its click is done with. The side panel that was open stays."""
        if theme.NEW:  # else the look was switched meanwhile, which put the theme on
            self._side_after = self.frame.side_name
            self._rebuild_frame()

    def _log(self, line):
        self.log_view.appendPlainText(line)

    def _managed_sig(self):
        return tuple(str(self.s[k]) for k in MANAGED_KEYS)

    def _launch_servers(self):
        """Start llama-server(s) in a background thread (loading a model takes a while)."""
        s = dict(self.s)
        self.starting = True
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.statusBar().showMessage("Loading model onto GPU(s)… (see View ▸ Log)")
        self._show_log()

        ticket = self.servers.begin()  # here, so a Stop pressed from now on reaches this start

        def run():
            # start() kills what it launched if it fails or is cancelled, so no stop() here:
            # that could kill servers a newer start already brought up
            try:
                eps = self.servers.start(s, self.bridge.log.emit, ticket=ticket)
                self.bridge.ready.emit(eps)
            except StartCancelled:
                self.bridge.cancelled.emit()
            except Exception as e:  # noqa: BLE001
                self.bridge.error.emit(str(e))
        threading.Thread(target=run, daemon=True).start()

    def start_servers_only(self):
        self.current_settings()
        if self.s["backend"] != "managed":
            QMessageBox.information(self, "Servers", "The external backend is selected; there is nothing to start.")
        elif self.starting:
            return
        elif self.engine.active and self.run_managed:
            # a restart would kill the servers the job is using and fail every image left
            self.statusBar().showMessage(("The check against the images" if self.check_run else "Captioning")
                                         + " is using the servers: stop it first", 4000)
        elif self.servers.running() and self.server_sig == self._managed_sig():
            # same settings: reloading would only re-read the whole model from disk
            self.statusBar().showMessage(f"{len(self.servers.endpoints)} server(s) already running", 4000)
        else:
            self.server_sig = self._managed_sig()
            self._launch_servers()

    def stop_servers(self):
        if self.engine.active and self.run_managed:
            if QMessageBox.question(self, "Stop servers", (
                    "Captions are being checked against the image on these servers. Stop the check and the servers?"
                    if self.check_run else "Captioning is running on these servers. Stop captioning and the servers?"),
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            self._no_job_note()
            self.engine.cancel()  # first, so the dropped connections count as stopped, not failed
        self.servers.cancel()
        self.servers.stop()
        self.server_sig = None
        self.statusBar().showMessage("Servers stopped", 3000)

    def _servers_ready(self, eps):
        if not self.servers.running():  # stopped (or one died) between its health check and now
            return self._servers_cancelled()
        self.starting = False
        self.statusBar().showMessage(f"{len(eps)} server(s) ready", 4000)
        if self.pending_job:
            job, self.pending_job = self.pending_job, None
            self._run_engine(eps, *job)
        else:
            self._start_ended()  # its job was cleared away, or Stop came just as the model finished

    def _servers_error(self, msg):
        self.starting = False
        self.server_sig = None
        waiting, self.pending_job = self.pending_job, None
        self._start_ended()
        if waiting:  # the job ends here; before the box, which stays open until you are back at the PC
            self._post_job_note(msg)
        QMessageBox.critical(self, "Server failed to start", msg)

    def _servers_cancelled(self):
        self.starting = False
        self.server_sig = None
        if self.pending_job:  # stopped by the user: no note
            self.pending_job = self.job_note = None
        self._start_ended()
        self.statusBar().showMessage("Server start stopped", 4000)

    def _start_ended(self):
        """A server start ended without a job to run: the controls go back to idle, unless a job runs elsewhere
        (vast.ai or an external server). The rows, the progress bar and Stop are that job's then."""
        if not self.engine.active and not self.vast.active:
            if not self.job_started:  # the job that waited for the model (one that ran ends in _on_finished)
                self._end_job_point()
            self._controls_idle()

    def _controls_idle(self):
        self._reset_queued()
        self.check_run = None
        self.progress.setVisible(False)
        self.a_stop.setEnabled(False)
        self._new_eta()
        self._update_undo()  # after Stop: undo is off while Stop is on

    # ------------------------------------------------------------------ captioning
    def _commit_open_editors(self):
        """Save what is typed in an open caption box and close it (Ctrl+Return works from inside one),
        so the job sees it as the image's caption. Text typed in the large preview counts the same."""
        self._commit_preview()
        for ed in self.grid.viewport().findChildren(CaptionEditor):
            if not ed.isHidden():  # closed editors are hidden until they are deleted
                before = self._save_errors
                self.grid.commitData(ed)
                if self._save_errors == before:  # else it stays open with its text
                    self.grid.closeEditor(ed, QAbstractItemDelegate.NoHint)

    def _commit_preview(self):
        """Save what is typed in the preview window through the model, as a commit of a grid box does."""
        w = self._preview
        if w is None:
            return
        try:
            w.save_typed()
        except RuntimeError:  # the window is already deleted
            self._preview = None

    def _commit_preview_of(self, path):
        """Save the preview's typing when a job's caption arrives for that image (or for the other image of a pair
        sharing its caption file). Not for other images: each save would be an undo step of its own, tidy the text
        in the middle of typing, and show its error again."""
        w = self._preview
        if w is not None and w.path and (os.path.normcase(caption_path(w.path))
                                         == os.path.normcase(caption_path(path))):
            self._commit_preview()

    def _busy(self):
        # a check counts until its last answer is handled: a run begun before that would get its late signals
        return self.engine.active or self.starting or self.vast.active or self.check_run is not None

    def _captioning_now(self):
        """Captions are being made, so the ones on the list may be replaced any moment (a check never does that)."""
        return self._busy() and self.check_run is None

    def _doing(self, inside=False):
        """What the job that is going does, as the start of a sentence, or `inside` one."""
        text = "Captions are being checked against the image" if self.check_run else "Captioning is running"
        return text[0].lower() + text[1:] if inside else text

    def _not_while(self):
        return "Not while captions are being checked" if self.check_run else "Not while captioning"

    def _job_rows(self, which, s):
        """The rows Caption All (which="all") or Caption Selected would caption."""
        if which == "selected":
            rows = self._selected_as_shown()
        else:  # everything currently visible in the grid
            self.proxy.refilter()  # a box closed just now: its image may not pass the filter any more
            rows = self.proxy.shown_rows()
        if which == "all" and s.get("revise_existing"):
            # revising takes captioned images too, but never a caption file that couldn't be read: its caption is
            # unknown, so there is nothing to correct and a caption of its own may be lost
            rows = [r for r in rows if not self.model.items[r].get("unreadable")]
        elif s["skip_existing"] and which == "all":
            # a caption file that couldn't be read may well hold a caption: leave it alone too
            rows = [r for r in rows if not self.model.items[r]["caption"].strip()
                    and not self.model.items[r].get("unreadable")]
        return rows

    def _begin_job(self, rows, engine, label):
        """Mark rows queued and start the job's bookkeeping (snapshots, undo group, Stop button)."""
        self.model.set_statuses(rows, QUEUED)
        self.snapshots = {self.model.items[r]["path"]: self.model.items[r]["caption"] for r in rows}
        self.job_group = self.model.history.group(label)
        self._count_job(rows, engine)

    def _begin_check(self, rows):
        """_begin_job for a check against the images: no snapshots, no undo group and no restore point, because it
        writes nothing. An image whose captioning failed stays shown as failed."""
        self.check_run = CheckRun()
        self.check_run.chosen = [self.model.items[r]["path"] for r in rows]
        self.model.set_statuses(rows, QUEUED, only=(IDLE,))
        self.snapshots, self.job_group = {}, None
        self._count_job(rows, self.engine)

    def _count_job(self, rows, engine):
        self.failures = self.warnings = self.unread = 0
        self.job_saved = set()
        self.job_engine = engine
        self._new_eta()
        # for the job note (docs/job-notes-contract.md): when it began, how much work, which folder, which run
        self.job_note = {"start": time.time(), "total": len(rows), "stopped": False, "id": uuid.uuid4().hex,
                         "title": self._job_title([self.model.items[r]["path"] for r in rows])}
        self.a_stop.setEnabled(True)
        self._update_undo()

    @staticmethod
    def _job_title(paths):
        """The name of the images' folder when they all share one, else "Captions". Never a path."""
        try:
            name = os.path.basename(os.path.commonpath([os.path.dirname(p) for p in paths]).rstrip("\\/"))
        except ValueError:  # nothing, or different drives
            name = ""
        return name or "Captions"

    def _no_job_note(self):
        """The user ends this job (it then ends like a normal finish): nothing to tell them."""
        if self.job_note:
            self.job_note["stopped"] = True

    def _post_job_note(self, reason, check=None):
        """Leave the launcher a note that this job ended (never for a stop by the user, a recovery download or a
        job that was not begun here). `check`: the CheckRun that ended. Never raises, never touches the job."""
        try:
            job, self.job_note = self.job_note, None
            if not job or job["stopped"] or self.vast.recovering and self.job_engine is self.vast:
                return
            saved = len(self.job_saved) if check is None else check.done
            lost = self.failures + self.unread  # an answer nobody can read checked nothing
            failed = bool(reason) or (lost > 0 and saved == 0)  # captions kept as they were are not failures
            now = time.time()
            rulz_events.post_job_note(
                "training-captioner", "failed" if failed else "done", job["title"],
                rulz_events.job_key("training-captioner", job["start"], job["id"]),
                where="vast" if self.job_engine is self.vast else "pc", at=now, seconds=now - job["start"],
                done=saved, failed=lost)
        except Exception:  # noqa: BLE001
            pass

    def _refuse_while_stopping(self):
        """Stop was pressed but the servers still owe answers: say so, instead of a click that does nothing."""
        n = self.engine.in_flight
        if self.engine.stopping:
            self.statusBar().showMessage(
                (f"Stopping: waiting for {n} request(s) the server is still answering. " if n else "Stopping. ")
                + "Captioning can start again when that is done.", 8000)
        elif self.check_run is not None:
            self.statusBar().showMessage(f"{self._doing()}: wait for it or stop it first", 4000)

    def caption(self, which):
        if self._busy():
            self._refuse_while_stopping()
            return
        self._commit_open_editors()
        self._apply_search()  # Caption All takes what the grid shows: a search still being typed counts
        s = self.current_settings()
        rows = self._job_rows(which, s)
        paths = [self.model.items[r]["path"] for r in rows]
        if not paths:
            self.statusBar().showMessage("Nothing to caption", 3000)
            return
        s = self._with_revise(s, rows)
        if s["backend"] == "external" and not external_endpoints(s):
            QMessageBox.warning(self, "Settings", "Add at least one endpoint URL in Settings.")
            return
        system, user, label = self.sys_edit.toPlainText(), self.user_edit.toPlainText().strip(), "captioning"
        if self.second_prompt() is not None:
            job = self._with_second(s, rows)
            if job is None:
                self.statusBar().showMessage("Captioning was not started", 4000)
                return
            rows, s, label = job
            paths = [self.model.items[r]["path"] for r in rows]
        self._start_local_job(rows, paths, system, user, s, label)

    def _ask_go_on(self, title, text, go_text):
        """A question before a run: True for `go_text`, False for Cancel."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle(title)
        box.setTextFormat(Qt.PlainText)  # it can hold a prompt's name
        box.setText(text)
        go = box.addButton(go_text, QMessageBox.AcceptRole)
        cancel = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        box.deleteLater()
        return box.clickedButton() is go

    def _with_second(self, s, rows):
        """A run with the second prompt that is picked: (rows, settings with the engine's "second", the job's name), or
        None when it is not to begin. The texts are read here, once: a prompt saved or deleted later, also while the
        model still loads, does not change this run."""
        prompt, mode, title = self.second_prompt(), s["second_mode"], "Second prompt"
        second = dict(SECOND_JOBS[mode], system=prompt["system"], user=prompt["user"].strip())
        first, name = self.prompt_name() or "the current prompt", prompt["name"]
        images, clips = video.split_clips(rows, lambda r: self.model.items[r]["path"])
        if not images:
            QMessageBox.information(self, title, "A second prompt can't be used for video clips, and there are only "
                                    "clips to caption here. Set Second prompt to Off to caption them.")
            return None
        if clips and not self._ask_go_on(title, (
                f"A second prompt can't be used for video clips. Leave out the {clips:,} clip{'' if clips == 1 else 's'} "
                f"and caption the {len(images):,} image{'' if len(images) == 1 else 's'}?"), "Leave out clips"):
            return None
        if mode == "refine" and not (placeholders.has_previous(second["system"])
                                     or placeholders.has_previous(second["user"])) and not self._ask_go_on(title, (
                f"The second prompt has no {placeholders.PREVIOUS}, so it doesn't see the first answer. The first answer "
                f"would be lost.\n\nTo use it, write {placeholders.PREVIOUS} in the saved prompt '{name}' where the "
                "first answer goes."), "Go on"):
            return None

        def short(text):  # the name of the undo step is an entry of a menu
            return text if len(text) <= 32 else text[:31].rstrip() + "…"
        return images, dict(s, second=second), f"captioning with {short(first)} + {short(name)}"

    def _with_revise(self, s, rows):
        """With Revise existing captions on: the settings with each row's caption as the grid shows it now
        (backend.fill_for_image hands it to the model to correct). An image without a caption is captioned anew."""
        if not s.get("revise_existing"):
            return s
        return dict(s, revise_from={self.model.items[r]["path"]: self.model.items[r]["caption"] for r in rows
                                    if self.model.items[r]["caption"].strip()})

    def _start_local_job(self, rows, paths, system, user, s, label):
        """Queue `rows` and start them on the servers (loading the model first when it isn't)."""
        rows = self._open_job_point(restore.RUN, label, rows)
        if rows is None:
            return
        paths = [self.model.items[r]["path"] for r in rows]
        self._begin_job(rows, self.engine, label)
        if s.get("second"):
            self._log(f"Two prompts for each image: {label}. {SECOND_WORDS[s['second_mode']]}")
        self._to_servers(paths, system, user, s)

    def _to_servers(self, *job):
        """Start the job that has begun, (paths, system prompt, user message, settings), on the servers, or keep it in
        pending_job while the model loads."""
        s = job[-1]
        self.run_managed = s["backend"] == "managed"
        # the settings go with the job: ones changed while the model loads apply to the next job, not
        # to this one (whose servers were started with the old ones)
        if s["backend"] == "external":
            self._run_engine(external_endpoints(s), *job)
        elif self.servers.running() and self.server_sig == self._managed_sig():
            self._run_engine(list(self.servers.endpoints), *job)
        else:
            self.pending_job = job
            self.server_sig = self._managed_sig()
            self._launch_servers()

    # ------------------------------------------------------------------ check against image
    def check_against_image(self, selected=False):
        """Captions > Check against image: the model compares captions with their images (vision_check.py). A job like
        captioning, on a local or external server, that writes nothing: what it finds goes to the review marks' file.
        `selected`: that choice is the one ticked."""
        if self.vast.active:
            QMessageBox.information(self, CHECK_TITLE, "Captions can't be checked against the image on vast.ai, only on "
                                    "a local or external server. A Caption on vast.ai run is going: start the check "
                                    "when it has ended.")
            return
        if self._busy() or self.a_stop.isEnabled():
            if self.engine.stopping:
                self._refuse_while_stopping()
            else:
                self.statusBar().showMessage("The model is loading: the check can start when it is ready"
                                             if self.starting and not self.pending_job else
                                             f"{self._doing()}: wait for it or stop it first", 4000)
            return
        if self.writing:
            return
        self._commit_open_editors()
        self._apply_search()  # "the images shown" is what the search box says now
        s = self.current_settings()
        if s["backend"] == "external" and not external_endpoints(s):
            QMessageBox.warning(self, "Settings", "Add at least one endpoint URL in Settings.")
            return
        scopes = self._check_scopes()
        if not any(scope.paths for scope in scopes.values()):
            self.statusBar().showMessage("There are no captions to check", 4000)
            return
        dlg = VisionCheckDialog(scopes, "It runs on the external server set in Settings, not on vast.ai."
                                if s["backend"] == "external" else
                                "It runs on this PC with the model set in Settings, not on vast.ai.", self, selected,
                                "vision" not in s["review_skip"].split(","))
        paths = dlg.paths() if dlg.exec() else []
        dlg.deleteLater()
        rows = [self.model.index_of[p] for p in paths if p in self.model.index_of]
        if not rows or self._busy():
            return
        self._begin_check(rows)
        # neither a second prompt nor Revise is in these settings: only caption() puts them there
        self._to_servers([self.model.items[r]["path"] for r in rows], "", "", s)

    def _can_check(self, it):
        return bool(it["caption"].strip()) and not it.get("unreadable") and it.get("unsaved") is None

    def _check_scopes(self):
        """What the three choices of the dialog stand for now."""
        items = self.model.items

        def scope(rows):
            chosen = [items[r] for r in rows]
            good = [it for it in chosen if self._can_check(it)]
            return Scope(tuple(it["path"] for it in good),
                         frozenset(it["path"] for it in good if it.get("vision") is not None), len(chosen) - len(good))
        self.proxy.refilter()  # a box closed just now: its image may not pass the filter any more
        unchecked = [r for r, it in enumerate(items) if it["caption"].strip() and "ok" not in it]
        return {SELECTED: scope(self._selected_as_shown()), SHOWN: scope(self.proxy.shown_rows()),
                UNCHECKED: scope(self.proxy.in_shown_order(unchecked))}

    def _show_turn(self, path, status):
        """The engine took an image, or put it back in its queue."""
        row = self.model.index_of.get(path)
        if self.check_run is not None and row is not None and self.model.items[row]["status"] == ERROR:
            return  # its captioning failed, which a check does not change
        self.model.set_status(path, status)

    def _turn_over(self, path):
        """An image of a check is done with, however that went."""
        if self.check_run is not None:
            self.check_run.over.add(path)
        row = self.model.index_of.get(path)
        if row is not None and self.model.items[row]["status"] in (QUEUED, BUSY):
            self.model.set_status(path, IDLE)

    def _on_checked(self, path, text, finding):
        """The model's answer about the caption `text` (None: it can't be read). It counts only while that is still the
        image's caption, letter for letter. Nothing here writes a caption, a restore point or an undo step."""
        row = self.model.index_of.get(path)
        if row is None or self._closing or self.engine.is_dropped(path):
            return
        run, name = self.check_run or CheckRun(), os.path.basename(path)
        if self.model.items[row]["caption"] != text:
            run.changed += 1
            self._log(f"Not checked against the image: {name}: its caption was changed meanwhile")
        elif finding is None:
            self.unread += 1
            self.model.set_not_seen(path, text, NOT_READ)
            self._log(f"Not checked against the image: {name}: {NOT_READ}")
        elif self.model.set_finding(path, text, finding):
            run.done += 1
            run.wrong += bool(finding.wrong)
            run.known += bool(finding.wrong) and self.model.quieted(row)
        self._turn_over(path)

    def _on_check_failed(self, path, err):
        self.failures += 1
        self.model.set_not_seen(path, (self.check_run.texts or {}).get(path), "the request failed (see the log)")
        self._log(f"Not checked against the image: {os.path.basename(path)}: {err}")
        self._turn_over(path)

    def run_problems(self):
        """What went wrong in the current (or last) job so far, a few words each."""
        return ([f"{self.unread:,} answers couldn't be read" if self.unread > 1 else "1 answer couldn't be read"]
                if self.unread else []) + ([f"{self.failures} failed"] if self.failures else []) \
            + ([f"{self.warnings} warning(s)"] if self.warnings else [])

    def _check_finished(self, run, stopped):
        """A check ended: what it found, in one line. Never "fine" for a caption the model gave no answer about."""
        reason, n = self.engine.stop_reason, run.done
        what = f"Checked {n:,} caption{'' if n == 1 else 's'} against the image: "
        if not n:
            msg = "No caption was checked against the image"
        elif run.wrong:
            msg = what + (f"the model thinks {run.wrong:,} {'has a detail' if run.wrong == 1 else 'have details'} "
                          "that may not match" + (
                              "" if "vision" in self.s["review_skip"].split(",") else
                              " (Needs review)" if not run.known else
                              " (you marked it as checked)" if run.known == run.wrong == 1 else
                              " (you marked them as checked)" if run.known == run.wrong else
                              f" (Needs review, less {run.known:,} you marked as checked)"))
        else:
            msg = what + "the model found nothing that doesn't match"
        rest = self.run_problems()[:bool(self.unread) + bool(self.failures)]  # a warning is no caption
        if run.changed:
            rest.append(f"{run.changed:,} changed meanwhile")
        gone = sum(p not in run.texts and p in self.model.index_of for p in run.chosen) if run.texts is not None else 0
        if gone:
            rest.append(f"{gone:,} had no saved caption any more")
        left = sum(p not in run.over and not self.engine.is_dropped(p) for p in run.texts or ())
        if left > 0 and (stopped or reason):
            rest.append(f"{left:,} not reached")
        msg += f". Not checked: {', '.join(rest)}" if rest else ""
        if reason:
            msg = "The check stopped: no server responding. " + msg
        elif stopped:
            msg = "The check was stopped. " + msg
        self._log(msg)
        self.statusBar().showMessage(msg, 60000)  # longer than captioning's: it is the only place with the numbers
        if rest or reason:
            self._show_log()
        self._post_job_note(reason, run)
        if reason:
            self._log(reason.replace("\n\n", " "))
            self._stop_box("Check stopped", reason)

    def recaption_flagged(self):
        """Re-caption the images the caption check flags (and that are not marked as checked), as one
        captioning job and one undo step, with a prompt and token limit chosen just for this run."""
        if self._busy():
            self._refuse_while_stopping()
            return
        self._commit_open_editors()
        self._apply_search()
        self.model.recheck()  # the check trails captions by a moment: flag what is true now
        s = self.current_settings()
        rows = [r for r in self._job_rows("all", dict(s, skip_existing=False))
                if self.model.items[r].get("issues") and not self.model.items[r].get("unreadable")]
        if not rows:
            self.statusBar().showMessage("No flagged captions to re-caption", 4000)
            return
        if s["backend"] == "external" and not external_endpoints(s):
            QMessageBox.warning(self, "Settings", "Add at least one endpoint URL in Settings.")
            return
        # a caption that is only too long is a good one: replaced only when its box is ticked
        long = {r for r in rows if self.model.only_too_long(r)}
        # and so may one be that only the image check doubts, whether it is too long as well or not
        doubted = {r for r in rows if self.model.flagged_by_model_only(r)}
        dlg = RecaptionDialog(len(rows) - len(long) - len(doubted), self.prompts, s["max_tokens"], self,
                              too_long=len(long), vision=len(doubted), **self._second_name())
        choice = dlg.choice() if dlg.exec() else None
        spared = (set() if dlg.include_too_long else long) | (set() if dlg.include_vision else doubted)
        rows = [r for r in rows if r not in spared]
        dlg.deleteLater()
        if choice is None or self._busy():
            return
        prompt, max_tokens = choice
        system, user = ((prompt["system"], prompt["user"].strip()) if prompt
                        else (self.sys_edit.toPlainText(), self.user_edit.toPlainText().strip()))
        # only this job gets the token limit: self.s and the settings file keep their own
        job_s = dict(s, max_tokens=max_tokens)
        rows = [r for r in rows if r < len(self.model.items)]  # the list may have changed while the dialog was open
        paths = [self.model.items[r]["path"] for r in rows]
        self._start_local_job(rows, paths, system, user, job_s, "re-captioning flagged")

    def preview_prompt(self):
        """Show the prompts, prefix and suffix as one image would get them, placeholders filled in."""
        self._commit_open_editors()
        rows = self._selected_rows()
        if rows:
            row = rows[0]
        elif self.proxy.rowCount():
            row = self.proxy.mapToSource(self.proxy.index(0, 0)).row()
        else:
            QMessageBox.information(self, "Preview placeholders", "There are no images in the list yet. The "
                                    "preview shows the text for one image.")
            return
        path = self.model.items[row]["path"]
        s = self.current_settings()
        # exactly what the job gives this image: the folder's own prompts, prefix, suffix and trigger included
        system, user, s_img = backend.fill_for_image(path, self.sys_edit.toPlainText(),
                                                     self.user_edit.toPlainText().strip(), s)
        second, clip_note = self.second_prompt(), ""
        if second is not None and video.is_video(path):
            second, clip_note = None, " The second prompt is not used for clips: a run with one leaves them out."
        if second is not None:
            sys2, user2, _ = backend.fill_for_image(path, second["system"], second["user"].strip(), s,
                                                    folder_prompts=False, previous="(the first answer)")
            second = (sys2, user2, SECOND_WORDS[s["second_mode"]])
        dlg = PreviewDialog(path, (system, user, s_img["prefix"], s_img["suffix"]), self, second=second)
        key, own = folder_settings.match(path, s.get("folder_settings"))
        if video.is_video(path):  # a clip uses the video prompt: the folder's own prompts don't apply to it
            own = {k: v for k, v in own.items() if k not in ("system", "user")}
            note = QLabel("This is a video clip: the system prompt and user message are the video prompt "
                          "(Settings \u25b8 Video clips)." + clip_note)
            note.setWordWrap(True)
            dlg.layout().insertWidget(1, note)
        if own:
            names = ", ".join(folder_settings.LABELS[k].lower() for k in folder_settings.FIELDS if k in own)
            where = s["folder_settings"][key].get("path")  # the folder whose settings matched, not the image's own
            where = os.path.basename((where if isinstance(where, str) else key).rstrip("\\/")) or key
            note = QLabel(f"Folder settings for {where} apply ({names}).")
            note.setWordWrap(True)
            dlg.layout().insertWidget(1, note)
        dlg.exec()
        dlg.deleteLater()

    def _second_name(self):
        """What the windows that use no second prompt are told, so they can say so."""
        second = self.second_prompt()
        return {"second": second["name"]} if second is not None else {}

    def _compare_endpoints(self):
        """The endpoints Compare may use right now ([] when none: managed servers not loaded yet)."""
        s = self.current_settings()
        if s["backend"] == "external":
            return external_endpoints(s)
        if self.starting:  # llama-server is launched and listed before it can answer
            raise RuntimeError("The model is still loading. Run again when it is ready.")
        if self.servers.running() and self.server_sig == self._managed_sig():
            return list(self.servers.endpoints)
        return []

    def compare_prompts(self):
        """Captions > Compare prompts: 2-3 prompts (or tries) on 1-4 selected images, side by side."""
        if self._busy():
            if self.engine.stopping:
                self._refuse_while_stopping()
            elif self.starting:
                self.statusBar().showMessage("The model is loading: Compare can run when it is ready", 4000)
            else:
                self.statusBar().showMessage(f"{self._doing()}: wait for it or stop it first", 4000)
            return
        self._commit_open_editors()
        rows, clips = video.split_clips(self._selected_as_shown(), lambda r: self.model.items[r]["path"])
        if clips and not rows:
            self.statusBar().showMessage(f"Compare prompts works on images only: {clips} clip(s) left out, "
                                         "nothing to compare", 6000)
            return
        if not 1 <= len(rows) <= 4:
            self.statusBar().showMessage("Select 1 to 4 images to compare prompts on"
                                         + (f" ({clips} clip(s) left out: Compare works on images only)" if clips else ""), 4000)
            return
        s = self.current_settings()
        if s["backend"] == "external" and not external_endpoints(s):
            QMessageBox.warning(self, "Settings", "Add at least one endpoint URL in Settings.")
            return
        if s["backend"] == "managed" and not self._compare_endpoints():
            if QMessageBox.question(self, "Compare prompts", "The model is not loaded. Load it now? Compare "
                                    "can run when it is ready.") != QMessageBox.Yes:
                return
            self.start_servers_only()
        items = [self.model.items[r] for r in rows]
        dlg = CompareDialog([it["path"] for it in items], rows, [it["caption"] for it in items], self.prompts,
                            (self.sys_edit.toPlainText(), self.user_edit.toPlainText().strip()),
                            self._compare_endpoints, self._save_compared, s, self, **self._second_name())
        dlg.cut_saved = self._compare_cut_off
        if clips:
            dlg.setWindowTitle(f"{dlg.windowTitle()} ({clips} clip(s) left out: Compare works on images only)")
            self.statusBar().showMessage(f"Compare prompts left out {clips} clip(s): it works on images only", 6000)
        dlg.exec()
        dlg.deleteLater()

    def _save_compared(self, changes, label):
        """_apply_changes for Compare prompts. Its window closes after saving, so a caption that was not saved goes
        into the log, as one of a job does."""
        paths = [(self.model.items[r]["path"], text) for r, text in changes]
        result = self._apply_changes(changes, label)
        if result is None:  # cancelled: the window stays open and has them still
            return None
        for path, text in paths:
            row = self.model.index_of.get(path)
            if row is None or self.model.items[row]["caption"] != tidy(text):
                self._log(f"Compare prompts: caption of {os.path.basename(path)} not saved: {text}")
        return result

    def _compare_cut_off(self, path, text):
        """Compare prompts saved a caption that hit the token limit: warn and mark it, as a job does."""
        row = self.model.index_of.get(path)
        if row is not None and self.model.items[row]["caption"] == text:  # not when the save failed or was skipped
            self._log(f"WARNING {os.path.basename(path)}: {CUT_OFF}")
            self.model.mark_cut_off(path)

    def export_dataset(self, selected_only=False):
        """File > Export dataset: copy the images and captions into a new dataset folder (export.py). The
        dialog stays open beside the window while the copy runs; the captions are the ones the list has now."""
        dlg = self._export_dlg
        if dlg is not None and dlg.isVisible():
            if dlg.worker is None and dlg.finished_path and self.model.items:
                dlg.close()  # one export per dialog: a new one below
            else:
                if dlg.worker is None and not dlg.finished_path:  # not started yet: show the list as it is now
                    dlg.set_items(self._export_items(), self._selected_paths(), selected_only)
                dlg.raise_()
                dlg.activateWindow()
                return
        if not self.model.items:
            self.statusBar().showMessage("The list is empty: add images to export first", 4000)
            return
        dlg = ExportDialog(self._export_items(), self._selected_paths(), self.s.get("trainer_dir") or "",
                           self.s.get("export") or {},
                           self._save_export_state, self._save_trainer_dir, selected_only, self._captioning_now(),
                           parent=self, trigger_of=self._trigger_of())
        dlg.send_to = self._send_to_trainer  # Send to RulZ AI Trainer after the export (only when the launcher is there)
        dlg.live = self._export_live
        dlg.fresh = self._export_items
        dlg.checked_of = self._checked_paths  # Leave out images not checked
        dlg.finished.connect(lambda _=0, d=dlg: (setattr(self, "_export_dlg", None) if self._export_dlg is d
                                                 else None, d.deleteLater()))
        self._export_dlg = dlg
        dlg.show()

    def _export_items(self):
        self._commit_open_editors()
        self.model.recheck()  # the check trails captions by a moment: flag what is true now
        return [(it["path"], it["caption"], export.flagged(it.get("issues"))) for it in self.model.items]

    def _checked_paths(self):
        return {it["path"] for it in self.model.items if "ok" in it}

    def _trigger_of(self):
        """trigger_of(path): the trigger word of that image as it is set when asked (its folder may have its own)."""
        cache, seen = {}, [None]

        def trigger_of(path):
            table = self.s.get("folder_settings") or {}
            if table is not seen[0]:  # changed while the Export dialog was open
                cache.clear()
                seen[0] = table
            own = folder_settings.for_image(path, table, cache)
            return own.get("trigger", self.trigger.text().strip())
        return trigger_of

    def _any_trigger(self):
        """True when a trigger word is set, in the main settings or for a folder."""
        return bool(self.trigger.text().strip()) or any(
            folder_settings.overrides(e).get("trigger") for e in (self.s.get("folder_settings") or {}).values())

    def _selected_paths(self):
        return {self.model.items[r]["path"] for r in self._selected_rows()}

    def _save_export_state(self, state):
        self.s["export"] = state
        config.save_settings(self.s)

    def _save_trainer_dir(self, path):
        self.s["trainer_dir"] = path
        config.save_settings(self.s)

    def remove_banned_words(self):
        if self._edit_refused():
            return
        words = check.flag_words(self.s["banned_words"])
        if not words:
            QMessageBox.information(self, "Remove banned words", "No banned words are set. Add them in "
                                    "Settings \u25b8 Caption check \u25b8 Banned words.")
            return
        self._commit_open_editors()
        self._apply_search()
        dlg = RemoveBannedDialog(self._captions, self._apply_changes, len(self._selected_rows()),
                                 self.proxy.rowCount(), words, self)
        dlg.exec()
        dlg.deleteLater()

    def _run_engine(self, eps, paths, system, user, s):
        self.progress.setVisible(True)
        self.progress.setRange(0, len(paths))
        self.progress.setValue(0)
        workers = sum(e["slots"] for e in eps)
        if self.check_run is not None:  # with the captions as they are now: the model may have loaded for minutes
            items = [self.model.items[self.model.index_of[p]] for p in paths if p in self.model.index_of]
            texts = self.check_run.texts = {it["path"]: it["caption"] for it in items if self._can_check(it)}
            self._log(f"Checking {len(texts)} caption(s) against the image with {workers} worker(s) on {len(eps)} "
                      "endpoint(s)")
            self.engine.start_check(list(texts.items()), eps, s)
        else:
            self._log(f"Captioning {len(paths)} image(s) with {workers} worker(s) on {len(eps)} endpoint(s)")
            self.engine.start(paths, eps, system, user, s)
        if not eps:  # nothing ran. (Not engine.active: a very short job may be over already, its signals still to come)
            self._on_finished()
            return
        self.job_started = True
        self.a_start_srv.setEnabled(not self.run_managed)

    def stop_caption(self):
        if self.vast.active:
            return self._stop_vast()
        self._no_job_note()
        self.engine.cancel()
        self.servers.cancel()
        self.pending_job = None
        self.statusBar().showMessage("Stopping after in-flight requests finish…")

    def _reset_queued(self):
        self.model.set_statuses(range(len(self.model.items)), IDLE, only=(QUEUED, BUSY))

    def _on_captioned(self, path, text):
        """Save a job's caption. Returns True when the result is dealt with for good (saved, or deliberately not
        saved: the user's edit or a newer file kept, the image off the list), False when it could not be saved."""
        row = self.model.index_of.get(path)
        if row is None or self.job_engine.is_dropped(path):  # removed during the job (maybe added again)
            return True
        if self._closing:  # a reply that came just as the window closed: the run's restore point is closed too
            return False
        self._commit_preview_of(path)
        # an inline editor open on this card holds the old text: commit it now, so it can't
        # overwrite the model's caption later and any typing in it counts as an edit below
        ed = self.grid.indexWidget(self.proxy.mapFromSource(self.model.index(row)))
        if ed is not None:
            self.grid.commitData(ed)
            self.grid.closeEditor(ed, QAbstractItemDelegate.NoHint)
        before = self.snapshots.pop(path, None)
        if self._keep_unsaved(row, text):
            return True
        if before is not None and self.model.items[row]["caption"] != before:
            self.model.set_status(path, IDLE)
            self._log(f"Kept your edit of {os.path.basename(path)} (model caption not saved): {text}")
            return True
        # and the file itself: another program (or the other image of a pair sharing one caption file)
        # may have written it since it was read
        try:
            on_disk, exists = read_caption(path)
        except OSError as e:
            self.failures += 1
            self.model.set_status(path, ERROR)
            self._log(f"FAILED {os.path.basename(path)}: couldn't read the caption file already there, "
                      f"so it wasn't replaced ({e})")
            return False
        if exists and on_disk != self.model.items[row]["caption"]:
            self.model.show_caption(row, on_disk)
            self._log(f"Kept {os.path.basename(caption_path(path))}: it changed on disk while "
                      f"{os.path.basename(path)} was being captioned (model caption not saved): {text}")
            return True
        try:
            self._write_logged(path, on_disk, exists, text, lambda: self.model.set_caption(
                row, text, force=True, group=self.job_group))
            self.job_saved.add(path)
            return True
        except RuntimeError as e:  # captioned, but the .txt couldn't be written: that image failed
            self.failures += 1
            self._log(f"FAILED {os.path.basename(path)}: {e}")
            return False

    def _write_logged(self, path, before, had_file, text, write):
        """Save a job's caption `text` with write(), after what the file holds now went into the job's restore point.
        Raises RuntimeError when it is not saved, also when that can't be logged: nothing is written then."""
        text = tidy(text)
        # A caption that comes back as it was has nothing to restore or review (undo doesn't count it either). It is
        # logged all the same until it is written: its file is written anew, and that can fail half way too.
        changes = not (had_file and tidy(before) == text)
        logged = made = False
        try:
            if not self.job_no_point:
                try:
                    if self.job_point is None:  # a caption outside a job begun here: never written unlogged
                        remote = self.job_engine is self.vast
                        self.job_point = restore.begin(
                            restore.VAST if remote else restore.RUN, self.job_group[1] if self.job_group else
                            "captioning", 1, self.vast_job_run if remote else None)
                        made = True
                    self.job_point.log([(path, before, had_file, text, True)])
                    logged = True
                except OSError as e:
                    self.model.set_status(path, ERROR)
                    raise RuntimeError(f"the restore point couldn't be written ({e.strerror or e}), so the caption "
                                       f"was left as it is. Model caption not saved: {text}") from None
            try:
                write()
            except (RuntimeError, OSError, UnicodeEncodeError) as e:
                kept = ""
                if logged and isinstance(e, (WriteFailed, OSError)):
                    kept = self._write_failed(self.job_point, path, before, had_file)
                    self.job_wrote += bool(kept)  # the run did change the file: Review shows it too
                elif logged:  # nothing was written
                    self.job_point.skip(path)
                if isinstance(e, UnicodeEncodeError):  # a character no file can hold
                    self.model.set_status(path, ERROR)
                raise RuntimeError(f"{e}{kept}") from None
            if logged and not changes:
                self.job_point.skip(path)
            self.job_wrote += changes
        finally:
            if made and not self.a_stop.isEnabled():  # no job runs whose end would close it
                self._end_job_point()
                self._update_review()

    def _keep_unsaved(self, row, text):
        """Text the user typed for this image that could not be saved earlier wins over the model's caption `text`, as
        any edit does; it is tried again now. False when there is none."""
        typed = self.model.items[row].get("unsaved")
        if typed is None:
            return False
        path = self.model.items[row]["path"]
        name = os.path.basename(path)
        try:
            self.model.setData(self.model.index(row), typed)
            self.model.set_status(path, IDLE)
            self._log(f"Kept your edit of {name}, saved now (model caption not saved): {text}")
        except RuntimeError as e:  # shown in red; the text is still in its caption box
            self.failures += 1
            self.model.set_status(path, ERROR)
            self._log(f"Kept your edit of {name}, which still can't be saved ({e}). Model caption not saved: {text}")
        return True

    def _on_failed(self, path, err):
        if self.job_engine.is_dropped(path):
            return
        if self.check_run is not None:
            return self._on_check_failed(path, err)
        self.failures += 1
        self.model.set_status(path, ERROR)
        self._log(f"FAILED {os.path.basename(path)}: {err}")

    def _on_warning(self, path, msg):
        self.warnings += 1
        self._log(f"WARNING {os.path.basename(path)}: {msg}" if path else f"WARNING: {msg}")
        if msg == CUT_OFF and path in self.job_saved:  # not when the caption was kept as it was
            self.model.mark_cut_off(path)

    def _on_progress(self, done, total):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self._eta_counts = (done, total)
        self._feed_eta()
        if not self._eta_timer.isActive() and self.a_stop.isEnabled():
            self._eta_timer.start()
        self._show_progress()

    def _new_eta(self):
        """A job begins or has ended: nothing measured so far counts any more."""
        self._eta_timer.stop()
        self._eta.start(0)
        self._eta_counts, self._eta_fed, self.progress_line = (0, 0), 0, ""

    def _feed_eta(self):
        """Hand the engine's counts to the estimate. An image removed during the job is counted as done without being
        captioned (or still will be): it is taken out of both numbers, or the speed would jump."""
        done, total = self._eta_counts
        skips = getattr(self.job_engine, "skips", None)  # vast.ai captions removed images all the same
        skipped, waiting = skips() if skips else (0, 0)
        # never down: the engine may have skipped more by now than the count being handled says
        self._eta_fed = max(self._eta_fed, done - skipped)
        self._eta.total = total - skipped - waiting
        self._eta.update(self._eta_fed)

    def eta_text(self):
        """"12 a minute, about 38 min left", or "" when it can't be told (or the job is being stopped)."""
        if getattr(self.job_engine, "stopping", False):
            return ""
        return self._eta.text(self._eta_fed)

    def _show_progress(self):
        done, total = self._eta_counts
        where = " on vast.ai" if self.job_engine is self.vast else ""
        left = self.eta_text()
        self.progress_line = (f"{'Checking' if self.check_run else 'Captioning'}{where} {done}/{total}"
                              + (f", {left}" if left else ""))
        self.statusBar().showMessage(self.progress_line)

    def _tick_eta(self):
        """The estimate moves on while no caption arrives. Only the run's own line, or an empty status bar, is written
        over: another message stays."""
        if not self.a_stop.isEnabled():
            return self._eta_timer.stop()
        if self.statusBar().currentMessage() in ("", self.progress_line):
            self._feed_eta()
            self._show_progress()

    def _on_vast_status(self, msg):
        if msg.startswith("Captioning on vast.ai ") and self._eta_counts[1]:  # the count, which has a time left to it
            self._show_progress()
        else:
            self.statusBar().showMessage(msg)

    def _on_finished(self):
        # late signal of the previous job, after the next one started (or while that one waits for the model)
        if self.job_engine.active or (self.pending_job and self.job_engine is self.engine):
            return
        check, stopped = self.check_run, bool(self.job_note and self.job_note["stopped"])
        self._end_job_point()  # every caption of the job was handled before this signal
        self._controls_idle()
        self.a_start_srv.setEnabled(True)
        if check is not None:
            return self._check_finished(check, stopped)
        notes = [f"{self.failures} failed"] if self.failures else []
        notes += [f"{self.warnings} warning(s)"] if self.warnings else []
        remote = self.job_engine is self.vast
        reason = self.job_engine.stop_reason
        if remote:
            msg = "Caption on vast.ai ended" if reason else "Caption on vast.ai finished"
        else:
            msg = "Captioning stopped: no server responding" if reason else "Captioning finished"
        msg += f" — {', '.join(notes)} (see log)" if notes else ""
        self.statusBar().showMessage(msg, 8000)
        if notes or reason:
            self._show_log()
        self._post_job_note(reason)  # before the box below: it stays open until you are back at the PC
        if reason:
            self._log(reason.replace("\n\n", " "))
            self._stop_box("Caption on vast.ai" if remote else "Captioning stopped", reason)

    def _stop_box(self, title, reason):
        """Why a job stopped by itself. Part of it can come from the server or the rented machine: never shown as HTML,
        which could load a file or a share."""
        if "<" in reason:
            reason = "<p>" + html.escape(reason).replace("\n", "<br>") + "</p>"
        QMessageBox.warning(self, title, reason)

    def closeEvent(self, e):
        # also while the model still loads for a job that waits for it
        if (self.engine.active or self.pending_job) and QMessageBox.question(
                self, "Quit", "Captions are being checked against the image. Quit anyway? What was found so far is "
                "kept." if self.check_run else "Captioning is in progress. Quit anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            e.ignore()
            return
        if self.vast.active:
            if QMessageBox.question(
                    self, "Quit", "A Caption on vast.ai run is going. Quit anyway?\n\nThe instance finishes "
                    f"captioning, then stops itself {vast.IDLE_MINUTES} minutes after the last contact from this "
                    "app (its disk, with the captions, keeps billing until you destroy it). Next time the app "
                    "starts it offers to download the captions. If the instance is still starting, it is "
                    "destroyed instead (nothing of yours is on it yet).",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                e.ignore()
                return
        if not self._typed_done():  # before anything is stopped
            e.ignore()
            return
        if self.vast.active:
            self.vast.abandon()
        self._closing = True  # what other apps hand over is not shown any more
        for t in (self._recv_timer, self._recv_drain):
            if t is not None:
                t.stop()
        self._arrived.clear()  # taken from the inbox but not shown yet: lost with the window
        self._receiver.close()  # waits for a look at the inbox for about a second at most; a stuck one is left behind
        if self._export_dlg is not None:  # a copy still running is cancelled, and its temporary folder removed
            self._export_dlg.abort()
        try:
            self.current_settings()
            config.save_settings(self.s)  # False (not saved) is no reason to keep servers running
        finally:  # whatever saving did, the job is cancelled and the servers are stopped
            try:
                self.engine.cancel()
            finally:
                video.shutdown()  # kill ffmpeg runs for frames and thumbnails; waiting ones never start
                self.model.drop_queued_thumbs()
                self.servers.stop()
                self._end_job_point()  # captions still on their way are not saved any more (_closing)
                self.put_done()
                self.model.close_marks()  # last: the typed captions are saved and the window does close
        e.accept()

    def _typed_done(self):
        """Before quitting: save every typed caption. False when one can't be saved and the user wants to stay."""
        failed = []
        self._save_open_editors(failed)
        left = self._save_kept()
        left += [p for p in dict.fromkeys(failed) if p and p not in left]
        if not failed and not left:
            return True
        if not self._ask_drop("Quit", "Quit without that text?", left):
            return False
        for path in left:
            self.model.forget_unsaved(path)
        docs = [ed.document() for ed in self.grid.viewport().findChildren(CaptionEditor)]
        try:
            docs += [self._preview.edit.document()] if self._preview is not None else []
        except RuntimeError:  # the window is already deleted
            pass
        for doc in docs:  # or closing them would try to save, and warn, again
            doc.setModified(False)
        return True

    # ------------------------------------------------------------------ Caption on vast.ai
    def caption_on_vast(self):
        if self._busy():
            self.statusBar().showMessage(f"{self._doing()}: wait for it or stop it first" if self.check_run else
                                         "A captioning job is running: wait for it or stop it first", 4000)
            return
        if missing := vast.missing_ssh():  # before anything is rented
            QMessageBox.warning(self, "Caption on vast.ai", missing)
            return
        if self.second_prompt() is not None and not self._ask_go_on(
                "Caption on vast.ai", "Caption on vast.ai can't use a second prompt. Go on with the first prompt only "
                f"({self.prompt_name() or 'the current prompt'})?", "First prompt only"):
            return
        self._commit_open_editors()
        self._apply_search()
        s = self.current_settings()
        path_of = lambda r: self.model.items[r]["path"]  # noqa: E731
        sel, clips = video.split_clips(self._job_rows("selected", s), path_of)
        every, more = video.split_clips(self._job_rows("all", s), path_of)  # vast.ai captions images only
        dlg = VastDialog(s, len(sel), len(every), self, **({"n_clips": max(clips, more)} if clips or more else {}))
        accepted = dlg.exec()
        dlg.deleteLater()  # once this method is done: what was chosen is still read below
        changed = False
        if dlg.saved_key:
            self.s["vast_api_key"], changed = dlg.saved_key, True
        if accepted and dlg.hf_token.text().strip() != self.s.get("hf_token", ""):  # not after Cancel
            self.s["hf_token"], changed = dlg.hf_token.text().strip(), True
        if changed:
            config.save_settings(self.s)
        if not accepted or self._busy():
            return
        job = dlg.job()
        rows = sel if job["which"] == "selected" else every
        rows = [r for r in rows if not self.model.items[r].get("unreadable")]
        if not rows:
            self.statusBar().showMessage("Nothing to caption", 3000)
            return
        run_id = uuid.uuid4().hex[:12]
        rows = self._open_job_point(restore.VAST, "captioning on vast.ai", rows, run_id)
        if rows is None:
            return
        self._begin_job(rows, self.vast, "captioning on vast.ai")
        self.run_managed = False
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self._show_log()
        paths = [self.model.items[r]["path"] for r in rows]
        self._log(f"Caption on vast.ai: {len(paths)} image(s), {job['offer']['n']}x {job['offer']['gpu']} at "
                  f"${job['offer']['dph']:.3f}/h, {job['model']['repo']}/{job['model']['file']}, after: {job['after']}")
        self.vast_job_run = run_id
        self.job_started = True
        if self.vast.start(dict(job, run_id=run_id, paths=paths, system=self.sys_edit.toPlainText(),
                                user=self.user_edit.toPlainText().strip(), s=self._with_revise(s, rows))) is False:
            self._no_job_note()
            self._on_finished()  # it did not start: nothing else would end the job

    def _stop_vast(self):
        box = QMessageBox(self)
        box.setWindowTitle("Stop Caption on vast.ai")
        box.setText("Stop downloading captions and end the instance now?\n\nDestroy: the instance and every "
                    "caption not yet on this PC are gone, and billing ends.\nStop: the GPU billing ends; the disk "
                    "(with the captions) keeps billing, and the instance may not start again if its GPU gets "
                    "rented. Server ▸ vast.ai runs can download the rest later.")
        destroy = box.addButton("Destroy", QMessageBox.DestructiveRole)
        stop = box.addButton("Stop", QMessageBox.AcceptRole)
        box.addButton("Keep going", QMessageBox.RejectRole)
        run_id = self.vast_job_run
        box.exec()
        box.deleteLater()
        if box.clickedButton() in (destroy, stop):
            action = "destroy" if box.clickedButton() is destroy else "stop"
            # the run may have ended while the box was open (and never cancel another one started since)
            if self.vast_job_run == run_id:
                self._no_job_note()
                if self.vast.cancel(action) is not False:
                    self.statusBar().showMessage("Ending the vast.ai run…")
                    return
            if action == "destroy":
                self._destroy_ended_run(run_id)

    def _destroy_ended_run(self, run_id):
        """Destroy was chosen, but the run had just ended by itself: its instance may only be stopped, and a run
        stopped by choice ("kept") is never offered again. Destroy it now."""
        if self.vast.active and self.vast.run_id == run_id:  # still saving its end
            QTimer.singleShot(200, lambda: self._destroy_ended_run(run_id))
            return
        run = self.vast.run
        if run is None or run["run_id"] != run_id:
            run = next((r for r in vast.load_runs() if r["run_id"] == run_id), None)
        if run is None or run.get("state") in ("closed", "forgotten"):  # never rented, or destroyed already
            return
        if run.get("state") == "kept":  # not any more: offered again if this destroy does not work out
            run["state"] = "stopped"
            try:
                vast.save_run(run)
            except OSError as e:
                self._log(f"vast.ai: could not save the run state ({e})")
        key, _ = vast.api_key(self.s)
        if self._busy() or not key:
            QMessageBox.warning(self, "Caption on vast.ai", f"The run had already ended, so instance "
                                f"{run.get('instance_id') or run['label']} was not destroyed; it may keep billing. Use "
                                "Server ▸ vast.ai runs to destroy it.")
            return
        self._recover_vast(run, key, "destroy")

    def open_vast_runs(self, at_start=False):
        """Offer what to do with each run that is still open, one after the other: download its captions, destroy
        it, or leave it (which goes on to the next one)."""
        if self._busy():
            if not at_start:
                self.statusBar().showMessage(f"{self._doing()}: wait for it or stop it first" if self.check_run else
                                             "A captioning job is running: wait for it or stop it first", 4000)
            return
        runs = vast.open_runs()
        if not runs:
            if not at_start:
                QMessageBox.information(self, "vast.ai runs", "There is no open Caption on vast.ai run.")
            return
        free = [r for r in runs if not vast.run_in_use(r["run_id"])]
        if len(free) < len(runs):  # said, never hidden: it may bill
            names = ", ".join(r["label"] for r in runs if r not in free)
            text = IN_USE.format(f"{len(runs) - len(free)} open vast.ai run(s) ({names}) are")
            self._log(text)
            if at_start:
                self.statusBar().showMessage(text, 8000)
            else:
                QMessageBox.information(self, "vast.ai runs", text)
        for n, run in enumerate(free, 1):
            if self._busy() or not self._offer_vast_run(run, len(free) - n):
                return

    def _offer_vast_run(self, run, more):
        """The box for one open run (`more` others come after it). True when it was left: go on to the next."""
        key, _ = vast.api_key(self.s)
        if run.get("instance_id") is None:
            return self._unresolved_run(run, key, more)
        o = run.get("offer") or {}
        box = QMessageBox(self)
        box.setWindowTitle("vast.ai run still open")
        box.setText(f"A Caption on vast.ai run is still open: {len(run.get('ids', {}))} image(s) on "
                    f"{o.get('n', '?')}x {o.get('gpu', '?')} (instance {run.get('instance_id') or 'not known yet'}, "
                    f"label {run['label']}).\n\nDownload remaining captions now: the instance is started if it was "
                    "stopped and still has some, the captions are written next to the images whose caption file has "
                    "not changed since the run started, then it is destroyed or stopped as chosen at the start.\nDestroy: the "
                    "instance and the captions not yet on this PC are gone.\nLeave it: ask again next time (a "
                    "stopped instance keeps billing for its disk)."
                    + (MORE_RUNS.format(more) if more else ""))
        download = box.addButton("Download remaining captions now", QMessageBox.AcceptRole)
        destroy = box.addButton("Destroy", QMessageBox.DestructiveRole)
        leave = box.addButton("Leave it", QMessageBox.RejectRole)
        if more:  # also Esc and the X
            box.setEscapeButton(box.addButton("Leave all", QMessageBox.RejectRole))
        favorite = box.addButton("Favorite", QMessageBox.ActionRole)
        ignore = box.addButton("Ignore this machine", QMessageBox.ActionRole)
        box.exec()
        box.deleteLater()
        clicked = box.clickedButton()
        if clicked in (ignore, favorite):  # only changes the shared lists; the run and the instance are untouched
            self.ignore_run_machine(run, key, favorite=clicked is favorite)
            return self._offer_vast_run(run, more)
        if clicked not in (download, destroy):
            return clicked is leave
        if not key:
            QMessageBox.warning(self, "vast.ai runs", "No vast.ai API key found (Server ▸ Caption on vast.ai lets "
                                "you paste one).")
            return
        if clicked is destroy and QMessageBox.question(
                self, "Destroy instance", "Destroy the instance? Captions not yet on this PC are lost.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self._recover_vast(run, key, "destroy" if clicked is destroy else "download")

    def _recover_vast(self, run, key, action):
        if vast.run_in_use(run["run_id"]):  # before its restore point is asked for, which that window has too
            QMessageBox.warning(self, "vast.ai runs", IN_USE.format(f"The run {run['label']} is"))
            return
        go, point = True, None
        if action != "destroy":  # which writes no caption, so nothing may hold it up
            go, point = self._open_point(restore.VAST, "captions from vast.ai", len(run.get("ids") or {}),
                                         run["run_id"])
        if not go or self._busy():  # the list and the runs may have changed while the box was open
            if point:
                point.close()
            return
        self._set_job_point(point, action != "destroy")
        if not self.vast.recover(run, key, action):  # its signals arrive after this method
            self._end_job_point()
            QMessageBox.warning(self, "vast.ai runs", IN_USE.format(f"The run {run['label']} is"))
            return
        self.job_started = True
        self.failures = self.warnings = 0
        self.job_group, self.job_saved = self.model.history.group("captions from vast.ai"), set()
        self.snapshots = {}
        self.job_engine = self.vast
        self._new_eta()
        self.run_managed = False
        self.a_stop.setEnabled(True)
        self._update_undo()
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self._show_log()
        self.vast_job_run = run["run_id"]

    def ignore_open_run_machine(self, favorite=False):
        """Server menu: ignore (or favorite) the machine of the open run. Stops and destroys nothing."""
        runs = vast.open_runs()
        run = runs[-1] if runs else None  # the one saved last
        if self.vast.active:  # the machine in use, not that of an older open run (None: not rented yet)
            run = next((r for r in runs if r["run_id"] == self.vast_job_run), None)
        if run is None:
            QMessageBox.information(self, "vast.ai machines", "There is no open Caption on vast.ai run.")
            return
        self.ignore_run_machine(run, vast.api_key(self.s)[0], favorite=bool(favorite))

    def ignore_run_machine(self, run, key, favorite=False):
        """Add the machine of this run to the shared ignored list (or the favorites). The machine id is the one
        saved when the instance was rented, else the instance record's machine_id from vast.ai; the favorite's
        $/hour is the saved offer's, else the instance's. Returns True when it is listed."""
        o = run.get("offer") or {}
        mid = vast.vast_ignore.machine_key(o.get("machine_id"))
        host, dph = o.get("host_id"), o.get("dph")
        if (mid is None or (favorite and dph is None)) and key and run.get("instance_id") is not None:
            try:
                info = vast.VastApi(key).instance(run["instance_id"]) or {}
            except Exception:  # noqa: BLE001
                info = {}
            if mid is None:
                mid, host = vast.vast_ignore.machine_key(info.get("machine_id")), info.get("host_id")
            if dph is None:
                dph = info.get("dph_total")
        gpu = f"{o['n']}x {o['gpu']}" if o.get("n", 1) > 1 and o.get("gpu") else str(o.get("gpu") or "")
        what = f"Machine {mid} ({gpu or 'GPU not known'}) "
        if favorite:
            ok = ignore_ui.favorite_machine(self, mid, what + "will be listed first in every RulZ app. The instance "
                                            "keeps running.", gpu=gpu, host_id=host, dph=dph)
        else:
            ok = ignore_ui.ignore_machine(self, mid, what + "will not be offered again. The instance keeps "
                                          "running.", gpu=gpu, host_id=host)
        if ok:
            self._log(f"vast.ai: machine {mid} added to the {'favorites' if favorite else 'ignored list'} "
                      "(the instance was not touched)")
        return ok

    def _unresolved_run(self, run, key, more):
        """A run whose rental answer was unclear: the app never learnt whether an instance exists. It stays listed
        until it is found or the user forgets it. True when it was left."""
        box = QMessageBox(self)
        box.setWindowTitle("vast.ai run not resolved")
        box.setText(f"vast.ai's answer to a rental was unclear, so the app does not know whether an instance with "
                    f"the label {run['label']} exists (and bills).\n\nLook for it again: if it is found, its "
                    "captions are downloaded or it is destroyed as usual.\nForget this run: only after you have "
                    f"checked the vast.ai console (console.vast.ai, Instances) for the label {run['label']} and "
                    "destroyed it if it is there.\nLeave it: ask again next time."
                    + (MORE_RUNS.format(more) if more else ""))
        look = box.addButton("Look for it again", QMessageBox.AcceptRole)
        forget = box.addButton("Forget this run", QMessageBox.DestructiveRole)
        leave = box.addButton("Leave it", QMessageBox.RejectRole)
        if more:  # also Esc and the X
            box.setEscapeButton(box.addButton("Leave all", QMessageBox.RejectRole))
        box.exec()
        box.deleteLater()
        clicked = box.clickedButton()
        if clicked is forget:
            if QMessageBox.question(
                    self, "Forget this run", f"Have you checked the vast.ai console for an instance labelled "
                    f"{run['label']} and destroyed it if it was there? The app will not look for it again.",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) \
                    == QMessageBox.Yes:
                vast.forget_run(run)
                self._log(f"vast.ai: run {run['label']} forgotten (checked in the vast.ai console by you)")
            return
        if clicked is not look:
            return clicked is leave
        if not key:
            QMessageBox.warning(self, "vast.ai runs", "No vast.ai API key found (Server ▸ Caption on vast.ai lets "
                                "you paste one).")
            return
        self._recover_vast(run, key, "download")

    def _on_vast_item(self, item):
        """One result of a vast.ai run, handled like a local engine's signal, then acknowledged (journalled), so
        the run is only closed once it is written and a replay never repeats it. Results of an older run (a signal
        still queued when a new run started) are ignored."""
        if item["run"] != self.vast_job_run:
            return
        path = item["path"]
        done = True
        if item["kind"] == "caption":
            done = (self._on_recovered if self.vast.recovering else self._on_captioned)(path, item["text"])
            if item["cut"]:
                self._on_warning(path, CUT_OFF)
        else:
            self._on_failed(path, item["text"])
        # acknowledged only when written (or deliberately kept as it was); a caption that could not be written
        # stays replayable and keeps the instance from being destroyed automatically
        (self.vast.ack if done else self.vast.nack)(item["run"], item["id"])

    def _on_recovered(self, path, text):
        """A caption from a run the app was closed during: written only when the caption file is still as it was
        when the run started; images no longer in the list are written by path (and logged)."""
        name = os.path.basename(path)
        text = tidy(text)  # as set_caption saves it, so "already written" compares like with like
        if self.vast.is_dropped(path):
            return True
        if self._closing:  # not acknowledged: the next recovery of the run hands it over again
            return False
        self._commit_preview_of(path)
        row = self.model.index_of.get(path)
        if row is not None:  # an open caption box holds what is being typed: that counts as the caption now
            ed = self.grid.indexWidget(self.proxy.mapFromSource(self.model.index(row)))
            if ed is not None:
                self.grid.commitData(ed)
                self.grid.closeEditor(ed, QAbstractItemDelegate.NoHint)
            if self._keep_unsaved(row, text):
                return True
        try:
            stored = self.vast.hash_of(path)
            on_disk, exists = read_caption(path)
        except KeyError:
            return True  # not an image of this run
        except OSError as e:
            self.failures += 1
            self._log(f"FAILED {name}: couldn't read the caption file already there, so it wasn't replaced ({e})")
            return False
        if exists and on_disk == text:
            return True  # written before the app closed
        in_list = None
        if row is not None:  # the caption the window holds must be unchanged too (an edit not yet on disk)
            it = self.model.items[row]
            in_list = vast.text_hash(it["caption"]) if (it.get("has_file") or it["caption"]) else None
        if (vast.text_hash(on_disk) if exists else None) != stored or (row is not None and in_list != stored):
            self._log(f"Kept {os.path.basename(caption_path(path))}: it changed since the vast.ai run started "
                      f"(model caption not saved): {text}")
            return True
        try:
            if row is not None:
                self._write_logged(path, on_disk, exists, text, lambda: self.model.set_caption(
                    row, text, force=True, group=self.job_group))
                self.job_saved.add(path)
            else:
                self._write_logged(path, on_disk, exists, text, lambda: write_caption(path, text))
                self._log(f"Wrote the caption of {path} (the image is not in the list): {text}")
            return True
        except RuntimeError as e:
            self.failures += 1
            self._log(f"FAILED {name}: {e}")
            return False
