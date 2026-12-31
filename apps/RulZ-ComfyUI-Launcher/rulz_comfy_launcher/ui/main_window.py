"""The main window: the list of configurations on the left, the selected one on the right."""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import (QByteArray, QEvent, QEventLoop, QObject, QProcessEnvironment, QTimer, Qt, QUrl,
                            Signal)
from PySide6.QtGui import QWindowStateChangeEvent
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPushButton,
                               QScrollArea, QSizePolicy, QSpinBox, QSplitter, QStackedWidget, QSystemTrayIcon,
                               QTabWidget, QToolButton, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__, control, httpcontrol, startup, winlaunch, winmem, wsl, wslmem
from ..afterqueue import STOP as STOP_LATER
from ..comfyapi import ServerStatus, StatusPoller
from ..command import (ENV_DUMP_SCRIPT, LOG_PREFIX, build_introspection_script, diff_shell_env, instance_url,
                       launch_signature, merge_env, page_url, parse_env_dump, preview_command, resolve_least_gpu,
                       taken_gpu_uuids, validate, validate_together)
from ..control import StartResult
from ..detachedrun import DetachedRecords, config_scope, records_path
from ..gpus import GpuMonitor, without_vendor
from ..gpus import read_once as read_gpus_once
from ..httpcontrol import HttpControlService
from ..idle import IdleTracker
from ..instance import InstanceManager, PortWatcher, State
from ..jobs import FAILED as JOB_FAILED
from ..jobs import FailureLimiter, JobTracker, failed_message, job_lines, more_failed_message
from ..logfile import LogFileWriter, open_folder_path, safe_folder_name
from ..model import (GPU_AUTO, GPU_CPU, GPU_LEAST, THEME_DARK, THEME_LIGHT, ConfigStore, Profile,
                     default_config_dir)
from ..notify import Notifier, autostart_refused_text
from ..options import Catalog, builtin_catalog, parse_introspection_output
from ..startreport import AGAIN, SeenStore, StartWatch, seen_path
from ..winmem import WinMemoryMonitor
from ..wslmem import WslMemoryMonitor, is_low
from . import theme
from .alerts_ui import AlertsDialog, PhoneAlerts
from .folder_menu import FolderOpener
from .profile_editor import ProfileEditor
from .page_opener import PageOpener
from .ram_bar import RamBar
from .render_guard import RenderGuard
from .report_ui import StartReports
from .stop_dialogs import PendingLine
from . import server_menu
from .queue_rescue import QueueRescue
from .switch import CANCEL_TIP, SwitchControl
from . import drive_check
from .drive_check import DriveReading
from .widgets import (ElidedLabel, GpuStrip, LogSearchBar, LogView, NoWheelComboBox,
                      NoWheelDoubleSpinBox, NoWheelSpinBox, StatusDot, StatusPill, chain_tab_order, fit_button, plain)


def _short_gpu(name: str) -> str:
    for prefix in ("NVIDIA GeForce RTX ", "NVIDIA GeForce GTX ", "NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


class _SingleClicks(QObject):
    """Event filter that drops the second press of a double click, for buttons whose first click turns them
    into another action (Start into Stop, Stop into Force stop)."""

    def eventFilter(self, _watched, event):
        return event.type() == QEvent.Type.MouseButtonDblClick


STATUS_INTERVAL_MS = 5000          # how often a running server's queue is read
STATUS_INTERVAL_TRAY_MS = 15000    # the same while the window is hidden in the tray
STATUS_FAIL_LIMIT = 3              # failed rounds in a row before "Not responding"
STATUS_TIMEOUT_MS = 3000

def probe_port(port: int, timeout: float = 0.3) -> bool:
    """One blocking look at a local port: True when something accepts a connection. For a start nobody is
    watching, where the port watcher may not have checked the port yet (right after start-up) or only
    every 15 s (in the tray)."""
    if not 1 <= int(port) <= 65535:
        return False
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=timeout):
            return True
    except OSError:
        return False


# Blocking readings in the GUI thread (right before a start nobody is watching, or a manual start's RAM
# check) run in a worker thread with a hard deadline, a little longer than the subprocess's own timeout:
# on Windows subprocess.run waits for the killed process with no timeout, and a wsl.exe that does not die
# would otherwise freeze the window for good.
GPU_READ_SECONDS = 5.0        # nvidia-smi's own timeout
GPU_READ_DEADLINE = 6.0       # the most the window waits for it
RAM_READ_SECONDS = 5.0        # wsl.exe cat /proc/meminfo
RAM_READ_DEADLINE = 6.0
RAM_BUDGET_SECONDS = 12.0     # all RAM readings of one command or batch together
# So one command from rcl or the control service (one configuration) blocks the window for at most
# GPU_READ_DEADLINE + RAM_READ_DEADLINE + one 0.3 s port probe = about 12.3 s (rcl waits 30 s); a batch at
# sign-in for at most GPU_READ_DEADLINE + RAM_BUDGET_SECONDS + 0.3 s per configuration. A queued start and
# a crash restart each run one check: at most the same 12.3 s (no GPU reading is needed there: their card
# is already fixed).

WAITING_FOR_ANSWER = "The launcher is waiting for an answer in its window."


class DeadlineReader:
    """Runs a blocking reading in a daemon thread and waits for it at most a given time.

    A reading that misses its deadline counts as unavailable and its thread is left behind (a daemon: it
    never holds up quitting). While that thread is still stuck, the same reading (same key) is not started
    again: it would only pile up threads and make every check wait the full deadline."""

    def __init__(self):
        self._stuck: dict[str, threading.Thread] = {}

    def read(self, key: str, fn, deadline: float) -> tuple[bool, object]:
        """(True, value) when ``fn`` returned in time (an exception counts as None), else (False, None)."""
        old = self._stuck.get(key)
        if old is not None:
            if old.is_alive():
                return False, None
            del self._stuck[key]
        if deadline <= 0:
            return False, None
        box: dict = {}

        def work():
            try:
                box["value"] = fn()
            except Exception:   # noqa: BLE001 - a failed reading is an unavailable one
                box["value"] = None

        thread = threading.Thread(target=work, name=f"rulz-read-{key}", daemon=True)
        thread.start()
        thread.join(deadline)
        if thread.is_alive():
            self._stuck[key] = thread
            return False, None
        return True, box.get("value")


class _Budget:
    """Seconds left for the RAM readings of one command or batch."""

    def __init__(self, seconds: float):
        self._end = time.monotonic() + seconds

    def left(self) -> float:
        return max(0.0, self._end - time.monotonic())


# The log line written when a start came from outside the window.
SOURCE_LINES = {control.SOURCE_RCL: "Started by rcl.",
                control.SOURCE_HTTP: "Started by the control service.",
                control.SOURCE_AUTOSTART: "Started at sign-in."}


def _device_label(name: str) -> str:
    """A card's name the way ComfyUI reports it ("cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync"),
    without the device prefix and the allocator suffix."""
    text = name.strip()
    if text.startswith("cuda:"):
        rest = text.partition(" ")[2]
        if rest:
            text = rest
    if " : " in text:
        text = text.split(" : ", 1)[0]
    return without_vendor(text.strip()) or "GPU"


def gpu_summary(profile: Profile) -> str:
    if profile.gpu_mode == GPU_CPU:
        return "CPU"
    if profile.gpu_mode == GPU_LEAST:
        return "least used GPU"
    if profile.gpu_mode == GPU_AUTO:
        return "all GPUs"
    if not profile.gpus:
        return "no GPU ticked"
    return " + ".join(_short_gpu(g.name) or "GPU" for g in profile.gpus)


class ProfileRow(QWidget):
    """One line in the configuration list."""
    check_toggled = Signal(str, bool)
    action_clicked = Signal(str)
    cancel_clicked = Signal(str)   # do not wait for the queue any more

    def __init__(self, profile_id: str, parent=None):
        super().__init__(parent)
        self.profile_id = profile_id
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 7, 8, 7)
        column.setSpacing(2)
        layout = QHBoxLayout()
        layout.setSpacing(9)
        column.addLayout(layout)
        self.check = QCheckBox()
        self.check.setToolTip("Tick the configurations that 'Start checked' should start together.")
        self.check.toggled.connect(lambda on: self.check_toggled.emit(self.profile_id, on))
        self.dot = StatusDot()
        text = QVBoxLayout()
        text.setSpacing(1)
        self.name = ElidedLabel()
        self.name.setObjectName("rowName")
        self.sub = ElidedLabel()
        self.sub.setObjectName("rowSub")
        for label in (self.name, self.sub):
            # Long text ends in ... instead of widening the list.
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        text.addWidget(self.name)
        text.addWidget(self.sub)
        self.button = QToolButton()
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.setMinimumWidth(64)
        self.button.clicked.connect(lambda: self.action_clicked.emit(self.profile_id))
        self._single_clicks = _SingleClicks(self)
        self.button.installEventFilter(self._single_clicks)
        layout.addWidget(self.check)
        layout.addWidget(self.dot)
        layout.addLayout(text, 1)
        layout.addWidget(self.button)
        # A stop or restart that waits for the queue: a line of its own, only while there is one.
        self.pending = PendingLine()
        self.pending.cancel_clicked.connect(lambda: self.cancel_clicked.emit(self.profile_id))
        column.addWidget(self.pending)

    def polish_children(self):
        for widget in (self, self.name, self.sub, self.check, self.button, *self.pending.findChildren(QWidget)):
            widget.ensurePolished()
        self.layout().invalidate()

    def update_row(self, name: str, sub: str, tone: str, checked: bool, action: str, pending: str = "",
                   pending_tip: str = "") -> bool:
        """True when the row has become higher or lower."""
        self.name.setText(name or "(no name)")
        self.check.setAccessibleName(f"Start {name or '(no name)'} with Start checked")
        self.sub.setText(sub)
        self.setToolTip(plain(f"{name}\n{sub}"))
        self.dot.set_tone(tone)
        if self.check.isChecked() != checked:
            self.check.blockSignals(True)
            self.check.setChecked(checked)
            self.check.blockSignals(False)
        self.button.setText(action)
        spoken = "Force stop" if action == "Force" else action
        self.button.setAccessibleName(f"{spoken} {name or '(no name)'}")
        self.pending.cancel.setAccessibleName(f"Cancel, {name or '(no name)'}")
        return self.pending.set_pending(pending, pending_tip)


class _WslWaiter(QObject):
    """Runs ``startup.wait_for_wsl`` on a plain daemon thread (it blocks for up to a couple of minutes, and a
    thread of the global pool would hold the launcher's exit) and hands the answer back to the GUI thread
    with a queued signal."""
    answered = Signal(bool)

    def __init__(self, parent=None, distros: list[str] | None = None):
        super().__init__(parent)
        # Every distro the checked configurations use ("" is the default one): all must answer.
        self.distros = list(distros) if distros else [""]

    def start(self) -> None:
        threading.Thread(target=self._run, name="wait-for-wsl", daemon=True).start()

    def _run(self) -> None:
        try:
            ok = bool(startup.wait_for_wsl(distros=self.distros))
        except Exception:
            ok = False
        try:
            self.answered.emit(ok)
        except RuntimeError:
            pass   # the window is gone: nobody wants the answer


class PreferencesDialog(QDialog):
    def __init__(self, settings, parent=None, control_service: HttpControlService | None = None,
                 token_file: Path | None = None, startup_state: str | None = None,
                 phone_alerts: PhoneAlerts | None = None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setMinimumWidth(460)
        # The settings scroll and the buttons below them do not: the whole list is taller than a small or
        # scaled screen.
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)   # Tab goes to the fields, not to the area
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        form = QFormLayout(body)
        form.setContentsMargins(20, 16, 20, 16)
        form.setVerticalSpacing(12)
        form.setHorizontalSpacing(16)
        self.theme = NoWheelComboBox()
        self.theme.addItem("Dark", THEME_DARK)
        self.theme.addItem("Light", THEME_LIGHT)
        self.theme.setCurrentIndex(max(0, self.theme.findData(settings.theme)))
        self.theme.setToolTip("The look of the launcher. The Light mode button in the sidebar switches it too.")
        self.stagger = NoWheelDoubleSpinBox()
        self.stagger.setRange(0.0, 120.0)
        self.stagger.setDecimals(1)
        self.stagger.setSuffix(" s")
        self.stagger.setValue(settings.stagger_seconds)
        self.stagger.setToolTip("When several configurations start together, wait this long between them.")
        self.stop_timeout = NoWheelSpinBox()
        self.stop_timeout.setRange(1, 300)
        self.stop_timeout.setSuffix(" s")
        self.stop_timeout.setValue(settings.stop_timeout)
        self.stop_timeout.setToolTip("How long to wait after Ctrl+C before ComfyUI is forced to stop.")
        self.log_lines = NoWheelSpinBox()
        self.log_lines.setRange(200, 200000)
        self.log_lines.setSingleStep(1000)
        self.log_lines.setValue(settings.log_max_lines)
        for spin in (self.stagger, self.stop_timeout, self.log_lines):
            spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
            spin.lineEdit().setTextMargins(9, 0, 0, 0)   # Qt ignores the style sheet's left padding here
        form.addRow("Theme", self.theme)
        form.addRow("Pause between simultaneous starts", self.stagger)
        form.addRow("Wait for a clean stop", self.stop_timeout)
        form.addRow("Log lines kept per server", self.log_lines)
        self.close_to_tray = QCheckBox("Closing the window keeps the launcher in the tray")
        self.close_to_tray.setChecked(settings.close_to_tray)
        self.close_to_tray.setToolTip("The close button hides the window to the notification area instead "
                                      "of exiting. Use Exit in the tray menu to quit.")
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.close_to_tray.setEnabled(False)
            self.close_to_tray.setToolTip("No notification area is available on this system.")
        form.addRow(self.close_to_tray)
        self.keep_awake = QCheckBox("Keep the PC awake while a queue is running")
        self.keep_awake.setChecked(settings.keep_awake)
        self.keep_awake.setToolTip("Windows does not go to sleep by itself while a server renders or has jobs "
                                   "waiting.")
        hint = QLabel("Works only while the launcher runs. The screen can still turn off.")
        hint.setObjectName("hint")
        hint.setContentsMargins(30, 0, 0, 0)   # under the text, not under the tick box
        hint.setWordWrap(True)
        awake = QVBoxLayout()
        awake.setSpacing(2)
        awake.addWidget(self.keep_awake)
        awake.addWidget(hint)
        form.addRow(awake)

        form.addRow(self._heading("Notifications"))
        no_tray = not QSystemTrayIcon.isSystemTrayAvailable()
        self.notify_ready = QCheckBox("Notify when a server is ready")
        self.notify_ready.setChecked(settings.notify_ready)
        self.notify_crash = QCheckBox("Notify when a server crashes or is restarted")
        self.notify_crash.setChecked(settings.notify_crash)
        self.notify_stopped = QCheckBox("Notify when a server stops")
        self.notify_stopped.setChecked(settings.notify_stopped)
        self.ram_notify = QCheckBox("Notify when WSL RAM runs low")
        self.ram_notify.setChecked(settings.ram_notify)
        self.notify_queue_done = QCheckBox("Notify when a queue has finished")
        self.notify_queue_done.setChecked(settings.notify_queue_done)
        self.notify_job_failed = QCheckBox("Notify when a job fails")
        self.notify_job_failed.setChecked(settings.notify_job_failed)
        for box in (self.notify_ready, self.notify_crash, self.notify_stopped, self.notify_queue_done,
                    self.notify_job_failed, self.ram_notify):
            if no_tray:
                box.setEnabled(False)
                box.setToolTip("No notification area is available on this system.")
            form.addRow(box)
        self.notify_ready.setToolTip(self.notify_ready.toolTip() or "A message in the notification area "
                                     "when a server has finished starting.")
        self.notify_crash.setToolTip(self.notify_crash.toolTip() or "A message when a server ends with an "
                                     "error, and when the launcher restarts it or gives up.")
        self.notify_stopped.setToolTip(self.notify_stopped.toolTip() or "A message when a server ends "
                                       "after you pressed Stop.")
        self.notify_queue_done.setToolTip(self.notify_queue_done.toolTip() or "A message with the number "
                                          "of jobs when a server's queue is empty again. A queue that ran "
                                          "for less than a minute gives no message, unless a job in it "
                                          "failed.")
        self.notify_job_failed.setToolTip(self.notify_job_failed.toolTip() or "A message with the node and "
                                          "the reason when a job ends with an error. At most one a minute "
                                          "for each server.")
        self.ram_notify.setToolTip(self.ram_notify.toolTip() or "A message when the free RAM of WSL drops "
                                   "below the limit set here.")
        # Only when the window passes it in (tests may build the dialog alone).
        self.phone_alerts = phone_alerts
        if phone_alerts is not None:
            self._build_phone(form)

        form.addRow(self._heading("WSL memory"))
        self.ram_warn = NoWheelSpinBox()
        self.ram_warn.setRange(1, 50)
        self.ram_warn.setSuffix(" %")
        self.ram_warn.setValue(settings.ram_warn_percent)
        self.ram_warn.setToolTip("WSL RAM counts as low when less than this share of it is available. "
                                 "The launcher warns before a start and when it drops, but it cannot "
                                 "stop WSL from running out.")
        form.addRow("Warn when WSL RAM available is below", self.ram_warn)

        form.addRow(self._heading("Drives"))
        self.low_space = NoWheelSpinBox()
        self.low_space.setRange(0, 10000)
        self.low_space.setSuffix(" GB")
        self.low_space.setSpecialValueText("Off")
        self.low_space.setValue(settings.low_space_gb)
        self.low_space.setToolTip("Warns before a start when a drive the server writes to (output, input, "
                                  "temp, user) has less free space than this. 0 turns it off.")
        form.addRow("Warn when a drive has less free than", self.low_space)

        form.addRow(self._heading("Log files"))
        self.log_file_max_mb = NoWheelSpinBox()
        self.log_file_max_mb.setRange(1, 500)
        self.log_file_max_mb.setSuffix(" MB")
        self.log_file_max_mb.setValue(settings.log_file_max_mb)
        self.log_file_max_mb.setToolTip("A run's log file is split into a new file after this size.")
        self.log_files_keep = NoWheelSpinBox()
        self.log_files_keep.setRange(1, 100)
        self.log_files_keep.setValue(settings.log_files_keep)
        self.log_files_keep.setToolTip("How many log files are kept for each configuration. "
                                       "Older ones are deleted.")
        for spin in (self.ram_warn, self.low_space, self.log_file_max_mb, self.log_files_keep):
            spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
            spin.lineEdit().setTextMargins(9, 0, 0, 0)
        form.addRow("Start a new file after", self.log_file_max_mb)
        form.addRow("Keep the last", self.log_files_keep)

        # The HTTP control service; only when the window passes it in (tests may build the dialog alone).
        self.control_service = control_service
        self.token_file = token_file
        self.control_enabled: QCheckBox | None = None
        self._token = ""
        self._token_unread = False         # there is a saved token, but it could not be read
        self._token_error = ""
        if control_service is not None and token_file is not None:
            self._build_control(form, settings)
        # Start with Windows; only when the window passes the shortcut's state in.
        self.startup_state = startup_state
        self.start_with_windows: QCheckBox | None = None
        if startup_state is not None:
            self._build_startup(form, settings, startup_state)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setProperty("primary", True)
        buttons.accepted.connect(self.accept)
        self._focus_cleared = False
        buttons.rejected.connect(self.reject)
        self._scroll.setWidget(body)
        for part in (self._scroll.viewport(), body):   # the dialog's own background shows through
            part.setAutoFillBackground(False)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._scroll, 1)
        foot = QHBoxLayout()
        foot.setContentsMargins(20, 12, 20, 16)
        foot.addWidget(buttons)
        outer.addLayout(foot)
        self._body, self._foot = body, foot

    def _fit_to_screen(self):
        """As tall as the settings, or as the screen allows; wide enough that nothing is cut at the side."""
        self._body.ensurePolished()
        bar = self._scroll.verticalScrollBar().sizeHint().width()
        width = max(self.minimumWidth(), self._body.sizeHint().width() + bar)
        layout = self._body.layout()
        height = layout.heightForWidth(width - bar) if layout.hasHeightForWidth() else 0
        height = max(height, self._body.sizeHint().height()) + self._foot.sizeHint().height()
        screen = self.screen()
        if screen is not None:
            room = screen.availableGeometry()
            width, height = min(width, room.width() - 20), min(height, room.height() - 60)   # the title bar
        self.setMinimumWidth(width)
        self.resize(width, height)

    @staticmethod
    def _heading(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("sideTitle")
        return label

    # -- phone alerts ---------------------------------------------------------
    def _build_phone(self, form: QFormLayout):
        self.phone_state = QLabel(self.phone_alerts.summary())
        self.phone_setup = QPushButton("Set up\u2026")
        self.phone_setup.setProperty("controlSize", "sm")
        self.phone_setup.setAutoDefault(False)
        self.phone_setup.setToolTip("Messages on your phone or in a chat: ntfy, Discord, a webhook or your own "
                                    "command. Saved in that dialog, also if you then cancel Preferences.")
        self.phone_setup.clicked.connect(lambda _checked=False: self._set_up_phone())
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.phone_state, 1)
        row.addWidget(self.phone_setup)
        form.addRow("Phone alerts", row)

    def _set_up_phone(self):
        dialog = AlertsDialog(self.phone_alerts, self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()
        self.phone_state.setText(self.phone_alerts.summary())

    # -- control service ------------------------------------------------------
    def _build_control(self, form: QFormLayout, settings):
        form.addRow(self._heading("Control service"))
        self.control_enabled = QCheckBox("Let programs on this PC control the launcher (HTTP on 127.0.0.1)")
        self.control_enabled.setChecked(settings.control_http_enabled)
        self.control_enabled.setToolTip("Scripts and other programs on this PC can read the state and start "
                                        "or stop configurations, with the token below. Other computers "
                                        "cannot reach it.")
        self.control_enabled.toggled.connect(self._on_control_toggled)
        form.addRow(self.control_enabled)
        self.control_port = NoWheelSpinBox()
        self.control_port.setRange(1024, 65535)
        self.control_port.setValue(settings.control_http_port)
        self.control_port.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        self.control_port.lineEdit().setTextMargins(9, 0, 0, 0)
        self.control_port.setToolTip("The service listens on 127.0.0.1 at this port. If the port is taken, "
                                     "it stays off; no other port is tried.")
        form.addRow("Port", self.control_port)
        self.token_field = QLineEdit()
        self.token_field.setReadOnly(True)
        self.token_field.setEchoMode(QLineEdit.EchoMode.Password)
        self.token_field.setPlaceholderText("No token yet")
        self.token_field.setToolTip("Programs send it as: Authorization: Bearer <token>")
        self.copy_token = QPushButton("Copy")
        self.copy_token.setProperty("controlSize", "sm")
        self.copy_token.setToolTip("Copy the token to the clipboard.")
        self.copy_token.clicked.connect(self._copy_token)
        self.new_token_button = QPushButton("Make a new one")
        self.new_token_button.setProperty("controlSize", "sm")
        self.new_token_button.setToolTip("Replace the token now, also in the running service, even if you "
                                         "press Cancel. Programs that use the old one are refused from now "
                                         "on.")
        self.new_token_button.clicked.connect(lambda: self._make_token())
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.token_field, 1)
        row.addWidget(self.copy_token)
        row.addWidget(self.new_token_button)
        form.addRow("Token", row)
        self.control_state = QLabel()
        self.control_state.setObjectName("hint")
        self.control_state.setWordWrap(True)
        form.addRow(self.control_state)
        # The token shown and copied is the one the running service really uses; otherwise the saved one.
        running = self.control_service.token if self.control_service.is_listening() else ""
        self._token = running or self._saved_token()
        # A token made by ticking the box: only in memory until OK (Cancel leaves no file behind).
        self.pending_token = ""
        self._refresh_control()

    # -- start with Windows ---------------------------------------------------
    def _build_startup(self, form: QFormLayout, settings, state: str):
        form.addRow(self._heading("Start with Windows"))
        self.start_with_windows = QCheckBox("Start the launcher when I sign in to Windows")
        self.start_with_windows.setChecked(state == "on")
        self.start_with_windows.setToolTip("Adds a shortcut to your Startup folder. It opens the launcher "
                                           "in the tray.")
        form.addRow(self.start_with_windows)
        self.autostart_checked = QCheckBox("Then start the checked configurations")
        self.autostart_checked.setChecked(settings.autostart_checked)
        self.autostart_checked.setToolTip("After sign-in the launcher waits for WSL, then starts the "
                                          "configurations that are ticked, with the same checks as "
                                          "rcl. One with a warning is not started.")
        self.autostart_checked.setEnabled(self.start_with_windows.isChecked())
        self.start_with_windows.toggled.connect(self.autostart_checked.setEnabled)
        form.addRow(self.autostart_checked)
        if state == "other":
            hint = QLabel("A shortcut for another copy of the launcher is in the Startup folder. "
                          "Ticking this replaces it.")
            hint.setObjectName("hint")
            hint.setWordWrap(True)
            form.addRow(hint)

    def _saved_token(self) -> str:
        """The token in the file, "" when there is none. One that cannot be read now is said in the state line."""
        try:
            return httpcontrol.read_token(self.token_file) or ""
        except OSError as exc:
            self._token_unread = True
            self._token_error = f"The saved token could not be read: {exc}"
            return ""

    def _on_control_toggled(self, on: bool):
        # A saved token that could not be read is kept: OK reads it again, and only "Make a new one" replaces it.
        if on and not self._token and not self._token_unread:
            # Made now so it can be copied, but saved only when the dialog is accepted (the window then
            # writes it with httpcontrol.save_token before the service starts).
            self._token = self.pending_token = httpcontrol.make_token()
        self._refresh_control()

    def _make_token(self):
        try:
            token = httpcontrol.new_token(self.token_file)
        except httpcontrol.PrivateFileError as exc:
            self._token_error = f"The token file could not be made readable only by you: {exc}"
        except OSError as exc:
            self._token_error = f"The token could not be saved: {exc}"
        else:
            self._token, self._token_error, self._token_unread = token, "", False
            self.pending_token = ""                  # saved now; nothing waits for OK any more
            self.control_service.set_token(token)   # a running service takes the new one at once
        self._refresh_control()

    def _copy_token(self):
        if self._token:
            QGuiApplication.clipboard().setText(self._token)

    def _refresh_control(self):
        self.token_field.setText(self._token)
        self.token_field.setPlaceholderText("Not readable" if self._token_unread else "No token yet")
        self.copy_token.setEnabled(bool(self._token))
        self.new_token_button.setEnabled(bool(self._token) or self.control_enabled.isChecked())
        service = self.control_service
        text = self._token_error or service.state_text()
        problem = bool(self._token_error or service.error)
        self.control_state.setText(text)
        if (self.control_state.objectName() == "notice") != problem:
            self.control_state.setObjectName("notice" if problem else "hint")
            theme.set_role(self.control_state)

    def showEvent(self, event):
        if not self._focus_cleared:
            self._fit_to_screen()
        super().showEvent(event)
        if not self._focus_cleared:
            # no field is rung at start-up; Tab brings the ring to the first one
            self._focus_cleared = True
            QTimer.singleShot(0, lambda: self.setFocus(Qt.FocusReason.OtherFocusReason))


class MainWindow(QMainWindow):
    def __init__(self, store: ConfigStore, job=None, parent=None):
        super().__init__(parent)
        self.store = store
        theme.ensure_theme(QApplication.instance(), store.settings.theme)
        self.manager = InstanceManager(job, self)
        self.gpu_monitor = GpuMonitor(job, parent=self)
        self.ram_monitor = WslMemoryMonitor(job, parent=self)
        # Windows' memory, read while only configurations that run on Windows are active.
        self.win_ram_monitor = WinMemoryMonitor(parent=self)
        # Server status (queue and GPU memory), "not responding", and the idle stop.
        self.status_poller = StatusPoller(STATUS_INTERVAL_MS, STATUS_TIMEOUT_MS, STATUS_FAIL_LIMIT, self)
        self.idle = IdleTracker()
        self.guard = RenderGuard(self)   # asks before a render is stopped, waits for queues, keeps the PC awake
        self.switch = SwitchControl(self)   # "Switch to this server"
        self.rescue = QueueRescue(self)   # saves the queue on a restart; before the window's own connects below
        self._jobs: dict[str, JobTracker] = {}         # profile id -> the finished jobs of its run
        self._job_failures = FailureLimiter()
        self.phone = PhoneAlerts(store.path, self)     # alerts to the phone, apart from the tray messages
        self.phone.problem.connect(self._on_alert_problem)
        # profile id -> the starts of ComfyUI seen in this run: a second one is a restart
        self._ready_lines: dict[str, StartWatch] = {}
        self._status_interval_ms = STATUS_INTERVAL_MS
        self._statuses: dict[str, ServerStatus] = {}   # profile id -> last reading of a running server
        self._responding: dict[str, bool] = {}         # profile id -> False while it does not answer
        self._pending_reasons: dict[str, str] = {}     # profile id -> why this GPU was picked, logged at start
        self._pending_sources: dict[str, str] = {}     # profile id -> "Started by rcl." etc., logged at start
        self._pending_checks: dict[str, list[str]] = {}   # drive check warnings nobody was asked about
        self._drive_found: dict[str, tuple] = {}       # profile id -> (queued snapshot, findings)
        self.autostart_requested = False               # started with --autostart (app.py sets it)
        self.quiet_start = False                       # --minimized or --autostart: no box at start (app.py sets it)
        self._autostart_waiter: _WslWaiter | None = None
        self._pending_tray: list[str] = []             # tray messages made before the tray icon existed
        self._load_error_pending = bool(store.load_error)
        self._distros_asked = False                    # wsl.exe -l was started (again only after it failed)
        self._load_error_deferred = False              # the box waits for the first time the window shows
        self.notifier: Notifier | None = None
        self._ram_low = False                     # the last RAM reading was below the limit
        self._writers: dict[str, LogFileWriter] = {}   # profile id -> file of the run that is active
        self._writer_errors: set[str] = set()       # profile ids whose file error was already shown
        self._was_active: set[str] = set()
        self.watcher = PortWatcher(parent=self)
        self.builtin = builtin_catalog()
        self.catalogs: dict[str, Catalog] = {}
        self._catalog_busy: set[str] = set()
        self._catalog_tried: set[str] = set()
        self._preview_cards: dict[str, int] | None = None   # the cards at the last reading (uuid -> index)
        self._env_busy: set[str] = set()   # profile ids whose ~/.bashrc import is running
        self._catalog_path = self.store.path.with_name("catalogs.json")
        self._current: Profile | None = None
        self._rows: dict[str, ProfileRow] = {}
        self._items: dict[str, QListWidgetItem] = {}
        self._logs: dict[str, LogView] = {}
        self._quitting = False
        self._finishing_quit = False
        self._ever_shown = False         # the window has been on screen once (its layout is real)
        self._closing_for_real = False
        self._exit_requested = False     # Exit from the tray menu: skip close-to-tray
        self._in_tray = False            # the window is hidden to the tray: poll less
        self._session_ending = False     # Windows is logging off or shutting down
        self._tray_hint_shown = False
        self._save_error = ""
        self._tray: QSystemTrayIcon | None = None
        self._focus_cleared = False
        self._readings = DeadlineReader()   # blocking GPU and RAM readings, with a hard deadline
        # Questions open now during which a remote start is refused: "Start anyway?", "Restart anyway?" and
        # the "still running" question when the window is closed.
        self._start_questions = 0
        # The start at sign-in: configurations still waiting in the queue, and the names refused so far.
        # The one tray message about refusals is sent when nothing waits any more.
        self._autostart_waiting: set[str] = set()
        self._autostart_ids: list[str] | None = None   # remembered by begin_autostart
        self._autostart_refused: list[str] = []
        self._autostart_held: set[str] = set()   # ticked, but still "Checking" when the others started
        self._quit_keeps_detached = False   # this exit leaves the servers that keep running alone
        self._orphans_told: set[str] = set()   # re-attached servers whose configuration was deleted

        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(theme.app_icon())
        self.resize(1280, 860)
        self.setMinimumSize(1100, 640)

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(500)
        self._save_timer.timeout.connect(self._save_now)
        # The option list only follows an edited install path once typing has paused: every
        # keystroke changes the catalog key and the panel would rebuild its ~100 rows each time.
        self._catalog_timer = QTimer(self)
        self._catalog_timer.setSingleShot(True)
        self._catalog_timer.setInterval(600)
        self._catalog_timer.timeout.connect(self._apply_catalog_switch)

        self._build_ui()
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)   # so the window itself can hold the focus at start
        QShortcut(QKeySequence("Ctrl+Shift+L"), self, activated=self.toggle_theme)
        self._page_opener = PageOpener(QDesktopServices.openUrl,
                                       lambda message: self.statusBar().showMessage(message, 10000), self)
        self._build_tray()
        self.notifier = Notifier(self._tray, lambda: self.store.settings, self)
        # The HTTP control service (off by default); every command goes through control.py.
        self.control_http = HttpControlService(
            lambda request: control.handle(self, request, control.SOURCE_HTTP), self)
        QShortcut(QKeySequence("Ctrl+F"), self, activated=self._focus_log_search)
        self._load_catalog_cache()

        self.manager.set_stagger_seconds(store.settings.stagger_seconds)
        self.manager.set_unattended_check(self._unattended_refusal)
        self.manager.set_unattended_prepare(self._prepare_unattended)
        self.manager.state_changed.connect(self._on_state_changed)
        self.manager.output.connect(self._on_output)
        self.manager.ready.connect(self._on_ready)
        self.manager.crashed.connect(self._on_crashed)
        self.manager.unknown_option.connect(self._on_unknown_option)
        self.manager.restart_scheduled.connect(self._on_restart_scheduled)
        self.manager.restart_gave_up.connect(self._on_restart_gave_up)
        self.manager.restart_refused.connect(self._on_restart_refused)
        self.manager.restart_abandoned.connect(self._on_restart_abandoned)
        self.manager.queued_start_refused.connect(self._on_queued_start_refused)
        self.ram_monitor.updated.connect(self._on_ram)
        self.ram_monitor.unavailable.connect(self._on_ram_unavailable)
        self.win_ram_monitor.updated.connect(self._on_ram)
        self.win_ram_monitor.unavailable.connect(self._on_ram_unavailable)
        self.gpu_monitor.updated.connect(self._on_gpus)
        self.status_poller.status.connect(self._on_status)
        self.status_poller.responding.connect(self._on_responding)
        self.status_poller.round_failed.connect(self._on_round_failed)
        self.status_poller.jobs.connect(self._on_jobs)
        self.watcher.changed.connect(self._on_port_changed)
        # Logoff / shutdown: must run before the app quits, so a direct connection.
        QGuiApplication.instance().commitDataRequest.connect(
            self._on_commit_data, Qt.ConnectionType.DirectConnection)

        self._populate_list()
        start = self.store.find(self.store.settings.last_profile) or self.store.profiles[0]
        self._select_profile(start)
        self._restore_geometry()
        # Servers an earlier launcher left running: busy at once, before the control service (here) or the
        # local socket and the start at sign-in (app.py, after this) can serve a command.
        self.detached_records = DetachedRecords(records_path(self.store.path), config_scope(self.store.path))
        self.manager.set_detached_records(self.detached_records)
        self.manager.set_log_lines(self.store.settings.log_max_lines)
        self.manager.reattach_gone.connect(self._on_reattach_gone)
        self.manager.detached_gone.connect(self._on_detached_gone)
        self._reattach_detached()
        if self.phone.alerts.load_problem:
            self.statusBar().showMessage(self.phone.alerts.load_problem, 30000)
            self._tray_notice(self.phone.alerts.load_problem)   # nobody may see the window (a start at sign-in)

        self.gpu_monitor.start()
        self._sync_watched_ports()
        self._sync_ram_source()
        self.watcher.start()
        # The distro list (wsl.exe) only when a configuration runs in WSL: now if one does, otherwise the
        # first time the editor shows one (a new one, "Runs in" switched to WSL).
        self.editor.distros_wanted.connect(self._ensure_distros)
        if any(not p.is_windows for p in self.store.profiles):
            self._ensure_distros()
        if self.store.settings.control_http_enabled:
            self._apply_control_http()
        if self._load_error_pending:
            QTimer.singleShot(200, self._load_error_at_start)

    # ======================================================================
    # building the window
    # ======================================================================
    def _build_ui(self):
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self._splitter = splitter
        self.setCentralWidget(splitter)

        # ---- sidebar -------------------------------------------------------
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(330)
        # Every part goes into its parent before it is filled: Qt styles a finished part all over again when it is
        # moved into another widget.
        splitter.addWidget(sidebar)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 18, 0, 12)
        side.setSpacing(8)

        # Brand block, the same as in the other RulZ apps: logo, then the app's name.
        self.logo = QLabel()
        self.logo.setContentsMargins(18, 0, 0, 0)
        self._update_logo()
        side.addWidget(self.logo)
        brand = QLabel("COMFYUI LAUNCHER")
        brand.setObjectName("brandSub")
        brand.setContentsMargins(20, 0, 0, 0)
        side.addWidget(brand)
        side.addSpacing(12)

        title = QLabel("Configurations")
        title.setObjectName("sideTitle")
        title.setContentsMargins(16, 0, 0, 0)
        side.addWidget(title)

        tools = QHBoxLayout()
        tools.setContentsMargins(10, 0, 10, 0)
        tools.setSpacing(4)
        for text, tip, slot, danger in (
            ("New", "Add a configuration", self._new_profile, False),
            ("Duplicate", "Copy the selected configuration", self._duplicate_profile, False),
            ("Delete", "Delete the selected configuration", self._delete_profile, True),
        ):
            button = QPushButton(text)
            button.setProperty("controlSize", "sm")
            button.setProperty("danger", danger)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            fit_button(button, padding=26)
            tools.addWidget(button)
        tools.addStretch(1)
        for icon_name, tip, delta in (("arrow-up", "Move up", -1), ("arrow-down", "Move down", 1)):
            button = QToolButton()
            button.setProperty("iconOnly", True)
            theme.set_icon(button, icon_name, "muted", 16)
            button.setToolTip(tip)
            button.setAccessibleName(tip)
            button.clicked.connect(lambda _=False, delta=delta: self._move_profile(delta))
            tools.addWidget(button)
        side.addLayout(tools)

        self.list = QListWidget()
        self.list.setAccessibleName("Configurations")
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.currentItemChanged.connect(self._on_list_selection)
        self.row_menu = server_menu.RowMenu(self, self.list)   # right click, menu key, Shift+F10
        side.addWidget(self.list, 1)

        bottom = QVBoxLayout()
        bottom.setContentsMargins(10, 0, 10, 0)
        bottom.setSpacing(6)
        self.start_checked = QPushButton("Start checked")
        self.start_checked.setToolTip("Start every ticked configuration, one after the other.")
        self.start_checked.clicked.connect(self._start_checked)
        self.stop_all = QPushButton("Stop all")
        self.stop_all.clicked.connect(self._stop_all)
        row = QHBoxLayout()
        row.addWidget(self.start_checked, 2)
        row.addWidget(self.stop_all, 1)
        bottom.addLayout(row)
        prefs = QPushButton("Preferences")
        prefs.setProperty("flat", True)
        prefs.setProperty("controlSize", "sm")
        prefs.clicked.connect(self._open_preferences)
        self.theme_button = QPushButton()
        self.theme_button.setProperty("flat", True)
        self.theme_button.setProperty("controlSize", "sm")
        self.theme_button.setToolTip("Switch between dark and light (Ctrl+Shift+L)")
        self.theme_button.clicked.connect(self.toggle_theme)
        about = QLabel(f"v{__version__}")
        about.setObjectName("hint")
        row = QHBoxLayout()
        row.setSpacing(2)
        row.addWidget(prefs)
        row.addWidget(self.theme_button)
        row.addStretch(1)
        row.addWidget(about)
        bottom.addLayout(row)
        side.addLayout(bottom)

        # ---- main area -----------------------------------------------------
        main = QWidget()
        splitter.addWidget(main)
        column = QVBoxLayout(main)
        column.setContentsMargins(16, 12, 6, 0)
        column.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(10)
        self.title = ElidedLabel()
        self.title.setObjectName("pageTitle")
        self.pill = StatusPill()
        self.notice = QLabel()
        self.notice.setObjectName("notice")
        self.notice.setVisible(False)
        self.server_line = QLabel()   # the running server's GPU memory, one line for each card
        self.server_line.setObjectName("hint")
        self.server_line.setVisible(False)
        heading = QVBoxLayout()
        heading.setSpacing(2)
        name_row = QHBoxLayout()
        name_row.setSpacing(10)
        name_row.addWidget(self.title)
        name_row.addWidget(self.pill)
        name_row.addStretch(0)
        heading.addLayout(name_row)
        header.addLayout(heading, 1)
        self.stop_menu_button = QToolButton()
        self.stop_menu_button.setProperty("iconOnly", True)
        theme.set_icon(self.stop_menu_button, "chevron-down", "muted", 16)
        self.stop_menu_button.setToolTip("Stop later")
        self.stop_menu_button.setAccessibleName("Stop later")
        self.stop_menu_button.clicked.connect(self._show_stop_menu)
        self.stop_menu = QMenu(self)
        self.stop_later_action = QAction("Stop when the queue is done", self.stop_menu)
        self.stop_later_action.triggered.connect(self._stop_current_when_done)
        self.stop_menu.addAction(self.stop_later_action)
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self._start_current)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self._stop_current)
        self._single_clicks = _SingleClicks(self)
        self.stop_button.installEventFilter(self._single_clicks)
        self.restart_button = QPushButton("Restart")
        self.restart_button.clicked.connect(self._restart_current)
        self.open_button = QPushButton("Open in browser")
        self.open_button.clicked.connect(self._open_current)
        for button in (self.start_button, self.stop_button, self.restart_button, self.open_button):
            fit_button(button)
            if button is self.stop_button:
                # Stop shares its place with the small menu button, which is only there while the server runs:
                # together as wide as "Force stop", so nothing moves and the name keeps its room.
                group = QWidget()
                row = QHBoxLayout(group)
                row.setContentsMargins(0, 0, 0, 0)
                row.setSpacing(2)
                row.addWidget(button, 1)
                row.addWidget(self.stop_menu_button)
                force = button.fontMetrics().horizontalAdvance("Force stop") + 30
                # The theme limits its width; its size hint does not know that and is some pixels wider.
                self.stop_menu_button.ensurePolished()
                small = min(self.stop_menu_button.sizeHint().width(), self.stop_menu_button.maximumWidth())
                both = button.minimumWidth() + 2 + small
                group.setFixedWidth(max(force, both))   # not only at least: its size hint can be a pixel wider
                header.addWidget(group, 0, Qt.AlignmentFlag.AlignTop)
            else:
                header.addWidget(button, 0, Qt.AlignmentFlag.AlignTop)
        header.setContentsMargins(0, 0, 10, 0)
        column.addLayout(header)
        self.reports = StartReports(SeenStore(seen_path(self.store.path)), self._profile_name,
                                    lambda profile_id: self.store.find(profile_id) is not None,
                                    self._on_report_changed, self)
        column.addWidget(self.reports.line)   # "2 custom nodes failed to load"
        # Under the header, over the whole width: beside the buttons there is no room for them in a small window.
        column.addWidget(self.notice)
        column.addWidget(self.server_line)
        self.pending_line = PendingLine()
        self.pending_line.cancel_clicked.connect(self._cancel_pending_current)
        column.addWidget(self.pending_line)
        column.addWidget(self.rescue.panel)

        self.tabs = QTabWidget()
        column.addWidget(self.tabs, 1)
        # Beside the tabs, so they are there on both pages and take no room from the header.
        self.folders = FolderOpener(self._folder_context, self.statusBar().showMessage, self)
        corner = QWidget()
        corner_row = QHBoxLayout(corner)
        corner_row.setContentsMargins(0, 0, 10, 2)
        corner_row.setSpacing(8)
        corner_row.addWidget(self.reports.button)
        corner_row.addWidget(self.folders.button)
        self.tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)
        self.editor = ProfileEditor()
        self.editor.changed.connect(self._on_profile_edited)
        self.editor.refresh_catalog_requested.connect(lambda: self._request_catalog(self._current, True))
        self.editor.import_env_requested.connect(self._import_env)
        self.tabs.addTab(self.editor, "Settings")

        log_page = QWidget()
        log_page.setObjectName("page")
        self.tabs.addTab(log_page, "Log")
        log_layout = QVBoxLayout(log_page)
        log_layout.setContentsMargins(0, 8, 10, 10)
        log_layout.setSpacing(6)
        bar = QHBoxLayout()
        self.url_label = QLabel()
        self.url_label.setObjectName("muted")
        self.url_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        wrap = QCheckBox("Wrap long lines")
        wrap.setChecked(True)
        wrap.toggled.connect(self._set_log_wrap)
        self._wrap = wrap
        copy = QPushButton("Copy all")
        copy.setProperty("controlSize", "sm")
        copy.clicked.connect(self._copy_log)
        clear = QPushButton("Clear")
        clear.setProperty("controlSize", "sm")
        clear.clicked.connect(self._clear_log)
        save = QPushButton("Save log...")
        save.setProperty("controlSize", "sm")
        save.setToolTip("Save what the log shows to a text file.")
        save.clicked.connect(self._save_log)
        self.open_logs_button = QPushButton("Open log folder")
        self.open_logs_button.setProperty("controlSize", "sm")
        self.open_logs_button.setToolTip("Needs 'Save the log of each run to a file' in the settings "
                                         "of this configuration.")
        self.open_logs_button.clicked.connect(self._open_log_folder)
        bar.addWidget(self.url_label, 1)
        bar.addWidget(wrap)
        bar.addWidget(copy)
        bar.addWidget(save)
        bar.addWidget(self.open_logs_button)
        bar.addWidget(clear)
        log_layout.addLayout(bar)
        self.log_search = LogSearchBar(None)
        log_layout.addWidget(self.log_search)
        self.log_stack = QStackedWidget()
        self._empty_log = QLabel("This configuration has not been started yet.")
        self._empty_log.setObjectName("muted")
        self._empty_log.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.log_stack.addWidget(self._empty_log)
        self.log_stack.currentChanged.connect(self._on_log_shown)
        log_layout.addWidget(self.log_stack, 1)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 940])

        self.gpu_strip = GpuStrip()
        self.statusBar().addWidget(self.gpu_strip, 1)
        self.ram_bar = RamBar()
        self.statusBar().addWidget(self.ram_bar)
        self.statusBar().setSizeGripEnabled(False)
        self._update_theme_button()

    def _build_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        tray = QSystemTrayIcon(self.windowIcon(), self)
        menu = self._build_tray_menu()
        tray.setContextMenu(menu)
        self._tray_menu = menu
        tray.activated.connect(self._on_tray_activated)
        tray.setToolTip(APP_NAME)
        tray.show()
        self._tray = tray

    def ensure_tray(self) -> bool:
        """Make the tray icon if there is none yet and the notification area is there now (at sign-in it
        can appear after the launcher). True when the launcher has a tray icon."""
        if self._tray is None and QSystemTrayIcon.isSystemTrayAvailable():
            self._build_tray()
            if self._tray is not None:
                self.notifier = Notifier(self._tray, lambda: self.store.settings, self)
                self._flush_pending_tray()
        return self._tray is not None

    def _tray_notice(self, text: str) -> None:
        """One tray message from the window itself. Before the tray icon exists (at sign-in the notification
        area can be late) it waits and is shown once ``ensure_tray`` has made the icon."""
        if self._tray is not None:
            self._tray.showMessage(APP_NAME, text, QSystemTrayIcon.MessageIcon.Warning, 8000)
        elif text not in self._pending_tray:
            self._pending_tray.append(text)

    def _flush_pending_tray(self) -> None:
        pending, self._pending_tray = self._pending_tray, []
        for text in pending:
            self._tray_notice(text)

    def _load_error_at_start(self) -> None:
        """The config file could not be read (and was moved aside). A quiet start (tray, sign-in) shows no
        box nobody is there to answer: a tray message now, the box the first time the window opens."""
        if not self._load_error_pending:
            return
        if self.quiet_start:
            # Shown only when the user brings the window up (show_and_raise, or restoring it from
            # minimized), never by a show the launcher makes itself at start.
            self._load_error_deferred = True
            self._tray_notice("The configuration file could not be read; see the window for details.")
        else:
            self._show_load_error()

    def _reattach_detached(self) -> None:
        """Load the record file and take over the servers listed in it (see detached.py)."""
        records = self.detached_records
        records.load()
        if records.load_error:
            self.statusBar().showMessage(records.load_error, 30000)
            self._tray_notice(records.load_error)
        if not records.servers:
            return
        for profile_id in records.servers:
            self._ensure_log(profile_id)

        def catalog_for(snapshot: Profile) -> Catalog:
            return self.catalog_for(snapshot)   # the settings it runs with, not later edits

        self.manager.reattach(catalog_for, self.store.settings.stop_timeout)

    def _on_reattach_gone(self, names: list) -> None:
        if not names:
            return
        quoted = [f"'{n}'" for n in names]
        if len(quoted) == 1:
            text = f"{quoted[0]} was not running any more when the launcher started."
        else:
            text = f"{', '.join(quoted[:-1])} and {quoted[-1]} were not running any more when the launcher started."
        self._tray_notice(text)

    def _on_detached_gone(self, profile_id: str) -> None:
        self.phone.crashed(profile_id, self._profile_name(profile_id), None)
        if self.notifier is not None:
            self.notifier.detached_gone(self._profile_name(profile_id))

    def _detached_inst(self, profile_id: str):
        inst = self.manager.instance(profile_id)
        return inst if inst is not None and getattr(inst, "detached", False) and inst.active else None

    def _is_checking(self, profile_id: str) -> bool:
        """A re-attached server not yet known to be running: nothing is read from WSL for it until then."""
        inst = self.manager.instance(profile_id)
        return inst is not None and bool(getattr(inst, "checking", False))

    def _orphans(self) -> list:
        """Active instances whose configuration is not in the list any more (a re-attached server whose
        configuration was deleted while the launcher was closed)."""
        found = []
        for profile_id in self.manager.active_ids():
            inst = self.manager.instance(profile_id)
            if inst is not None and inst.profile is not None and self.store.find(profile_id) is None:
                found.append(inst)
        return found

    def _tell_orphan(self, inst) -> None:
        """Once per server: it runs from a configuration that no longer exists, so it has no line in the list."""
        if inst.profile_id in self._orphans_told:
            return
        self._orphans_told.add(inst.profile_id)
        text = (f"'{inst.profile.name}' keeps running (port {inst.profile.port}), but its configuration was "
                "deleted, so it is not in the list. Stop all (or rcl --stop-all, or rcl --stop with its name) "
                "stops it.")
        self._log_launcher(inst.profile_id, text)
        self.statusBar().showMessage(text, 30000)
        self._tray_notice(text)

    def _show_load_error(self) -> None:
        if self._load_error_pending:
            self._load_error_pending = False
            QMessageBox.warning(self, APP_NAME, self.store.load_error)

    # ---- the start at sign-in (--autostart) ----------------------------------------------------
    def begin_autostart(self) -> None:
        """Called once by app.py for a start with --autostart. Without ``autostart_checked`` or with no
        checked configuration nothing else happens (the launcher is only in the tray). Otherwise it waits
        for WSL off the GUI thread (right after sign-in it often is not up yet) and then starts the checked
        configurations through ``start_unattended``."""
        if not self.autostart_requested or not self.store.settings.autostart_checked:
            return
        if self._autostart_waiter is not None or not any(p.checked for p in self.store.profiles):
            return
        checked = [p for p in self.store.profiles if p.checked]
        # The configurations WSL is waited for are the ones started: ticks changed meanwhile do not count.
        self._autostart_ids = [p.id for p in checked]
        # Only the distros of checked WSL configurations; configurations that run on Windows need no wait.
        distros = list(dict.fromkeys(p.distro.strip() for p in checked if not p.is_windows))
        if not distros:
            QTimer.singleShot(0, self, lambda: self._on_autostart_wsl(True))
            return
        self.statusBar().showMessage("Waiting for WSL, then the checked configurations start...", 0)
        waiter = _WslWaiter(self, distros)
        waiter.answered.connect(self._on_autostart_wsl)
        self._autostart_waiter = waiter
        waiter.start()

    def _on_autostart_wsl(self, answered: bool) -> None:
        self._autostart_waiter = None
        self.statusBar().clearMessage()
        if not self.control_available():
            return   # the launcher is closing; nothing is started
        # Only the configurations remembered by begin_autostart (whose distros were waited for), still
        # ticked and not already running. Called without begin_autostart (no wait), they are the ticked
        # ones now.
        ids = self._autostart_ids
        self._autostart_ids = None
        if ids is None:
            ids = [p.id for p in self.store.profiles if p.checked]
        # A server the last launcher left running may still be looked for: whether it has to be started is
        # known when that check is done (_on_state_changed).
        self._autostart_held = {p.id for p in self.store.profiles
                                if p.id in ids and p.checked and self._is_checking(p.id)
                                and (answered or p.is_windows)}
        checked = [p for p in self.store.profiles
                   if p.id in ids and p.checked and not self.manager.is_busy(p.id)]
        if not answered:
            # WSL is not up: the configurations that run on Windows do not need it and still start.
            checked = [p for p in checked if p.is_windows]
            message = ("WSL did not answer, so the WSL configurations were not started at sign-in." if checked
                       else "WSL did not answer, so nothing was started at sign-in.")
            self.statusBar().showMessage(message, 30000)
            self._tray_notice(message)
            if not checked:
                return
        if checked:
            self._autostart(checked)

    def _autostart_after_check(self, profile_id: str) -> None:
        """The check of a ticked configuration that was held back is done: start it when its server is gone,
        unless the user stopped or unticked it meanwhile."""
        profile, inst = self.store.find(profile_id), self.manager.instance(profile_id)
        if (self.control_available() and profile is not None and profile.checked
                and not self.manager.is_busy(profile_id) and not (inst is not None and inst.stop_requested)):
            self._autostart([profile])

    def _autostart(self, checked: list[Profile]) -> None:
        result = self.start_unattended(checked, control.SOURCE_AUTOSTART)
        if result.unavailable:
            if result.message:   # a start question is open in the window; closing says nothing
                self._tray_notice(f"Nothing was started at sign-in: {result.message}")
            return
        names = []
        for profile in checked:
            reasons = result.refused.get(profile.id)
            if reasons:
                names.append(profile.name)
                self._on_output(profile.id, f"\n{LOG_PREFIX}Not started at sign-in: {' '.join(reasons)}\n")
        # A batch starts one after the other and each queued one is checked again right before it starts
        # (it can still be refused then): the tray message waits until none is waiting any more.
        self._autostart_waiting |= {pid for pid in result.started if self.manager.state(pid) == State.QUEUED}
        self._autostart_refused += names
        self._autostart_notice_if_done()
        if result.started:
            self.statusBar().showMessage(f"Started at sign-in: {len(result.started)}.", 10000)

    def _autostart_notice_if_done(self) -> None:
        """The one tray message about configurations the start at sign-in did not start. Always shown
        (the user asked for these starts), and kept until the tray icon exists."""
        if self._autostart_waiting or not self._autostart_refused:
            return
        names, self._autostart_refused = self._autostart_refused, []
        self._tray_notice(autostart_refused_text(names))

    def _on_queued_start_refused(self, profile_id: str, _reason: str) -> None:
        """A queued start nobody is watching was refused right before it would have started (the manager
        has written "Not started: <reasons>" in its log)."""
        if profile_id in self._autostart_waiting:
            self._autostart_waiting.discard(profile_id)
            profile = self.store.find(profile_id)
            self._autostart_refused.append(profile.name if profile is not None
                                           else self._profile_name(profile_id))
            self._autostart_notice_if_done()

    def start_hidden(self) -> bool:
        """Start in the tray (``--minimized``), without the "still running here" hint. False when there is
        no tray icon to start in; the window then stays as it is."""
        if not self.ensure_tray():
            return False
        self._tray_hint_shown = True
        self._hide_to_tray()
        return True

    def _build_tray_menu(self) -> QMenu:
        menu = QMenu()
        show = QAction("Show window", menu)
        show.triggered.connect(self.show_and_raise)
        start = QAction("Start checked", menu)
        start.triggered.connect(self._start_checked)
        stop = QAction("Stop all", menu)
        stop.triggered.connect(self._stop_all)
        to_tray = QAction("Close to tray", menu)
        to_tray.setCheckable(True)
        to_tray.setChecked(self.store.settings.close_to_tray)
        to_tray.toggled.connect(self._set_close_to_tray)
        self._close_to_tray_action = to_tray
        leave = QAction("Exit", menu)
        leave.triggered.connect(self._exit_from_tray)
        menu.addAction(show)
        menu.addSeparator()
        menu.addAction(start)
        menu.addAction(stop)
        menu.addSeparator()
        menu.addAction(to_tray)
        menu.addAction(leave)
        server_menu.add_to_tray(menu, self, to_tray)   # a submenu for each configuration
        return menu

    # ======================================================================
    # the configuration list
    # ======================================================================
    def _populate_list(self):
        self.list.blockSignals(True)
        self.list.clear()
        self._rows.clear()
        self._items.clear()
        for profile in self.store.profiles:
            self._add_list_row(profile)
        self.list.blockSignals(False)
        self._refresh_start_checked()
        self._chain_rows()

    def _chain_rows(self):
        """Tab goes from the list through its lines, top to bottom, then to Start checked."""
        rows = [self._rows[p.id] for p in self.store.profiles if p.id in self._rows]
        chain_tab_order(self.list, [w for r in rows for w in (r.check, r.button, r.pending.cancel)]
                        + [self.start_checked])

    def _add_list_row(self, profile: Profile, index: int | None = None):
        """One list line for a profile, at the end or at `index`. Call with list signals blocked."""
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, profile.id)
        row = ProfileRow(profile.id)
        row.check_toggled.connect(self._on_row_checked)
        row.action_clicked.connect(self._on_row_action)
        row.cancel_clicked.connect(self._cancel_waiting)
        if index is None:
            self.list.addItem(item)
        else:
            self.list.insertItem(index, item)
        self.list.setItemWidget(item, row)
        self._rows[profile.id] = row
        self._items[profile.id] = item
        self._refresh_row(profile)
        self._fit_row(item, row)

    @staticmethod
    def _fit_row(item: QListWidgetItem, row: ProfileRow) -> None:
        row.polish_children()   # the theme fonts decide the height
        hint = row.sizeHint()
        hint.setHeight(hint.height() + 4)   # the style sheet's 2 px margin above and below an item
        item.setSizeHint(hint)

    def _insert_list_row(self, profile: Profile):
        self.list.blockSignals(True)
        self._add_list_row(profile, self.store.profiles.index(profile))
        self.list.blockSignals(False)
        self._refresh_start_checked()
        self._chain_rows()

    def _drop_list_row(self, profile_id: str):
        item = self._items.pop(profile_id, None)
        self._rows.pop(profile_id, None)
        if item is not None:
            self.list.takeItem(self.list.row(item))

    def _display_state(self, profile: Profile) -> tuple[str, str, bool]:
        """(text, tone, is an outside server on the port) for a profile. The tone is a name
        (theme.TONE_*), not a colour: the colour comes from the active theme when it is drawn."""
        state = self.manager.state(profile.id)
        if state in (State.STOPPED, State.FAILED) and self._is_external(profile):
            return "Port in use (not started here)", theme.TONE_EXTERNAL, True
        if state == State.RUNNING and self._responding.get(profile.id, True) is False:
            # Yellow, not red: it may only be busy loading a large model.
            return "Not responding", theme.TONE_BUSY, False
        detached = self._detached_inst(profile.id)
        if detached is not None:
            if state == State.STARTING and detached.checking:
                return "Checking", theme.TONE_BUSY, False
            if state == State.RUNNING:
                return "Running (detached)", theme.TONE_OK, False
        return state.value, theme.STATE_TONES[state], False

    def _refresh_row(self, profile: Profile):
        row = self._rows.get(profile.id)
        if row is None:
            return
        text, tone, external = self._display_state(profile)
        state = self.manager.state(profile.id)
        status = self._statuses.get(profile.id)
        if state == State.RUNNING and status is not None and self._responding.get(profile.id, True):
            text = status.text()   # "2 running · 5 waiting · 14.2 GB" instead of the word Running
            if self._detached_inst(profile.id) is not None:
                text += " (detached)"
        sub = f"port {profile.port}  ·  {gpu_summary(profile)}"
        if profile.is_windows:
            sub += "  ·  Windows"   # where it runs; a line without it runs in WSL
        if external:
            sub = "In use  ·  " + sub
        elif state != State.STOPPED:
            sub = f"{text}  ·  " + sub
        if state in (State.STOPPED, State.FAILED):
            action = "Start"
        elif state == State.STOPPING:
            action = "Force"
        else:
            action = "Stop"
        waits = self.guard.pending(profile.id)
        short, line = self._pending_text(profile.id, waits, row.pending)
        if row.update_row(profile.name, sub, tone, profile.checked, action, short, line):
            self._fit_row(self._items[profile.id], row)
        row.button.setToolTip({"Start": "Start this configuration", "Stop": "Stop this server",
                               "Force": "It is still stopping. End it now."}[action])

    def _refresh_start_checked(self):
        count = sum(1 for p in self.store.profiles if p.checked)
        self.start_checked.setText(f"Start checked ({count})" if count else "Start checked")
        self.start_checked.setEnabled(count > 0)
        self.stop_all.setEnabled(self.manager.any_active())

    def _on_list_selection(self, current: QListWidgetItem | None, _previous):
        if current is None:
            return
        profile = self.store.find(current.data(Qt.ItemDataRole.UserRole))
        if profile is not None and profile is not self._current:
            self._select_profile(profile)

    def _select_profile(self, profile: Profile):
        self._current = profile
        item = self._items.get(profile.id)
        if item is not None and self.list.currentItem() is not item:
            self.list.blockSignals(True)
            self.list.setCurrentItem(item)
            self.list.blockSignals(False)
        self._catalog_timer.stop()   # a switch pending for the old profile must not touch this one
        # Catalog and options go in together, so the option rows are built at most once.
        self.editor.set_profile(profile, self.catalog_for(profile))
        self.editor.set_gpus(self.gpu_monitor.gpus())
        self.editor.options.set_busy(self._catalog_key(profile) in self._catalog_busy)
        self.store.settings.last_profile = profile.id
        log = self._logs.get(profile.id)
        self.log_stack.setCurrentWidget(log if log is not None else self._empty_log)
        self._refresh_header()
        self._refresh_preview()
        self._schedule_save()

    def _on_row_checked(self, profile_id: str, checked: bool):
        profile = self.store.find(profile_id)
        if profile is not None:
            profile.checked = checked
            self._refresh_start_checked()
            self._schedule_save()

    def _on_row_action(self, profile_id: str):
        profile = self.store.find(profile_id)
        if profile is None:
            return
        if self.manager.state(profile_id) in (State.STOPPED, State.FAILED):
            self._start_profiles([profile])
        else:
            self._on_row_stop(profile_id)

    def _on_row_stop(self, profile_id: str) -> None:
        """Stop, or Force stop for one that is still stopping: the row's button and its menus."""
        if self.manager.state(profile_id) == State.STOPPING:
            self._force_stop(profile_id)
        else:
            self.guard.stop(profile_id)   # asks when it is rendering

    def _new_profile(self):
        base = self._current
        profile = Profile(name=self.store.unique_name("New configuration"), port=self.store.free_port())
        if base is not None:
            profile.backend = base.backend   # with its folder and Python: a Windows install stays one
            profile.distro, profile.user = base.distro, base.user
            profile.comfy_dir, profile.python = base.comfy_dir, base.python
            profile.env = [list(pair) for pair in base.env]
            profile.pre_commands = base.pre_commands
        self.store.add(profile, after=base)
        self._insert_list_row(profile)
        self._select_profile(profile)
        self.tabs.setCurrentIndex(0)
        self.editor.name.setFocus()
        self.editor.name.selectAll()
        self._sync_watched_ports()
        self._sync_ram_source()

    def _duplicate_profile(self):
        base = self._current
        if base is None:
            return
        profile = base.clone(self.store.unique_name(f"{base.name} copy"))
        profile.port = self.store.free_port(base.port)
        profile.checked = False
        self.store.add(profile, after=base)
        self._insert_list_row(profile)
        self._select_profile(profile)
        self._sync_watched_ports()
        self._sync_ram_source()

    def _delete_profile(self):
        profile = self._current
        if profile is None:
            return
        if self.manager.is_busy(profile.id):
            QMessageBox.information(self, APP_NAME,
                                    plain(f"'{profile.name}' is running. Stop it before deleting it."))
            return
        if not self._confirm("Delete configuration",
                             f"Delete the configuration '{profile.name}'?\n\n"
                             "This only removes it from the launcher. "
                             + ("Nothing in its ComfyUI folder is touched." if profile.is_windows
                                else "Nothing inside WSL is touched.")
                             + (" Its saved jobs are kept." if self.rescue.saved_for(profile.id) else ""),
                             "Delete", danger=True):
            return
        if self.manager.is_busy(profile.id) or self.store.find(profile.id) is not profile:
            # Started (by rcl or the control service) or changed while the question was open.
            QMessageBox.information(self, APP_NAME,
                                    plain(f"'{profile.name}' is running. Stop it before deleting it."))
            return
        index = self.store.profiles.index(profile)
        self.guard.forget(profile.id)
        self.store.remove(profile)
        self.manager.forget(profile.id)
        self.reports.forget(profile.id)
        log = self._logs.pop(profile.id, None)
        if log is not None:
            self.log_stack.removeWidget(log)
            log.deleteLater()
        # Only this line goes (dropping the current item must not select another one yet).
        self.list.blockSignals(True)
        self._drop_list_row(profile.id)
        self.list.blockSignals(False)
        if not self.store.profiles:
            self.store.add(Profile())
            self._insert_list_row(self.store.profiles[0])
        self._refresh_start_checked()
        self._select_profile(self.store.profiles[min(index, len(self.store.profiles) - 1)])
        self._sync_watched_ports()
        self._sync_ram_source()

    def _move_profile(self, delta: int):
        profile = self._current
        if profile is None:
            return
        profiles = self.store.profiles
        index = profiles.index(profile)
        target = index + delta
        if not 0 <= target < len(profiles):
            return
        other = profiles[target]
        profiles[index], profiles[target] = other, profiles[index]
        # Only the two lines that swap places are rebuilt, not the whole list.
        self.list.blockSignals(True)
        self._drop_list_row(profile.id)
        self._drop_list_row(other.id)
        for position in sorted((index, target)):
            self._add_list_row(profiles[position], position)
        self.list.setCurrentItem(self._items[profile.id])   # the editor already shows this profile
        self.list.blockSignals(False)
        self._refresh_start_checked()
        self._chain_rows()
        self._schedule_save()

    # ======================================================================
    # the selected configuration
    # ======================================================================
    def _on_profile_edited(self):
        profile = self._current
        if profile is None:
            return
        self.editor.gpus.refresh_names()
        self._refresh_row(profile)
        self._refresh_header()
        self._refresh_preview()
        self._sync_watched_ports()
        self._sync_ram_source()
        # The folder, Python, distro or user may have changed while the options of the old one were being read.
        self.editor.options.set_busy(self._catalog_key(profile) in self._catalog_busy)
        if self.editor.options.catalog() is not self.catalog_for(profile):
            self._catalog_timer.start()   # restarted by each keystroke
        else:
            self._catalog_timer.stop()
        self._schedule_save()

    def _apply_catalog_switch(self):
        profile = self._current
        if profile is None:
            return
        self.editor.set_catalog(self.catalog_for(profile))
        self.editor.options.set_busy(self._catalog_key(profile) in self._catalog_busy)

    def _refresh_header(self):
        profile = self._current
        if profile is None:
            return
        self.title.setText(profile.name or "(no name)")
        self.title.setToolTip(plain(profile.name))
        text, tone, external = self._display_state(profile)
        self.pill.set_status(text, tone)
        state = self.manager.state(profile.id)
        idle = state in (State.STOPPED, State.FAILED)
        self.start_button.setEnabled(idle and not external)
        self.stop_button.setEnabled(not idle)
        self.stop_button.setText("Force stop" if state == State.STOPPING else "Stop")
        waits = self.guard.pending(profile.id)
        self.stop_menu_button.setVisible(state == State.RUNNING)
        self.stop_menu_button.setEnabled(state == State.RUNNING and (waits is None or waits.kind != STOP_LATER))
        self.pending_line.set_pending(self._pending_text(profile.id, waits, self.pending_line)[1])
        self.restart_button.setEnabled(state in (State.STARTING, State.RUNNING))
        self.open_button.setEnabled(state == State.RUNNING or external)
        self.open_logs_button.setEnabled(bool(profile.log_to_file))
        # One primary button in the view: Start while the configuration can be started, Open in
        # browser once it is running (or its port is served by another program).
        open_primary = self.open_button.isEnabled() and not self.start_button.isEnabled()
        if bool(self.open_button.property("primary")) != open_primary \
                or bool(self.start_button.property("primary")) == open_primary:
            theme.set_role(self.open_button, primary=open_primary)
            theme.set_role(self.start_button, primary=not open_primary)

        inst = self.manager.instance(profile.id)
        notice = ""
        if inst is not None and inst.active and state != State.STOPPING:
            # Compared with the option list the instance was started with, so a
            # list that was re-read meanwhile does not look like an edit.
            if launch_signature(profile, inst.catalog or self.catalog_for(profile)) != inst.signature:
                notice = "Settings changed since it started. Restart to apply them."
        self.notice.setText(notice)
        self.notice.setVisible(bool(notice))
        self._refresh_server_line()
        url = inst.url if inst is not None and inst.active else instance_url(profile)
        self.url_label.setText(page_url(url, profile.open_rulzflow))
        self.reports.show_for(profile.id)
        self.rescue.show()

    def _pending_text(self, profile_id: str, waits, line: PendingLine) -> tuple[str, str]:
        """(short, long) text of what is going on or waits for this server, with the matching tip on Cancel."""
        moving, tip, can_cancel = self.rescue.line_for(profile_id)
        switching = self.switch.line_for(profile_id)
        if moving:
            line.set_cancel_tip(tip, can_cancel)
            return moving, moving
        line.set_cancel_tip(CANCEL_TIP if switching else "")
        return (waits.short_text(), waits.text()) if waits else (switching, switching)

    def _on_report_changed(self, profile_id: str):
        if self._current is not None and self._current.id == profile_id:
            self.reports.show_for(profile_id)

    def _folder_context(self):
        """What "Open folder" looks in: a running server's own settings, else what the form says."""
        profile = self._current
        if profile is None:
            return None
        inst = self.manager.instance(profile.id)
        running = inst is not None and inst.active and inst.profile is not None
        used = inst.profile if running else profile.snapshot()
        catalog = (inst.catalog if running else None) or self.catalog_for(used)
        distro_of = getattr(inst, "wsl_distro", None) if running else None
        return profile.id, used, catalog, distro_of() if distro_of else used.distro

    def _refresh_server_line(self):
        """Under the title of a running server: its GPU memory, and what is left on each card.
        The two numbers are different things (this server's PyTorch, and the whole card)."""
        profile = self._current
        status = self._statuses.get(profile.id) if profile is not None else None
        lines: list[str] = []
        if (profile is not None and status is not None and self.manager.state(profile.id) == State.RUNNING
                and self._responding.get(profile.id, True)):
            gib = 1024 ** 3
            for device in status.devices:
                if device.vram_total <= 0:
                    continue   # the CPU device has no card memory
                lines.append(f"This server: {device.torch_vram_total / gib:.1f} GB on "
                             f"{_device_label(device.name)}  ·  card free: {device.vram_free / gib:.1f} GB")
        self.server_line.setText("\n".join(lines))
        self.server_line.setVisible(bool(lines))

    def _refresh_preview(self):
        profile = self._current
        if profile is None:
            return
        catalog = self.catalog_for(profile)
        gpus = self.gpu_monitor.gpus()
        python = None
        if profile.is_windows and not winlaunch.on_network_share(profile):   # no share lookups while typing
            found = self.editor.python_choice(profile) or winlaunch.python_for(profile)
            python = found.path or None
        command = preview_command(profile, catalog, self.gpu_monitor.index_by_uuid(), python=python)
        self.editor.set_preview(command, validate(profile, catalog, gpus))

    def _start_current(self):
        if self._current is not None:
            self._start_profiles([self._current])

    def _stop_current(self):
        profile = self._current
        if profile is None:
            return
        if self.manager.state(profile.id) == State.STOPPING:
            self._force_stop(profile.id)
        else:
            self.guard.stop(profile.id)   # asks when it is rendering

    def _force_stop(self, profile_id: str) -> None:
        self.cancel_deferred(profile_id, "Force stop was pressed, so nothing waits for the queue any more.")
        self.manager.force_stop(profile_id)

    def _show_stop_menu(self) -> None:
        self.stop_menu.popup(self.stop_button.mapToGlobal(self.stop_button.rect().bottomLeft()))

    def _stop_current_when_done(self) -> None:
        if self._current is not None:
            self.guard.stop_when_done(self._current.id)

    def _cancel_pending_current(self) -> None:
        if self._current is not None:
            self._cancel_waiting(self._current.id)

    def _cancel_waiting(self, profile_id: str) -> None:
        """Cancel on a row or in the header: the switch to it, or what waits for its queue."""
        if self.rescue.line_for(profile_id)[0]:
            self.rescue.cancel_by_user(profile_id)
        elif self.switch.line_for(profile_id):
            self.switch.cancel_by_user()
        else:
            self.guard.cancel_by_user(profile_id)

    def cancel_deferred(self, profile_id: str | None = None, reason: str = "") -> None:
        """The one way to drop a stop or restart that waits for a queue: of one server, or of all (None)."""
        self.guard.cancel_deferred(profile_id, reason)

    def _restart_current(self):
        if self._current is not None:
            self._restart_profile(self._current)

    def _restart_profile(self, profile: Profile) -> None:
        if not self._quitting:
            self.guard.restart(profile)   # asks when it is rendering

    def _restart_check(self, profile: Profile, catalog: Catalog, gpus: list | None = None,
                       look_at_port: bool = False):
        """(errors, warnings, (profiles to start, why each card)) for ``_settle_start``: the same checks as for
        a start, made before the running instance is stopped. No RAM check: the old server still holds its
        memory. ``gpus`` replaces the monitor's readings. ``look_at_port``: the settings are from a while ago and
        the watcher may not watch their port any more, so a changed port is looked at now (at most 0.3 s)."""
        if gpus is None:
            gpus = self.gpu_monitor.gpus()
        others = [p for p in self.manager.active_profiles() if p.id != profile.id]
        # "Least used GPU" is picked again for the new run, with this server's own card free again.
        resolved, reasons, least_errors = self._resolve_least_gpu([profile], others, gpus)
        issues = validate(profile, catalog, gpus) + validate_together(resolved, others)
        problems = least_errors + [i.message for i in issues if i.level == "error"]
        inst = self.manager.instance(profile.id)
        old_port = inst.profile.port if inst is not None and inst.profile is not None else None
        if profile.port != old_port and all(p.port != profile.port for p in others) \
                and (self.watcher.is_open(profile.port) or (look_at_port and probe_port(profile.port))):
            problems.append(f"Port {profile.port} is already in use by a program that was not started "
                            "from this launcher.")
        notes = [(i.message, i.message) for i in issues if i.level == "warning"]
        return problems, notes, (resolved, reasons)

    def _settle_restart(self, profile: Profile, catalog: Catalog, accepted: set[str], drives: list):
        """``drives``: the drive check's findings, read once when Restart was clicked."""
        def check():
            errors, warnings, payload = self._restart_check(profile, catalog)
            refusals = [f.text for f in drives if f.refusal]
            notes = [(f"drive-check:{f.key}", f.text) for f in drives if not f.refusal]
            return errors + refusals, warnings + notes, payload

        return self._settle_start(check, "Cannot restart", "Restart anyway?", "Restart anyway", accepted)

    # -- the drive and folder check (ui/drive_check.py, startcheck.py) --------------------------
    def _begin_drive_check(self, items: list, limit: float) -> DriveReading:
        """Start reading for (profile, catalog) pairs, in the background."""
        return DriveReading(items, limit, self.store.settings.low_space_gb)

    def _prepare_unattended(self, profile: Profile, catalog: Catalog, then) -> None:
        """Before a queued start or a crash restart: read without blocking, then let the check run."""
        if not self.control_available():
            then()   # the check refuses
            return
        reading = self._begin_drive_check([(profile, catalog)], drive_check.UNATTENDED_LIMIT)

        def ready():
            self._drive_found[profile.id] = (profile, reading.findings().get(profile.id))
            then()

        reading.when_done(self, ready)

    def _restart_now(self, resolved: Profile, catalog: Catalog, reasons: dict[str, str]) -> None:
        self._save_now()
        if resolved.id in reasons:
            self._pending_reasons[resolved.id] = reasons[resolved.id]
        self.manager.restart(resolved, catalog, self.store.settings.stop_timeout)

    def _open_current(self):
        if self._current is not None:
            self._open_profile(self._current)

    def _open_profile(self, profile: Profile) -> None:
        inst = self.manager.instance(profile.id)
        url = inst.url if inst is not None and inst.active else instance_url(profile)
        self._open_page(profile.id, profile, inst if inst is not None and inst.active else None, url)

    def _open_page(self, profile_id, profile, inst, url):
        saved = self.store.find(profile_id)
        current = saved or profile

        def valid():
            return (not self._quitting and not self._closing_for_real
                    and self.store.find(profile_id) is saved
                    and (inst is None or (self.manager.instance(profile_id) is inst and inst.active)))

        self._page_opener.open(profile_id, current.name, url, current.open_rulzflow, valid,
                               lambda: current.open_rulzflow)

    # ======================================================================
    # starting and stopping
    # ======================================================================
    def _is_external(self, profile: Profile) -> bool:
        """True when something we did not start is listening on the profile's port."""
        if not self.watcher.is_open(profile.port):
            return False
        return all(p.port != profile.port for p in self.manager.active_profiles())

    def _start_problems(self, profiles: list[Profile], gpus: list | None = None,
                        others: list[Profile] | None = None) -> tuple[list[str], list[str]]:
        """The errors and the warnings that stand in the way of starting these profiles. One place
        for a start the user asks for and for an unattended restart, so the two never drift.

        ``gpus`` replaces the monitor's readings and ``others`` the active servers, for a start from
        outside the window (a fresh reading, and the configurations accepted before it in a batch)."""
        errors: list[str] = []
        warnings: list[str] = []
        if gpus is None:
            gpus = self.gpu_monitor.gpus()
        for profile in profiles:
            for issue in validate(profile, self.catalog_for(profile), gpus):
                (errors if issue.level == "error" else warnings).append(f"{profile.name}: {issue.message}")
            if self._is_external(profile):
                errors.append(self._external_port_text(profile))
        for issue in validate_together(profiles, self.manager.active_profiles() if others is None else others):
            (errors if issue.level == "error" else warnings).append(issue.message)
        return errors, warnings

    @staticmethod
    def _external_port_text(profile: Profile) -> str:
        return (f"{profile.name}: port {profile.port} is already in use by a program that was not started "
                "from this launcher, probably another ComfyUI. Stop that one first, or pick another port.")

    def _resolve_least_gpu(self, profiles: list[Profile], others: list[Profile], gpus: list | None = None
                           ) -> tuple[list[Profile], dict[str, str], list[str]]:
        """Turn each "least used GPU" profile into one with a real card, from the live readings.

        ``others`` are the servers already active. Cards picked earlier in this same list count as
        taken too, so a batch spreads over the cards. Returns the profiles to start (same order and
        ids; a profile whose card could not be picked is left out), why each card was picked, and the
        errors for the ones left out. ``gpus`` replaces the monitor's readings (see _start_problems)."""
        if gpus is None:
            gpus = self.gpu_monitor.gpus()
        resolved: list[Profile] = []
        reasons: dict[str, str] = {}
        errors: list[str] = []
        # Cards the batch's fixed-GPU configurations will use count as taken from the start, wherever
        # they are in the list; least-used ones picked earlier in the list are added as they go.
        fixed = [p for p in profiles if p.gpu_mode != GPU_LEAST]
        picked: list[Profile] = []
        for profile in profiles:
            if profile.gpu_mode != GPU_LEAST:
                resolved.append(profile)
                continue
            snapshot, reason = resolve_least_gpu(profile, gpus, taken_gpu_uuids(others + fixed + picked, gpus))
            if snapshot is None:
                errors.append(f"{profile.name}: {reason}")
                continue
            resolved.append(snapshot)
            picked.append(snapshot)
            reasons[profile.id] = reason
        return resolved, reasons, errors

    def _ram_reading(self, profile: Profile, budget: _Budget | None = None):
        """The monitor's reading when it is from the current run and at most 15 seconds old, else one
        blocking reading (right before a start, where waking WSL is fine), waited for at most
        RAM_READ_DEADLINE (and what is left of ``budget``). None when it cannot be read in time.
        For a configuration that runs on Windows: Windows' memory (a reading never blocks, and no wsl.exe)."""
        monitor = self.win_ram_monitor if profile.is_windows else self.ram_monitor
        info, age = monitor.last, monitor.last_age
        if monitor.running and info is not None and age is not None and age <= 15.0:
            return info
        if profile.is_windows:
            return winmem.read_once()   # looked up when it runs, so tests can replace it
        deadline = RAM_READ_DEADLINE if budget is None else min(RAM_READ_DEADLINE, budget.left())
        distro, user = profile.distro, profile.user
        # wslmem.read_once is looked up when it runs, so tests can replace it.
        _done, info = self._readings.read(
            f"ram:{distro}:{user}",
            lambda: wslmem.read_once(distro, user, timeout_seconds=RAM_READ_SECONDS), deadline)
        return info

    def _ram_warning(self, profile: Profile, budget: _Budget | None = None) -> str | None:
        """A warning text when WSL has little RAM left, else None (also when it cannot be read)."""
        limit = self.store.settings.ram_warn_percent
        info = self._ram_reading(profile, budget)
        if info is None or not is_low(info, limit):
            return None
        if profile.is_windows:
            return (f"Windows has only {info.available_gb:.1f} of {info.total_gb:.1f} GB RAM available "
                    f"(below the {limit}% set in Preferences). Starting another server may make Windows run "
                    "out of memory.")
        return (f"WSL has only {info.available_gb:.1f} of {info.total_gb:.1f} GB RAM available "
                f"(below the {limit}% set in Preferences). Starting another server may stop WSL "
                "and every server in it.")

    @staticmethod
    def _ram_key(profile: Profile) -> tuple:
        return ("windows",) if profile.is_windows else (profile.distro, profile.user)

    def _unattended_problems(self, profile: Profile, others: list[Profile] | None = None,
                             gpus: list | None = None, memory: dict | None = None,
                             budget: _Budget | None = None) -> list[str]:
        """Everything that stops a start nobody is watching: each error and each warning a manual start
        would show or ask about, low WSL RAM, and a port another program has opened. The one rule for a
        crash restart, a queued start nobody is watching, and a start by rcl, the control service or
        sign-in (``_unattended_refusal`` and ``start_unattended`` both come here). ``memory`` keeps the RAM
        answer per distro and user, so a batch reads it once; ``budget`` caps the time all its RAM
        readings may take together."""
        errors, warnings = self._start_problems([profile], gpus, others)
        problems = errors + warnings
        key = self._ram_key(profile)
        if memory is not None and key in memory:
            warning = memory[key]
        else:
            warning = self._ram_warning(profile, budget)
            if memory is not None:
                memory[key] = warning
        if warning:
            problems.append(warning)
        # The port watcher may not have looked at this port yet (right after start-up) or only long ago
        # (in the tray): a port it does not know to be open is looked at now, unless our own server uses
        # it. Its own answer is not permission.
        port = profile.port
        if (not self.watcher.is_open(port) and all(p.port != port for p in self.manager.active_profiles())
                and probe_port(port)):
            problems.append(self._external_port_text(profile))
        return problems

    def _unattended_refusal(self, profile: Profile) -> str | None:
        """The check right before an automatic restart and before a queued start nobody is watching (the
        manager calls it). Nobody is watching, so no dialog: anything a manual start would ask about (an
        error or a warning) is a reason not to start. The same readings and checks as
        ``start_unattended``."""
        if self._quitting or self._closing_for_real or self._session_ending:
            return "the launcher is closing."
        queued, found = self._drive_found.pop(profile.id, (None, None))
        if queued is not profile:
            found = None   # an answer for an earlier start that was cancelled
        gpus = self._unattended_gpus([profile])
        problems = self._unattended_problems(profile, None, gpus, None, _Budget(RAM_BUDGET_SECONDS))
        problems += drive_check.refusals(profile, found or [])
        if not problems and found is not None:
            self._pending_checks[profile.id] = drive_check.warnings(found)
        return " ".join(problems) if problems else None

    # ---- starts and stops from outside the window (rcl, the control service, sign-in) ----------
    def control_available(self) -> bool:
        """False while the launcher is closing: commands are refused then."""
        return not (self._quitting or self._closing_for_real or self._session_ending)

    def control_profiles(self) -> list[Profile]:
        return list(self.store.profiles)

    def control_orphans(self) -> list[Profile]:
        """Running servers whose configuration was deleted, under their instance's id: they can be stopped."""
        return [replace(inst.profile, id=inst.profile_id) for inst in self._orphans()]

    def _unattended_gpus(self, profiles: list[Profile]) -> list:
        """GPU readings for a start nobody is watching. In the tray the monitor is stopped and its readings
        are old, and right after start-up it has none yet: then one fresh reading is taken. A reading that
        fails counts as no readings at all, never as permission to use old ones.

        Readings only matter for "least used GPU" (the pick, and its allowed cards); without such a
        profile none is taken. A reading that does not finish within GPU_READ_DEADLINE (nvidia-smi or the
        driver hangs) is given up: the monitor's last readings are used then, and each profile's log says
        so."""
        gpus = self.gpu_monitor.gpus()
        if not any(p.gpu_mode == GPU_LEAST for p in profiles):
            return gpus
        if self._in_tray or not gpus:
            # read_gpus_once is looked up when it runs, so tests can replace it.
            done, fresh = self._readings.read("gpus", lambda: read_gpus_once(timeout_seconds=GPU_READ_SECONDS),
                                              GPU_READ_DEADLINE)
            if done:
                return fresh if fresh is not None else []
            for profile in profiles:
                self._log_launcher(profile.id, f"The GPU reading did not answer within {GPU_READ_DEADLINE:.0f} "
                                               "s; the GPU monitor's last readings are used.")
        return gpus

    def start_unattended(self, profiles: list[Profile], source: str) -> StartResult:
        """The one way to start configurations when nobody is watching (rcl, the control service, the
        start at sign-in). Never shows a dialog: any error or warning refuses that configuration, with
        its reasons. Configurations are checked one after the other, each against the servers already
        active and the ones accepted before it, so a clash refuses the later one."""
        result = StartResult()
        if not self.control_available():
            result.unavailable = True
            return result
        if self._start_questions:
            # A "Start anyway?" question is open: this command runs inside its event loop, and the start
            # the user is deciding about was checked without this one. Refused; stop and status still work.
            result.unavailable = True
            result.message = WAITING_FOR_ANSWER
            return result
        candidates: list[Profile] = []
        for profile in profiles:
            if self.store.find(profile.id) is not profile:
                result.refused[profile.id] = ["This configuration does not exist any more."]
            elif (self.manager.state(profile.id) == State.STOPPING
                  and not self.manager.restart_pending(profile.id)):
                # It is going away: "already running" would be a lie and nothing would start.
                if profile.id not in result.stopping:
                    result.stopping.append(profile.id)
                    result.refused[profile.id] = [control.stopping_text(profile.name)]
            elif self.manager.is_busy(profile.id):
                if profile.id not in result.already:
                    result.already.append(profile.id)
            elif all(c.id != profile.id for c in candidates):
                candidates.append(profile)
        if not candidates:
            return result

        # The time this may block the window is bounded: see GPU_READ_DEADLINE and RAM_BUDGET_SECONDS.
        # The drive check runs beside the GPU and RAM readings, so a slow one does not add to them.
        reading = self._begin_drive_check([(p, self.catalog_for(p)) for p in candidates],
                                          drive_check.UNATTENDED_LIMIT)
        gpus = self._unattended_gpus(candidates)
        active = self.manager.active_profiles()
        accepted: list[Profile] = []         # resolved snapshots, in order
        reasons: dict[str, str] = {}
        memory: dict = {}
        budget = _Budget(RAM_BUDGET_SECONDS)
        for profile in candidates:
            key = self._ram_key(profile)
            if key not in memory:
                memory[key] = self._ram_warning(profile, budget)
        drives = reading.findings()
        for index, profile in enumerate(candidates):
            found = drives.get(profile.id, [])
            refused = drive_check.refusals(profile, found)
            # Cards of fixed-GPU configurations later in the batch count as taken for a least-used pick.
            later_fixed = [p for p in candidates[index + 1:] if p.gpu_mode != GPU_LEAST]
            resolved, why, least_errors = self._resolve_least_gpu([profile], active + accepted + later_fixed,
                                                                  gpus)
            if least_errors:
                result.refused[profile.id] = least_errors + refused
                continue
            snapshot = resolved[0]
            problems = self._unattended_problems(snapshot, active + accepted, gpus, memory, budget) + refused
            if problems:
                result.refused[profile.id] = problems
                continue
            accepted.append(snapshot)
            self._pending_checks[profile.id] = drive_check.warnings(found)
            if profile.id in why:
                reasons[profile.id] = why[profile.id]
        if not accepted:
            return result

        self._save_now()
        settings = self.store.settings
        line = SOURCE_LINES.get(source, f"Started by {source}.")
        items = []
        for snapshot in accepted:
            profile = self.store.find(snapshot.id)
            self._ensure_log(snapshot.id)
            items.append((snapshot, self.catalog_for(profile)))
            if self._catalog_key(profile) not in self._catalog_tried:
                self._request_catalog(profile, False)
            # Written in the log when the start really happens (a batch starts one after the other).
            self._pending_sources[snapshot.id] = line
            if snapshot.id in reasons:
                self._pending_reasons[snapshot.id] = reasons[snapshot.id]
            result.started.append(snapshot.id)
        if len(items) == 1:
            snapshot, catalog = items[0]
            self.manager.start(snapshot, catalog, settings.stop_timeout)
        else:
            # Each one that waits in the queue is checked again right before it starts (unattended=True);
            # the reply still says "starting" for it, and rcl --wait sees how it ends.
            self.manager.start_many(items, settings.stagger_seconds, settings.stop_timeout, unattended=True)
        return result

    def stop_by_command(self, profile_id: str) -> str:
        """A clean stop from outside the window. Works for a running or starting server, a queued start,
        a crash restart waiting in the queue and a restart waiting for the old process (manager.stop
        cancels all three). Returns "stopping", "cancelled" (it had not started) or "not running"."""
        if not self.manager.is_busy(profile_id):
            if self.switch.target_id == profile_id:
                self.switch.cancel("A stop was asked for from outside the window.")
                return "cancelled"   # it was going to be started
            return "not running"
        self.cancel_deferred(profile_id, "A stop was asked for from outside the window, so nothing waits for "
                                         "the queue any more.")
        self.manager.stop(profile_id)
        state = self.manager.state(profile_id)
        if state in (State.STOPPED, State.FAILED):
            return "cancelled"
        return "stopping" if state == State.STOPPING else state.value.lower()

    def stop_all_by_command(self) -> None:
        self.cancel_deferred(None, "A stop was asked for from outside the window, so nothing waits for the "
                                   "queue any more.")
        self.manager.stop_all()

    def control_status(self) -> list[dict]:
        """Each configuration for ``--status`` and ``GET /status``: name, id, state (a lowercase word),
        port and address (the ones a server was started with while it is active), the server's status
        text, whether it answers (null until known and when it is not running) and its tick."""
        entries = []
        for profile in self.store.profiles:
            inst = self.manager.instance(profile.id)
            active = inst is not None and inst.active and inst.profile is not None
            entries.append(self._status_entry(
                profile.id, profile.name, inst.profile.port if active else profile.port,
                inst.url if active and inst.url else instance_url(profile), bool(profile.checked)))
        for inst in self._orphans():
            # A re-attached server whose configuration was deleted: listed so it can be seen and stopped.
            entries.append(self._status_entry(
                inst.profile_id, inst.profile.name + control.ORPHAN_SUFFIX, inst.profile.port,
                inst.url or instance_url(inst.profile), False))
        return entries

    def _status_entry(self, profile_id: str, name: str, port: int, url: str, checked: bool) -> dict:
        state = self.manager.state(profile_id)
        running = state == State.RUNNING
        responding = self._responding.get(profile_id) if running else None
        status = self._statuses.get(profile_id) if running and responding is not False else None
        return {
            "name": name,
            "id": profile_id,
            "state": state.value.lower(),
            "port": port,
            "url": url,
            "status": status.text() if status is not None else None,
            "responding": responding,
            "checked": checked,
        }

    def _settle_start(self, check, cannot_title: str, ask_title: str, ok_text: str,
                      accepted: set[str] | None = None):
        """Run ``check`` and ask about its warnings until the answer still holds. Returns its payload, or
        None when the start must not happen.

        ``check()`` returns (errors, warnings, payload); each warning is (key, text), the key saying what
        kind of warning it is (the RAM warning's numbers change on every reading). While "Start anyway?" is
        open, commands from rcl or the control service still run (Qt's nested event loop): their starts
        are refused (``_start_questions``), but a crash restart or a queued start can still begin. So the
        checks run again after "yes": a new error shows "Cannot start" and nothing starts, a new warning is
        asked about again. ``accepted``: the keys already said yes to; new ones are added to it."""
        accepted = set() if accepted is None else accepted
        while True:
            if self._quitting:
                return None
            errors, warnings, payload = check()
            if payload is None or self._quitting:
                return None
            if ((errors or not all(key in accepted for key, _text in warnings))
                    and (self._in_tray or self.isMinimized())):
                self.show_and_raise()   # from the tray menu: a question nobody sees would block the window
            if errors:
                QMessageBox.warning(self, cannot_title, plain("\n\n".join(errors)))
                return None
            if all(key in accepted for key, _text in warnings):
                return payload
            self._start_questions += 1
            try:
                answer = self._confirm(ask_title, "\n\n".join(text for _key, text in warnings)
                                       + f"\n\n{ask_title}", ok_text)
            finally:
                self._start_questions -= 1
            if not answer:
                return None
            accepted.update(key for key, _text in warnings)

    def _start_profiles(self, profiles: list[Profile]):
        if self._quitting or all(self.manager.is_busy(p.id) for p in profiles):
            return
        self._save_now()
        # One reading for the whole batch, beside the RAM reading; the answers after a box use it too. Those that
        # run now are read as well: one may have ended by the time a question is answered, and is started then.
        reading = self._begin_drive_check([(p, self.catalog_for(p)) for p in profiles], drive_check.MANUAL_LIMIT)

        def check():
            # Again after each answer: something may have started meanwhile (see _settle_start).
            to_start = [p for p in profiles if not self.manager.is_busy(p.id)]
            if not to_start:
                return [], [], None
            # Before the checks, so they see the card that will really be used.
            resolved, reasons, errors = self._resolve_least_gpu(to_start, self.manager.active_profiles())
            problems, warnings = self._start_problems(resolved)
            errors = errors + problems
            keyed = [(text, text) for text in warnings]
            if not errors:
                # One reading for WSL (the first WSL configuration's distro) and one for Windows.
                for windows in (False, True):
                    first = next((p for p in to_start if p.is_windows == windows), None)
                    memory = self._ram_warning(first) if first is not None else None
                    if memory:
                        keyed.append(("windows-ram" if windows else "wsl-ram", memory))
                drives = reading.findings()
                for profile in to_start:
                    found = drives.get(profile.id, [])
                    errors = errors + drive_check.refusals(profile, found)
                    keyed += drive_check.questions(profile, found)
            return errors, keyed, (to_start, resolved, reasons)

        settled = self._settle_start(check, "Cannot start", "Start anyway?", "Start anyway")
        if settled is None:
            return
        to_start, resolved, reasons = settled

        settings = self.store.settings
        items = []
        by_id = {p.id: p for p in resolved}
        for profile in to_start:
            self._ensure_log(profile.id)
            items.append((by_id[profile.id], self.catalog_for(profile)))
            if self._catalog_key(profile) not in self._catalog_tried:
                self._request_catalog(profile, False)
            if profile.id in reasons:
                self._pending_reasons[profile.id] = reasons[profile.id]   # logged when it starts
        if len(items) == 1:
            profile, catalog = items[0]
            self.manager.start(profile, catalog, settings.stop_timeout)
            if self._current is not None and profile.id == self._current.id:
                self.log_stack.setCurrentWidget(self._logs[profile.id])
                self.tabs.setCurrentIndex(1)
        else:
            self.manager.start_many(items, settings.stagger_seconds, settings.stop_timeout)
            if self._current is not None and self._current.id in self._logs:
                self.log_stack.setCurrentWidget(self._logs[self._current.id])

    def _start_checked(self):
        self._start_profiles([p for p in self.store.profiles if p.checked])

    def _stop_all(self):
        self.guard.stop_all()   # asks when a server is rendering

    def _ensure_log(self, profile_id: str) -> LogView:
        log = self._logs.get(profile_id)
        if log is None:
            log = LogView(self.store.settings.log_max_lines)
            log.set_wrap(self._wrap.isChecked())
            self._logs[profile_id] = log
            self.log_stack.addWidget(log)
            log.setAccessibleName("Server log")
            chain_tab_order(self.log_search.next_button, [log])
            if (self._current is not None and self._current.id == profile_id
                    and self.log_stack.currentWidget() is self._empty_log):
                self.log_stack.setCurrentWidget(log)   # e.g. a re-attached server selected at start
        return log

    def _watch_ready_line(self, profile_id: str, text: str):
        """When ComfyUI has restarted itself (ComfyUI-Manager does that), the jobs that waited are gone."""
        if (AGAIN in self._ready_lines.setdefault(profile_id, StartWatch()).feed(text)
                and profile_id in self._jobs):
            self._jobs[profile_id].restarted()

    def _on_output(self, profile_id: str, text: str):
        self._watch_ready_line(profile_id, text)
        log = self._ensure_log(profile_id)
        log.feed(text)
        self.reports.feed(profile_id, text)
        writer = self._writers.get(profile_id)
        if writer is not None:
            writer.write(text)
            if writer.error and profile_id not in self._writer_errors:
                self._writer_errors.add(profile_id)
                message = f"The log file could not be written: {writer.error}"
                log.feed(f"\n{LOG_PREFIX}{message}\n")
                self.statusBar().showMessage(message, 10000)

    def _profile_name(self, profile_id: str) -> str:
        profile = self.store.find(profile_id)
        if profile is not None:
            return profile.name
        inst = self.manager.instance(profile_id)
        return inst.profile.name if inst is not None and inst.profile is not None else "A server"

    def _on_crashed(self, profile_id: str, code: int):
        self.notifier.crashed(self._profile_name(profile_id), code)
        self.phone.crashed(profile_id, self._profile_name(profile_id), code)

    def _on_unknown_option(self, profile_id: str):
        """ComfyUI refused an option at start, typically after an update: read its option list again."""
        self._request_catalog(self.store.find(profile_id), False)

    def _on_restart_scheduled(self, profile_id: str, try_number: int, max_tries: int):
        self.notifier.restarting(self._profile_name(profile_id), try_number, max_tries)

    def _on_restart_gave_up(self, profile_id: str, tries: int):
        self.notifier.gave_up(self._profile_name(profile_id), tries)
        self.phone.gave_up(profile_id, self._profile_name(profile_id), tries)

    def _on_restart_refused(self, profile_id: str, reason: str):
        self.notifier.refused(self._profile_name(profile_id), reason)
        self.phone.gave_up(profile_id, self._profile_name(profile_id))   # the reason stays on this PC

    def _on_restart_abandoned(self, profile_id: str):
        self.phone.gave_up(profile_id, self._profile_name(profile_id))   # the tray's messages are as before

    def _on_alert_problem(self, profile_id: str, text: str):
        """A phone alert could not be sent (the text holds no address): said in that server's log."""
        if self._closing_for_real:
            return
        if self.store.find(profile_id) is not None or self.manager.instance(profile_id) is not None:
            self._log_launcher(profile_id, text)
        else:
            self.statusBar().showMessage(text, 15000)

    def _logs_dir(self) -> Path:
        """Log files go next to the config file, so a second launcher (--config) keeps its own."""
        return self.store.path.parent / "logs"

    def _sync_log_writer(self, profile_id: str, inst):
        """One file for each run: opened when an instance with log_to_file becomes active, closed when it ends."""
        writer = self._writers.get(profile_id)
        if inst is not None and inst.active and not getattr(inst, "checking", False):
            if writer is None and inst.profile is not None and inst.profile.log_to_file:
                settings = self.store.settings
                self._writers[profile_id] = LogFileWriter(self._logs_dir(), inst.profile.name, profile_id,
                                                          settings.log_file_max_mb, settings.log_files_keep)
                self._writer_errors.discard(profile_id)
        elif writer is not None:
            writer.close()
            del self._writers[profile_id]

    def _on_ready(self, profile_id: str):
        inst = self.manager.instance(profile_id)
        if inst is not None and inst.profile is not None:
            self.notifier.ready(self._profile_name(profile_id), inst.url)
            profile = self.store.find(profile_id) or inst.profile
            if profile.auto_open:
                self._open_page(profile_id, profile, inst, inst.url)

    def _on_state_changed(self, profile_id: str):
        inst = self.manager.instance(profile_id)
        self.guard.on_state(profile_id, inst)   # first: its line still goes into the run's log file
        self.switch.tick_later()   # from the event loop: the manager may still have a crash to handle
        self._sync_log_writer(profile_id, inst)
        # Who started it (rcl, the control service, sign-in), then why this card: in the log of this run.
        for pending in (self._pending_sources, self._pending_reasons):
            reason = pending.get(profile_id)
            if reason is None:
                continue
            if inst is not None and inst.active and inst.state == State.STARTING:
                del pending[profile_id]
                self._log_launcher(profile_id, reason)
            elif not self.manager.is_busy(profile_id):
                del pending[profile_id]    # the start did not happen
        if profile_id in self._pending_checks:
            if inst is not None and inst.active and inst.state == State.STARTING:
                for text in self._pending_checks.pop(profile_id):
                    self._log_launcher(profile_id, f"Warning: {text}")
            elif not self.manager.is_busy(profile_id):
                del self._pending_checks[profile_id]
        if profile_id in self._autostart_waiting and self.manager.state(profile_id) != State.QUEUED:
            self._autostart_waiting.discard(profile_id)   # it left the queue: started, or stopped by the user
            self._autostart_notice_if_done()
        if profile_id in self._autostart_held and not self._is_checking(profile_id):
            self._autostart_held.discard(profile_id)
            QTimer.singleShot(0, self, lambda: self._autostart_after_check(profile_id))
        self._sync_status(profile_id, inst)
        was_active = profile_id in self._was_active
        is_active = inst is not None and inst.active
        (self._was_active.add if is_active else self._was_active.discard)(profile_id)
        if is_active and not was_active:
            self.reports.start_run(profile_id, bool(getattr(inst, "checking", False)))
        elif was_active and not is_active:
            self.reports.end_run(profile_id)
        if is_active and inst.state == State.RUNNING:
            self.reports.server_ready(profile_id)
        if (was_active and not is_active and inst is not None and inst.stop_requested
                and self.manager.state(profile_id) == State.STOPPED
                and not (self._quitting or self._closing_for_real or self._session_ending)):
            self.notifier.stopped(self._profile_name(profile_id))   # after a Stop, not a restart or an exit
        self._sync_ram_monitor()
        if inst is not None and not inst.active and inst.profile is not None:
            # Our own server just ended: its port must not be shown as
            # "in use by another program" until the next regular check.
            self.watcher.forget(inst.profile.port)
        profile = self.store.find(profile_id)
        if profile is not None:
            self._refresh_row(profile)
            if profile is self._current:
                self._refresh_header()
        elif inst is not None and inst.state == State.RUNNING and inst.profile is not None:
            self._tell_orphan(inst)
        self._refresh_start_checked()
        self._sync_watched_ports()
        self._sync_polling()
        self._refresh_tray_tip()
        if self._quitting and not self._quit_still_waiting():
            self._finish_quit()

    # ======================================================================
    # server status, "not responding" and the idle stop
    # ======================================================================
    def _log_launcher(self, profile_id: str, message: str):
        """A line from the launcher in the log of an instance (and in its log file)."""
        self._on_output(profile_id, f"\n{LOG_PREFIX}{message}\n")

    def _sync_status(self, profile_id: str, inst):
        """Read a server's status while it runs, and nothing else. The idle clock starts here too,
        with the idle time it was started with (a later edit applies from the next start)."""
        if inst is not None and inst.active and inst.state == State.RUNNING:
            self.status_poller.watch(profile_id, inst.url)
            if profile_id not in self._jobs:
                self._jobs[profile_id] = JobTracker()
            minutes = inst.profile.idle_stop_minutes if inst.profile is not None else 0
            if minutes > 0 and not self.idle.tracked(profile_id):
                self.idle.start(profile_id, minutes)
            return
        self.status_poller.unwatch(profile_id)
        self.idle.stop(profile_id)
        self._jobs.pop(profile_id, None)   # its open queue ends without a "Queue finished"
        self._job_failures.forget(profile_id)
        self.phone.forget(profile_id)
        if inst is None or not inst.active:
            self._ready_lines.pop(profile_id, None)
        self._statuses.pop(profile_id, None)
        self._responding.pop(profile_id, None)

    def _is_running(self, profile_id: str) -> bool:
        inst = self.manager.instance(profile_id)
        return inst is not None and inst.active and inst.state == State.RUNNING

    def _refresh_status_views(self, profile_id: str):
        profile = self.store.find(profile_id)
        if profile is None:
            return
        self._refresh_row(profile)
        if profile is self._current:
            self._refresh_header()

    def _on_status(self, profile_id: str, status):
        if not self._is_running(profile_id):
            return   # a late reading of a server that has stopped meanwhile
        self._statuses[profile_id] = status
        self._responding[profile_id] = True
        self._follow_jobs(profile_id, status)   # before anything here can stop the server
        self._apply_idle(profile_id, status, True)
        self.guard.on_reading(profile_id, status.busy)   # may stop or restart it, when that waits for the queue
        self.switch.reading(profile_id, status.busy)
        self._refresh_status_views(profile_id)

    def _on_round_failed(self, profile_id: str):
        # A missed reading: the queue was unknown for that time, so it does not count as idle.
        if self._is_running(profile_id):
            self._apply_idle(profile_id, None, self._responding.get(profile_id, True))
            self.guard.on_no_answer(profile_id)
            self.switch.reading(profile_id, None)
            if profile_id in self._jobs:
                self._jobs[profile_id].no_answer()

    def _on_responding(self, profile_id: str, responding: bool):
        if not self._is_running(profile_id):
            return
        self._responding[profile_id] = responding
        if responding:
            self._log_launcher(profile_id, "ComfyUI answers again.")
        else:
            self._statuses.pop(profile_id, None)   # old numbers would only mislead
            seconds = STATUS_FAIL_LIMIT * self._status_interval_ms // 1000
            self._log_launcher(profile_id, f"ComfyUI has not answered for {seconds} s. It may be busy "
                                           "loading a model, or stuck.")
            self.notifier.not_responding(self._profile_name(profile_id))
            self.phone.not_responding(profile_id, self._profile_name(profile_id))
        # No reading counts as no idle time: the clock starts again, and a fresh reading follows.
        self._apply_idle(profile_id, None, responding)
        self._refresh_status_views(profile_id)

    # -- finished jobs -------------------------------------------------------
    def _follow_jobs(self, profile_id: str, status):
        tracker = self._jobs.get(profile_id)
        if tracker is None:
            return
        # While jobs are taken off or queued again the queue may look empty: that is not "Queue finished".
        read = tracker.reading(max(status.running, int(self.rescue.holds(profile_id))), status.pending)
        self._tell_queue_done(profile_id, tracker.finished())
        held = self._job_failures.due(profile_id)
        if held and self.notifier is not None:
            self.notifier.job_failed(self._profile_name(profile_id), more_failed_message(held))
        self.phone.held_failures(profile_id, self._profile_name(profile_id))
        if read and self.status_poller.read_jobs(profile_id):
            tracker.sent()

    def _on_jobs(self, profile_id: str, jobs, server_ms: int | None = None):
        tracker = self._jobs.get(profile_id)
        if tracker is None or not self._is_running(profile_id):
            return
        new = tracker.answer(jobs, server_ms)
        for line in job_lines(new):
            self._log_launcher(profile_id, line)
        failed = [job for job in new if job.outcome == JOB_FAILED]
        if failed and self.notifier is not None and self.notifier.wants_job_failed():
            more = self._job_failures.take(profile_id, len(failed))
            if more is not None and self.notifier.job_failed(self._profile_name(profile_id),
                                                             failed_message(failed[-1], more)):
                tracker.failure_told(failed[-1].id)
        if failed and self.phone.jobs_failed(profile_id, self._profile_name(profile_id), failed):
            tracker.failure_told(failed[-1].id, phone=True)
        self._tell_queue_done(profile_id, tracker.finished())

    def _tell_queue_done(self, profile_id: str, summary):
        if summary is None:
            return
        self.phone.queue_finished(profile_id, self._profile_name(profile_id), summary)
        if not summary.worth_telling() or self.notifier is None:
            return
        if self.notifier.queue_finished(self._profile_name(profile_id), summary.text()):
            self._job_failures.forget(profile_id)

    def _flush_queue_done(self, profile_id: str):
        """The launcher is about to stop a server because its queue is done: its message goes first."""
        tracker = self._jobs.get(profile_id)
        if tracker is not None:
            self._tell_queue_done(profile_id, tracker.flush())

    def _apply_idle(self, profile_id: str, status, responding: bool):
        if not self.idle.tracked(profile_id):
            return
        if status is not None and responding and not status.busy and self.guard.holds(profile_id):
            return   # the user is (about to be) asked about it: the idle clock runs on, the next reading decides
        verdict = self.idle.update(profile_id, status, responding)
        if verdict is None:
            return
        inst = self.manager.instance(profile_id)
        minutes = inst.profile.idle_stop_minutes if inst is not None and inst.profile is not None else 0
        name = self._profile_name(profile_id)
        if verdict == "warn":
            left = max(1, minutes - 1)
            plural = "s" if left != 1 else ""
            self._log_launcher(profile_id, f"Idle for {left} minute{plural}: stopping in 1 minute unless "
                                           "a job starts.")
            self.statusBar().showMessage(f"{name} has been idle for {left} minute{plural}. It stops in "
                                         "1 minute unless a job starts.", 10000)
            self.notifier.idle_stopping(name)
        elif verdict == "stop":
            plural = "s" if minutes != 1 else ""
            self._log_launcher(profile_id, f"Idle for {minutes} minute{plural}: stopping the server "
                                           "(Ctrl+C).")
            self._flush_queue_done(profile_id)
            self.manager.stop(profile_id)

    def _sync_watched_ports(self):
        # Saved ports, plus the ports running instances were started with (the
        # saved port may have been edited since).
        ports = {p.port for p in self.store.profiles}
        ports |= {p.port for p in self.manager.active_profiles()}
        self.watcher.set_ports(ports)

    def _confirm_ready(self, profile_id: str, port: int):
        """An open port only counts as "ready" if our instance is still alive a
        moment later. If another program took the port, ComfyUI fails to bind and
        has ended by then."""
        inst = self.manager.instance(profile_id)
        if (inst is not None and inst.state == State.STARTING and inst.profile is not None
                and inst.profile.port == port and self.watcher.is_open(port)):
            inst.mark_ready()

    def _on_port_changed(self, port: int, is_open: bool):
        if is_open:
            for profile_id in self.manager.active_ids():
                inst = self.manager.instance(profile_id)
                if (inst is not None and inst.profile is not None and inst.profile.port == port
                        and inst.state == State.STARTING):
                    QTimer.singleShot(2500, self, lambda pid=profile_id: self._confirm_ready(pid, port))
        for profile in self.store.profiles:
            if profile.port == port:
                self._refresh_row(profile)
        if self._current is not None and self._current.port == port:
            self._refresh_header()

    def _on_gpus(self):
        gpus = self.gpu_monitor.gpus()
        self.gpu_strip.set_gpus(gpus)
        self.editor.set_gpus(gpus)
        # The preview and its checks use which cards there are, not how busy they are (read every 2 seconds).
        cards = self.gpu_monitor.index_by_uuid()
        changed, self._preview_cards = cards != self._preview_cards, cards
        # A Windows configuration's preview also shows the Python found on disk, which can appear meanwhile.
        profile = self._current
        if profile is not None and profile.gpus and (changed or profile.is_windows):
            self._refresh_preview()

    def _sync_ram_monitor(self):
        """Read WSL's memory only while something is active (a reader keeps WSL awake). A re-attached
        server still being checked does not count: the reader would start a distro that may have stopped."""
        # While any WSL server is active the bar shows WSL's memory ("WSL RAM"); with only servers that run
        # on Windows, Windows' memory ("RAM"). No wsl.exe is started for a Windows server.
        active = [p for p in self.manager.active_profiles() if not self._is_checking(p.id)]
        in_wsl = [p for p in active if not p.is_windows]
        if in_wsl:
            if self.win_ram_monitor.running:
                self.win_ram_monitor.stop()
                self._ram_low = False
            self.ram_bar.set_source(wsl=True)
            if not self.ram_monitor.running:
                self.ram_monitor.start(in_wsl[0].distro, in_wsl[0].user)
        elif active:
            if self.ram_monitor.running:
                self.ram_monitor.stop()
                self._ram_low = False
            self.ram_bar.set_source(wsl=False)
            if not self.win_ram_monitor.running:
                self.win_ram_monitor.start()
        else:
            self.ram_monitor.stop()
            self.win_ram_monitor.stop()
            self.ram_bar.set_idle()
            self._ram_low = False
        self._sync_ram_source()

    def _sync_ram_source(self):
        """With no configuration (and no server) in WSL the readout is Windows' ("RAM"), and it is not shown
        before it has had a reading. Starts and stops no reader."""
        active = self.manager.active_profiles()
        wsl_used = any(not p.is_windows for p in [*self.store.profiles, *active])
        if not wsl_used:
            self.ram_bar.set_source(wsl=False)
        elif all(self._is_checking(p.id) for p in active) and not self.ram_bar.has_reading:
            self.ram_bar.set_source(wsl=True)
        self.ram_bar.set_hide_without_reading(not wsl_used)

    def _on_ram(self, info):
        limit = self.store.settings.ram_warn_percent
        self.ram_bar.set_info(info, limit)
        low = is_low(info, limit)
        if low and not self._ram_low:
            self.notifier.ram_low(info.available_gb, info.total_gb)   # once for each drop
        self._ram_low = low

    def _on_ram_unavailable(self, _reason: str):
        self._ram_low = False
        self.ram_bar.set_info(None, self.store.settings.ram_warn_percent)

    def _ensure_distros(self):
        """Start ``wsl -l -q`` for the editor's distro list: once, and again after it failed (right after
        sign-in WSL may not answer yet)."""
        if self._distros_asked:
            return
        self._distros_asked = True
        wsl.list_distros(self).finished.connect(self._on_distros)

    def _on_distros(self, code: int, out: str, _err: str):
        if code == 0:
            self.editor.set_distros(wsl.parse_distros(out))
        else:
            self._distros_asked = False   # asked again when a WSL configuration or the window is shown next

    # ======================================================================
    # the option catalog
    # ======================================================================
    @staticmethod
    def _catalog_key(profile: Profile) -> str:
        if profile.is_windows:
            # "<windows>" can never be a WSL distro name, so the WSL keys (and the saved cache) stay as they were.
            return "|".join(["<windows>", profile.comfy_dir.strip(), profile.python.strip()])
        return "|".join([profile.distro, profile.user, profile.comfy_dir.strip(), profile.python.strip()])

    def catalog_for(self, profile: Profile) -> Catalog:
        return self.catalogs.get(self._catalog_key(profile), self.builtin)

    def _load_catalog_cache(self):
        try:
            data = json.loads(self._catalog_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        for key, entry in data.items():
            if isinstance(entry, dict) and isinstance(entry.get("data"), dict):
                catalog = Catalog.from_data(entry["data"], source="read from this install")
                if catalog.options:
                    self.catalogs[key] = catalog
        self._catalog_raw = data

    def _store_catalog(self, key: str, data: dict):
        raw = getattr(self, "_catalog_raw", {})
        raw[key] = {"fetched": int(time.time()), "data": data}
        # Installs no configuration points at any more (a path edited long ago) would stay forever.
        in_use = {self._catalog_key(p) for p in self.store.profiles} | {key}
        for stale in [k for k in raw if k not in in_use]:
            del raw[stale]
            self.catalogs.pop(stale, None)
            self._catalog_tried.discard(stale)   # so Start reads it again if a profile returns to it
        self._catalog_raw = raw
        try:
            self._catalog_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._catalog_path.with_name(self._catalog_path.name + ".tmp")
            tmp.write_text(json.dumps(raw), encoding="utf-8")
            tmp.replace(self._catalog_path)
        except OSError:
            pass

    def _request_catalog(self, profile: Profile | None, by_user: bool):
        """Ask the profile's ComfyUI which options it supports (runs a tiny script in WSL)."""
        if profile is None:
            return
        key = self._catalog_key(profile)
        if key in self._catalog_busy:
            return
        self._catalog_busy.add(key)
        self._catalog_tried.add(key)
        if profile is self._current:
            self.editor.options.set_busy(True)
        source = (Path(__file__).resolve().parent.parent / "scripts" / "introspect_args.py").read_text(encoding="utf-8")
        name = profile.name
        if profile.is_windows:
            # The install's own Python runs the script directly (no wsl.exe, no bash).
            found = winlaunch.introspection_command(profile)
            if found is None:
                reason = winlaunch.python_missing_text(winlaunch.python_for(profile), profile.python)
                QTimer.singleShot(0, self, lambda: self._on_catalog(key, by_user, -1, "", reason, name))
                return
            argv, folder = found
            environment = QProcessEnvironment()
            for env_name, env_value in winlaunch.child_environment(os.environ, profile.env).items():
                environment.insert(env_name, env_value)
            command = wsl.Command(argv[0], argv[1:], source, 30000, self, environment=environment,
                                  working_dir=folder)
        else:
            script = build_introspection_script(profile, source)
            command = wsl.run_bash(script, profile.distro, profile.user, timeout_ms=30000, parent=self)
        command.finished.connect(lambda code, out, err: self._on_catalog(key, by_user, code, out, err, name))

    def _on_catalog(self, key: str, by_user: bool, code: int, out: str, err: str, name: str = ""):
        self._catalog_busy.discard(key)
        current = self._current
        is_current = current is not None and self._catalog_key(current) == key
        if is_current:
            self.editor.options.set_busy(False)
        data = parse_introspection_output(out) if code == 0 else None
        if data is None:
            if by_user:
                detail = (err or out).strip()[-600:] or (
                    "No answer from its Python." if key.startswith("<windows>|") else "No answer from WSL.")
                # The configuration's current name (it may have been renamed meanwhile).
                names = [p.name for p in self.store.profiles if self._catalog_key(p) == key]
                who = f" of '{', '.join(names) if names else name}'" if (names or name) else ""
                QMessageBox.warning(self, "Could not read the options",
                                    plain(f"ComfyUI's option list{who} could not be read from this install, so "
                                          f"the built-in list stays in use.\n\n{detail}"))
            return
        self.catalogs[key] = Catalog.from_data(data, source="read from this install")
        self._store_catalog(key, data)
        if is_current and current is not None:
            self.editor.set_catalog(self.catalogs[key])
            self._refresh_preview()
            self._refresh_header()

    # ======================================================================
    # environment import
    # ======================================================================
    def _import_env(self):
        profile = self._current
        if profile is None or profile.id in self._env_busy or profile.is_windows:
            # A read for this configuration is still running (a second click does nothing), or it runs on
            # Windows, where there is no ~/.bashrc (the button is hidden then).
            return
        self._env_busy.add(profile.id)
        command = wsl.run_bash(ENV_DUMP_SCRIPT, profile.distro, profile.user, timeout_ms=30000, parent=self)
        command.finished.connect(lambda code, out, err: self._on_env(profile, code, out, err))

    def _on_env(self, profile: Profile, code: int, out: str, err: str):
        self._env_busy.discard(profile.id)
        if self.store.find(profile.id) is None:
            return
        base, interactive = parse_env_dump(out)
        if code != 0 or not interactive:
            QMessageBox.warning(self, "Import failed", plain("The environment could not be read from WSL.\n\n"
                                + (err.strip()[-400:] or "No answer from WSL.")))
            return
        found = diff_shell_env(base, interactive)
        if not found:
            QMessageBox.information(self, "Nothing to import",
                                    "Your ~/.bashrc does not set any variables that a launcher start is missing.")
            return
        listing = "\n".join(f"{name} = {value if len(value) < 90 else value[:87] + '...'}" for name, value in found)
        one = len(found) == 1
        question = (f"Add this variable to '{profile.name}'?\nA variable with the same name is replaced." if one else
                    f"Add these {len(found)} variables to '{profile.name}'?\nVariables with the same name are replaced.")
        if not self._confirm("Import variables", f"{question}\n\n{listing}",
                             "Add variable" if one else "Add variables"):
            return
        profile.env = merge_env(profile.env, found)
        if profile is self._current:
            self.editor.reload_env()
            self._on_profile_edited()
        else:
            self._schedule_save()

    # ======================================================================
    # log tab
    # ======================================================================
    def _current_log(self) -> LogView | None:
        return self._logs.get(self._current.id) if self._current is not None else None

    def _set_log_wrap(self, wrap: bool):
        for log in self._logs.values():
            log.set_wrap(wrap)

    def _copy_log(self):
        log = self._current_log()
        if log is not None:
            QGuiApplication.clipboard().setText(log.toPlainText())

    def _clear_log(self):
        log = self._current_log()
        if log is not None:
            log.clear_log()

    def _on_log_shown(self, index: int):
        """The search bar follows whichever log the stack shows."""
        widget = self.log_stack.widget(index)
        self.log_search.set_log_view(widget if isinstance(widget, LogView) else None)

    def _focus_log_search(self):
        self.tabs.setCurrentIndex(1)
        self.log_search.focus_search()

    def _save_log(self):
        profile, log = self._current, self._current_log()
        if profile is None or log is None:
            QMessageBox.information(self, APP_NAME, "There is no log to save yet. Start the configuration first.")
            return
        default = f"{safe_folder_name(profile.name)}_{datetime.now():%Y-%m-%d_%H-%M-%S}.log"
        path, _filter = QFileDialog.getSaveFileName(self, "Save log", str(Path.home() / default),
                                                    "Log files (*.log);;All files (*)")
        if not path:
            return
        try:
            log.save_to(Path(path))
        except OSError as exc:
            QMessageBox.warning(self, "Could not save the log", f"The log could not be saved:\n{exc}")
            return
        self.statusBar().showMessage(f"Log saved to {path}", 8000)

    def _open_log_folder(self):
        profile = self._current
        if profile is None:
            return
        folder = open_folder_path(self._logs_dir(), profile.name, profile.id)
        if not folder.is_dir():
            self.statusBar().showMessage("No log file has been written for this configuration yet.", 8000)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ======================================================================
    # preferences, saving, tray, closing
    # ======================================================================
    def _confirm(self, title: str, text: str, ok_text: str, danger: bool = False) -> bool:
        """A question with its own action word on the answer button (red when it destroys something)."""
        box = QMessageBox(QMessageBox.Icon.Question, title, text, QMessageBox.StandardButton.NoButton, self)
        box.setTextFormat(Qt.TextFormat.PlainText)   # names and program output are shown as they are
        yes = box.addButton(ok_text, QMessageBox.ButtonRole.AcceptRole)
        theme.set_role(yes, primary=not danger, danger=danger)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(box.button(QMessageBox.StandardButton.Cancel) if danger else yes)
        box.exec()
        return box.clickedButton() is yes

    # ======================================================================
    # theme
    # ======================================================================
    def _update_logo(self):
        pixmap = theme.logo_pixmap(150)
        if pixmap.isNull():
            self.logo.setPixmap(QPixmap())
            self.logo.setText("RulZ")
            self.logo.setObjectName("pageTitle")
        else:
            self.logo.setPixmap(pixmap)

    def _update_theme_button(self):
        dark = theme.is_dark()
        self.theme_button.setText("Light mode" if dark else "Dark mode")
        theme.set_icon(self.theme_button, "sun" if dark else "moon", "muted", 16)
        fit_button(self.theme_button, "Light mode", "Dark mode", padding=44)

    def set_theme(self, mode: str):
        """Switch the whole launcher to dark or light right away, and remember the choice."""
        mode = mode if mode in (THEME_DARK, THEME_LIGHT) else THEME_DARK
        self.store.settings.theme = mode
        self._save_now()
        switched = mode != theme.mode()
        if switched:
            theme.apply_theme(QApplication.instance(), mode)   # rethemes every top-level window itself
        self._update_logo()
        self._update_theme_button()
        self._refresh_header()
        if not switched:
            for widget in QApplication.topLevelWidgets():
                theme.retheme(widget)

    def toggle_theme(self):
        self.set_theme(THEME_LIGHT if theme.is_dark() else THEME_DARK)

    def _user_opened_window(self) -> None:
        """The user brought the window up: the box a quiet start held back is shown now (once)."""
        if self._load_error_deferred and self._load_error_pending:
            self._load_error_deferred = False
            QTimer.singleShot(0, self._show_load_error)

    def changeEvent(self, event):
        super().changeEvent(event)
        if (event.type() == QEvent.Type.WindowStateChange and not self.isMinimized()
                and isinstance(event, QWindowStateChangeEvent)
                and event.oldState() & Qt.WindowState.WindowMinimized):
            self._user_opened_window()   # restored from the taskbar by the user

    def showEvent(self, event):
        super().showEvent(event)
        self._ever_shown = True
        if not self._focus_cleared:
            # Qt would put the focus on the first button or field and ring it at start-up.
            self._focus_cleared = True
            QTimer.singleShot(0, lambda: self.setFocus(Qt.FocusReason.OtherFocusReason))

    def _control_token_path(self) -> Path:
        return httpcontrol.token_path(self.store.path)

    def _apply_control_http(self) -> None:
        """Switch the control service on or off to match the settings. A port that cannot be used is
        shown in Preferences, the status bar and the tray; no other port is tried."""
        settings = self.store.settings
        service = self.control_http
        if not settings.control_http_enabled:
            service.stop()
            return
        try:
            # Also makes the token file readable by this Windows user only, every time the service starts.
            token = httpcontrol.ensure_token(self._control_token_path())
        except httpcontrol.PrivateFileError as exc:
            # Never run with a token other users could read: off, and the reason in Preferences and the tray.
            reason = f"the token file could not be made readable only by you ({exc})"
            service.fail(reason)
            self._control_http_failed(f"The control service is off: {reason}.")
            return
        except OSError as exc:
            reason = f"its token could not be read or saved ({exc})"
            service.fail(reason)
            self._control_http_failed(f"The control service is off: {reason}.")
            return
        service.set_token(token)
        if service.is_listening() and service.port == settings.control_http_port:
            return
        if not service.start(settings.control_http_port):
            self._control_http_failed(f"The control service could not listen on 127.0.0.1:"
                                      f"{settings.control_http_port}: {service.error}")

    def _control_http_failed(self, message: str) -> None:
        self.statusBar().showMessage(message, 15000)
        self._tray_notice(message)   # waits for the tray icon when it is not there yet

    def _open_preferences(self):
        dialog = PreferencesDialog(self.store.settings, self, control_service=self.control_http,
                                   token_file=self._control_token_path(),
                                   startup_state=self._startup_state(), phone_alerts=self.phone)
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self._apply_preferences(dialog)
        finally:
            dialog.deleteLater()   # a child of the window: it would stay until the launcher closes

    def _apply_preferences(self, dialog: PreferencesDialog):
        settings = self.store.settings
        chosen = dialog.theme.currentData()
        if chosen != settings.theme:
            self.set_theme(chosen)
        settings.stagger_seconds = dialog.stagger.value()
        settings.stop_timeout = dialog.stop_timeout.value()
        settings.log_max_lines = dialog.log_lines.value()
        self.manager.set_stagger_seconds(settings.stagger_seconds)
        settings.notify_ready = dialog.notify_ready.isChecked()
        settings.notify_crash = dialog.notify_crash.isChecked()
        settings.notify_stopped = dialog.notify_stopped.isChecked()
        settings.ram_notify = dialog.ram_notify.isChecked()
        settings.notify_queue_done = dialog.notify_queue_done.isChecked()
        settings.notify_job_failed = dialog.notify_job_failed.isChecked()
        settings.keep_awake = dialog.keep_awake.isChecked()
        self.guard.sync_awake()
        settings.ram_warn_percent = dialog.ram_warn.value()
        settings.low_space_gb = dialog.low_space.value()
        settings.log_file_max_mb = dialog.log_file_max_mb.value()
        settings.log_files_keep = dialog.log_files_keep.value()
        if self.ram_monitor.running and self.ram_monitor.last is not None:
            self.ram_bar.set_info(self.ram_monitor.last, settings.ram_warn_percent)
        for log in self._logs.values():
            log.set_max_lines(settings.log_max_lines)
        self.manager.set_log_lines(settings.log_max_lines)
        if dialog.close_to_tray.isEnabled():
            self._set_close_to_tray(dialog.close_to_tray.isChecked())
        if dialog.control_enabled is not None:
            settings.control_http_enabled = dialog.control_enabled.isChecked()
            settings.control_http_port = dialog.control_port.value()
            saved = True
            if settings.control_http_enabled and dialog.pending_token:
                # The token shown (and maybe copied) when the box was ticked; saved only now, on OK.
                try:
                    httpcontrol.save_token(self._control_token_path(), dialog.pending_token)
                except OSError as exc:
                    # Never another token in its place: the one the user copied would not work. Off,
                    # and why, in Preferences (state line), the status bar and the tray. The setting is
                    # off too, so neither the next start nor the next OK makes a token nobody was shown;
                    # ticking the box again shows a new one.
                    saved = False
                    settings.control_http_enabled = False
                    reason = f"its token could not be saved ({exc})"
                    self.control_http.fail(reason)
                    self._control_http_failed(f"The control service is off: {reason}.")
            if saved:
                self._apply_control_http()
        if dialog.start_with_windows is not None:
            settings.autostart_checked = dialog.autostart_checked.isChecked()
            self._apply_startup_choice(dialog.startup_state, dialog.start_with_windows.isChecked())
        self._schedule_save()

    def _startup_paths(self) -> tuple[Path, Path]:
        """This launcher's config file and the default one: a launcher with ``--config`` has its own
        shortcut."""
        return self.store.path, default_config_dir() / "config.json"

    def _startup_state(self) -> str:
        """"off", "on" or "other" for the Startup shortcut. Reading one that exists takes a moment
        (PowerShell reads its target), so the wait cursor shows."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return startup.shortcut_state(*self._startup_paths())
        except Exception:
            return "off"
        finally:
            QApplication.restoreOverrideCursor()

    def _apply_startup_choice(self, state: str, want: bool) -> None:
        """Make the Startup shortcut match the tick. Ticking creates (or replaces) it; unticking removes it
        only when it was ours ("on"). A failure shows its reason and leaves things as they really are."""
        try:
            if want and state != "on":
                startup.create_shortcut(*self._startup_paths())
            elif not want and state == "on":
                startup.remove_shortcut(*self._startup_paths())
        except startup.StartupError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _set_close_to_tray(self, on: bool):
        """One place for the setting, so Preferences and the tray menu stay in step."""
        self.store.settings.close_to_tray = bool(on)
        action = getattr(self, "_close_to_tray_action", None)
        if action is not None and action.isChecked() != bool(on):
            action.blockSignals(True)
            action.setChecked(bool(on))
            action.blockSignals(False)
        self._schedule_save()

    def _schedule_save(self):
        self._save_timer.start()

    def _save_now(self) -> bool:
        self._save_timer.stop()
        settings = self.store.settings
        # A launcher that started in the tray (sign-in, --minimized) and saves before its window was ever
        # shown has no real layout yet (the splitter reports [0, 0]): the stored values are kept then.
        if self._ever_shown:
            settings.geometry = bytes(self.saveGeometry().toBase64().data()).decode("ascii")
            sizes = self._splitter.sizes()
            if len(sizes) == 2 and all(s > 0 for s in sizes):
                settings.splitter = sizes
        try:
            self.store.save()
        except OSError as exc:
            self._save_error = str(exc)
            self.statusBar().showMessage(f"The configuration could not be saved: {exc}", 8000)
            return False
        self._save_error = ""
        return True

    def _restore_geometry(self):
        settings = self.store.settings
        if settings.geometry:
            self.restoreGeometry(QByteArray.fromBase64(settings.geometry.encode("ascii")))
        if len(settings.splitter) == 2 and all(s > 0 for s in settings.splitter):
            self._splitter.setSizes(settings.splitter)

    def _refresh_tray_tip(self):
        if self._tray is None:
            return
        running = [p.name + (" (detached)" if self._detached_inst(p.id) is not None else "")
                   for p in self.store.profiles if self.manager.state(p.id) == State.RUNNING]
        running += [f"{inst.profile.name} (detached, configuration deleted)" for inst in self._orphans()
                    if inst.state == State.RUNNING]
        self._tray.setToolTip(f"{APP_NAME}\nRunning: {', '.join(running)}" if running else APP_NAME)

    def _on_tray_activated(self, reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self.show_and_raise()

    def show_and_raise(self):
        if self._in_tray:
            self._in_tray = False
            self.gpu_monitor.start()
            self._sync_polling()
            self.watcher.check_now()
        if self.isMinimized():
            # Not showNormal(): that also ends "maximized".
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
        self._user_opened_window()
        if self._current is not None and not self._current.is_windows:
            self._ensure_distros()

    def _exit_from_tray(self):
        self.show_and_raise()
        self._exit_requested = True
        try:
            self.close()
        finally:
            # Still here (the user cancelled the "still running" question): the next
            # close-button click goes back to the tray again.
            self._exit_requested = False

    def _sync_polling(self):
        """Port checks every 4 s, or every 15 s in the tray unless an instance is starting
        (its ready signal must not wait for the slow check). The GPU monitor is not touched:
        it is stopped and started with the window."""
        starting = any(self.manager.state(p.id) == State.STARTING for p in self.store.profiles)
        self.watcher.set_interval(15000 if self._in_tray and not starting else 4000)
        # Status reads of running servers: slower while nobody can see the numbers.
        self._status_interval_ms = STATUS_INTERVAL_TRAY_MS if self._in_tray else STATUS_INTERVAL_MS
        self.status_poller.set_interval(self._status_interval_ms)

    def _hide_to_tray(self):
        self.hide()
        if not self._in_tray:
            self._in_tray = True
            self.gpu_monitor.stop()   # keeps the last readings for gpus()
            self._sync_polling()
        if self._tray is not None and not self._tray_hint_shown:
            self._tray_hint_shown = True
            self._tray.showMessage(APP_NAME, "Still running here. Click the icon to open the window.",
                                   QSystemTrayIcon.MessageIcon.Information, 4000)

    def closeEvent(self, event):
        if self._closing_for_real:
            event.accept()
            return
        if self._session_ending:
            # Windows is ending the session: no tray, no question, no waiting.
            self._closing_for_real = True
            self.manager.release_detached()   # one that did not stop in time keeps its record
            self.phone.close(0)               # Windows is not kept waiting for the network
            event.accept()
            return
        if self._quitting:
            event.ignore()
            return
        if self._tray is not None and self.store.settings.close_to_tray and not self._exit_requested:
            event.ignore()
            self._hide_to_tray()
            return
        if not self.manager.any_active():
            event.ignore()
            self._finish_quit()
            return
        box = QMessageBox(self)
        box.setTextFormat(Qt.TextFormat.PlainText)   # a configuration's name is never read as HTML
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(APP_NAME)
        count = len(self.manager.active_profiles())
        box.setText(f"{count} ComfyUI server{'s are' if count != 1 else ' is'} still running.")
        kept = len(self.manager.detached_ids())
        leave = None
        if kept:
            others = count - kept
            box.setInformativeText(
                f"{kept} server{'s keep' if kept != 1 else ' keeps'} running after the launcher exits "
                "(Keep running when the launcher closes)"
                + (f"; the other{'s stop' if others != 1 else ' stops'}." if others > 0 else ".")
                + " Stop all and exit stops every one.")
            leave = box.addButton("Exit", QMessageBox.ButtonRole.AcceptRole)
        else:
            box.setInformativeText("Servers belong to the launcher: they stop when it exits.")
        stop = box.addButton("Stop all and exit", QMessageBox.ButtonRole.DestructiveRole)
        theme.set_role(stop, primary=False, danger=True)
        keep = box.addButton("Keep running in the tray", QMessageBox.ButtonRole.AcceptRole) \
            if self._tray is not None else None
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        costs = self.guard.closing_details()
        switching = self.switch.status()
        if switching is not None:
            line = (f"A switch to '{switching.target_name}' is under way: {switching.text}. It needs the launcher "
                    "and is cancelled on exit.")
            costs = f"{costs}\n\n{line}" if costs else line
        if costs:
            box.setInformativeText(f"{costs}\n\n{box.informativeText()}")
            # Something would be lost: staying is the default, and the one red button.
            if leave is not None:
                theme.set_role(leave, primary=False)
            if keep is not None:
                theme.set_role(keep, primary=True)
            box.setDefaultButton(keep if keep is not None else cancel)
        # While this is open, commands still run (its event loop): a start now would be stopped at once or
        # left running behind a "Keep running" the user chose without it. Refused like during "Start anyway?".
        self._start_questions += 1
        try:
            box.exec()
        finally:
            self._start_questions -= 1
        clicked = box.clickedButton()
        event.ignore()
        if clicked is stop:
            self._begin_quit()
        elif leave is not None and clicked is leave:
            self._begin_quit(keep_detached=True)
        elif keep is not None and clicked is keep:
            self._hide_to_tray()

    SESSION_STOP_WAIT_MS = 3000    # Windows gives a logoff only a few seconds
    SESSION_KILL_WAIT_MS = 1000    # time for the forced stop to reach WSL
    SESSION_CANCEL_MS = 60000      # still running this long after the request: the logoff was cancelled

    def _on_commit_data(self, _session_manager=None):
        """Windows logoff / shutdown (Qt's commitDataRequest): save now and give ComfyUI its Ctrl+C
        before the process is ended, without blocking the session end on a question."""
        if self._session_ending or self._closing_for_real:
            return
        self._session_ending = True
        # Another program can cancel the logoff, and Qt does not report that. If the launcher is
        # still running a minute later, the session went on: back to normal closing.
        QTimer.singleShot(self.SESSION_CANCEL_MS, self, self._session_end_cancelled)
        self.editor.env.commit_edit()
        self._save_timer.stop()
        self._page_opener.stop()
        self._save_now()
        self.guard.release()
        self.manager.stop_all()
        self._wait_until_idle(self.SESSION_STOP_WAIT_MS)
        if self.manager.any_active():
            self.manager.force_stop_all()
            self._wait_until_idle(self.SESSION_KILL_WAIT_MS)

    def _wait_until_idle(self, limit_ms: int) -> None:
        """Run the event loop until no instance is active, or for at most limit_ms."""
        if not self.manager.any_active():
            return
        loop = QEventLoop(self)

        def check(_pid):
            if not self.manager.any_active():
                loop.quit()

        self.manager.state_changed.connect(check)
        QTimer.singleShot(limit_ms, loop, loop.quit)
        try:
            loop.exec()
        finally:
            self.manager.state_changed.disconnect(check)
            loop.deleteLater()

    def _session_end_cancelled(self):
        if not self._closing_for_real:
            self._session_ending = False
            self.guard.sync_awake()
            if not self._quitting:
                self._page_opener.resume()

    def _begin_quit(self, keep_detached: bool = False):
        """Stop the servers and exit once they have stopped. ``keep_detached``: leave the servers that keep
        running when the launcher closes alone (they are not signalled and their records stay)."""
        self._quitting = True
        self._quit_keeps_detached = bool(keep_detached)
        self._page_opener.stop()
        self.guard.release()
        self.setEnabled(False)
        self.statusBar().showMessage("Stopping all servers ...")
        if keep_detached:
            # The servers that keep running are let go now, not at the end: no crash restart, no idle stop
            # and no status reads for them while the others stop. One the user asked to stop is still
            # waited for (its stop is carried out first).
            self.manager.release_detached(unless_stopping=True)
            for profile_id in self.manager.detached_ids():
                if profile_id not in self.manager.stopping_detached():
                    self.idle.stop(profile_id)
                    self.status_poller.unwatch(profile_id)
            self.manager.stop_all(include_detached=False)
        else:
            self.manager.stop_all()
        limit = (self.store.settings.stop_timeout + 12) * 1000
        QTimer.singleShot(limit, self, self._force_stop_for_quit)
        QTimer.singleShot(limit + 5000, self, self._finish_quit)
        if not self._quit_still_waiting():
            self._finish_quit()

    def _quit_still_waiting(self) -> bool:
        """Whether an exit still waits for servers to stop (not for the ones it leaves running)."""
        if self._quit_keeps_detached:
            return self.manager.any_active(include_detached=False) or bool(self.manager.stopping_detached())
        return self.manager.any_active()

    def _force_stop_for_quit(self) -> None:
        if self._quit_keeps_detached:
            self.manager.force_stop_all(include_detached=False)
            for profile_id in self.manager.stopping_detached():
                self.manager.force_stop(profile_id)
        else:
            self.manager.force_stop_all()

    def _finish_quit(self):
        if self._closing_for_real or self._finishing_quit:
            return
        self._finishing_quit = True   # the save-error box below runs a nested event loop: no second pass
        # Closing from here on, before any quit-time box: commands from rcl and the control service run
        # inside that box's event loop, and a server they started now would never be stopped.
        self._quitting = True
        self.guard.release()
        self.control_http.stop()
        self._page_opener.stop()
        self.editor.env.commit_edit()   # the title bar's X does not take the focus from an open cell
        while not self._save_now():
            self.setEnabled(True)
            answer = QMessageBox.warning(
                self, APP_NAME,
                f"The configuration could not be saved:\n{self._save_error}\n\n"
                "Retry, or exit and lose the changes made since the last successful save?",
                QMessageBox.StandardButton.Retry | QMessageBox.StandardButton.Discard,
                QMessageBox.StandardButton.Retry)
            if answer != QMessageBox.StandardButton.Retry:
                break
        self._closing_for_real = True
        self.phone.close()   # an alert being sent gets a moment; one still waiting is dropped
        self.folders.close()
        # What still runs and keeps running when the launcher closes is left running, with its record.
        self.manager.release_detached()
        self.control_http.stop()
        self.watcher.stop()
        self.status_poller.unwatched_all()
        self.gpu_monitor.stop()
        self.ram_monitor.stop()
        self.win_ram_monitor.stop()
        for writer in self._writers.values():
            writer.close()
        self._writers.clear()
        if self._tray is not None:
            self._tray.hide()
        self.close()
        QApplication.quit()
