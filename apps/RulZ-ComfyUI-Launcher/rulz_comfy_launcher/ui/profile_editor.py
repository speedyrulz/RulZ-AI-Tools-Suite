"""The settings page for one configuration."""
from __future__ import annotations

import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication, QIntValidator
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from .. import winlaunch
from ..command import Issue
from ..gpus import GpuInfo
from ..model import BACKEND_WINDOWS, BACKEND_WSL, WSL_DEFAULT_DIR, WSL_DEFAULT_PYTHON, Profile
from ..options import Catalog
from . import theme
from .options_panel import OptionsPanel
from .widgets import Card, EnvTable, GpuSelector, NoWheelComboBox, NoWheelSpinBox, fit_spin

DEFAULT_IDLE_MINUTES = 30   # what ticking "Stop when idle for" starts at
KEEP_RUNNING_HELP = ("The server keeps running after the launcher closes or crashes. While the launcher is "
                     "closed there is no crash restart, idle stop or notification; the launcher catches up "
                     "when it opens again.")
KEEP_RUNNING_WSL_ONLY = "Only for ComfyUI in WSL."

_FOLDER_TIP_WSL = "The Linux path of the folder that holds main.py."
_FOLDER_TIP_WINDOWS = ("The Windows folder that holds main.py. For the portable build, the ComfyUI folder inside "
                       "ComfyUI_windows_portable.")
_PYTHON_TIP_WSL = ("The interpreter that runs main.py: a path inside the ComfyUI folder, a full path, or a "
                   "command name. If an 'activate' script sits next to it, the virtual environment is "
                   "activated first.")
_PYTHON_TIP_WINDOWS = ("Leave empty to find it: venv\\Scripts\\python.exe or .venv\\Scripts\\python.exe in the "
                       "ComfyUI folder, or python_embeded\\python.exe beside it (the portable build). Or enter "
                       "a full path, or a path inside the ComfyUI folder.")
_ENV_HINT_WSL = ("Variables set before ComfyUI starts. $NAME is replaced by bash, so "
                 "$CUDA_HOME/bin:$PATH works. Rows are applied from top to bottom.")
_ENV_HINT_WINDOWS = ("Variables set before ComfyUI starts. Values are used exactly as typed: %NAME% and $NAME "
                     "are not replaced. Rows are applied from top to bottom.")

_LISTEN_CHOICES = [
    ("127.0.0.1", "127.0.0.1   (this PC only)"),
    ("0.0.0.0", "0.0.0.0   (all IPv4 addresses: reachable from your network)"),
    ("0.0.0.0,::", "0.0.0.0,::   (all IPv4 and IPv6 addresses)"),
]


def _label(text: str, tip: str = "") -> QLabel:
    label = QLabel(text)
    label.setObjectName("muted")
    if tip:
        label.setToolTip(tip)
    return label


class ProfileEditor(QWidget):
    changed = Signal()
    refresh_catalog_requested = Signal()
    import_env_requested = Signal()
    distros_wanted = Signal()   # a WSL configuration is shown and the distro list was never set

    def __init__(self, parent=None):
        super().__init__(parent)
        self._profile: Profile | None = None
        self._python_choice: tuple[tuple[str, str, str], winlaunch.PythonChoice] | None = None
        self._loading = False
        self._distros: list[str] | None = None
        self._issues: list[Issue] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)   # Tab goes to the fields, not to the page
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        page = QWidget()
        page.setObjectName("page")
        scroll.setWidget(page)
        column = QVBoxLayout(page)
        column.setContentsMargins(4, 8, 12, 16)
        column.setSpacing(12)

        # ---- install and network -------------------------------------------
        card = Card("ComfyUI install")
        column.addWidget(card)
        grid = QGridLayout()
        card.body().addLayout(grid)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(3, 3)
        self._grid = grid

        self.name = QLineEdit()
        self.name.setPlaceholderText("A name for this configuration")
        self.distro = NoWheelComboBox()
        self.distro.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.distro.setMinimumContentsLength(14)
        self.comfy_dir = QLineEdit()
        self.comfy_dir.setPlaceholderText("~/ComfyUI")
        self.comfy_dir.setFont(theme.mono_font())
        self.python = QLineEdit()
        self.python.setPlaceholderText("venv/bin/python")
        self.python.setFont(theme.mono_font())
        self.port = QLineEdit()
        self.port.setValidator(QIntValidator(1, 65535, self.port))
        self.port.setMaximumWidth(110)
        self.port.setPlaceholderText("8188")
        self.listen = NoWheelComboBox()
        self.listen.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.listen.setMinimumContentsLength(14)
        self.listen.setEditable(True)
        for value, text in _LISTEN_CHOICES:
            self.listen.addItem(text, value)
        self.user = QLineEdit()
        self.user.setPlaceholderText("default user")
        self.auto_open = QCheckBox("Open the browser when the server is ready")
        self.open_rulzflow = QCheckBox("Open the RulZFlow page instead of ComfyUI's")
        self.open_rulzflow.setToolTip("Requires the RulZFlow extension on this ComfyUI. "
                                     "Otherwise the normal page opens.")
        self.restart_on_crash = QCheckBox("Restart if it crashes")
        self.restart_on_crash.setToolTip(
            "Start the server again by itself when it ends with an error. It never restarts after a "
            "Stop you pressed, after a clean exit, or when a start check failed (folder, Python, "
            "port, GPU). A restart uses the settings the server was started with.")
        self.restart_max_tries = NoWheelSpinBox()
        self.restart_max_tries.setRange(1, 20)
        self.restart_max_tries.setValue(3)
        self.restart_window_minutes = NoWheelSpinBox()
        self.restart_window_minutes.setRange(1, 1440)
        self.restart_window_minutes.setValue(10)
        for spin in (self.restart_max_tries, self.restart_window_minutes):
            fit_spin(spin)
        self.restart_max_tries.setAccessibleName("At most this many restarts")
        self.restart_window_minutes.setAccessibleName("Restarts in this many minutes")
        self.restart_row = QWidget()
        restart_layout = QHBoxLayout(self.restart_row)
        restart_layout.setContentsMargins(24, 0, 0, 0)
        restart_layout.setSpacing(8)
        restart_layout.addWidget(_label("at most"))
        restart_layout.addWidget(self.restart_max_tries)
        restart_layout.addWidget(_label("restarts in"))
        restart_layout.addWidget(self.restart_window_minutes)
        restart_layout.addWidget(_label("minutes"))
        restart_layout.addStretch(1)
        self.restart_row.setVisible(False)
        idle_tip = ("Stops the server with a normal stop (Ctrl+C) after its queue has been empty this "
                    "long. Never stops a server that does not answer or whose state is unknown.")
        self.idle_stop = QCheckBox("Stop when idle for")
        self.idle_stop.setToolTip(idle_tip)
        self.idle_stop_minutes = NoWheelSpinBox()
        self.idle_stop_minutes.setRange(1, 1440)
        self.idle_stop_minutes.setValue(DEFAULT_IDLE_MINUTES)
        fit_spin(self.idle_stop_minutes)
        self.idle_stop_minutes.setEnabled(False)
        self.idle_stop_minutes.setAccessibleName("Stop when idle for this many minutes")
        self.idle_stop_minutes.setToolTip(idle_tip)
        self.idle_row = QWidget()
        idle_layout = QHBoxLayout(self.idle_row)
        idle_layout.setContentsMargins(0, 0, 0, 0)
        idle_layout.setSpacing(8)
        idle_layout.addWidget(self.idle_stop)
        idle_layout.addWidget(self.idle_stop_minutes)
        idle_layout.addWidget(_label("minutes", idle_tip))
        idle_layout.addStretch(1)
        self.keep_running = QCheckBox("Keep running when the launcher closes")
        self.keep_running.setToolTip(KEEP_RUNNING_HELP)
        self.log_to_file =QCheckBox("Save the log of each run to a file")
        self.log_to_file.setToolTip(
            "Writes what the server prints to a file in the 'logs' folder next to the launcher's "
            "configuration file (one subfolder for each configuration). Use Open log folder on the "
            "Log tab to see it.")

        # Where ComfyUI runs: in WSL, or installed on Windows itself (a folder with a venv, or the portable build).
        self.backend = NoWheelComboBox()
        self.backend.addItem("WSL", BACKEND_WSL)
        self.backend.addItem("Windows", BACKEND_WINDOWS)
        self.backend.setToolTip("WSL: ComfyUI installed inside a WSL distro. Windows: ComfyUI installed on "
                                "Windows itself, in a folder with a venv or as the portable build.")
        self.browse = QPushButton("Browse")
        self.browse.setProperty("controlSize", "sm")
        self.browse.setToolTip("Pick the ComfyUI folder")
        self.browse.clicked.connect(self._browse_folder)
        folder_box = QWidget()
        self._folder_box = folder_box
        folder_row = QHBoxLayout(folder_box)
        folder_row.setContentsMargins(0, 0, 0, 0)
        folder_row.setSpacing(8)
        folder_row.addWidget(self.comfy_dir, 1)
        folder_row.addWidget(self.browse)
        self.python_found = QLabel()
        self.python_found.setObjectName("hint")
        self.python_found.setWordWrap(True)
        self.python_found.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.distro_label = _label("WSL distro")
        self.folder_label = _label("ComfyUI folder", _FOLDER_TIP_WSL)
        self.user_label = _label("Linux user", "Leave empty to use the distro's default user.")
        self.python_label = _label("Python", _PYTHON_TIP_WSL)
        grid.addWidget(_label("Runs in"), 0, 0)
        grid.addWidget(self.backend, 0, 1, Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(_label("Name"), 1, 0)
        grid.addWidget(self.name, 1, 1)
        grid.addWidget(_label("Port"), 1, 2)
        grid.addWidget(self.port, 1, 3, Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(self.distro_label, 2, 0)
        grid.addWidget(self.distro, 2, 1)
        self.listen_label = _label("Listen on", "The address ComfyUI accepts connections on (--listen).")
        grid.addWidget(self.listen_label, 2, 2)
        grid.addWidget(self.listen, 2, 3)
        grid.addWidget(self.folder_label, 3, 0)
        grid.addWidget(folder_box, 3, 1)
        grid.addWidget(self.user_label, 3, 2)
        grid.addWidget(self.user, 3, 3)
        grid.addWidget(self.python_label, 4, 0)
        grid.addWidget(self.python, 4, 1, 1, 3)
        for r, c in ((0, 0), (1, 0), (1, 2), (2, 0), (2, 2), (3, 2), (4, 0)):
            grid.itemAtPosition(r, c).widget().setBuddy(grid.itemAtPosition(r, c + 1).widget())
        self.comfy_dir.setAccessibleName(self.folder_label.text())   # in a box with Browse: no buddy reaches it
        grid.addWidget(self.python_found, 5, 1, 1, 3)
        grid.addWidget(self.auto_open, 6, 0, 1, 4)
        grid.addWidget(self.open_rulzflow, 7, 0, 1, 4)
        grid.addWidget(self.restart_on_crash, 8, 0, 1, 4)
        grid.addWidget(self.restart_row, 9, 0, 1, 4)
        grid.addWidget(self.idle_row, 10, 0, 1, 4)
        grid.addWidget(self.log_to_file, 11, 0, 1, 4)
        grid.addWidget(self.keep_running, 12, 0, 1, 4)
        self.keep_running_hint = QLabel(KEEP_RUNNING_HELP)
        self.keep_running_hint.setObjectName("hint")
        self.keep_running_hint.setWordWrap(True)
        self.keep_running_hint.setContentsMargins(24, 0, 0, 0)
        grid.addWidget(self.keep_running_hint, 13, 0, 1, 4)

        # ---- GPUs ----------------------------------------------------------
        card = Card("GPUs")
        column.addWidget(card)
        self.gpus = GpuSelector()
        card.body().addWidget(self.gpus)

        # ---- options -------------------------------------------------------
        card = Card("ComfyUI options")
        column.addWidget(card)
        self.options = OptionsPanel()
        card.body().addWidget(self.options)

        # ---- environment ---------------------------------------------------
        card = Card("Environment inside WSL")
        column.addWidget(card)
        self.env_card = card
        hint = QLabel(_ENV_HINT_WSL)
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        self.env_hint = hint
        card.body().addWidget(hint)
        self.env = EnvTable()
        self.env.table.setAccessibleName("Environment variables")
        card.body().addWidget(self.env)
        self.pre_commands_label = _label("Commands to run first (bash, optional)",
                                         "Run inside the ComfyUI folder after the variables above are set, "
                                         "for example: source ~/my-env.sh")
        card.body().addWidget(self.pre_commands_label)
        self.pre_commands = QPlainTextEdit()
        self.pre_commands.setFont(theme.mono_font())
        self.pre_commands.setPlaceholderText("for example: source ~/my-env.sh")
        self.pre_commands.setFixedHeight(64)
        self.pre_commands.setTabChangesFocus(True)
        self.pre_commands.setAccessibleName("Commands to run first")
        card.body().addWidget(self.pre_commands)

        # ---- extra arguments and preview -----------------------------------
        card = Card("Command")
        column.addWidget(card)
        card.body().addWidget(_label("Extra arguments (added at the end, as you would type them in a terminal)"))
        self.extra_args = QLineEdit()
        self.extra_args.setAccessibleName("Extra arguments")
        self.extra_args.setFont(theme.mono_font())
        self.extra_args.setPlaceholderText("anything the option list does not cover")
        card.body().addWidget(self.extra_args)
        row = QHBoxLayout()
        self.preview_label = _label("This is what will run inside WSL")
        row.addWidget(self.preview_label)
        row.addStretch(1)
        copy = QPushButton("Copy")
        copy.setProperty("flat", True)
        copy.setProperty("controlSize", "sm")
        copy.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        copy.clicked.connect(self._copy_preview)
        row.addWidget(copy)
        card.body().addLayout(row)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setAccessibleName("Command preview")
        self.preview.setFont(theme.mono_font())
        self.preview.setFixedHeight(84)
        card.body().addWidget(self.preview)
        self.issues = QLabel()
        self.issues.setWordWrap(True)
        self.issues.setTextFormat(Qt.TextFormat.RichText)
        self.issues.setVisible(False)
        card.body().addWidget(self.issues)
        column.addStretch(1)

        # ---- wiring --------------------------------------------------------
        self.name.textChanged.connect(self._on_field)
        self.comfy_dir.textChanged.connect(self._on_field)
        self.python.textChanged.connect(self._on_field)
        self.user.textChanged.connect(self._on_field)
        self.extra_args.textChanged.connect(self._on_field)
        self.pre_commands.textChanged.connect(self._on_field)
        self.port.textChanged.connect(self._on_field)
        self.distro.currentIndexChanged.connect(self._on_field)
        self.backend.currentIndexChanged.connect(self._on_backend_changed)
        self.listen.currentIndexChanged.connect(self._on_field)
        self.listen.editTextChanged.connect(self._on_field)
        self.auto_open.toggled.connect(self._on_field)
        self.open_rulzflow.toggled.connect(self._on_field)
        self.restart_on_crash.toggled.connect(self.restart_row.setVisible)
        self.restart_on_crash.toggled.connect(self._on_field)
        self.restart_max_tries.valueChanged.connect(self._on_field)
        self.restart_window_minutes.valueChanged.connect(self._on_field)
        self.idle_stop.toggled.connect(self._on_idle_toggled)
        self.idle_stop_minutes.valueChanged.connect(self._on_field)
        self.log_to_file.toggled.connect(self._on_field)
        self.keep_running.toggled.connect(self._on_field)
        self.gpus.changed.connect(self.changed)
        self.options.changed.connect(self.changed)
        self.options.refresh_requested.connect(self.refresh_catalog_requested)
        self.env.changed.connect(self._on_field)
        self.env.import_requested.connect(self.import_env_requested)
        self.set_profile(None)

    def retheme(self):
        """Colours inside rich text come from the active palette, so draw them again."""
        self._show_issues()

    # -- data in ------------------------------------------------------------
    def profile(self) -> Profile | None:
        return self._profile

    def set_profile(self, profile: Profile | None, catalog: Catalog | None = None):
        """Show a profile. With a catalog, the option rows get the catalog and the profile's
        options together, so they are built once, not once for each."""
        self._profile = profile
        self._loading = True
        self.setEnabled(profile is not None)
        p = profile or Profile(name="")
        self.backend.setCurrentIndex(max(0, self.backend.findData(p.backend)))
        self.name.setText(p.name)
        self.comfy_dir.setText(p.comfy_dir)
        self.python.setText(p.python)
        self.user.setText(p.user)
        self.port.setText(str(p.port))
        self._fill_distros(p.distro)
        index = self.listen.findData(p.listen)
        if index >= 0:
            self.listen.setCurrentIndex(index)
        else:
            self.listen.setCurrentIndex(-1)
            self.listen.setEditText(p.listen)
        if self.listen.lineEdit() is not None:
            self.listen.lineEdit().setCursorPosition(0)   # show the start of the address, not its end
        self.auto_open.setChecked(p.auto_open)
        self.open_rulzflow.setChecked(p.open_rulzflow)
        self.restart_on_crash.setChecked(p.restart_on_crash)
        self.restart_max_tries.setValue(p.restart_max_tries)
        self.restart_window_minutes.setValue(p.restart_window_minutes)
        self.restart_row.setVisible(p.restart_on_crash)
        self.idle_stop.setChecked(p.idle_stop_minutes > 0)
        self.idle_stop_minutes.setValue(p.idle_stop_minutes or DEFAULT_IDLE_MINUTES)
        self.idle_stop_minutes.setEnabled(p.idle_stop_minutes > 0)
        self.log_to_file.setChecked(p.log_to_file)
        self.keep_running.setChecked(p.keep_running)
        self.extra_args.setText(p.extra_args)
        self.pre_commands.setPlainText(p.pre_commands)
        self.env.set_rows(p.env)
        self.gpus.set_profile(profile)
        self.options.set_options(profile.options if profile else None, catalog)
        self._apply_backend(p.is_windows)
        self._loading = False

    def set_catalog(self, catalog: Catalog):
        if self.options.catalog() is not catalog:
            self.options.set_catalog(catalog)

    def set_gpus(self, gpus: list[GpuInfo]):
        self.gpus.set_gpus(gpus)

    def set_distros(self, distros: list[str]):
        self._distros = list(distros)
        self._loading = True
        self._fill_distros(self._profile.distro if self._profile else "")
        self._loading = False

    def reload_env(self):
        if self._profile:
            self._loading = True
            self.env.set_rows(self._profile.env)
            self._loading = False

    def set_preview(self, command: str, issues: list[Issue]):
        if self.preview.toPlainText() != command:
            self.preview.setPlainText(command)
        self._issues = list(issues)
        self._show_issues()

    def _show_issues(self):
        if self._issues:
            lines = []
            for issue in self._issues:
                color = theme.C["danger-text" if issue.level == "error" else "warn-text"]
                word = "Problem" if issue.level == "error" else "Note"
                text = issue.message.replace("&", "&amp;").replace("<", "&lt;")
                lines.append(f'<span style="color:{color}"><b>{word}:</b> {text}</span>')
            self.issues.setText("<br>".join(lines))
        self.issues.setVisible(bool(self._issues))

    # -- internals ----------------------------------------------------------
    def _fill_distros(self, current: str):
        self.distro.blockSignals(True)
        self.distro.clear()
        self.distro.addItem("Default distro", "")
        known = self._distros or []
        for name in known:
            self.distro.addItem(name, name)
        if current and current not in known:
            suffix = "   (not installed?)" if self._distros is not None else ""
            self.distro.addItem(current + suffix, current)
        self.distro.setCurrentIndex(max(0, self.distro.findData(current)))
        self.distro.blockSignals(False)

    def _listen_value(self) -> str:
        text = self.listen.currentText().strip()
        for value, label in _LISTEN_CHOICES:
            if text == label:
                return value
        # A partly edited choice: without its description. Other spaces stay, so validate() reports them.
        text = re.sub(r"\s+\(.*$", "", text)
        return ",".join(part.strip() for part in text.split(",") if part.strip()) or "127.0.0.1"

    def _on_idle_toggled(self, on: bool):
        self.idle_stop_minutes.setEnabled(on)
        p = self._profile
        if on and not self._loading and p is not None and p.idle_stop_minutes == 0:
            self.idle_stop_minutes.blockSignals(True)   # ticking starts at the default, not at an old edit
            self.idle_stop_minutes.setValue(DEFAULT_IDLE_MINUTES)
            self.idle_stop_minutes.blockSignals(False)
        self._on_field()

    def _on_field(self, *_):
        if self._loading or self._profile is None:
            return
        p = self._profile
        p.name = self.name.text().strip()
        p.comfy_dir = self.comfy_dir.text().strip()
        p.python = self.python.text().strip()
        p.user = self.user.text().strip()
        try:
            p.port = int(self.port.text())
        except ValueError:
            p.port = 0   # empty while typing; validation reports it
        p.distro = self.distro.currentData() or ""
        p.listen = self._listen_value()
        p.auto_open = self.auto_open.isChecked()
        p.open_rulzflow = self.open_rulzflow.isChecked()
        p.restart_on_crash = self.restart_on_crash.isChecked()
        p.restart_max_tries = self.restart_max_tries.value()
        p.restart_window_minutes = self.restart_window_minutes.value()
        p.idle_stop_minutes = self.idle_stop_minutes.value() if self.idle_stop.isChecked() else 0
        p.log_to_file = self.log_to_file.isChecked()
        if not p.is_windows:
            # Disabled for Windows: the saved choice is kept as it is (it applies again if switched back to WSL).
            p.keep_running = self.keep_running.isChecked()
        p.extra_args = self.extra_args.text()
        p.pre_commands = self.pre_commands.toPlainText()
        p.env = self.env.rows()
        self._show_python_found()
        self.changed.emit()

    def _copy_preview(self):
        QGuiApplication.clipboard().setText(self.preview.toPlainText())

    # -- where ComfyUI runs -------------------------------------------------
    def _on_backend_changed(self, _index: int):
        if self._loading or self._profile is None:
            return
        p = self._profile
        p.backend = self.backend.currentData() or BACKEND_WSL
        self._loading = True
        # The WSL defaults mean nothing on Windows (and the other way round): a field still holding the
        # other side's default is cleared or filled in, anything the user typed stays.
        if p.is_windows:
            if self.comfy_dir.text().strip() == WSL_DEFAULT_DIR:
                self.comfy_dir.setText("")
            if self.python.text().strip() == WSL_DEFAULT_PYTHON:
                self.python.setText("")
        else:
            if not self.comfy_dir.text().strip():
                self.comfy_dir.setText(WSL_DEFAULT_DIR)
            if not self.python.text().strip():
                self.python.setText(WSL_DEFAULT_PYTHON)
        self.keep_running.setChecked(p.keep_running)
        self._apply_backend(p.is_windows)
        self._loading = False
        self._on_field()

    def _apply_backend(self, windows: bool):
        """Show the fields of a WSL or of a Windows configuration."""
        for widget in (self.distro_label, self.distro, self.user_label, self.user, self.pre_commands_label,
                       self.pre_commands, self.env.importer):
            widget.setVisible(not windows)
        self.browse.setVisible(windows)
        self._place_fields(windows)
        self.options.set_windows(windows)
        self.folder_label.setToolTip(_FOLDER_TIP_WINDOWS if windows else _FOLDER_TIP_WSL)
        self.comfy_dir.setPlaceholderText("C:\\ComfyUI" if windows else WSL_DEFAULT_DIR)
        self.python_label.setToolTip(_PYTHON_TIP_WINDOWS if windows else _PYTHON_TIP_WSL)
        self.python.setPlaceholderText("found automatically" if windows else WSL_DEFAULT_PYTHON)
        self.env_card.title_label.setText("Environment" if windows else "Environment inside WSL")
        self.env_hint.setText(_ENV_HINT_WINDOWS if windows else _ENV_HINT_WSL)
        self.env.setToolTip(_ENV_HINT_WINDOWS if windows else "")
        self.preview_label.setText("This is what will run" if windows else "This is what will run inside WSL")
        self.keep_running.setEnabled(not windows)
        self.keep_running.setToolTip(KEEP_RUNNING_WSL_ONLY if windows else KEEP_RUNNING_HELP)
        self.keep_running_hint.setVisible(not windows)
        self._show_python_found()
        if not windows and self._profile is not None and self._distros is None:
            self.distros_wanted.emit()

    def _place_fields(self, windows: bool):
        """Without the distro and the Linux user, Listen on and the folder share one row: no empty cell."""
        cells = (((2, 0), (2, 2)) if windows else ((2, 2), (3, 0)))
        for (row, column), label, field in zip(cells, (self.listen_label, self.folder_label),
                                               (self.listen, self._folder_box)):
            for offset, widget in enumerate((label, field)):
                self._grid.removeWidget(widget)
                self._grid.addWidget(widget, row, column + offset)

    def _show_python_found(self):
        """Under the python field of a Windows configuration: the interpreter a start would use."""
        p = self._profile
        self._python_choice = None
        if p is None or not p.is_windows:
            self.python_found.setVisible(False)
            return
        if winlaunch.on_network_share(p):
            # Not looked up while typing (an unreachable share would freeze the window); the start looks.
            self.python_found.setText("On a network folder: Python is looked for when the server starts.")
            self.python_found.setVisible(True)
            return
        choice = winlaunch.python_for(p)
        self._python_choice = (p.id, p.comfy_dir, p.python), choice
        if choice.found:
            text = f"Found: {choice.path}" + ("  (portable build)" if choice.embedded else "")
        elif not winlaunch.windows_folder(p):
            text = "Not found yet: set the ComfyUI folder."
        else:
            text = winlaunch.python_missing_text(choice, p.python)
        self.python_found.setText(text)
        self.python_found.setVisible(True)

    def python_choice(self, profile: Profile) -> winlaunch.PythonChoice | None:
        """What was just looked up for "Found:", when it was for these very settings: the preview made right
        after it needs the same. Given once only: a later preview looks again, the files may have changed."""
        if self._python_choice is None:
            return None
        (key, choice), self._python_choice = self._python_choice, None
        return choice if key == (profile.id, profile.comfy_dir, profile.python) else None

    def _browse_folder(self):
        start = self.comfy_dir.text().strip().strip('"') or "C:\\"
        folder = QFileDialog.getExistingDirectory(self, "Pick the ComfyUI folder", start)
        if folder:
            self.comfy_dir.setText(folder.replace("/", "\\"))
