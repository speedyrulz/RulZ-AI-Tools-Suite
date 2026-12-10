"""The dialogs. Every one is shown with ``open()`` and reports through signals, never ``exec()``
(a nested event loop hangs offscreen tests and blocks the engine host's replies)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from posematch import gpu
from posematch.library import LibraryError, add_sources
from posematch.library.store import classify_source

from . import theme
from .errors import HostError
from .settings import THEMES, Settings
from .widgets import Button, Label, Switch

# The engines the settings dialog offers: (registry name, label, needs a card).
ENGINES = (
    ("nlf-l", "NLF (GPU)", True),
    ("rtmw3d-x", "RTMW3D-x (CPU only)", False),
)
PREFERRED_CARD = gpu.PREFERRED_CARD


# The device need of every built-in engine. A name that is not here (fake, an engine added by
# POSEMATCH_EXTRA_ENGINES) keeps the device as it is given.
CPU_ONLY_ENGINES = frozenset({"rtmw3d-x", "rtmw3d-x-flip"})
CARD_ENGINES = frozenset({"nlf-l", "nlf-l-aug5"})


def engine_cpu_only(engine: str) -> bool:
    return engine in CPU_ONLY_ENGINES


def engine_needs_card(engine: str) -> bool:
    """False for an engine that runs on the CPU only."""
    return not engine_cpu_only(engine)


def device_for(engine: str, device: str) -> str:
    """The device an engine really runs on: "cpu" for a CPU-only engine, else the one given."""
    return "cpu" if engine_cpu_only(engine) else device


class BaseDialog(QDialog):
    """A title, a body and a footer of buttons, in the guide's dialog spacing."""

    def __init__(self, title: str, parent: QWidget | None = None, width: int = 460) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(width)
        self.outer = QVBoxLayout(self)
        self.outer.setContentsMargins(int(theme.SPACE["space-5"]), int(theme.SPACE["space-4"]),
                                      int(theme.SPACE["space-5"]), int(theme.SPACE["space-4"]))
        self.outer.setSpacing(int(theme.SPACE["space-3"]))
        self.title_label = Label(title, "dialog-title")
        self.outer.addWidget(self.title_label)
        self.body = QVBoxLayout()
        self.body.setSpacing(int(theme.SPACE["space-2"]))
        self.outer.addLayout(self.body)
        self.footer = QHBoxLayout()
        self.footer.setSpacing(int(theme.SPACE["space-2"]))
        self.footer.addStretch(1)
        self.outer.addLayout(self.footer)

    def add_text(self, text: str, token: str = "muted") -> Label:
        label = Label(text, "ui", token)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(label)
        return label

    def add_button(self, text: str, variant: str = "secondary", icon: str | None = None) -> Button:
        button = Button(text, variant, "md", icon=icon)
        self.footer.addWidget(button)
        return button


class MessageDialog(BaseDialog):
    def __init__(self, title: str, message: str, parent: QWidget | None = None) -> None:
        super().__init__(title, parent)
        self.message = self.add_text(message, "body")
        self.ok_button = self.add_button("Close", "primary")
        self.ok_button.clicked.connect(self.accept)


class ConfirmDialog(BaseDialog):
    """Asks before something is deleted. ``confirmed`` is emitted only on the confirm button."""

    confirmed = Signal()

    def __init__(self, title: str, message: str, confirm_text: str, danger: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(title, parent)
        self.message = self.add_text(message, "body")
        self.cancel_button = self.add_button("Cancel", "ghost")
        self.confirm_button = self.add_button(confirm_text, "danger" if danger else "primary")
        self.cancel_button.clicked.connect(self.reject)
        self.confirm_button.clicked.connect(self._confirm)

    def _confirm(self) -> None:
        self.confirmed.emit()
        self.accept()


class LibraryDialog(BaseDialog):
    """Create a library (a name and folders and files), or add to an existing one (``name`` given).

    Errors (a missing folder, an unsupported file, an empty name) are shown in the dialog.
    ``library_saved(name)`` is emitted once the sources are stored; nothing is scanned or analysed.
    """

    library_saved = Signal(str)

    def __init__(self, data_dir: str | Path, name: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__("Add to the library" if name else "New library", parent, 520)
        self._data_dir = Path(data_dir)
        self._fixed_name = name
        self.picker: QFileDialog | None = None
        self.name_edit = QLineEdit(name or "")
        self.name_edit.setPlaceholderText("Library name")
        self.name_edit.setReadOnly(bool(name))
        self.body.addWidget(Label("Name", "caption", "faint"))
        self.body.addWidget(self.name_edit)

        self.body.addWidget(Label("Folders and files", "caption", "faint"))
        self.path_list = QListWidget()
        self.path_list.setObjectName("sourceList")
        self.path_list.setMinimumHeight(110)
        self.body.addWidget(self.path_list)

        pick = QHBoxLayout()
        self.add_folder_button = Button("Add a folder", "secondary", "sm", icon="folder-plus")
        self.add_files_button = Button("Add files", "secondary", "sm", icon="image-plus")
        self.remove_button = Button("Remove from list", "ghost", "sm", icon="x")
        for b in (self.add_folder_button, self.add_files_button, self.remove_button):
            pick.addWidget(b)
        pick.addStretch(1)
        self.body.addLayout(pick)

        row = QHBoxLayout()
        self.subfolders_switch = Switch("Include subfolders", True)
        row.addWidget(self.subfolders_switch)
        row.addWidget(Label("Include subfolders", "ui", "text"))
        row.addStretch(1)
        self.body.addLayout(row)

        self.error_label = Label("", "ui", "danger-text")
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        self.body.addWidget(self.error_label)

        self.cancel_button = self.add_button("Cancel", "ghost")
        self.create_button = self.add_button("Add" if name else "Create library", "primary")
        self.cancel_button.clicked.connect(self.reject)
        self.create_button.clicked.connect(self.save)
        self.add_folder_button.clicked.connect(self.pick_folder)
        self.add_files_button.clicked.connect(self.pick_files)
        self.remove_button.clicked.connect(self.remove_selected)

    def paths(self) -> list[str]:
        return [self.path_list.item(i).text() for i in range(self.path_list.count())]

    def show_error(self, text: str) -> None:
        self.error_label.setText(text)
        self.error_label.setVisible(bool(text))

    def add_path(self, path: str | Path) -> bool:
        """Add a folder or an image file to the list. A bad path is reported in the dialog."""
        try:
            _kind, absolute = classify_source(path)
        except LibraryError as exc:
            self.show_error(str(exc))
            return False
        if absolute not in self.paths():
            self.path_list.addItem(absolute)
        self.show_error("")
        return True

    def remove_selected(self) -> None:
        for item in self.path_list.selectedItems():
            self.path_list.takeItem(self.path_list.row(item))

    def _open_picker(self, mode: QFileDialog.FileMode, title: str, on_selected: Callable) -> None:
        dialog = QFileDialog(self, title)
        dialog.setFileMode(mode)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        if mode == QFileDialog.FileMode.Directory:
            dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
            dialog.fileSelected.connect(on_selected)
        else:
            dialog.filesSelected.connect(on_selected)
        self.picker = dialog
        dialog.open()

    def pick_folder(self) -> None:
        self._open_picker(QFileDialog.FileMode.Directory, "Choose a folder", self.add_path)

    def pick_files(self) -> None:
        self._open_picker(QFileDialog.FileMode.ExistingFiles, "Choose images",
                          lambda files: [self.add_path(f) for f in files])

    def save(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            self.show_error("Give the library a name.")
            return
        if not self.paths():
            self.show_error("Add at least one folder or image file.")
            return
        try:
            add_sources(self._data_dir, name, self.paths(), self.subfolders_switch.isChecked())
        except (LibraryError, OSError) as exc:
            self.show_error(str(exc))
            return
        self.library_saved.emit(name)
        self.accept()


class VramDialog(BaseDialog):
    """Not enough video memory: the card, what it has and what the engine needs, every card's
    free memory, and a button for each other card. ``use_card(name)`` carries the choice."""

    use_card = Signal(str)

    def __init__(self, error: HostError, parent: QWidget | None = None) -> None:
        super().__init__(error.title, parent, 500)
        self.error = error
        self.add_text(error.message, "body")
        self.card_buttons: dict[str, Button] = {}
        self.cancel_button = self.add_button("Cancel", "ghost")
        self.cancel_button.clicked.connect(self.reject)
        for name, free in (error.cards or ()):
            if error.card_name and (name == error.card_name or error.card_name in name or name in error.card_name):
                continue
            button = self.add_button(f"Use {name}", "primary", icon="cpu")
            button.setToolTip(f"{free} MiB free")
            button.clicked.connect(lambda _c=False, n=name: self._choose(n))
            self.card_buttons[name] = button

    def _choose(self, name: str) -> None:
        self.use_card.emit(name)
        self.accept()


def pick_card(cards, saved: str | None):
    """The card to select: the saved one when it is in the list, else the one whose name contains
    'RTX 4060 Ti', else the first."""
    if not cards:
        return None
    if saved and saved.lower() not in ("cpu", gpu.AUTO_DEVICE):
        low = saved.lower()
        for card in cards:
            if card.name.lower() == low or low in card.name.lower():
                return card
    for card in cards:
        if PREFERRED_CARD.lower() in card.name.lower():
            return card
    return cards[0]


class SettingsDialog(BaseDialog):
    """Engine, card, idle-unload minutes and theme.

    The fields start from what is running (``running``: ``engine``, ``device``, ``idle_minutes``,
    ``theme``), not from the saved file, so pressing Apply changes nothing that was not touched.
    ``applied(changed)`` carries only the fields the user changed; ``values()`` has all four."""

    applied = Signal(dict)
    clear_results_requested = Signal()  # the "Clear saved results" button; the dialog stays open

    def __init__(
        self,
        settings: Settings,
        card_lister: Callable[[], list] | None = None,
        parent: QWidget | None = None,
        running: dict | None = None,
        clear_enabled: bool = True,
    ) -> None:
        super().__init__("Settings", parent, 500)
        run = {"engine": settings.engine, "device": settings.device,
               "idle_minutes": settings.idle_minutes, "theme": settings.theme}
        run.update(running or {})
        self._settings = settings
        self._running = run
        self.cards: list = []
        self.card_error: str | None = None
        self.body.addWidget(Label("Engine", "caption", "faint"))
        self.engine_combo = QComboBox()
        for name, label, _gpu in ENGINES:
            self.engine_combo.addItem(label, name)
        if self.engine_combo.findData(run["engine"]) < 0:
            self.engine_combo.addItem(run["engine"], run["engine"])
        self.engine_combo.setCurrentIndex(self.engine_combo.findData(run["engine"]))
        self.body.addWidget(self.engine_combo)

        self.body.addWidget(Label("Graphics card", "caption", "faint"))
        self.card_combo = QComboBox()
        self.body.addWidget(self.card_combo)
        self.card_note = Label("", "caption", "warn-text")
        self.card_note.setWordWrap(True)
        self.card_note.setVisible(False)
        self.body.addWidget(self.card_note)

        self.body.addWidget(Label("Unload the engine after this many idle minutes", "caption", "faint"))
        self.idle_spin = QSpinBox()
        self.idle_spin.setRange(1, 1440)
        self.idle_spin.setValue(int(run["idle_minutes"]))
        self.idle_spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)  # zero-width buttons in the style sheet; NoButtons squeezes the editor
        self.body.addWidget(self.idle_spin)

        self.body.addWidget(Label("Theme", "caption", "faint"))
        self.theme_combo = QComboBox()
        for mode in THEMES:
            self.theme_combo.addItem(mode.capitalize(), mode)
        self.theme_combo.setCurrentIndex(self.theme_combo.findData(run["theme"]))
        self.body.addWidget(self.theme_combo)

        self.body.addWidget(Label("Saved results", "caption", "faint"))
        self.add_text(
            "The poses and thumbnails saved when libraries were analysed. "
            "Your images are never touched."
        )
        self.clear_button = Button("Clear saved results…", "danger", "sm", icon="trash-2")
        self.clear_button.setEnabled(clear_enabled)
        self.clear_button.clicked.connect(lambda _checked=False: self.clear_results_requested.emit())
        clear_row = QHBoxLayout()
        clear_row.addWidget(self.clear_button)
        clear_row.addStretch(1)
        self.body.addLayout(clear_row)
        self.clear_note = Label("Not while an analysis is running", "caption", "faint")
        self.clear_note.setVisible(not clear_enabled)
        self.body.addWidget(self.clear_note)

        self.cancel_button = self.add_button("Cancel", "ghost")
        self.apply_button = self.add_button("Apply", "primary")
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button.clicked.connect(self.apply)

        self._list_cards(card_lister)
        self.engine_combo.currentIndexChanged.connect(self._engine_changed)
        self._engine_changed()
        self._initial = self.values()  # what the dialog showed when it opened

    def _list_cards(self, lister: Callable[[], list] | None) -> None:
        lister = lister or gpu.list_cards
        try:
            self.cards = list(lister())
        except Exception as exc:  # noqa: BLE001 - the reason is shown; the saved card name is kept
            self.cards = []
            self.card_error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, gpu.GpuError) else str(exc)
        self.card_combo.clear()
        # the card shown: the running one; for an engine that runs on the CPU, the saved one
        running_device = str(self._running["device"])
        saved = running_device if running_device.lower() != "cpu" else self._settings.device
        for card in self.cards:
            self.card_combo.addItem(f"{card.name}  ·  {card.free_mib:,} MiB free", card.name)
        if self.cards:
            chosen = pick_card(self.cards, saved)
            self.card_combo.setCurrentIndex(self.card_combo.findData(chosen.name))
        else:
            keep = saved if saved.lower() != "cpu" else gpu.AUTO_DEVICE
            self.card_combo.addItem(keep, keep)
        if self.card_error:
            self.card_note.setText(f"The cards could not be listed: {self.card_error}. The saved card name is kept.")
            self.card_note.setVisible(True)

    def selected_engine(self) -> str:
        return self.engine_combo.currentData()

    def _needs_card(self) -> bool:
        return engine_needs_card(self.selected_engine())

    def _engine_changed(self) -> None:
        # RTMW3D-x runs on the CPU only: the card list is switched off and the device is "cpu".
        self.card_combo.setEnabled(self._needs_card() and self.card_combo.count() > 0)

    def values(self) -> dict:
        engine = self.selected_engine()
        device = (self.card_combo.currentData() or gpu.AUTO_DEVICE) if self._needs_card() else "cpu"
        return {
            "engine": engine,
            "device": device,
            "idle_minutes": self.idle_spin.value(),
            "theme": self.theme_combo.currentData(),
        }

    def changed(self) -> dict:
        """The fields that differ from what the dialog showed when it opened."""
        now = self.values()
        return {k: v for k, v in now.items() if v != self._initial[k]}

    def apply(self) -> None:
        self.applied.emit(self.changed())
        self.accept()
