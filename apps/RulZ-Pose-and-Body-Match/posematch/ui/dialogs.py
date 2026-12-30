"""The dialogs. Every one is shown with ``open()`` and reports through signals, never ``exec()``
(a nested event loop hangs offscreen tests and blocks the engine host's replies)."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Qt, Signal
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
from posematch.library.datadir import DB_NAME
from posematch.library.store import classify_source, connect

from . import theme
from .errors import HostError
from .names import device_label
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
        self._new = not name
        self.picker: QFileDialog | None = None
        self.name_edit = QLineEdit(name or "")
        self.name_edit.setPlaceholderText("Library name")
        self.name_edit.setReadOnly(bool(name))
        self.name_edit.setAccessibleName("Name")
        if name:
            self.name_edit.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # it cannot be changed here
        self.body.addWidget(Label("Name", "caption", "faint"))
        self.body.addWidget(self.name_edit)

        self.body.addWidget(Label("Folders and files", "caption", "faint"))
        self.path_list = QListWidget()
        self.path_list.setObjectName("sourceList")
        self.path_list.setMinimumHeight(110)
        self.path_list.setAccessibleName("Folders and files")
        self.path_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.path_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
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
        self.name_edit.returnPressed.connect(self.save)
        self.add_folder_button.clicked.connect(self.pick_folder)
        self.add_files_button.clicked.connect(self.pick_files)
        self.remove_button.clicked.connect(self.remove_selected)
        if name:
            self.add_folder_button.setFocus()

    def paths(self) -> list[str]:
        return [self.path_list.item(i).text() for i in range(self.path_list.count())]

    def show_error(self, text: str) -> None:
        self.error_label.setText(text)
        self.error_label.setVisible(bool(text))

    def add_path(self, path: str | Path) -> bool:
        """Add a folder or an image file to the list. A bad path is reported in the dialog."""
        return self._add_path(path, set(self.paths()))

    def _add_path(self, path: str | Path, listed: set[str]) -> bool:
        """``listed`` holds the paths in the list, and gets the new one."""
        try:
            _kind, absolute = classify_source(path)
        except LibraryError as exc:
            self.show_error(str(exc))
            return False
        if absolute not in listed:
            listed.add(absolute)
            self.path_list.addItem(absolute)
            self.path_list.item(self.path_list.count() - 1).setToolTip(absolute)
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
        dialog.finished.connect(lambda _result, d=dialog: self._picker_finished(d))
        dialog.open()

    def _picker_finished(self, dialog: QFileDialog) -> None:
        """Free the picker (a hidden one would live as long as this dialog)."""
        if self.picker is dialog:
            self.picker = None
        dialog.deleteLater()

    def pick_folder(self) -> None:
        self._open_picker(QFileDialog.FileMode.Directory, "Choose a folder", self.add_path)

    def pick_files(self) -> None:
        self._open_picker(QFileDialog.FileMode.ExistingFiles, "Choose images",
                          self.add_files)

    def add_files(self, files: list[str]) -> None:
        """Add every file that can be used and show the reason for each that cannot."""
        listed = set(self.paths())  # read once: thousands of files may be picked together
        problems = [self.error_label.text() for f in files if not self._add_path(f, listed)]
        self.show_error("\n".join(problems))

    def _existing_name(self, name: str) -> str | None:
        """The saved library with this name by the store's rule (letters A-Z match in either case), or None."""
        if not (self._data_dir / DB_NAME).exists():
            return None
        conn = connect(self._data_dir)
        try:
            row = conn.execute("SELECT name FROM libraries WHERE name = ?", (name,)).fetchone()
        finally:
            conn.close()
        return None if row is None else row["name"]

    def save(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            self.show_error("Give the library a name.")
            return
        if not self.paths():
            self.show_error("Add at least one folder or image file.")
            return
        try:
            existing = self._existing_name(name) if self._new else None
            if existing is not None:
                self.show_error(f"There is already a library named \"{existing}\". Choose another name, "
                                "or select it and press Add.")
                return
            add_sources(self._data_dir, name, self.paths(), self.subfolders_switch.isChecked())
        except (LibraryError, OSError) as exc:
            self.show_error(str(exc))
            return
        except sqlite3.Error as exc:
            self.show_error(f"The saved libraries in {self._data_dir / DB_NAME} could not be used: {exc}")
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
        cards = list(error.cards or ())
        full = error.card_name
        exact = any(name == full for name, _free in cards)
        for name, free in cards:
            # The card that is full is not offered. Its name is compared in part only when no card
            # has exactly that name: "RTX 4060" must not hide "RTX 4060 Ti".
            if name == full or (full and not exact and (full in name or name in full)):
                continue
            button = self.add_button(f"Use {name}", "primary", icon="cpu")
            button.setToolTip(f"{free} MiB free")
            button.clicked.connect(lambda _c=False, n=name: self._choose(n))
            self.card_buttons[name] = button

    def _choose(self, name: str) -> None:
        self.use_card.emit(name)
        self.accept()


def pick_card(cards, saved: str | None):
    """The card to select: the saved one (its full name or UUID, then part of its name), else the one whose name contains
    'RTX 4060 Ti', else the first."""
    if not cards:
        return None
    if saved and saved.lower() not in ("cpu", gpu.AUTO_DEVICE):
        low = saved.lower()
        for card in cards:
            if low in (card.name.lower(), card.uuid.lower()):
                return card
        for card in cards:
            if low in card.name.lower():
                return card
    for card in cards:
        if PREFERRED_CARD.lower() in card.name.lower():
            return card
    return cards[0]


class _CardRelay(QObject):
    """Carries card lookup answers from the lookup thread to the UI thread. It lives as long as the
    app, so the thread never holds (and never drops the last reference to) a dialog: a Qt object
    freed from a plain Python thread can crash the process."""

    listed = Signal(object, object, object)  # the dialog's token, the cards (or []), the error (or None)


_relay: _CardRelay | None = None


def _card_relay() -> _CardRelay:
    """The relay, made on first use on the UI thread (dialogs are only built there)."""
    global _relay
    if _relay is None:
        _relay = _CardRelay()
    return _relay


def _lookup_cards(lister: Callable[[], list], token: object, relay: _CardRelay) -> None:
    """The lookup thread: no widget and no dialog is touched here."""
    try:
        cards, error = list(lister()), None
    except Exception as exc:  # noqa: BLE001 - the reason is shown; the saved card name is kept
        cards = []
        error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, gpu.GpuError) else str(exc)
    try:
        relay.listed.emit(token, cards, error)
    except (RuntimeError, TypeError):
        pass  # the app is shutting down


CLEAR_NOT_ANALYSING = "Not while an analysis is running"
CLEAR_NOT_REMOVING = "Not while a library is being removed"
NEW_FILES_LABEL = "Look for new images"
NEW_FILES_HINT = ("Counts new and changed images when you choose a library or come back to the window. "
                  "Nothing is analysed by itself.")


class SettingsDialog(BaseDialog):
    """Engine, card, idle-unload minutes, theme and the new-files check.

    The fields start from what is running (``running``: ``engine``, ``device``, ``idle_minutes``,
    ``theme``, ``check_new_files``), not from the saved file, so pressing Apply changes nothing that
    was not touched.
    ``applied(changed)`` carries only the fields the user changed; ``values()`` has all of them."""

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
               "idle_minutes": settings.idle_minutes, "theme": settings.theme,
               "check_new_files": settings.check_new_files}
        run.update(running or {})
        self._settings = settings
        self._running = run
        self.cards: list = []
        self.card_error: str | None = None
        self._cards_pending = False  # the card lookup (nvidia-smi, in a thread) has not answered yet
        self._closed = False  # a lookup that answers after the dialog closed is dropped
        self.body.addWidget(Label("Engine", "caption", "faint"))
        self.engine_combo = QComboBox()
        self.engine_combo.setAccessibleName("Engine")
        for name, label, _gpu in ENGINES:
            self.engine_combo.addItem(label, name)
        if self.engine_combo.findData(run["engine"]) < 0:
            self.engine_combo.addItem(run["engine"], run["engine"])
        self.engine_combo.setCurrentIndex(self.engine_combo.findData(run["engine"]))
        self.body.addWidget(self.engine_combo)

        self.body.addWidget(Label("Graphics card", "caption", "faint"))
        self.card_combo = QComboBox()
        self.card_combo.setAccessibleName("Graphics card")
        self.body.addWidget(self.card_combo)
        self.card_note = Label("", "caption", "warn-text")
        self.card_note.setWordWrap(True)
        self.card_note.setVisible(False)
        self.body.addWidget(self.card_note)

        self.body.addWidget(Label("Unload the engine after this many idle minutes", "caption", "faint"))
        self.idle_spin = QSpinBox()
        self.idle_spin.setAccessibleName("Unload the engine after this many idle minutes")
        self.idle_spin.setRange(1, 1440)
        self.idle_spin.setValue(int(run["idle_minutes"]))
        self.idle_spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)  # zero-width buttons in the style sheet; NoButtons squeezes the editor
        self.body.addWidget(self.idle_spin)

        self.body.addWidget(Label("Theme", "caption", "faint"))
        self.theme_combo = QComboBox()
        self.theme_combo.setAccessibleName("Theme")
        for mode in THEMES:
            self.theme_combo.addItem(mode.capitalize(), mode)
        self.theme_combo.setCurrentIndex(self.theme_combo.findData(run["theme"]))
        self.body.addWidget(self.theme_combo)

        new_files_row = QHBoxLayout()
        new_files_row.addWidget(Label(NEW_FILES_LABEL, "ui", "text"))
        new_files_row.addStretch(1)
        self.new_files_switch = Switch(NEW_FILES_LABEL, bool(run["check_new_files"]))
        new_files_row.addWidget(self.new_files_switch)
        self.body.addLayout(new_files_row)
        hint = Label(NEW_FILES_HINT, "caption", "faint")
        hint.setWordWrap(True)
        self.body.addWidget(hint)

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
        self.clear_note = Label(CLEAR_NOT_ANALYSING, "caption", "faint")
        self.clear_note.setVisible(not clear_enabled)
        self.body.addWidget(self.clear_note)

        self.cancel_button = self.add_button("Cancel", "ghost")
        self.apply_button = self.add_button("Apply", "primary")
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button.clicked.connect(self.apply)

        self._card_token = object()  # which dialog a relayed answer belongs to
        _card_relay().listed.connect(self._on_relay_listed, Qt.ConnectionType.QueuedConnection)
        self.finished.connect(self._on_finished)
        self._list_cards(card_lister)
        self.engine_combo.currentIndexChanged.connect(self._engine_changed)
        self._engine_changed()
        self._initial = self.values()  # what the dialog showed when it opened

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._fit_height()

    def _fit_height(self) -> None:
        """Qt opens a dialog no taller than two thirds of the screen, which would cut the wrapped
        texts: keep it as tall as they need. (Not in the side panel, which scrolls.)"""
        if self.isWindow():
            self.setMinimumHeight(self.outer.totalHeightForWidth(self.width()))

    def set_clear_enabled(self, enabled: bool, why_not: str = CLEAR_NOT_ANALYSING) -> None:
        """An analysis or a removal started or ended while the dialog is open."""
        self.clear_note.setText(why_not)
        self.clear_button.setEnabled(enabled)
        self.clear_note.setVisible(not enabled)

    def cards_pending(self) -> bool:
        """True until the card lookup has answered."""
        return self._cards_pending

    def _on_finished(self, _result: int = 0) -> None:
        self._closed = True
        try:
            _card_relay().listed.disconnect(self._on_relay_listed)
        except (RuntimeError, TypeError):
            pass  # already disconnected

    def _list_cards(self, lister: Callable[[], list] | None) -> None:
        """Look the cards up in a thread (nvidia-smi can take a while, or hang up to its timeout);
        until it answers, the combo holds the saved card name, so Apply keeps working."""
        lister = lister or gpu.list_cards
        self._cards_pending = True
        self._fill_cards([], None)
        self.card_note.setText("Looking up the graphics cards…")
        self.card_note.setToken("muted")
        self.card_note.setVisible(True)
        # The thread gets the token and the relay, never the dialog (see _CardRelay).
        threading.Thread(target=_lookup_cards, args=(lister, self._card_token, _card_relay()),
                         name="posematch-cards", daemon=True).start()

    def _on_relay_listed(self, token, cards, error) -> None:
        if token is self._card_token:
            self._on_cards_listed(cards, error)

    def _on_cards_listed(self, cards, error) -> None:
        if self._closed or not self._cards_pending:
            return  # the dialog closed before the answer came
        shown = self.values()["device"]
        untouched = shown == self._initial["device"]
        self._cards_pending = False
        self._fill_cards(cards, error)
        self._engine_changed()
        # What the dialog "showed when it opened" now includes the picked card, as it did when the
        # lookup was synchronous; a card the user changed meanwhile stays a change.
        if not untouched:
            return
        running = str(self._running["device"])
        if self.cards and self._needs_card() and running.lower() not in ("cpu", gpu.AUTO_DEVICE):
            try:
                gpu.find_card(running, self.cards)
            except gpu.GpuError:
                # The card in use is gone (or its name no longer fits one card). Another one is
                # shown, so that is a change: Apply switches to it.
                self.card_note.setText(
                    f"{device_label(running)} was not found. Press Apply to use the card shown here.")
                self.card_note.setToken("warn-text")
                self.card_note.setVisible(True)
                return
        self._initial["device"] = self.values()["device"]

    def _fill_cards(self, cards: list, error: str | None) -> None:
        self.cards = list(cards)
        self.card_error = error
        self.card_combo.clear()
        # the card shown: the running one; for an engine that runs on the CPU, the saved one
        running_device = str(self._running["device"])
        saved = running_device if running_device.lower() != "cpu" else self._settings.device
        names = [card.name for card in self.cards]
        for card in self.cards:
            # Two cards of the same name can only be told apart by their UUID.
            device = card.uuid if names.count(card.name) > 1 and card.uuid else card.name
            self.card_combo.addItem(f"{card.name}  ·  {card.free_mib:,} MiB free", device)
        if self.cards:
            chosen = pick_card(self.cards, saved)
            self.card_combo.setCurrentIndex(next(i for i, card in enumerate(self.cards) if card is chosen))
        else:
            keep = saved if saved.lower() != "cpu" else gpu.AUTO_DEVICE
            self.card_combo.addItem(device_label(keep) if keep.lower().startswith("gpu-") else keep, keep)
        if self.card_error:
            self.card_note.setText(f"The cards could not be listed: {self.card_error}. The saved card name is kept.")
            self.card_note.setToken("warn-text")
            self.card_note.setVisible(True)
        elif not self._cards_pending:
            self.card_note.setVisible(False)  # the "looking up" note is done
        if self.isVisible():
            self._fit_height()

    def selected_engine(self) -> str:
        return self.engine_combo.currentData()

    def _needs_card(self) -> bool:
        return engine_needs_card(self.selected_engine())

    def _engine_changed(self) -> None:
        # RTMW3D-x runs on the CPU only: the card list is switched off and the device is "cpu".
        self.card_combo.setEnabled(self._needs_card() and self.card_combo.count() > 0 and not self._cards_pending)

    def values(self) -> dict:
        engine = self.selected_engine()
        device = (self.card_combo.currentData() or gpu.AUTO_DEVICE) if self._needs_card() else "cpu"
        return {
            "engine": engine,
            "device": device,
            "idle_minutes": self.idle_spin.value(),
            "theme": self.theme_combo.currentData(),
            "check_new_files": self.new_files_switch.isChecked(),
        }

    def changed(self) -> dict:
        """The fields that differ from what the dialog showed when it opened."""
        now = self.values()
        return {k: v for k, v in now.items() if v != self._initial[k]}

    def apply(self) -> None:
        self.applied.emit(self.changed())
        self.accept()
