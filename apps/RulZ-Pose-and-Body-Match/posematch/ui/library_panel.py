"""The library panel: pick a saved library, edit its sources, analyse it.

The panel shows state and reports what the user asked for through signals; the window runs the
engine host. While an index run is going every edit is disabled.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPoint, Signal
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QListWidget, QMenu, QVBoxLayout, QWidget

from posematch.library import LibraryError, remove_library, remove_source
from posematch.library.datadir import DB_NAME
from posematch.library.index import IndexSummary
from posematch.library.lock import LockHeldError
from posematch.library.store import LibraryInfo, list_libraries

from . import theme
from .dialogs import ConfirmDialog, LibraryDialog
from .errors import HostError
from .names import engine_label
from .settings import Settings
from .widgets import Button, IconButton, Label, ProgressBar, SectionHeader


class LibraryPanel(QFrame):
    library_selected = Signal(str)  # the chosen library's name ("" when there is none)
    library_edited = Signal()  # sources were added or removed: saved results must be read again
    analyse_requested = Signal(str)
    stop_requested = Signal()

    def __init__(self, data_dir: str | Path, settings: Settings, engine_id: str, engine_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._data_dir = Path(data_dir)
        self._settings = settings
        self._engine_id = engine_id
        self._engine_name = engine_name
        self._libraries: list[LibraryInfo] = []
        self._running = False
        self.dialog: QWidget | None = None  # the dialog that is open, if any

        pad = int(theme.SPACE["space-3.5"])
        col = QVBoxLayout(self)
        col.setContentsMargins(pad, pad, pad, pad)
        col.setSpacing(int(theme.SPACE["space-2.5"]))
        self.header = SectionHeader("Library", "folder")
        # The new look keeps the rare, destructive Remove library in a menu (shown there only).
        self.more_button = IconButton("ellipsis", "More library actions", "sm")
        self.more_button.setVisible(False)
        self.more_button.clicked.connect(self.open_more_menu)
        self.header.addAction(self.more_button)
        self.more_menu: QMenu | None = None
        col.addWidget(self.header)

        pick = QHBoxLayout()
        self.combo = QComboBox()
        self.new_button = Button("New", "secondary", "sm", icon="folder-plus")
        pick.addWidget(self.combo, 1)
        pick.addWidget(self.new_button)
        col.addLayout(pick)

        self.info = Label("", "ui", "muted")
        self.info.setWordWrap(True)
        self.hint = Label("", "caption", "warn-text")
        self.hint.setWordWrap(True)
        self.hint.setVisible(False)
        col.addWidget(self.info)
        col.addWidget(self.hint)

        self.sources = QListWidget()
        self.sources.setObjectName("sourceList")
        self.sources.setMinimumHeight(70)
        self.sources.setMaximumHeight(110)
        col.addWidget(self.sources)

        edit = QHBoxLayout()
        self.add_button = Button("Add", "secondary", "sm", icon="image-plus")
        self.remove_source_button = Button("Remove source", "ghost", "sm", icon="x")
        self.remove_library_button = Button("Remove library", "danger", "sm", icon="trash-2")
        for b in (self.add_button, self.remove_source_button, self.remove_library_button):
            edit.addWidget(b)
        edit.addStretch(1)
        col.addLayout(edit)

        run = QHBoxLayout()
        self.analyse_button = Button("Analyse", "primary", "md", icon="play")
        self.stop_button = Button("Stop", "secondary", "md", icon="square")
        self.stop_button.setVisible(False)
        run.addWidget(self.analyse_button)
        run.addWidget(self.stop_button)
        run.addStretch(1)
        col.addLayout(run)

        self.progress = ProgressBar(0.0, with_percent=True)
        self.progress.setVisible(False)
        self.current_file = Label("", "caption", "faint")
        self.current_file.setVisible(False)
        self.summary = Label("", "ui", "muted")
        self.summary.setWordWrap(True)
        self.summary.setVisible(False)
        self.message = Label("", "ui", "danger-text")
        self.message.setWordWrap(True)
        self.message.setVisible(False)
        for w in (self.progress, self.current_file, self.summary, self.message):
            col.addWidget(w)
        col.addStretch(1)

        self.combo.activated.connect(self._on_combo)
        self.new_button.clicked.connect(self.open_new_dialog)
        self.add_button.clicked.connect(self.open_add_dialog)
        self.remove_source_button.clicked.connect(self.remove_selected_source)
        self.remove_library_button.clicked.connect(self.confirm_remove_library)
        self.analyse_button.clicked.connect(self._on_analyse)
        self.stop_button.clicked.connect(self.stop_requested)
        self.sources.itemSelectionChanged.connect(self._sync_buttons)
        self.refresh()

    def apply_look(self, new: bool) -> None:
        """The old look shows Remove library as a button; the new one keeps it in a menu."""
        pad = 20 if new else 14
        theme.set_margins(self.layout(), pad, pad, pad, pad, 12 if new else 10)
        self.remove_library_button.setVisible(not new)
        self.more_button.setVisible(new)
        self.sources.setMinimumHeight(theme.pick(70, 84))
        self.sources.setMaximumHeight(theme.pick(110, 132))

    def open_more_menu(self) -> None:
        """The new look's menu of library actions."""
        menu = QMenu(self)
        remove = menu.addAction("Remove library…")
        remove.setEnabled(self.remove_library_button.isEnabled())
        remove.triggered.connect(lambda _checked=False: self.confirm_remove_library())
        menu.aboutToHide.connect(menu.deleteLater)
        self.more_menu = menu
        menu.popup(self.more_button.mapToGlobal(QPoint(0, self.more_button.height())))

    # -- state ------------------------------------------------------------------------------
    def current_library(self) -> str | None:
        data = self.combo.currentData()
        return data or None

    def set_engine(self, engine_id: str, engine_name: str) -> None:
        self._engine_id, self._engine_name = engine_id, engine_name
        self._show_info()

    def refresh(self, select: str | None = None, *, notify: bool = True) -> bool:
        """Read the saved libraries again and show them; ``select`` (or the remembered library)
        is chosen. Emits library_selected when the chosen library changes (not when ``notify`` is
        False). Returns whether the chosen library changed."""
        before = self.current_library()
        try:
            self._libraries = list_libraries(self._data_dir) if (self._data_dir / DB_NAME).exists() else []
            error = ""
        except LibraryError as exc:
            self._libraries, error = [], str(exc)
        self.combo.blockSignals(True)
        self.combo.clear()
        for info in self._libraries:
            self.combo.addItem(info.name, info.name)
        wanted = select or before or self._settings.last_library
        index = self.combo.findData(wanted) if wanted else -1
        if index < 0 and self.combo.count():
            index = 0
        self.combo.setCurrentIndex(index)
        self.combo.blockSignals(False)
        if error:
            self._show_error(error)
        self._show_info()
        self._sync_buttons()
        after = self.current_library()
        if after != before and notify:
            self.library_selected.emit(after or "")
        return after != before

    def _info(self) -> LibraryInfo | None:
        name = self.current_library()
        return next((i for i in self._libraries if i.name == name), None)

    def _show_info(self) -> None:
        info = self._info()
        self.sources.clear()
        self.hint.setVisible(False)
        if info is None:
            self.info.setText("No library yet. Create one from a folder of reference images.")
            return
        done = info.valid_by_engine.get(self._engine_id, 0)
        self.info.setText(f"{done} of {info.members} analysed for {engine_label(self._engine_name)}")
        for s in info.sources:
            suffix = " (with subfolders)" if s.recursive else ""
            self.sources.addItem(f"{s.kind}: {s.path}{suffix}")
        others = sorted(e for e, n in info.valid_by_engine.items() if e != self._engine_id and n)
        if done == 0 and others:
            self.hint.setText(
                "This library was analysed for another engine. Run Analyse to use it with this engine; "
                "the other results are kept."
            )
            self.hint.setVisible(True)

    def _show_error(self, text: str) -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))

    def _sync_buttons(self) -> None:
        has = self._info() is not None
        idle = not self._running
        self.combo.setEnabled(idle and self.combo.count() > 0)
        self.new_button.setEnabled(idle)
        self.add_button.setEnabled(idle and has)
        self.remove_source_button.setEnabled(idle and has and bool(self.sources.selectedItems()))
        self.remove_library_button.setEnabled(idle and has)
        self.more_button.setEnabled(idle and has)
        self.analyse_button.setEnabled(idle and has)

    def _on_combo(self, _index: int) -> None:
        self._show_info()
        self._sync_buttons()
        self.summary.setVisible(False)
        self.library_selected.emit(self.current_library() or "")

    # -- editing ----------------------------------------------------------------------------
    def _open(self, dialog: QWidget) -> None:
        self.dialog = dialog
        dialog.finished.connect(lambda _result, d=dialog: self._dialog_finished(d))
        dialog.open()

    def _dialog_finished(self, dialog: QWidget) -> None:
        """A dialog ended: free it (a hidden dialog with a parent would live as long as the panel)."""
        if self.dialog is dialog:
            self.dialog = None
        dialog.deleteLater()

    def open_new_dialog(self) -> None:
        dialog = LibraryDialog(self._data_dir, parent=self)
        dialog.library_saved.connect(self._saved)
        self._open(dialog)

    def open_add_dialog(self) -> None:
        name = self.current_library()
        if name:
            dialog = LibraryDialog(self._data_dir, name, parent=self)
            dialog.library_saved.connect(self._saved)
            self._open(dialog)

    def _saved(self, name: str) -> None:
        self.summary.setVisible(False)
        self._show_error("")
        changed = self.refresh(select=name, notify=False)
        # One signal, so the window reads the references once and writes its settings once:
        # library_selected reloads and remembers the library; library_edited only reloads.
        if changed or self.current_library() == name:
            self.library_selected.emit(self.current_library() or "")
        else:
            self.library_edited.emit()

    def remove_selected_source(self) -> None:
        info, items = self._info(), self.sources.selectedItems()
        if info is None or not items:
            return
        source = info.sources[self.sources.row(items[0])]
        try:
            remove_source(self._data_dir, info.name, source.path)
        except (LibraryError, LockHeldError, OSError) as exc:
            self._show_error(str(exc))
            return
        self._show_error("")
        self.refresh()
        self.library_edited.emit()

    def confirm_remove_library(self) -> None:
        name = self.current_library()
        if not name:
            return
        dialog = ConfirmDialog(
            "Remove this library?",
            f"The library \"{name}\" and its saved results will be forgotten. Your image files are "
            "not touched: nothing is deleted, moved or changed in your folders.",
            "Remove library", danger=True, parent=self,
        )
        dialog.confirmed.connect(lambda: self._remove_library(name))
        self._open(dialog)

    def _remove_library(self, name: str) -> None:
        try:
            remove_library(self._data_dir, name)
        except (LibraryError, LockHeldError, OSError) as exc:
            self._show_error(str(exc))
            return
        self.summary.setVisible(False)
        self._show_error("")
        self.refresh()
        self.library_edited.emit()

    # -- analysing --------------------------------------------------------------------------
    def _on_analyse(self) -> None:
        name = self.current_library()
        if name:
            self.analyse_requested.emit(name)

    def is_running(self) -> bool:
        return self._running

    def set_running(self, running: bool) -> None:
        self._running = running
        self.analyse_button.setVisible(not running)
        self.stop_button.setVisible(running)
        self.stop_button.setEnabled(True)
        self.progress.setVisible(running)
        self.current_file.setVisible(running)
        if running:
            self.progress.setValue(0.0)
            self.progress.setLabel("starting")
            self.current_file.setText("")
            self.summary.setVisible(False)
            self._show_error("")
        self._sync_buttons()

    def show_progress(self, done: int, total: int, path: str) -> None:
        self.progress.setValue(done / total if total else 1.0)
        self.progress.setLabel(f"{done} of {total}  ·  {round(100 * done / total) if total else 100}%")
        self.current_file.setText(Path(path).name)

    def show_summary(self, summary: IndexSummary) -> None:
        a = summary.analysed
        text = (
            f"Analysed now: {a.get('ok', 0)} with a person, {a.get('no_person', 0)} without, "
            f"{a.get('unreadable', 0)} unreadable, {a.get('engine_error', 0)} engine errors. "
            f"Took {summary.seconds:.1f} s"
        )
        if summary.model_load_s is not None:
            text += f"; the model took {summary.model_load_s:.1f} s to load"
        text += "."
        if summary.to_do == 0 and not summary.stopped:
            text = f"Everything was already analysed ({summary.already_valid} files)."
        if summary.stopped:
            text += " Stopped early: press Analyse to continue where it left off."
        self.summary.setText(text)
        self.summary.setVisible(True)
        self.refresh()

    def show_error(self, error: HostError) -> None:
        """An index run failed. A held lock says another analysis is running."""
        if error.kind == "lock_held":
            text = "Another analysis is running on this data folder, for example the command line. Wait for it to finish, then press Analyse."
        else:
            text = f"{error.title}. {error.message}"
        self._show_error(text)
        self.refresh()
