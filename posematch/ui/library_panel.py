"""The library panel: pick a saved library, edit its sources, analyse it.

The panel shows state and reports what the user asked for through signals; the window runs the
engine host. While an index run is going every edit is disabled.
"""

from __future__ import annotations

import html
import sqlite3
import threading
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QScrollArea,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from posematch.library import LibraryError, remove_library, remove_source
from posematch.library.check import CheckResult
from posematch.library.datadir import DB_NAME
from posematch.library.index import IndexSummary
from posematch.library.lock import LockHeldError
from posematch.library.store import LibraryInfo, list_libraries

from . import theme
from .dialogs import ConfirmDialog, LibraryDialog
from .errors import HostError
from .names import engine_label
from .new_files import counts_text, unchecked_short, unchecked_text
from .settings import Settings
from .widgets import Button, ElidedLabel, IconButton, ProgressBar, SectionHeader, WrappedLabel

BATCH_REASON = "Off while a batch runs. Stop it in the Batch window, or wait until it has ended."

_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _same_library(a: str | None, b: str | None) -> bool:
    """The store's idea of one name: letters A-Z match in either case, other letters do not."""
    return (a or "").translate(_ASCII_LOWER) == (b or "").translate(_ASCII_LOWER)


def _short_source(kind: str, path: str, suffix: str, fits) -> str:
    """A source line that does not fit, shortened so that the last folder's (or file's) name stays
    whole: folders go from the middle first, then the words around the name. A name that does not
    fit by itself is returned alone, for the view to cut in its middle."""
    trimmed = path.rstrip("\\/")
    cut = max(trimmed.rfind("\\"), trimmed.rfind("/"))
    head, tail = path[:max(cut, 0)], path[max(cut, 0):]
    # The leading folders that can stay, the most first (each ends in its separator).
    heads = [head[: i + 1] for i in range(len(head) - 1, -1, -1) if head[i] in "\\/" and head[:i].strip("\\/")]
    short = "…" + tail if cut >= 0 else path
    lines = [f"{kind}{start}{short}{suffix}" for start in (*heads, "")] + [short + suffix, short]
    return next((line for line in lines if fits(line)), short)


class _SourceDelegate(QStyledItemDelegate):
    """Draws a source shortened for the list's width. The item keeps the whole text, which is also
    what a screen reader says."""

    def initStyleOption(self, option, index) -> None:  # noqa: N802
        super().initStyleOption(option, index)
        parts = index.data(Qt.ItemDataRole.UserRole)
        if not parts or option.widget is None or option.rect.width() <= 0:
            return
        style = option.widget.style()
        area = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, option, option.widget)
        margin = style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, option, option.widget) + 1
        width = area.width() - 2 * margin

        def fits(line: str) -> bool:
            return option.fontMetrics.horizontalAdvance(line) <= width

        if not fits(option.text):
            option.text = _short_source(*parts, fits)


class LibraryPanel(QFrame):
    library_selected = Signal(str)  # the chosen library's name ("" when there is none)
    library_edited = Signal()  # sources were added or removed: saved results must be read again
    analyse_requested = Signal(str)
    stop_requested = Signal()
    removing_changed = Signal(bool)  # a library is being removed in the background, or that ended
    remove_failed = Signal()  # the library is still there; removing_changed(False) came before
    analyse_primary_changed = Signal(bool)  # whether Analyse is the view's main action
    _removed = Signal(object)  # from the removing thread: the exception, or None

    def __init__(self, data_dir: str | Path, settings: Settings, engine_id: str, engine_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._data_dir = Path(data_dir)
        self._settings = settings
        self._engine_id = engine_id
        self._engine_name = engine_name
        self._libraries: list[LibraryInfo] = []
        self._running = False
        self._batch = False  # a batch runs: the libraries stay as they are
        self._remove_thread: threading.Thread | None = None  # remove_library runs here
        self._read_failed = False  # the last refresh could not read the saved libraries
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
        self.combo.setAccessibleName("Library")
        # Its width does not follow the longest library name (the tooltip has the whole name).
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(7)
        self.new_button = Button("New", "secondary", "sm", icon="folder-plus")
        pick.addWidget(self.combo, 1)
        pick.addWidget(self.new_button)
        col.addLayout(pick)

        self.info = WrappedLabel("", "ui", "muted")
        self.hint = WrappedLabel("", "caption", "warn-text")
        self.hint.setVisible(False)
        col.addWidget(self.info)
        col.addWidget(self.hint)

        self.sources = QListWidget()
        self.sources.setObjectName("sourceList")
        self.sources.setAccessibleName("Library folders and files")
        # A long path keeps its own name (_SourceDelegate); the tooltip has all of it.
        self.sources.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.sources.setItemDelegate(_SourceDelegate(self.sources))
        self.sources.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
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

        run = self._run_row = QHBoxLayout()
        self.analyse_button = Button("Analyse", "primary", "md", icon="play")
        self.stop_button = Button("Stop", "secondary", "md", icon="square")
        self.stop_button.setVisible(False)
        run.addWidget(self.analyse_button)
        run.addWidget(self.stop_button)
        self._new_files: CheckResult | None = None
        # The new-files notice takes the rest of the row, and wraps in what it gets.
        self.new_files_note = WrappedLabel("", "caption", "muted")
        run.addWidget(self.new_files_note, 1)
        col.addLayout(run)
        self.unchecked_note = WrappedLabel("", "caption", "warn-text")
        self.unchecked_note.setVisible(False)
        col.addWidget(self.unchecked_note)

        self.progress = ProgressBar(0.0, with_percent=True)
        self.progress.setVisible(False)
        self.current_file = ElidedLabel("", "caption", "faint")
        self.current_file.setVisible(False)
        self.summary = WrappedLabel("", "ui", "muted")
        self.summary.setVisible(False)
        self.message = WrappedLabel("", "ui", "danger-text")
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
        self._removed.connect(self._on_removed, Qt.ConnectionType.QueuedConnection)
        self.refresh()

    def apply_look(self, new: bool) -> None:
        """The old look shows Remove library as a button; the new one keeps it in a menu."""
        pad = 20 if new else 14
        theme.set_margins(self.layout(), pad, pad, pad, pad, 12 if new else 10)
        self.remove_library_button.setVisible(not new)
        self.more_button.setVisible(new)
        self.show_new_files(self._new_files)  # its words differ; sizes the source list too
        self.sources.setMaximumHeight(theme.pick(110, 132))
        self._place_run(new)

    def _place_run(self, new: bool) -> None:
        """The new look has Analyse, its progress and what a run said above the folder list, so they
        are in view at the window's start size; the old look keeps them under the folder buttons.
        Tab follows."""
        col = self.layout()
        block = (self.unchecked_note, self.progress, self.current_file, self.summary, self.message)
        col.removeItem(self._run_row)
        for widget in block:
            col.removeWidget(widget)
        at = col.indexOf(self.sources) if new else col.count() - 1  # (the last item is the stretch)
        col.insertLayout(at, self._run_row)
        for offset, widget in enumerate(block, 1):
            col.insertWidget(at + offset, widget)
        edit = (self.sources, self.add_button, self.remove_source_button, self.remove_library_button)
        run = (self.analyse_button, self.stop_button)
        order = (self.new_button, *run, *edit) if new else (self.new_button, *edit, *run)
        for before, after in zip(order, order[1:]):
            QWidget.setTabOrder(before, after)

    def _size_sources(self) -> None:
        """The old look's left column does not scroll and is tight in a small window: while the
        line about unchecked sources shows, the source list gives it the room."""
        short = not theme.NEW_LOOK and not self.unchecked_note.isHidden()
        self.sources.setMinimumHeight(44 if short else theme.pick(70, 84))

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

    def set_engine(self, engine_id: str, engine_name: str) -> bool:
        """Show the counts of another engine. Returns whether the chosen library changed (it can,
        when the saved libraries could not be read before)."""
        self._engine_id, self._engine_name = engine_id, engine_name
        return self.refresh(notify=False)  # a run the switch ended has saved results since the last reading

    def refresh(self, select: str | None = None, *, notify: bool = True) -> bool:
        """Read the saved libraries again and show them; ``select`` (or the remembered library)
        is chosen. Emits library_selected when the chosen library changes (not when ``notify`` is
        False). Returns whether the chosen library changed. When they cannot be read the reason is
        shown and the list, the chosen library and the remembered one stay as they are."""
        before = self.current_library()
        try:
            self._libraries = list_libraries(self._data_dir) if (self._data_dir / DB_NAME).exists() else []
        except (LibraryError, sqlite3.Error, OSError) as exc:
            self._read_failed = True
            self._show_error(self._problem(exc))
            self._show_info()
            self._sync_buttons()
            return False
        if self._read_failed:
            self._read_failed = False
            self._show_error("")
        self.combo.blockSignals(True)
        self.combo.clear()
        for info in self._libraries:
            self.combo.addItem(info.name, info.name)
        wanted = select or before or self._settings.last_library
        index = self._row_of(wanted)
        if index < 0 and self.combo.count():
            index = 0
        self.combo.setCurrentIndex(index)
        self.combo.blockSignals(False)
        self._show_info()
        self._sync_buttons()
        after = self.current_library()
        if after != before and notify:
            self.library_selected.emit(after or "")
        return after != before

    def _row_of(self, name: str | None) -> int:
        """The row of a library: the same spelling first, else one that differs only in case."""
        if not name:
            return -1
        names = [info.name for info in self._libraries]
        if name in names:
            return names.index(name)
        return next((i for i, other in enumerate(names) if _same_library(other, name)), -1)

    def _problem(self, exc: Exception) -> str:
        """What to show for a failed read or change. SQLite's own words do not name the file."""
        if isinstance(exc, sqlite3.Error):
            return f"The saved libraries in {self._data_dir / DB_NAME} could not be used: {exc}"
        return str(exc)

    def _info(self) -> LibraryInfo | None:
        name = self.current_library()
        return next((i for i in self._libraries if i.name == name), None)

    def _show_info(self) -> None:
        info = self._info()
        self.combo.setToolTip(BATCH_REASON if self._batch else self.current_library() or "")
        self.sources.clear()
        self.hint.setVisible(False)
        if info is None and self._read_failed:
            self.info.setText("The saved libraries could not be read.")
            return
        if info is None:
            self.info.setText("No library yet. Create one from a folder of reference images.")
            return
        done = info.valid_by_engine.get(self._engine_id, 0)
        if info.members:
            self.info.setText(f"{done} of {info.members} analysed for {engine_label(self._engine_name)}")
        elif info.sources:
            self.info.setText("No images listed yet. Press Analyse to find the images in your folders.")
        else:
            self.info.setText("This library has no folders or files. Press Add.")
        for s in info.sources:
            suffix = " (with subfolders)" if s.recursive else ""
            kind = f"{s.kind.capitalize()}: "
            text = f"{kind}{s.path}{suffix}"
            item = QListWidgetItem(text)
            item.setToolTip(text)
            item.setData(Qt.ItemDataRole.UserRole, (kind, str(s.path), suffix))
            self.sources.addItem(item)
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
        if text:
            self._bring_into_view(self.message)

    def _bring_into_view(self, widget: QWidget) -> None:
        """Scroll the column so a line that just appeared can be seen (a short window scrolls it).
        It waits for the layout to have placed the line."""
        def scroll() -> None:
            area = self.parentWidget()
            while area is not None and not isinstance(area, QScrollArea):
                area = area.parentWidget()
            if area is not None and not widget.isHidden():
                area.ensureWidgetVisible(widget, 0, theme.px(8))

        QTimer.singleShot(0, self, scroll)

    def analysed_count(self) -> int:
        """How many images of the chosen library have a saved analysis for the engine."""
        info = self._info()
        return 0 if info is None else info.valid_by_engine.get(self._engine_id, 0)

    def set_batch_running(self, running: bool) -> None:
        """While a batch runs, nothing here changes a library; each control's tooltip says why."""
        self._batch = running
        for widget in (self.new_button, self.add_button, self.remove_source_button,
                       self.remove_library_button, self.analyse_button):
            widget.setToolTip(BATCH_REASON if running else "")
        self.more_button.setToolTip(BATCH_REASON if running else self.more_button.accessibleName())
        self.combo.setToolTip(BATCH_REASON if running else self.current_library() or "")
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        has = self._info() is not None
        idle = not self._running and not self.removing and not self._batch
        self.combo.setEnabled(idle and self.combo.count() > 0)
        self.new_button.setEnabled(idle)
        self.add_button.setEnabled(idle and has)
        self.remove_source_button.setEnabled(idle and has and bool(self.sources.selectedItems()))
        self.remove_library_button.setEnabled(idle and has)
        self.more_button.setEnabled(idle and has)
        self.analyse_button.setEnabled(idle and has)
        self._sync_primary()

    def analyse_is_primary(self) -> bool:
        """Whether Analyse is the view's one primary button. The old look always has it so. The new
        look gives that up when there is no library, or when the check says nothing is new: then the
        button on the empty results is the next step."""
        if not theme.NEW_LOOK:
            return True
        if self._info() is None:
            return False
        found = self._new_files
        nothing_new = (found is not None and not found.new and not found.changed
                       and not found.unchecked and self.analysed_count() > 0)
        return self._running or not nothing_new

    def _sync_primary(self) -> None:
        primary = self.analyse_is_primary()
        self.analyse_button.setVariant("primary" if primary else "secondary")
        self.analyse_primary_changed.emit(primary)

    def _on_combo(self, _index: int) -> None:
        self._show_info()
        self._sync_buttons()
        self.summary.setVisible(False)
        if not self._read_failed:
            self._show_error("")  # it was about the library chosen before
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
        if changed or _same_library(self.current_library(), name):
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
        except (LibraryError, LockHeldError, OSError, sqlite3.Error) as exc:
            self._show_error(self._problem(exc))
            return
        self._show_error("")
        self._reread_after_edit()
        # The pressed button goes off with the selection: say what happened and give the keyboard Add.
        self.summary.setText(f"Removed that {source.kind} from the library. No files were deleted.")
        self.summary.setVisible(True)
        self.add_button.setFocus(Qt.FocusReason.OtherFocusReason)
        self._bring_into_view(self.summary)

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

    @property
    def removing(self) -> bool:
        """True while a library is being removed in the background."""
        return self._remove_thread is not None

    def _remove_library(self, name: str) -> None:
        """Remove a library in a thread (the poses and thumbnails of a large one take a while);
        the rest happens in ``_on_removed`` on the UI thread. Nothing can be edited meanwhile."""
        if self._running or self.removing:
            return
        if self._batch:  # asked for before the batch started
            self._show_error(BATCH_REASON)
            return
        data_dir, remove = self._data_dir, remove_library

        def work() -> None:
            error = None
            try:
                remove(data_dir, name)
            except Exception as exc:  # noqa: BLE001 - every kind is reported by _on_removed
                error = exc
            try:
                self._removed.emit(error)
            except (RuntimeError, TypeError):
                pass  # the panel was deleted while this ran

        self._show_error("")
        self.summary.setText(f"Removing the library \"{name}\"…")
        self.summary.setVisible(True)
        self._remove_thread = threading.Thread(target=work, name="posematch-remove", daemon=False)
        self._sync_buttons()
        self.removing_changed.emit(True)
        try:
            self._remove_thread.start()
        except RuntimeError:  # no more threads: remove it here
            work()

    def _on_removed(self, error: Exception | None) -> None:
        if self._remove_thread is None:
            return  # the window closed and waited for it: nothing to show any more
        self._remove_thread = None
        self.summary.setVisible(False)
        self._sync_buttons()
        self.removing_changed.emit(False)
        if error is not None:
            self._show_error(self._problem(error))
            self.remove_failed.emit()
            return
        self._reread_after_edit()

    def finish_removing(self) -> None:
        """Wait for a removal that is going on (it holds the data lock: it is never cut off). For
        the window's end: its answer is not shown any more."""
        thread, self._remove_thread = self._remove_thread, None
        if thread is not None and thread.ident is not None:  # (None: it could not be started)
            thread.join()

    def _reread_after_edit(self) -> None:
        """Read the libraries again after a removal, with one signal: library_selected (from
        ``refresh``) when another library is chosen now, else library_edited. The window reads the
        references again for either."""
        if not self.refresh():
            self.library_edited.emit()

    # -- analysing --------------------------------------------------------------------------
    def _on_analyse(self) -> None:
        name = self.current_library()
        if name:
            self.analyse_requested.emit(name)

    def is_running(self) -> bool:
        return self._running

    def set_running(self, running: bool) -> None:
        # Analyse and Stop take each other's place: the keyboard goes with it.
        had_focus = self.window().focusWidget() in (self.analyse_button, self.stop_button)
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
            self._bring_into_view(self.current_file)  # with Stop and the bar over it
        self._sync_buttons()
        if had_focus:
            (self.stop_button if running else self.analyse_button).setFocus(Qt.FocusReason.OtherFocusReason)

    def show_progress(self, done: int, total: int, path: str) -> None:
        self.progress.setValue(done / total if total else 1.0)
        self.progress.setLabel(f"{done} of {total}  ·  {100 * done // total if total else 100}%")
        self.current_file.setText(Path(path).name)
        self.current_file.setToolTip(Path(path).name)

    def show_new_files(self, result: CheckResult | None) -> None:
        """What the new-files check found (None: nothing to say)."""
        self._new_files = result
        self.new_files_note.setText("" if result is None else counts_text(result.new, result.changed))
        text = "" if result is None else unchecked_text(result.unchecked)
        # The old look has room for one line only (the tooltip has the whole path). In the new look the
        # path may break after each separator: it has no spaces to wrap at.
        shown = text if theme.NEW_LOOK or result is None else unchecked_short(result.unchecked)
        shown = shown.replace("\\", "\\\u200b").replace("/", "/\u200b")
        self.unchecked_note.setText(shown)
        self.unchecked_note.setToolTip(f"<qt>{html.escape(text)}</qt>" if text else "")
        self.unchecked_note.setVisible(bool(text))
        self._size_sources()
        self._sync_primary()

    def show_summary(self, summary: IndexSummary) -> None:
        a = summary.analysed
        text = (
            f"Analysed now: {a.get('ok', 0)} with a person, {a.get('no_person', 0)} without, "
            f"{a.get('unreadable', 0)} unreadable, "
            f"{a.get('engine_error', 0)} engine {'error' if a.get('engine_error', 0) == 1 else 'errors'}. "
            f"Took {summary.seconds:.1f} s"
        )
        if summary.model_load_s is not None:
            text += f"; the model took {summary.model_load_s:.1f} s to load"
        text += "."
        skipped = self._skipped(summary)
        if summary.to_do == 0 and not summary.stopped:
            files = f"{summary.already_valid} {'file' if summary.already_valid == 1 else 'files'}"
            text = (f"Nothing new to analyse ({files} already analysed)." if skipped
                    else f"Everything was already analysed ({files}).")
        text = " ".join([text, *skipped])
        if summary.stopped:
            text += " Stopped early: press Analyse to continue where it left off."
        self.summary.setText(text)
        self.summary.setVisible(True)
        self.refresh()
        self._bring_into_view(self.summary)

    @staticmethod
    def _skipped(summary: IndexSummary) -> list[str]:
        """Sentences about what the run could not look at (the command line warns about the same)."""
        parts = [f"Not found: {path}. Its files were kept as they were." for path in summary.missing_sources]
        parts += [f"Could not be listed completely: {path} ({problem}). "
                  "The images that were found were added, and files no longer seen were kept."
                  for path, problem in summary.incomplete_sources]
        if summary.not_listed:
            n = summary.not_listed
            parts.append(f"{n} {'file was' if n == 1 else 'files were'} skipped because {'it' if n == 1 else 'they'} could not be reached.")
        if summary.unusable_names:
            names = ", ".join(ascii(Path(p).name)[1:-1] for p in summary.unusable_names[:3])
            more = len(summary.unusable_names) - 3
            parts.append("Skipped, because the name has a character that cannot be saved: "
                         + names + (f" and {more} more" if more > 0 else "") + ". Rename to use.")
        if summary.thumbnails_failed:
            n = summary.thumbnails_failed
            parts.append(f"{n} {'thumbnail' if n == 1 else 'thumbnails'} could not be written; the poses were saved.")
        return parts

    def show_error(self, error: HostError) -> None:
        """An index run failed. A held lock says another analysis is running."""
        if error.kind == "lock_held":
            text = "Another analysis is running on this data folder, for example the command line. Wait for it to finish, then press Analyse."
        else:
            text = f"{error.title}. {error.message}"
        self.refresh()
        self._show_error(text)  # last: a refresh that works again clears the message
