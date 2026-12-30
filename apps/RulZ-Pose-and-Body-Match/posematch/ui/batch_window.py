"""The Batch window: many input images, each matched against the chosen library, the picks saved in
one go (docs/library.md section 15).

One non-modal window, made when it is first opened and kept after it is closed. The batch itself
runs on the host's engine thread; the rows are ``batch_list.py``; which files are saved under which
names is ``batch.py``. Closing this window never stops a batch: the main window's note then shows
how far it is. Closing the main window asks first, then stops it (``shutdown``). Once it has ended,
closing the main window, Start again and Clear ask while there are picks that no save has written.
"""

from __future__ import annotations

import dataclasses
import itertools
import os
from collections import Counter
from typing import TYPE_CHECKING

from PySide6.QtCore import QMimeData, QPoint, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QMenu,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
)

from posematch.batch import BatchSettings
from posematch.imageio import SUPPORTED_EXTENSIONS
from posematch.library.store import is_supported
from posematch.query_options import adjust_query, effective_ignored

from . import handover, theme
from .batch import pick_items
from .batch_list import BatchList
from .compare import CompareContext, CompareWindow
from .dialogs import ConfirmDialog
from .errors import HostError
from .names import engine_label
from .shortlist import ALREADY_SAVING, SAVE_FLIPPED_TEXT, STOP_TEXT
from .widgets import Button, Label, ProgressBar, Stepper, Switch, WrappedLabel

if TYPE_CHECKING:
    from .main_window import MainWindow

TITLE = "Batch match"
TOP_N_MAX = 10
SETTINGS_SENTENCE = "Uses the main window's sliders and options as they are when you press Start."
EMPTY_TEXT = "Drop images here, or press Add images."
ADD_WHILE_RUNNING = ("A batch is running, so no images can be added. Stop it first, or wait until it "
                     "has ended.")
CLOSE_HINT = "You can close this window: the batch goes on, and the main window shows how far it is."
SAVE_WHILE_RUNNING = "Save picks when the batch has ended."
SAVE_WHILE_MATCHING = "Save picks when the other person has been matched."
START_TEXT, AGAIN_TEXT = "Start", "Start again"
AGAIN_HINT = "Start again matches every image anew and picks every match."
NOT_STARTED = "The batch could not be started: an analysis or another batch is still running."
NOT_REACHED = "Not matched: the batch ended before this image."
# What a row without a match counts as, in the sentence at the end.
_REASONS = {
    "no_person": "no person found",
    "not_enough_body": "not enough of the body visible",
    "unreadable": "unreadable",
    "engine_error": "engine error",
    "ok": "no match passes the filters",
}


def _count(number: int, one: str, many: str) -> str:
    return f"{number} {one if number == 1 else many}"


def _match_key(rank: int, entry) -> tuple[int, str, bool]:
    """What tells one saved match of an input from another (another person can give others)."""
    return rank, entry.path, entry.mirrored


class BatchWindow(QDialog):
    running_changed = Signal(bool)  # a batch started, or ended in any way

    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._window = window
        self.setWindowTitle(TITLE)
        self.setWindowFlags(Qt.WindowType.Window)
        self.setModal(False)
        self.setAcceptDrops(True)
        self.setMinimumSize(900, 600)
        self.resize(1100, 720)

        self.running = False
        self.compare: CompareWindow | None = None
        self.file_dialog: QFileDialog | None = None
        self.menu: QMenu | None = None
        self.discard_dialog: ConfirmDialog | None = None  # before unsaved picks are replaced or cleared
        self._tokens = itertools.count(1)
        self._token = 0  # of the batch whose rows are shown
        self._settings: BatchSettings | None = None  # as that batch was started
        self._engine: tuple[str, bool] = ("", True)  # its engine id and has_joint_conf
        self._ending = ""  # "finished", "stopped" or "failed" once it has ended
        self._stop_save = None  # the stop event of the save going on here
        self._main_note = ""  # what this window last wrote in the main window's note
        self._drag_waiting: str | None = None  # a flipped drag that found its copy not ready yet
        self._closed = False
        self._after_stop = None  # where Qt put the keyboard when the pressed Stop went off

        self._build()
        self._connect()
        theme.adopt(self)
        self.restyle()
        self.sync()

    # -- building ---------------------------------------------------------------------------
    def _build(self) -> None:
        col = QVBoxLayout(self)
        theme.set_margins(col, 16, 14, 16, 14, 10)

        top = QHBoxLayout()
        theme.set_margins(top, 0, 0, 0, 0, 8)
        self.count_label = Label("", "card-title")
        self.add_button = Button("Add images", "secondary", "sm", icon="image-plus")
        self.clear_button = Button("Clear", "ghost", "sm", icon="x")
        self.top_n_spin = QSpinBox()
        self.top_n_spin.setRange(1, TOP_N_MAX)
        self.top_n_spin.setValue(self._window.settings.batch_top_n)
        self.top_n_spin.setAccessibleName("Matches per image")
        self.top_n_spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        self.top_n_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.top_n_stepper = Stepper(self.top_n_spin, "Matches per image")
        top.addWidget(self.count_label)
        top.addSpacing(theme.px(8))
        top.addWidget(self.add_button)
        top.addWidget(self.clear_button)
        top.addStretch(1)
        top.addWidget(Label("Matches per image", "ui", "text"))
        top.addWidget(self.top_n_stepper)
        col.addLayout(top)

        self.library_note = WrappedLabel("", "ui", "muted")
        col.addWidget(self.library_note)
        self.notice = WrappedLabel("", "ui", "warn-text")
        col.addWidget(self.notice)

        run = QVBoxLayout()
        theme.set_margins(run, 0, 0, 0, 0, 4)
        row = QHBoxLayout()
        theme.set_margins(row, 0, 0, 0, 0, 8)
        self.start_button = Button(START_TEXT, "primary", "md", icon="play")
        self.stop_button = Button("Stop", "secondary", "md", icon="square")
        self.progress = ProgressBar(0.0, with_percent=True)
        row.addWidget(self.start_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.progress, 1)
        row.addStretch(0)
        run.addLayout(row)
        self.start_hint = WrappedLabel("", "caption", "muted")
        run.addWidget(self.start_hint)
        col.addLayout(run)

        self.error_note = WrappedLabel("", "ui", "danger-text")
        self.summary = WrappedLabel("", "ui", "text")
        col.addWidget(self.error_note)
        col.addWidget(self.summary)

        self.list = BatchList()
        self.list.marks_provider = lambda: self._window.shortlist.store.marks
        self.empty = Label(EMPTY_TEXT, "ui", "muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.list)
        col.addWidget(self.stack, 1)

        self.footer = QHBoxLayout()
        theme.set_margins(self.footer, 0, 0, 0, 0, 8)
        self.picked_label = Label("", "ui", "text")
        self.pick_all_button = Button("Pick all", "secondary", "sm")
        self.leave_all_button = Button("Leave out all", "secondary", "sm")
        self.flip_label = Label(SAVE_FLIPPED_TEXT, "ui", "text")
        self.flip_switch = Switch(SAVE_FLIPPED_TEXT, self._window.settings.save_flipped)
        self.stop_save_button = Button(STOP_TEXT, "secondary", "md", icon="square")
        self.save_button = Button("Save picks", "secondary", "md", icon="save")
        self.footer.addWidget(self.picked_label)
        self.footer.addSpacing(theme.px(8))
        self.footer.addWidget(self.pick_all_button)
        self.footer.addWidget(self.leave_all_button)
        self.footer.addStretch(1)
        self.footer.addWidget(self.flip_label)
        self.footer.addWidget(self.flip_switch)
        self.footer.addSpacing(theme.px(8))
        self.footer.addWidget(self.stop_save_button)
        self.footer.addWidget(self.save_button)
        col.addLayout(self.footer)
        self.save_hint = WrappedLabel("", "caption", "muted")
        self.save_hint.setAlignment(Qt.AlignmentFlag.AlignRight)
        col.addWidget(self.save_hint)
        self.save_note = WrappedLabel("", "ui", "muted")
        col.addWidget(self.save_note)
        self.stop_save_button.setVisible(False)
        self.notice.setVisible(False)
        self.save_note.setVisible(False)

    def _connect(self) -> None:
        self.add_button.clicked.connect(self.browse)
        self.clear_button.clicked.connect(self.ask_clear)
        self.top_n_spin.valueChanged.connect(self._on_top_n)
        self.start_button.clicked.connect(self.ask_start)
        self.stop_button.clicked.connect(self.stop)
        self.pick_all_button.clicked.connect(lambda _checked=False: self.pick_all(True))
        self.leave_all_button.clicked.connect(lambda _checked=False: self.pick_all(False))
        self.flip_switch.toggled.connect(self._on_flip)
        self.save_button.clicked.connect(self.ask_save)
        self.stop_save_button.clicked.connect(self.stop_saving)
        self.list.picks_changed.connect(self._sync_footer)
        self.list.person_chosen.connect(self.choose_person)
        self.list.open_requested.connect(self.open_compare)

        host = self._window.host
        host.batch_row.connect(self._on_row)
        host.batch_progress.connect(self._on_progress)
        host.batch_finished.connect(self._on_finished)
        host.batch_failed.connect(self._on_failed)
        host.batch_ranked.connect(self._on_ranked)
        host.batch_rank_failed.connect(self._on_rank_failed)
        self._window.shortlist.store.changed.connect(self.list.viewport().update)
        self._window.shortlist.save_flipped_changed.connect(self.flip_switch.setChecked)
        self._window.flipped_copies.ready.connect(self._on_flipped_ready)
        self._window.flipped_copies.failed.connect(self._on_flipped_failed)
        self._window.library_panel.library_selected.connect(self.sync)
        self._window.library_panel.library_edited.connect(self.sync)

    # -- the inputs ---------------------------------------------------------------------------
    def open_with(self, paths: list[str], left_out: int = 0) -> None:
        """Show the window and add ``paths``; ``left_out`` is how many dropped files are no images."""
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
        if paths or left_out:
            self.take(paths, left_out)

    def take(self, paths: list[str], left_out: int = 0) -> None:
        if self.running:
            self._notice(ADD_WHILE_RUNNING)
            return
        _added, already = self.list.batch.add(paths)
        said = []
        if left_out:
            what = _count(left_out, "file that is not an image was", "files that are not images were")
            said.append(f"{what} left out.")
        if already:
            said.append(f"{_count(already, 'image was', 'images were')} in the list already.")
        self._notice(" ".join(said))
        self.sync()

    def add_files(self, files: list[str]) -> None:
        usable = [f for f in files if os.path.isfile(f) and is_supported(f)]
        self.take(usable, len(files) - len(usable))

    def browse(self) -> None:
        patterns = " ".join("*" + ext for ext in SUPPORTED_EXTENSIONS)
        dialog = QFileDialog(self, "Add images")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFiles)
        dialog.setNameFilter(f"Images ({patterns})")
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.filesSelected.connect(self.add_files)
        dialog.finished.connect(lambda _result, d=dialog: self._dialog_finished(d))
        self.file_dialog = dialog
        dialog.open()

    def _dialog_finished(self, dialog: QFileDialog) -> None:
        if self.file_dialog is dialog:
            self.file_dialog = None
        dialog.deleteLater()

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.source() is None and any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        files = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if files and event.source() is None:  # (not a result dragged out of this app)
            event.acceptProposedAction()
            self.add_files(files)

    # -- picks that no save has written ---------------------------------------------------------
    def unsaved_words(self) -> str:
        """"2 images have matches that are not saved.", "" when every pick has been saved."""
        number = sum(
            1 for item in self.list.batch.items if item.row is not None and any(
                rank not in item.left_out and _match_key(rank, entry) not in item.saved
                for rank, entry in enumerate(item.row.entries, 1)))
        if not number:
            return ""
        return f"{_count(number, 'image has', 'images have')} matches that are not saved."

    def _unless_unsaved(self, title: str, then_what: str, confirm_text: str, action) -> None:
        """Do ``action``, asking first when it would lose picks that are not saved."""
        unsaved = self.unsaved_words()
        if not unsaved:
            action()
            return
        if self.discard_dialog is not None:
            return
        dialog = ConfirmDialog(title, f"{unsaved} {then_what}", confirm_text, danger=True, parent=self)

        def finished(_result: int) -> None:
            self.discard_dialog = None
            dialog.deleteLater()

        dialog.finished.connect(finished)
        dialog.accepted.connect(action)
        self.discard_dialog = dialog
        dialog.open()

    def ask_start(self) -> None:
        if self.running or self.why_not():
            self.sync()
            return
        self._unless_unsaved("Start again without saving?", "Starting again replaces them.",
                             "Start without saving", self.start)

    def ask_clear(self) -> None:
        if not self.running:
            self._unless_unsaved("Clear without saving?", "Clearing removes them.",
                                 "Clear without saving", self.clear)

    def clear(self) -> None:
        if self.running:
            return
        self._window.host.forget_batch()
        self._clear_compare()
        self.list.batch.clear()
        self.list.inputs.forget()
        self._ending = ""
        self.error_note.setText("")
        self._notice("")
        self._say_saving("")
        self.sync()

    def _notice(self, text: str) -> None:
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def _on_top_n(self, value: int) -> None:
        self._window.settings.batch_top_n = value
        self._window._save_settings()

    # -- starting and stopping ------------------------------------------------------------------
    def batch_settings(self) -> BatchSettings:
        """THE ONE PLACE where a batch's settings are made: what the main window shows at the moment
        Start is pressed."""
        controls = self._window.controls
        hidden = self._window.shortlist.store.marks.keys("hidden")
        group, group_limit = controls.grouping()
        return BatchSettings(
            weights=controls.weights(), allow_mirror=controls.allow_mirror(),
            everyone=controls.check_everyone(), query=controls.query_options(),
            filters=dataclasses.replace(controls.view_filters(), hidden=hidden),
            top_n=self.top_n_spin.value(), group=group, group_limit=float(group_limit),
        )

    def why_not(self) -> str:
        """Why Start is off, "" when it can be pressed."""
        window = self._window
        panel = window.library_panel
        if window.clearing:
            return "Saved results are being cleared. Start when that has ended."
        if panel.removing:
            return "A library is being removed. Start when that has ended."
        if panel.is_running() or window.host.index_running:
            return "An analysis is running. Start when it has ended."
        if not panel.current_library():
            return "Choose or create a library in the main window."
        if not panel.analysed_count():
            return "The library has no analysed images. Press Analyse in the main window."
        if not self.list.batch.items:
            return "Add images to match."
        return ""

    def start(self) -> None:
        if self.running or self.why_not():
            self.sync()
            return
        host = self._window.host
        settings = self.batch_settings()
        before, self._token = self._token, next(self._tokens)
        library = self._window.library_panel.current_library()
        if not host.start_batch(self._token, library, self.list.batch.paths(), settings):
            self._token = before
            self._notice(NOT_STARTED)
            return
        self.running, self._ending = True, ""
        self._settings, self._engine = settings, (host.engine_id, host.has_joint_conf)
        for item in self.list.batch.items:
            item.row, item.in_batch, item.waiting = None, True, "Waiting…"
            item.left_out, item.asked, item.note, item.unreached = set(), None, "", False
        self.list.top_n, self.list.rankable, self.list.column = settings.top_n, True, 0
        self.list.thumbs.forget_missing()
        self.list.inputs.renew()
        self._clear_compare()
        self.error_note.setText("")
        self._notice("")
        self._say_saving("")
        self.progress.setValue(0.0)
        self.progress.setLabel(f"0 of {len(self.list.batch.items)}")
        self.stop_button.setEnabled(True)
        self.list.batch.changed()
        self.list.doItemsLayout()
        self.list.scrollToTop()
        self.running_changed.emit(True)
        self.sync()

    def stop(self) -> None:
        if self.running:
            self._window.host.stop_batch()
            had_focus = self.focusWidget() is self.stop_button
            self.stop_button.setEnabled(False)  # the image being analysed is finished
            self._after_stop = self.focusWidget() if had_focus else None
            self.progress.setLabel("Stopping after this image…")

    def _mine(self, token) -> bool:
        return not self._closed and token == self._token

    def _done(self) -> int:
        return sum(1 for item in self.list.batch.items if item.row is not None)

    def _on_row(self, token, index: int, row) -> None:
        if not self._mine(token) or not 0 <= index < len(self.list.batch.items):
            return
        self.list.batch.items[index].row = row
        self.list.batch.changed(index)
        self._sync_footer()

    def _on_progress(self, token, done: int, total: int) -> None:
        if not self._mine(token):
            return
        self.progress.setValue(done / total if total else 1.0)
        if self.stop_button.isEnabled():
            self.progress.setLabel(f"{done} of {total}")
        if not self.isVisible():
            self._tell_progress()

    def _on_finished(self, token, summary) -> None:
        if self._mine(token):
            self._end("stopped" if summary.stopped else "finished")
            if not self.isVisible():
                self._tell_main("muted", f"Batch: {self.summary_text()} Press Batch to see it.")

    def _on_failed(self, token, error: HostError) -> None:
        if self._mine(token):
            self.error_note.setText(f"{error.title}. {error.message}")
            self._end("failed")
            if not self.isVisible():
                self._tell_main("error", f"The batch failed. {error.title}. Press Batch to see it.")

    def _end(self, how: str) -> None:
        self.running, self._ending = False, how
        for index, item in enumerate(self.list.batch.items):
            if item.in_batch and item.row is None:
                item.waiting, item.unreached = NOT_REACHED, True
                self.list.batch.changed(index)
        self.running_changed.emit(False)
        self.sync()

    def summary_text(self) -> str:
        """How the batch went: how many matched, how many not and why."""
        if not self._ending:
            return ""
        batch = [item for item in self.list.batch.items if item.in_batch]
        rows = [item.row for item in batch if item.row is not None]
        matched = sum(1 for row in rows if row.entries)
        reasons = Counter(row.status for row in rows if not row.entries)
        text = f"{matched} matched, {len(rows) - matched} not"
        if reasons:
            text += " (" + ", ".join(f"{n} {_REASONS[status]}" for status, n in reasons.items()) + ")"
        start = {"finished": "Finished.", "stopped": f"Stopped after {len(rows)} of {len(batch)}.",
                 "failed": f"Ended by an error after {len(rows)} of {len(batch)}."}[self._ending]
        return f"{start} {text}." if rows else start

    # -- what the main window says ----------------------------------------------------------------
    def library_changed(self) -> None:
        """The library was changed or another one chosen, or the engine: the reference set is let
        go, so no row can be matched again."""
        if self._closed:
            return
        self._window.host.forget_batch()
        self.list.rankable = False
        for item in self.list.batch.items:
            item.asked = None
        self._clear_compare()
        self.list.batch.changed()
        self.sync()

    def _tell_main(self, tone: str, text: str, *, stay: bool = False) -> None:
        if stay and self._window.error_shown():
            return  # an error can be read before the progress goes on over it
        self._window.show_note(tone, text, stay=stay)
        self._main_note = text

    def _tell_progress(self) -> None:
        self._tell_main("muted", f"Batch: {self._done()} of {len(self.list.batch.items)} done. "
                                 "Press Batch to see it.", stay=True)

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        if not event.spontaneous() and not self._closed and self.running:
            self._tell_progress()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._main_note and self._window.note.toolTip() == self._main_note and self._window.note.text():
            self._window._clear_note()
        self._main_note = ""
        self.sync()

    def shutdown(self) -> None:
        """The app is closing: the batch stops, and nothing that still arrives does anything here."""
        self._closed = True
        if self.running:
            self._window.host.stop_batch()
            self.running = False
        self._window.host.forget_batch()
        self.list.inputs.close()
        if self.compare is not None:
            self.compare.close()
        self.hide()

    # -- showing the state ---------------------------------------------------------------------
    def sync(self, *_args) -> None:
        """Set every control as things are now."""
        if self._closed:
            return
        # Start and Stop take each other's place: the keyboard goes with it.
        had_focus = self.focusWidget() in (self.start_button, self.stop_button)
        if not self.running and self._after_stop is not None:
            had_focus = had_focus or self.focusWidget() is self._after_stop  # not moved on since Stop
            self._after_stop = None
        items = self.list.batch.items
        panel = self._window.library_panel
        library = panel.current_library()
        self.count_label.setText(_count(len(items), "image", "images") if items else "No images yet")
        if library:
            analysed = _count(panel.analysed_count(), "analysed image", "analysed images")
            name = f"Library: {library} ({analysed}, {engine_label(self._window.engine)}). "
        else:
            name = "No library chosen. "
        self.library_note.setText(name + SETTINGS_SENTENCE)
        self.stack.setCurrentIndex(1 if items else 0)

        reason = "" if self.running else self.why_not()
        results = any(item.row is not None for item in items)
        self.add_button.setEnabled(not self.running)
        self.add_button.setToolTip(ADD_WHILE_RUNNING if self.running else "")
        self.clear_button.setEnabled(bool(items) and not self.running)
        self.top_n_spin.setEnabled(not self.running)
        self.top_n_stepper.restyle()
        self.start_button.setEnabled(not self.running and not reason)
        self.start_button.setVariant("secondary" if results else "primary")
        self.start_button.setText(AGAIN_TEXT if results else START_TEXT)
        self.start_button.setVisible(not self.running)
        self.stop_button.setVisible(self.running)
        self.progress.setVisible(self.running)
        hint = CLOSE_HINT if self.running else reason or (AGAIN_HINT if results else "")
        self.start_hint.setText(hint)
        self.start_hint.setVisible(bool(hint))
        self.error_note.setVisible(bool(self.error_note.text()))
        text = self.summary_text()
        self.summary.setText(text)
        self.summary.setVisible(bool(text))
        self._sync_footer()
        if had_focus:
            target = self.stop_button if self.running else self.start_button
            (target if target.isEnabled() else self.add_button).setFocus(Qt.FocusReason.OtherFocusReason)

    def _picks(self) -> list[tuple[int, int]]:
        return [(item.row.index, rank) for item in self.list.batch.items if item.row is not None
                for rank in range(1, len(item.row.entries) + 1) if rank not in item.left_out]

    def _matching(self) -> bool:
        """A row is being matched to another person: what it shows is not yet what was chosen."""
        return any(item.asked is not None for item in self.list.batch.items)

    def _sync_footer(self) -> None:
        items = self.list.batch.items
        total = sum(len(item.row.entries) for item in items if item.row is not None)
        picked = total - sum(len(item.left_out) for item in items)
        shown = total > 0
        for widget in (self.picked_label, self.pick_all_button, self.leave_all_button, self.flip_label,
                       self.flip_switch, self.save_button):
            widget.setVisible(shown)
        self.picked_label.setText(f"{picked} of {total} picked")
        self.pick_all_button.setEnabled(picked < total)
        self.leave_all_button.setEnabled(picked > 0)
        saving = self._stop_save is not None
        matching = self._matching()
        self.stop_save_button.setVisible(saving)
        self.save_button.setVariant("primary" if shown and not self.running else "secondary")
        self.save_button.setEnabled(picked > 0 and not self.running and not saving and not matching)
        hint = (SAVE_WHILE_RUNNING if self.running else SAVE_WHILE_MATCHING if matching
                else "No match is picked." if not picked else "")
        self.save_hint.setText(hint)
        self.save_hint.setVisible(shown and bool(hint))

    def pick_all(self, on: bool) -> None:
        for item in self.list.batch.items:
            if item.row is not None:
                item.left_out = set() if on else set(range(1, len(item.row.entries) + 1))
        self.list.batch.changed()
        self._sync_footer()

    # -- another person ------------------------------------------------------------------------
    def choose_person(self, index: int, person: int) -> None:
        item = self.list.batch.items[index]
        if item.row is None or not self.list.rankable:
            return
        if person == (item.row.person if item.asked is None else item.asked):
            return
        if self._window.host.rank_batch_row(self._token, item.row, person):
            item.asked, item.note = person, ""
        else:
            item.note = "Cannot be matched again"
        self.list.batch.changed(index)
        self._sync_footer()

    def _on_ranked(self, token, index: int, row) -> None:
        if not self._mine(token) or not 0 <= index < len(self.list.batch.items):
            return
        item = self.list.batch.items[index]
        if item.asked is None:
            return  # an answer that was on its way when the list or the library changed
        item.row, item.left_out, item.asked, item.note = row, set(), None, ""  # all picked again
        self.list.batch.changed(index)
        self.sync()

    def _on_rank_failed(self, token, index: int, error: HostError) -> None:
        if not self._mine(token) or not 0 <= index < len(self.list.batch.items):
            return
        item = self.list.batch.items[index]
        if item.asked is None:
            return
        item.asked, item.note = None, f"{error.title}. {error.message}"
        self.list.batch.changed(index)
        self._sync_footer()

    # -- the compare view ------------------------------------------------------------------------
    def open_compare(self, index: int, rank: int) -> None:
        """A match in this window's own compare view, scored as the batch scored it."""
        item = self.list.batch.items[index]
        row, settings = item.row, self._settings
        if row is None or settings is None or not 1 <= rank <= len(row.entries):
            return
        if not self.list.rankable:
            self._notice("Press Start again to compare: the library or the engine changed.")
            return
        person = row.people[row.person]
        context = CompareContext(
            entry=row.entries[rank - 1], input_path=row.path, input_people=list(row.people),
            query_index=row.person, input_size=(row.width, row.height), data_dir=self._window.data_dir,
            engine_id=self._engine[0], has_joint_conf=self._engine[1], weights=settings.weights,
            allow_mirror=settings.allow_mirror, query_person=adjust_query(person, settings.query),
            wanted_facing=settings.query.facing,
            left_out=effective_ignored(person, settings.query.ignored), everyone=settings.everyone,
        )
        compare = self._compare_window()
        compare.show_entry(context)
        compare.show()
        compare.raise_()
        compare.activateWindow()

    def _compare_window(self) -> CompareWindow:
        if self.compare is None:
            window = self._window
            compare = CompareWindow(self)
            compare.context_menu_requested.connect(
                lambda entry, flipped, menu: window._fill_menu(
                    menu, entry, flipped, compare, window._compare_notifier(compare, entry.path),
                    compare.reference_pick()))
            compare.drag_mime_provider = self._drag_mime
            compare.flipped_shown.connect(
                lambda shown: shown and window.flipped_copies.request(compare.current_entry().path))
            compare.dragged_out.connect(lambda entry: window.shortlist.mark_used(
                [entry.key], window._compare_notifier(compare, entry.path)))
            theme.adopt(compare)
            self.compare = compare
        return self.compare

    def _drag_mime(self, entry, flipped: bool) -> QMimeData | None:
        if not flipped:
            return handover.mime_for(entry.path)
        copies = self._window.flipped_copies
        file = copies.get(entry.path)
        if file is not None:
            return handover.mime_for(entry.path, file)
        self._drag_waiting = entry.path
        copies.request(entry.path)
        self.compare.show_note("muted", "The flipped copy is still being made. Drag again in a moment.")
        return None

    def _compare_shows(self, path: str) -> bool:
        entry = self.compare.current_entry() if self.compare is not None else None
        return entry is not None and entry.path == path

    def _on_flipped_ready(self, path: str, _file: str) -> None:
        if path == self._drag_waiting:
            self._drag_waiting = None
            if self._compare_shows(path):
                self.compare.show_note("muted", "The flipped copy is ready to drag.")

    def _on_flipped_failed(self, path: str, message: str) -> None:
        if self._compare_shows(path):
            self._drag_waiting = None
            self.compare.show_note("error", f"The flipped copy could not be made. {message}")

    def _clear_compare(self) -> None:
        if self.compare is not None and self.compare.current_entry() is not None:
            self.compare.clear("The library or the list changed. Open a match again to compare it.")

    # -- saving --------------------------------------------------------------------------------
    def _on_flip(self, on: bool) -> None:
        self._window.shortlist.set_save_flipped(on)

    def _say_saving(self, text: str, tone: str = "muted") -> None:
        self.save_note.setToken("danger-text" if tone == "error" else "muted")
        self.save_note.setText(text)
        self.save_note.setVisible(bool(text))

    def ask_save(self) -> None:
        """Ask for the folder as "Save copy" does: the remembered one, or another."""
        picks = self._picks()
        if not picks or self.running or self._matching():
            return
        if self._window.shortlist.saving:
            self._say_saving(ALREADY_SAVING, "error")
            return
        folder = handover.remembered_folder(self._window.settings)
        if not folder:
            self.choose_folder()
            return
        menu = QMenu(self)
        label = f"Save {_count(len(picks), 'pick', 'picks')} to {handover._menu_label(folder)}"
        menu.addAction(label).triggered.connect(lambda _checked=False: self.save_to(folder))
        other = menu.addAction("Save to another folder…")
        other.triggered.connect(lambda _checked=False: self.choose_folder())
        menu.aboutToHide.connect(menu.deleteLater)
        self.menu = menu
        menu.popup(self.save_button.mapToGlobal(QPoint(0, self.save_button.height())))

    def choose_folder(self) -> None:
        first = next((item.row.entries[0].path for item in self.list.batch.items
                      if item.row is not None and item.row.entries), "")
        handover._ask_folder(self, "Save picks to folder", os.path.dirname(first), self._window.settings,
                             self._window._save_settings, self.save_to)

    def save_to(self, folder: str) -> None:
        """One job for every picked match. One save of several runs at a time in the whole app."""
        if self._closed or self.running or self._matching():
            return
        window = self._window
        rows = [item.row for item in self.list.batch.items if item.row is not None]
        items = pick_items(rows, self._picks(), folder, flip=window.settings.save_flipped)
        if not items:
            return
        stop = window.shortlist.claim_saving()
        if stop is None:
            self._say_saving(ALREADY_SAVING, "error")
            return
        self._stop_save = stop
        keys = {entry.path: entry.key for row in rows for entry in row.entries}
        # in the order of ``items``: which pick of which input each one is
        picked = [(item, _match_key(rank, entry)) for item in self.list.batch.items if item.row is not None
                  for rank, entry in enumerate(item.row.entries, 1) if rank not in item.left_out]

        def progress(done: int, total: int) -> None:
            if not self._closed:
                self._say_saving(f"Saving {done} of {total}…")

        def done(result: handover.SeveralResult) -> None:
            window.shortlist.release_saving()
            for n, _path in result.saved:  # not the failed ones, nor those a stop left out
                item, key = picked[n]
                item.saved.add(key)
            window.shortlist.mark_used(list(dict.fromkeys(keys[items[n].path] for n, _path in result.saved)))
            if self._closed:
                return
            self._stop_save = None
            tone = "muted" if result.ok else "error"
            self._say_saving(result.text, tone)
            if not self.isVisible():
                self._tell_main(tone, result.text)
            self._sync_footer()

        self.stop_save_button.setEnabled(True)
        progress(0, len(items))
        self._sync_footer()
        handover.save_several(items, folder, done=done, progress=progress, cancelled=stop.is_set)

    def stop_saving(self) -> None:
        if self._stop_save is not None:
            self._stop_save.set()
            self.stop_save_button.setEnabled(False)  # the file being written is finished

    # -- looks -----------------------------------------------------------------------------------
    def restyle(self) -> None:
        self.top_n_spin.setFixedWidth(theme.pick(64, 72))
        if self.compare is not None:
            self.compare.apply_look(theme.NEW_LOOK)
