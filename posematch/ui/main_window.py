"""The main window: the four panels and the search flow between them. The frame around the
panels (the old look's top bar, or the new look's rail and page header) comes from a layout
(``layout.py``); ``switch_look`` builds the other one around the same panels, live.

Flow (every request has a fresh token and nothing shown comes from an older input, library or
engine; the host also drops replies that are no longer current):

    input chosen   -> host.search -> input_ready -> person 0 picked, skeletons drawn
    then, with a library chosen and its ReferenceSet loaded for this engine -> host.score -> ranked
    a click on another person, a slider, the mirror switch -> host.score again (arithmetic only)
    the wanted facing or the compared parts -> the same, with the person adjusted (``query_options``)
    "Check everyone in a photo" -> the same, and every person of a reference is scored
    "Show only", minimum score, top N -> the list is filtered only
    "Group similar poses", "Similar" -> the list is grouped again (``grouping``), nothing is scored
    library chosen, edited or analysed -> the ReferenceSet is read again, then scored again
    engine or card changed -> query, reference set and results are cleared, the input is searched again

    a result opened (double-click, Enter) -> the compare view shows it; a click on another input
    person, a slider or the mirror switch scores it again there; any change above clears it
    a new ranking or filter while it is open -> it follows the person the list now has for that file
    a right-click on a result (grid or compare view) -> the hand-over menu; a drag -> the file
    a right-click on a result, or the compare view's input -> the pose skeleton (copy, save)
    pin, hide, "used" marks and "Save N copies" of several selected results -> ``shortlist``
    library chosen, edited, analysed or cleared, engine changed, window active again -> the
    library is checked for new files (``new_files``); never during an analysis, removal or clear
    several images dropped, or "Batch" -> the Batch window (``batch_window``); while its batch runs
    nothing here analyses, clears or changes a library
"""

from __future__ import annotations

import dataclasses
import itertools
import sqlite3
import threading
from pathlib import Path

from PySide6.QtCore import QEvent, QMimeData, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QApplication, QMainWindow, QMenu, QWidget

from posematch import gpu
from posematch.library import LibraryError, LockHeldError, clear_analyses
from posematch.library.rank import RankedEntry
from posematch.query_options import adjust_query, effective_ignored

from . import handover, inputs
from . import settings as settings_module
from . import theme
from .batch_window import BatchWindow
from .compare import CompareContext, CompareWindow
from .controls import ControlsPanel
from .dialogs import (
    CARD_ENGINES,
    CLEAR_NOT_ANALYSING,
    CLEAR_NOT_REMOVING,
    ConfirmDialog,
    MessageDialog,
    SettingsDialog,
    VramDialog,
    device_for,
    engine_cpu_only,
)
from .engine_host import EngineHost
from .errors import HostError
from .input_panel import InputPanel
from .inputs import is_own_pasted
from .library_panel import LibraryPanel
from .names import device_label, engine_label
from .new_files import NewFiles
from .results import ResultsPanel, tile_size
from .settings import Settings
from .shortlist import Shortlist
from .layout import UiLayout

WINDOW_TITLE = "RulZ Pose and Body Match"
MIN_SIZE = (1100, 700)
NOTE_WIDTH = 420  # the note for hand-over results (the top bar's, or the new look's toast)
NOTE_SECONDS = 10  # how long a note stays
CLEAR_BUSY_NOTE = "An analysis is running, so nothing was cleared. Try again when it ends."
CLEARING_NOTE = "Clearing saved results ..."
BATCH_BUSY_NOTE = "A batch is running. Stop it first, or wait until it has ended."
REMOVING_BUSY_NOTE = "A library is being removed. Try again when that ends."
CLEARING_BUSY_NOTE = "Saved results are being cleared. Try again when that ends."
COMPARE_CLEARED = "The input, the library or the engine changed. Open a result again to compare it."
ANALYSING_INPUT = "Analysing the input image…"
NO_PERSON = "No person found in the input image, so there is nothing to match."
INPUT_FAILED = "The input image could not be analysed."
FLIP_NOT_READY = "The flipped copy is still being made. Drag again in a moment."

_BUSY = ("starting", "loading", "analysing")


class MainWindow(QMainWindow):
    _clear_finished = Signal(object, object)  # the ClearResult or the error, from the clearing thread

    def __init__(
        self,
        data_dir: Path,
        settings: Settings,
        *,
        engine: str | None = None,
        device: str | None = None,
        mode: str | None = None,
        warnings: list[str] | None = None,
        runner_factory=None,
        card_lister=None,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.settings = settings  # what the file holds; command-line values are not put in it
        self.engine = engine or settings.engine
        self.device = device or settings.device
        self.idle_minutes = settings.idle_minutes
        self.mode = mode or settings.theme
        self.warnings = list(warnings or [])
        if engine_cpu_only(self.engine):
            # An engine that runs on the CPU only refuses any other device, so every search would fail.
            if device and device.lower() != "cpu":
                self.warnings.append(
                    f"--device {device!r} ignored: {self.engine} runs on the CPU only, so it uses 'cpu'")
            self.device = "cpu"
        if not device:
            self._leave_cpu()
        self.save_error: str | None = None
        self._card_lister = card_lister
        self._tokens = itertools.count(1)

        inputs.clean_inputs(self.data_dir)  # pasted images a crash left behind
        handover.clean_handover(self.data_dir)  # and flipped copies
        self.flipped_copies = handover.FlippedCopies(self.data_dir, self)
        self.compare: CompareWindow | None = None  # made when a result is first opened
        self.batch_window: BatchWindow | None = None  # made when it is first opened
        self.quit_dialog: ConfirmDialog | None = None  # "Stop the batch and quit?"
        self._quit_confirmed = False
        self._drag_waiting: str | None = None  # a flipped drag that found its copy not ready yet

        # The engine thread. It loads nothing until a search or an index run asks for it.
        try:
            self.host = EngineHost(self.data_dir, self.engine, self.device, self.idle_minutes,
                                   factory=runner_factory, parent=self)
        except ValueError:  # an engine name this version does not know (a newer app's settings)
            self.warnings.append(f"unknown engine {self.engine!r}; using {Settings().engine!r}")
            self.engine = Settings().engine
            if not device:
                self._leave_cpu()
            self.host = EngineHost(self.data_dir, self.engine, self.device, self.idle_minutes,
                                   factory=runner_factory, parent=self)

        # the query: what is being matched, and what it is matched against
        self._input_path: str | None = None
        self._analysis = None
        self._person: int | None = None
        # (the input person, the options, the person scored for them): the same object is scored
        # again after a slider move, which LastComparison recognises.
        self._adjusted: tuple | None = None
        self._rank_parts_left_out = False  # of the ranking asked for last
        self._refset = None
        self._refs_pending = False
        self._refs_skipped = False  # the saved results were wanted while the library was being removed
        self._searching = False
        self._input_failed = False  # the last search of the input ended in an error
        # The token each kind of reply must carry to be shown. The host only drops a reply that
        # a newer request of the same kind replaced; a change of context (new input, library or
        # engine) can leave the old reply the newest of its kind, so the window keeps its own.
        self._expect: dict[str, int | None] = {"input": None, "refs": None, "rank": None, "index": None}
        self.settings_dialog: SettingsDialog | None = None
        self.vram_dialog: VramDialog | None = None
        self.message_dialog: MessageDialog | None = None
        self.clear_dialog: ConfirmDialog | None = None
        self._clear_thread: threading.Thread | None = None  # clear_analyses runs here (it holds the data lock)
        self._clear_done_at_close = False
        self._clear_finished.connect(self._on_clear_finished, Qt.ConnectionType.QueuedConnection)

        self.setWindowTitle(WINDOW_TITLE)
        self.setWindowIcon(theme.app_icon())
        self.setMinimumSize(*MIN_SIZE)
        self.resize(1280, 800)
        self.setAcceptDrops(True)

        # The look this window opens in (settings.json "ui"), set before anything is built so every
        # size is made at the right scale.
        new = settings.ui == "new"
        if theme.NEW_LOOK != new or (new and theme.PAGE != settings.page_size):
            theme.set_look(new, settings.page_size)
            theme.apply(QApplication.instance(), self.mode)

        self._note_timer = QTimer(self)
        self._note_timer.setSingleShot(True)
        self._note_timer.timeout.connect(self._clear_note)
        self._index_state: tuple = (False, 0, 0, "")  # running, done, total, library: for a new frame
        self.new_files = NewFiles(self._new_files_target, self)
        self._build_panels()
        self.new_files.changed.connect(self.library_panel.show_new_files)
        self.ui: UiLayout | None = None
        self._install_layout(new)

        self._connect()
        self.shortlist = Shortlist(self)  # reads the marks
        self.warnings.extend(self.shortlist.store.warnings)
        self._sync_theme_button()
        self._update_badge()
        self._apply_filters()
        self._apply_grouping()
        self.new_files.check()

    # -- building -------------------------------------------------------------------------
    def _build_panels(self) -> None:
        self.input_panel = InputPanel(self.data_dir)
        self.library_panel = LibraryPanel(self.data_dir, self.settings, self.host.engine_id, self.engine)
        self.controls = ControlsPanel(self.settings, self._save_settings)
        self.results = ResultsPanel()
        self.results.empty_action_provider = self._empty_action
        self.library_panel.analyse_primary_changed.connect(
            lambda primary: self.results.set_empty_primary(not primary or not theme.NEW_LOOK))
        self.results.set_empty_primary(not theme.NEW_LOOK or not self.library_panel.analyse_is_primary())
        self.results.reset_requested.connect(self.controls.search.reset)
        self.results.facing_counts_changed.connect(self.controls.set_facing_counts)
        self.controls.search.expanded_changed.connect(self.results.set_counting)
        self.controls.room_provider = self._controls_room
        self.controls.watch_room(self.results.stack)
        # a name that matches the old attribute, kept for the panels' own drop zone
        self.drop_zone = self.input_panel.drop_zone

    def _install_layout(self, new: bool) -> None:
        """Build the frame of a look around the panels and show it (the old frame is deleted)."""
        from .new.layout import NewLayout
        from .old.layout import OldLayout

        if self.ui is not None:
            self.ui.close_side()
            self.ui.teardown()
        self.ui = NewLayout(self) if new else OldLayout(self)
        root = self.ui.build()
        self.setCentralWidget(root)
        root.show()  # at once: a frame set on a shown window would otherwise show at the next event loop pass
        for panel in self.ui.panels():
            panel.apply_look(new)
        theme.adopt(self)  # the frame's margins and spacing, so a page-size switch can set them again
        self.ui.index_changed(*self._index_state)
        self.ui.header_changed()

    def _leave_cpu(self) -> None:
        """A saved "cpu" (an older version wrote it when RTMW3D-x was chosen) with an engine that
        needs a card: use the automatic card, or every search would fail."""
        if self.engine in CARD_ENGINES and self.device.lower() == "cpu":
            self.device = gpu.AUTO_DEVICE

    def switch_look(self, new: bool, *, save: bool = True) -> None:
        """Switch between the old and the new look, live: the panels, the input, the library, the
        results, a running analysis and the loaded engine all stay. ``save`` remembers the choice."""
        if save:
            self.settings.ui = "new" if new else "old"
        if new == theme.NEW_LOOK and self.ui is not None and self.ui.new_look == new:
            if save:
                self._save_settings()
            return
        theme.set_look(new, self.settings.page_size)
        theme.apply(QApplication.instance(), self.mode)
        self._install_layout(new)
        self._restyle_all()
        if save:
            self._save_settings()  # last: a failed save is noted in the frame just built

    def set_page_size(self, percent: int) -> None:
        """The new look's page size (75% to 110% in 5% steps). Saved only when it is not 90%."""
        percent = theme.clean_page_size(percent)
        if percent != self.settings.page_size:
            self.settings.page_size = percent
            self._save_settings()
        if theme.NEW_LOOK and percent != theme.PAGE:
            theme.set_look(True, percent)
            theme.apply(QApplication.instance(), self.mode)
            self._restyle_all()

    def _restyle_all(self) -> None:
        if self.compare is not None:
            self.compare.apply_look(theme.NEW_LOOK)
        theme.restyle(self)  # the compare window too: it is a child of this one
        self._sync_theme_button()
        self._update_badge()
        self.ui.header_changed()

    def _controls_room(self) -> int:
        """The height the controls may take while a full row of results stays under them."""
        chrome = self.results.height() - self.results.stack.height()
        return self.controls.height() + self.results.height() - chrome - tile_size().height() - 2

    def _apply_filters(self) -> None:
        self.results.set_filters(self.controls.view_filters(), self.controls.top_n())

    def _apply_grouping(self) -> None:
        self.results.set_grouping(*self.controls.grouping())

    def _empty_action(self):
        """The button the results show when there is nothing to show yet (new look only)."""
        if not self.library_panel.current_library():
            return "New library", "folder-plus", self.library_panel.open_new_dialog
        if not self._input_path:
            return "Browse for an image", "folder-open", self.input_panel.browse
        return None

    def _clear_note(self) -> None:
        self.note.setText("")
        self.ui.note_changed("")

    def _connect(self) -> None:
        h = self.host
        h.engine_status.connect(self._on_engine_status)
        h.input_ready.connect(self._on_input_ready)
        h.input_failed.connect(self._on_input_failed)
        h.index_progress.connect(self._on_index_progress)
        h.index_finished.connect(self._on_index_finished)
        h.index_failed.connect(self._on_index_failed)
        h.old_run_ended.connect(self.new_files.check)  # it may have saved one more image
        h.references_ready.connect(self._on_references_ready)
        h.references_failed.connect(self._on_references_failed)
        h.ranked.connect(self._on_ranked)
        h.rank_failed.connect(self._on_rank_failed)

        self.input_panel.input_chosen.connect(self._start_search)
        self.input_panel.person_clicked.connect(self._on_person_clicked)
        self.input_panel.batch_requested.connect(self.open_batch)
        self.library_panel.library_selected.connect(self._on_library_selected)
        self.library_panel.library_edited.connect(self._reload_and_rescore)
        self.library_panel.analyse_requested.connect(self._start_index)
        self.library_panel.stop_requested.connect(h.stop_index)
        self.library_panel.removing_changed.connect(self._sync_clear_button)
        self.library_panel.removing_changed.connect(self._on_removing_changed)
        self.library_panel.remove_failed.connect(self._on_remove_failed)
        self.controls.changed.connect(self._request_score)
        self.controls.changed.connect(self._update_compare)
        self.controls.filters_changed.connect(self._apply_filters)
        self.controls.filters_changed.connect(self._follow_compare)
        self.controls.grouping_changed.connect(self._apply_grouping)
        self.results.similar.failed.connect(lambda text: self.show_note("error", text))

        self.results.summary_changed.connect(lambda _text: self.ui.header_changed())
        self.results.result_activated.connect(self.open_compare)
        self.results.context_menu_requested.connect(
            lambda entry, menu: self._fill_menu(menu, entry, False, self, self.show_note, entry.person))
        self.results.drag_mime_provider = lambda entry: handover.mime_for(entry.path)
        self.flipped_copies.ready.connect(self._on_flipped_ready)
        self.flipped_copies.failed.connect(self._on_flipped_failed)

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            checks = getattr(self, "new_files", None)  # (None while the window is being built)
            if checks is not None:
                checks.window_activated()
            shortlist = getattr(self, "shortlist", None)
            if shortlist is not None:
                shortlist.window_activated()  # another window may have changed the marks

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        # (never a result dragged out of this app and let go of over the window)
        if event.source() is None and any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        """Files dropped beside the input's drop zone are taken the same way."""
        files = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if files and event.source() is None:
            event.acceptProposedAction()
            self.input_panel._on_dropped(files)

    def open_batch(self, paths: list[str], left_out: int = 0) -> None:
        if self.batch_window is None:
            self.batch_window = BatchWindow(self)
            self.batch_window.running_changed.connect(self._on_batch_running)
        self.batch_window.open_with(paths, left_out)

    def _on_batch_running(self, running: bool) -> None:
        self.library_panel.set_batch_running(running)
        self._sync_clear_button()

    def _ask_quit(self) -> None:
        """A batch's matches live only in the Batch window: ask before quitting stops a running one,
        or loses picks of an ended one that were not saved."""
        if self.isMinimized():
            self.showNormal()  # (closed from the taskbar: the question has to be seen)
        if self.quit_dialog is not None:
            return
        if self.batch_window.running:
            dialog = ConfirmDialog(
                "Stop the batch and quit?",
                "A batch is still running. Quitting stops it, and the matches you have not saved are lost.",
                "Stop and quit", danger=True, parent=self,
            )
        else:
            dialog = ConfirmDialog(
                "Quit without saving the batch?",
                f"{self.batch_window.unsaved_words()} Quitting loses them.",
                "Quit without saving", danger=True, parent=self,
            )
        dialog.accepted.connect(self._quit_anyway)
        self._adopt_dialog("quit_dialog", dialog)
        dialog.open()

    def _quit_anyway(self) -> None:
        self._quit_confirmed = True
        self.close()

    def closeEvent(self, event) -> None:  # noqa: N802
        batch = self.batch_window
        if batch is not None and not self._quit_confirmed and (batch.running or batch.unsaved_words()):
            event.ignore()  # before anything is shut down
            self._ask_quit()
            return
        self.new_files.close()  # never waited for: it may hang on a drive
        self.results.similar.close()  # quick: a run is cancelled
        self.controls.flush_pending()
        # Every wait below stays (nothing is cut off), but the window is hidden first with a wait
        # cursor, so it does not sit there looking hung.
        self.hide()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if self.compare is not None:
                self.compare.close()
            if self.batch_window is not None:
                self.batch_window.shutdown()  # first: the batch's end is then nobody's news
            self.host.shutdown()  # stops the threads and leaves no worker process
            self.flipped_copies.shutdown()
            self.library_panel.finish_removing()
            clearing = self._clear_thread
            if clearing is not None:
                clearing.join()  # it holds the data lock: let it finish, never cut it off
                self._clear_thread = None
                self._clear_done_at_close = True  # its queued answer finds the engine gone: ignore it
            handover.wait_for_jobs(60.0)  # a save in progress is finished, not cut off
            self.shortlist.close()  # the marks clicked just before are written
            inputs.clean_inputs(self.data_dir, own_only=True)  # this app's pasted images go with it
            handover.clean_handover(self.data_dir, own_only=True)  # and its flipped copies
        finally:
            QApplication.restoreOverrideCursor()
        super().closeEvent(event)

    def error_shown(self) -> bool:
        """True while an error note is up and its time is not over."""
        return self._note_timer.isActive() and self.note.token() == "danger-text"

    def show_note(self, tone: str, text: str, *, stay: bool = False) -> None:
        """A hand-over result or error in the top bar ("muted" or "error"); it goes after a while,
        with ``stay`` only when another note replaces it."""
        self.note.setToolTip(text)
        width = NOTE_WIDTH if not theme.NEW_LOOK else self.note.maximumWidth()
        self.note.setText(QFontMetrics(self.note.font()).elidedText(text, Qt.TextElideMode.ElideMiddle, width))
        self.note.setToken("danger-text" if tone == "error" else "muted")
        self.ui.note_changed(text)
        if stay:
            self._note_timer.stop()
        else:
            self._note_timer.start(NOTE_SECONDS * 1000)

    # -- the compare view and the hand-over -----------------------------------------------
    def _compare_window(self) -> CompareWindow:
        if self.compare is None:
            compare = CompareWindow(self)
            compare.context_menu_requested.connect(
                lambda entry, flipped, menu: self._fill_menu(
                    menu, entry, flipped, compare, self._compare_notifier(compare, entry.path),
                    compare.reference_pick()))
            compare.input_menu_requested.connect(self._fill_input_menu)
            compare.drag_mime_provider = self._compare_drag_mime
            compare.flipped_shown.connect(self._on_compare_flipped)
            compare.dragged_out.connect(lambda entry: self.shortlist.mark_used(
                [entry.key], self._compare_notifier(compare, entry.path)))
            theme.adopt(compare)  # its margins, so a page-size switch sets them again
            self.compare = compare
        return self.compare

    def _compare_notifier(self, compare: CompareWindow, path: str):
        """A note for a hand-over action started from the compare view: under the scores while
        that result is still shown, else (another result opened, or cleared) in the top bar."""
        def notify(tone: str, text: str) -> None:
            shown = compare.current_entry()
            if shown is not None and shown.path == path:
                compare.show_note(tone, text)
            else:
                self.show_note(tone, text)
        return notify

    def open_compare(self, entry: RankedEntry) -> None:
        """A result was opened: show it in the compare view (beside this window)."""
        if self._analysis is None or self._person is None or not self._input_path:
            return  # (the grid only has rows while there is a query)
        context = CompareContext(
            entry=entry,
            input_path=self._input_path,
            input_people=list(self._analysis.people),
            query_index=self._person,
            input_size=(self._analysis.width, self._analysis.height),
            input_image=self._input_preview(),
            data_dir=self.data_dir,
            engine_id=self.host.engine_id,
            has_joint_conf=self.host.has_joint_conf,
            weights=self.controls.weights(),
            allow_mirror=self.controls.allow_mirror(),
            query_person=self._query_person(),
            wanted_facing=self.controls.query_options().facing,
            left_out=self._left_out(),
            everyone=self.controls.check_everyone(),
        )
        compare = self._compare_window()
        shown = compare.current_entry()
        if shown is None or shown.path != entry.path:
            self._drag_waiting = None
        compare.show_entry(context)
        compare.show()
        compare.raise_()
        compare.activateWindow()

    def _input_preview(self):
        """The input panel's decoded preview of the input shown now (None until it has arrived),
        so the compare view need not decode the file again."""
        view = self.input_panel.image_view
        return getattr(view, "_image", None) if view.hasImage() else None

    def _update_compare(self) -> None:
        """A slider, the mirror switch or the matched input person changed: the compare view
        scores its reference again with them."""
        compare = self.compare
        if compare is None or not compare.isVisible() or compare.current_entry() is None:
            return  # (a closed one is filled again by open_compare)
        if self._analysis is None or self._person is None:
            return
        compare.update_scoring(list(self._analysis.people), self._person,
                               self.controls.weights(), self.controls.allow_mirror(),
                               self._query_person(), self.controls.query_options().facing, self._left_out(),
                               self.controls.check_everyone())

    def _follow_compare(self) -> None:
        """A new ranking or other filters: the open compare view shows the person the list now has
        for its file (it keeps a person the user clicked there)."""
        compare = self.compare
        if compare is None or not compare.isVisible() or not self.results.has_result():
            return
        shown = compare.current_entry()
        if shown is not None:
            compare.follow_ranking(self.results.entry_for(shown.path))

    def _clear_compare(self) -> None:
        self._drag_waiting = None
        if self.compare is not None and self.compare.current_entry() is not None:
            self.compare.clear(COMPARE_CLEARED)

    def _fill_menu(
        self, menu: QMenu, entry: RankedEntry, flipped: bool, parent: QWidget, notify, person: int = 0,
    ) -> None:
        """The actions for a right-click on one result, in the grid or the compare view. ``parent``
        (a window, never the menu, which is deleted when it closes) owns the folder dialog.
        ``person`` is the saved person of the reference the pose skeleton is drawn of (in the grid
        the one the entry matched, in the compare view the one shown there)."""
        if flipped and not entry.mirrored:
            # The compare view shows a re-picked person flipped: offer the flipped copy too.
            entry = dataclasses.replace(entry, mirrored=True)
        save_dir = handover.add_actions(
            menu, entry, flipped_shown=flipped, settings=self.settings, save_settings=self._save_settings,
            copies=self.flipped_copies, parent=parent, notify=notify,
            used=lambda: self.shortlist.mark_used([entry.key], notify),
        )
        self.shortlist.add_mark_actions(menu, entry, grid=parent is self, notify=notify)
        menu.addSeparator()
        versions = (False,) if not entry.mirrored else (True, False) if flipped else (False, True)
        handover.add_skeleton_actions(
            menu.addMenu("Pose skeleton"), self._saved_pose_source(entry, person), entry.path,
            versions=versions, save_dir=save_dir, settings=self.settings,
            save_settings=self._save_settings, parent=parent, notify=notify,
        )

    def _saved_pose_source(self, entry: RankedEntry, person: int):
        """Reads the saved pose when an action runs (in its thread), for the engine of the menu."""
        data_dir, engine_id = self.data_dir, self.host.engine_id

        def source():
            if self.host.engine_id != engine_id:
                raise handover.HandoverError(handover.POSE_GONE)
            return handover.saved_pose(data_dir, engine_id, entry.file_id, entry.key, person)

        return source

    def _fill_input_menu(self, path: str, person, size: tuple[int, int], menu: QMenu) -> None:
        """The pose skeleton of the input person, from the compare view's input picture."""
        compare = self.compare
        entry = compare.current_entry()
        # a pasted input lies in the app's own folder, which is no place to save to
        pictures = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
        handover.add_skeleton_actions(
            menu, lambda: (person, *size), path, save_dir=handover.remembered_folder(self.settings),
            settings=self.settings, save_settings=self._save_settings, parent=compare,
            start_dir=pictures if is_own_pasted(path, self.data_dir) else None,
            notify=self._compare_notifier(compare, entry.path),
        )

    # -- the new-files notice -------------------------------------------------------------
    def _new_files_target(self):
        """What may be checked for new files now, or None."""
        library = self.library_panel.current_library()
        if (not self.settings.check_new_files or not library or self.library_panel.is_running()
                or self.library_panel.removing or self.clearing):
            return None
        return self.data_dir, library, self.host.engine_id

    def _on_removing_changed(self, removing: bool) -> None:
        if removing:
            self.new_files.invalidate()  # (afterwards the library is read again, which checks)

    def _compare_drag_mime(self, entry: RankedEntry, flipped: bool) -> QMimeData | None:
        """A drag out of the compare view: the original file, or the flipped copy when the flipped
        view is shown (made in the background; until it is ready, no drag and a note)."""
        if not flipped:
            return handover.mime_for(entry.path)
        file = self.flipped_copies.get(entry.path)
        if file is not None:
            return handover.mime_for(entry.path, file)
        self._drag_waiting = entry.path
        self.flipped_copies.request(entry.path)
        if self.compare is not None:
            self.compare.show_note("muted", FLIP_NOT_READY)
        return None

    def _on_compare_flipped(self, shown: bool) -> None:
        entry = self.compare.current_entry() if self.compare is not None else None
        if shown and entry is not None:
            self.flipped_copies.request(entry.path)  # ready by the time it is dragged, usually

    def _on_flipped_ready(self, path: str, _file: str) -> None:
        if path == self._drag_waiting:
            self._drag_waiting = None
            entry = self.compare.current_entry() if self.compare is not None else None
            if entry is not None and entry.path == path:
                self.compare.show_note("muted", "The flipped copy is ready to drag.")

    def _on_flipped_failed(self, path: str, message: str) -> None:
        entry = self.compare.current_entry() if self.compare is not None else None
        if entry is not None and entry.path == path:
            self._drag_waiting = None
            self.compare.show_note("error", f"The flipped copy could not be made. {message}")

    # -- the top bar ----------------------------------------------------------------------
    def _engine_text(self) -> str:
        status = getattr(self, "host", None).status if hasattr(self, "host") else "not loaded"
        return f"{engine_label(self.engine)} · {device_label(self.device)} · {status}"

    def _update_badge(self) -> None:
        status = self.host.status
        self.engine_badge.setText(self._engine_text())
        if status == "loaded":
            self.engine_badge.setTone("ok")
        elif status in _BUSY:
            self.engine_badge.setTone("accent", "loader-2")
        else:
            self.engine_badge.setTone("neutral", "cpu")
        self.engine_badge.setBusy(status in _BUSY)
        # Also while the model loads or an image or run is being analysed: a long load or run can be
        # ended at once.
        self.unload_button.setEnabled(status == "loaded" or status in _BUSY)

    def _on_engine_status(self, status: str) -> None:
        self._update_badge()
        if self._searching:
            if status in ("starting", "loading"):
                self.input_panel.set_status("Loading the model (first search only)…")
            elif status == "analysing":
                self.input_panel.set_status("Analysing…")

    # -- the search flow ------------------------------------------------------------------
    def _next(self, kind: str) -> int:
        """A fresh token for a request of this kind; only its reply will be shown."""
        token = next(self._tokens)
        self._expect[kind] = token
        return token

    def _current(self, kind: str, token) -> bool:
        return self._expect[kind] == token

    def _invalidate(self) -> None:
        """The context changed (input, library, engine): no reference set and no ranking asked
        for before now may be shown or used."""
        self._expect["refs"] = None
        self._expect["rank"] = None
        self._refset, self._refs_pending, self._refs_skipped = None, False, False
        self.results.release_references()
        self._clear_compare()  # nothing it shows may be of the old input, library or engine

    def _query_person(self):
        """The person to score: the matched input person, changed as the search options say."""
        person = self._analysis.people[self._person]
        options = self.controls.query_options()
        if self._adjusted is None or self._adjusted[0] is not person or self._adjusted[1] != options:
            self._adjusted = (person, options, adjust_query(person, options))
        return self._adjusted[2]

    def _left_out(self) -> frozenset[str]:
        """The body parts that do not count for the matched input person."""
        person = self._analysis.people[self._person]
        return effective_ignored(person, self.controls.query_options().ignored)

    def _reset_query(self) -> None:
        self._analysis, self._person = None, None
        self._adjusted = None
        self.controls.set_query_person(None)
        self._input_failed = False
        self.input_panel.clear_people()

    def _start_search(self, path: str) -> None:
        """An input image was chosen (or is searched again): analyse it, and read the library's
        saved results again at the same time (they run on different threads), so a reference file
        changed or deleted outside the app is not scored with its old pose."""
        self._input_path = str(path)
        self._invalidate()
        self._reset_query()
        self._searching = True
        self.input_panel.set_status("Analysing…")
        self.results.clear(ANALYSING_INPUT)
        self.ui.header_changed()
        self.host.search(self._next("input"), self._input_path)
        self._request_references(message=False)

    def _request_references(self, message: bool = True) -> None:
        library = self.library_panel.current_library()
        if not library or self._refs_pending:
            return
        if self.library_panel.removing:  # its saved results are going: read again if it stays
            self._refs_skipped = True
            if message:
                self.results.show_message("Removing the library…")
            return
        self._refs_pending = True
        if message:
            self.results.show_message("Reading the library…")
        self.host.load_references(self._next("refs"), library)

    def _on_input_ready(self, token, analysis) -> None:
        if not self._current("input", token):
            return
        self._searching = False
        self._analysis = analysis
        self._adjusted = None
        people = analysis.people
        self.controls.set_query_person(people[0] if people else None)
        if not people:
            self._person = None
            self.input_panel.show_people([], None)
            self.input_panel.set_status("No person found in this image")
            self.results.clear(NO_PERSON)
            return
        self._person = 0  # the most prominent
        self.input_panel.show_people(people, 0, (analysis.width, analysis.height))
        n = len(people)
        self.input_panel.set_status(
            "1 person found" if n == 1 else
            f"{n} people found; click one to match, or press Tab until the picture is outlined and use the Left and "
            "Right keys")
        self._request_score()

    def _on_input_failed(self, token, error: HostError) -> None:
        if not self._current("input", token):
            return
        self._searching = False
        self._reset_query()
        if error.kind == "stopped":  # Unload now (or an engine change) ended the search: not an error
            self.results.clear("The search was stopped.")
            self.input_panel.set_status(
                "The engine was unloaded before the search finished. Choose the image again to search.")
            return
        self._input_failed = True
        self.results.clear(INPUT_FAILED)
        self.input_panel.set_status(f"{error.title}. {error.message}", "error")
        if error.kind == "not_enough_vram":
            self._show_vram(error)
        elif error.kind in ("load_failed", "engine_error", "other"):
            self._show_message(error)

    def _on_person_clicked(self, index: int) -> None:
        if self._analysis is None or not 0 <= index < len(self._analysis.people):
            return
        self._person = index
        self.input_panel.set_selected(index)
        self.controls.set_query_person(self._analysis.people[index])
        self._request_score()
        self._update_compare()

    def _request_score(self) -> None:
        if self._analysis is None or self._person is None:
            return
        if not self.library_panel.current_library():
            self.results.clear("Choose or create a library to see the matches.")
            return
        if self._refset is None:
            self._request_references()  # (does nothing while a reading is on its way)
            return
        self._rank_parts_left_out = bool(self._left_out())
        self.host.score(
            self._next("rank"), self._refset, self._query_person(),
            self.controls.weights(), self.controls.allow_mirror(), self.controls.check_everyone(),
        )

    def _on_references_ready(self, token, refset) -> None:
        if not self._current("refs", token):
            return
        self._refs_pending = False
        self._refset = refset
        self._request_score()

    def _on_references_failed(self, token, error: HostError) -> None:
        if not self._current("refs", token):
            return
        self._refs_pending = False
        if self.library_panel.removing:
            self._refs_skipped = True
            return  # it is gone already; the panel says so when the removal ends
        self.results.clear(f"{error.title}. {error.message}")

    def _on_ranked(self, token, result) -> None:
        if self._current("rank", token):
            self.results.set_parts_left_out(self._rank_parts_left_out)
            self.results.set_references(self._refset)
            self.results.set_result(result)
            self._follow_compare()

    def _on_rank_failed(self, token, error: HostError) -> None:
        if self._current("rank", token):
            self.results.clear(f"{error.title}. {error.message}")

    def _reload_and_rescore(self) -> None:
        """The library was chosen, edited, removed or analysed: whatever was asked about the old
        one is dropped, the saved results are read again, then scored again."""
        if self.batch_window is not None:
            self.batch_window.library_changed()
        self._invalidate()
        self.results.clear(self._no_match_reason())
        self.ui.header_changed()
        self._request_score()
        self.new_files.check()

    def _no_match_reason(self) -> str | None:
        """What the empty results say when it is not the library that is missing."""
        if self._searching:
            return ANALYSING_INPUT
        if self._analysis is not None and not self._analysis.people:
            return NO_PERSON
        if self._input_failed:
            return INPUT_FAILED
        return None

    def _on_library_selected(self, name: str) -> None:
        self.settings.last_library = name or None
        self._save_settings()
        self._reload_and_rescore()

    # -- indexing -------------------------------------------------------------------------
    def _set_running(self, running: bool, library: str = "") -> None:
        self.library_panel.set_running(running)
        self._sync_clear_button()
        self._index_state = (running, 0, 0, library)
        if running:
            self.new_files.invalidate()
        self.ui.index_changed(*self._index_state)

    def _on_remove_failed(self) -> None:
        """The library stays. What is shown stays too, unless something could not be read meanwhile."""
        self.new_files.check()
        if self._refs_skipped:
            self._reload_and_rescore()

    def _sync_clear_button(self, *_changed) -> None:
        """Clear saved results in the open settings: off during an analysis, a removal or a batch.
        The Batch window's Start follows the same changes."""
        if self.batch_window is not None:
            self.batch_window.sync()
        if self.settings_dialog is not None:
            removing = self.library_panel.removing
            batch = self.host.batch_running
            self.settings_dialog.set_clear_enabled(
                not (removing or batch or self.library_panel.is_running()),
                CLEAR_NOT_REMOVING if removing else BATCH_BUSY_NOTE if batch else CLEAR_NOT_ANALYSING)

    def _start_index(self, library: str) -> None:
        if self.clearing or self.library_panel.removing:
            self.show_note("error", CLEARING_BUSY_NOTE if self.clearing else REMOVING_BUSY_NOTE)
            return
        if self.host.batch_running:
            self.show_note("error", BATCH_BUSY_NOTE)
            return
        self._invalidate()  # the saved results are about to change
        self._set_running(True, library)
        if not self.host.start_index(self._next("index"), library):
            self._set_running(False)
        self._request_score()  # the results saved so far, not a "Reading..." that stays for the whole run

    def _on_index_progress(self, token, done: int, total: int, path: str, status) -> None:
        if self._current("index", token):
            self.library_panel.show_progress(done, total, path)
            self._index_state = (True, done, total, self._index_state[3])
            self.ui.index_changed(*self._index_state)

    def _on_index_finished(self, token, summary) -> None:
        if not self._current("index", token):
            return
        self._set_running(False)
        self.library_panel.show_summary(summary)
        self._reload_and_rescore()

    def _on_index_failed(self, token, error: HostError) -> None:
        if not self._current("index", token):
            return
        self._set_running(False)
        self.library_panel.show_error(error)
        self._reload_and_rescore()  # images saved before the failure count, as after Stop
        if error.kind == "not_enough_vram":
            self._show_vram(error, retry_library=self.library_panel.current_library())
        elif error.kind in ("load_failed", "engine_error", "other"):
            self._show_message(error)

    # -- engine and card ------------------------------------------------------------------
    def _apply_engine(self, engine: str, device: str, idle_minutes: float) -> None:
        """Switch engine or card. Query, reference set and results are cleared (nothing from the
        old engine stays on screen); the input is searched again with the new engine."""
        device = device_for(engine, device)
        self.host.set_engine(engine, device, idle_minutes)
        self.engine, self.device, self.idle_minutes = engine, device, idle_minutes
        if self.batch_window is not None:
            self.batch_window.library_changed()  # its rows were scored by the old engine
        self._invalidate()
        self._expect["input"] = None
        self._expect["index"] = None  # a run of the old engine ends; its replies are dropped
        self._reset_query()
        self.results.clear()
        self._set_running(False)
        library_changed = self.library_panel.set_engine(self.host.engine_id, engine)
        self._update_badge()
        if library_changed:
            self._on_library_selected(self.library_panel.current_library() or "")
        if self.batch_window is not None:
            self.batch_window.sync()  # the panel has the new engine's counts only now
        if self._input_path:
            self._start_search(self._input_path)
        self.new_files.check()

    def _adopt_dialog(self, attr: str, dialog) -> None:
        """Keep ``dialog`` in ``self.<attr>`` while it is open; when it finishes the attribute goes
        back to None and the dialog is deleted, so a closed dialog does not stay as a hidden child."""
        setattr(self, attr, dialog)

        def release(_result: int = 0) -> None:
            if getattr(self, attr, None) is dialog:
                setattr(self, attr, None)
            dialog.deleteLater()

        dialog.finished.connect(release)

    def open_settings(self) -> None:
        if self.ui.open_side("settings"):
            return  # the new look's settings panel
        running = {"engine": self.engine, "device": self.device,
                   "idle_minutes": self.idle_minutes, "theme": self.mode}  # the rest is as saved
        dialog = SettingsDialog(self.settings, self._card_lister, self, running,
                                clear_enabled=not (self.library_panel.is_running() or self.library_panel.removing))
        dialog.applied.connect(self._on_settings_applied)
        dialog.clear_results_requested.connect(self._confirm_clear_results)
        self._adopt_dialog("settings_dialog", dialog)
        self._sync_clear_button()
        dialog.open()

    def _confirm_clear_results(self) -> None:
        if self.host.batch_running:
            self.show_note("error", BATCH_BUSY_NOTE)
            return
        if self.library_panel.is_running():
            self.show_note("error", CLEAR_BUSY_NOTE)
            return
        if self.library_panel.removing:
            self.show_note("error", REMOVING_BUSY_NOTE)
            return
        if self.clearing:
            self.show_note("error", CLEARING_BUSY_NOTE)
            return
        dialog = ConfirmDialog(
            "Clear saved results?",
            "The saved poses and thumbnails of every library, for every engine, are deleted. "
            "Your libraries keep their folders; Analyse builds the results again. Your image files "
            "are not touched: nothing is deleted, moved or changed in your folders.",
            "Clear saved results", danger=True, parent=(
                self.settings_dialog if self.settings_dialog is not None and self.settings_dialog.isVisible()
                else self),
        )
        dialog.confirmed.connect(self._clear_results)
        self._adopt_dialog("clear_dialog", dialog)
        dialog.open()

    @property
    def clearing(self) -> bool:
        """True while the saved results are being cleared in the background."""
        return self._clear_thread is not None

    def _clear_results(self) -> None:
        """Delete every saved analysis and thumbnail. It runs in a thread (it can take many seconds
        for a large library); the rest happens in ``_on_clear_finished`` on the UI thread."""
        if self.host.batch_running:  # it started while the question was open
            self.show_note("error", BATCH_BUSY_NOTE)
            return
        if self.clearing or self.library_panel.removing:
            self.show_note("error", CLEARING_BUSY_NOTE if self.clearing else REMOVING_BUSY_NOTE)
            return
        data_dir = self.data_dir

        def work() -> None:
            try:
                result, error = clear_analyses(data_dir), None
            except Exception as exc:  # noqa: BLE001 - every kind is reported by _on_clear_finished
                result, error = None, exc
            try:
                self._clear_finished.emit(result, error)
            except (RuntimeError, TypeError):
                pass  # the window was deleted while this ran

        self.show_note("muted", CLEARING_NOTE)
        self._note_timer.stop()  # the note stays until the clearing ends
        self._clear_thread = threading.Thread(target=work, name="posematch-clear", daemon=False)
        self._clear_thread.start()
        self.new_files.invalidate()
        self._sync_clear_button()

    def _on_clear_finished(self, result, error) -> None:
        if self._clear_done_at_close:
            return  # the window closed and waited for the clearing; nothing to show or reload now
        # Nothing was loaded or changed meanwhile that this would miss: a refusal changes nothing,
        # so the window keeps what it shows. After a clear, _reload_and_rescore drops the old results.
        self._clear_thread = None
        if error is not None:
            self.new_files.check()
            self._sync_clear_button()
            if isinstance(error, LockHeldError):
                self.show_note("error", CLEAR_BUSY_NOTE)
            elif isinstance(error, sqlite3.Error):  # raised before or at the commit: nothing changed
                self.show_note("error", f"The saved results could not be cleared: {error}")
            elif isinstance(error, (LibraryError, OSError)):
                self.show_note("error", str(error))
            else:
                self.show_note("error", f"The saved results could not be cleared: {error}")
            return
        self.library_panel.summary.setVisible(False)  # "Analysed now ..." is about results that are gone
        self.library_panel.refresh()
        self._reload_and_rescore()
        analyses = "1 saved analysis" if result.analyses == 1 else f"{result.analyses} saved analyses"
        thumbs = "1 thumbnail" if result.thumbnails == 1 else f"{result.thumbnails} thumbnails"
        if result.thumbnails_failed:
            failed = ("1 thumbnail" if result.thumbnails_failed == 1
                      else f"{result.thumbnails_failed} thumbnails")
            self.show_note(
                "error",
                f"Cleared {analyses} and {thumbs}. {failed} could not be deleted; "
                "analysing the library again replaces them.")
            return
        self.show_note("muted", f"Cleared {analyses} and {thumbs}.")

    def _on_settings_applied(self, changed: dict) -> None:
        """``changed`` holds only the fields the user changed in the dialog. Only those are written
        to the settings (a command-line value stays out of the file unless its field was changed)
        and only a changed engine or card restarts the engine: a new idle time goes to the one
        that is running, so its loaded model, a running analysis and the results stay."""
        s = self.settings
        for key in ("engine", "device", "idle_minutes", "theme", "check_new_files"):
            if key in changed:
                if key == "device" and engine_cpu_only(changed.get("engine", self.engine)):
                    continue  # "cpu" comes with the engine; the chosen card stays remembered
                setattr(s, key, changed[key])
        if "theme" in changed and changed["theme"] != self.mode:
            self.set_theme(changed["theme"], save=False)
        if changed:
            self._save_settings()
        if "check_new_files" in changed:
            self.new_files.check()
        if "engine" not in changed and "device" not in changed:
            if "idle_minutes" in changed:
                self.idle_minutes = changed["idle_minutes"]
                self.host.set_idle_minutes(self.idle_minutes)
        else:
            self._apply_engine(
                changed.get("engine", self.engine), changed.get("device", self.device),
                changed.get("idle_minutes", self.idle_minutes),
            )

    def _show_vram(self, error: HostError, retry_library: str | None = None) -> None:
        dialog = VramDialog(error, self)
        dialog.use_card.connect(lambda name: self._use_card(name, retry_library))
        self._adopt_dialog("vram_dialog", dialog)
        dialog.open()

    def _use_card(self, name: str, retry_library: str | None) -> None:
        """'Use <other card>': switch the card and repeat what failed."""
        self.settings.device = name
        self._save_settings()
        self._apply_engine(self.engine, name, self.idle_minutes)  # searches the input again
        if retry_library:
            self._start_index(retry_library)

    def _show_message(self, error: HostError) -> None:
        dialog = MessageDialog(error.title, error.message, self)
        self._adopt_dialog("message_dialog", dialog)
        dialog.open()

    # -- theme and settings ---------------------------------------------------------------
    def _sync_theme_button(self) -> None:
        # The icon shows where the click goes: the sun on dark, the moon on light.
        self.theme_button.setIconName("sun" if self.mode == theme.DARK else "moon")
        self.theme_button.setLabel("Switch to light theme" if self.mode == theme.DARK else "Switch to dark theme")

    def _save_settings(self) -> None:
        try:
            settings_module.save(self.settings, self.data_dir)
            self.save_error = None
        except OSError as exc:
            self.save_error = str(exc)
            self.show_note("error", f"Your settings could not be saved, so this change is lost when the app closes. {exc}")

    def set_theme(self, mode: str, *, save: bool = True) -> None:
        """Switch the theme live; with ``save`` the choice is written to settings.json."""
        if mode not in theme.MODES:
            raise ValueError(f"unknown theme {mode!r}")
        self.mode = mode
        theme.apply(QApplication.instance(), mode)
        self._sync_theme_button()
        if save:
            self.settings.theme = mode
            self._save_settings()

    def toggle_theme(self) -> None:
        self.set_theme(theme.LIGHT if self.mode == theme.DARK else theme.DARK)
