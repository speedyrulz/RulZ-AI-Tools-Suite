"""The shortlist: pinned, hidden and "used" marks on results, and saving several copies at once.

The marks themselves are ``library/marks.py``. Here they are written off the UI thread, one after
the other (``MarkStore``), and the screen changes when the file has; ``Shortlist`` adds the menu
entries, answers the P and H keys, marks a result "used" after its picture was handed over, and
runs one "Save N copies" at a time. The badges and chips are drawn by ``results.py``.
"""

from __future__ import annotations

import os
import queue
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QMenu

from posematch.library.datadir import MARKS_NAME
from posematch.library.marks import Mark, Marks, MarksError
from posematch.library.rank import RankedEntry

from . import handover

if TYPE_CHECKING:
    from .main_window import MainWindow

CLOSE_WAIT_S = 10.0  # at the app's close, for the marks still being written
ALREADY_SAVING = "Copies are already being saved. Stop that first, or wait until it has ended."
SAVE_FLIPPED_TEXT = "Save mirrored ones flipped"
STOP_TEXT = "Stop saving"

_NOT_READ = (-1, -1, -1)  # a stamp no file has: the next look reads it

Notify = Callable[[str, str], None]  # (tone, text), as the hand-over actions give their results


def _stamp(path: Path) -> tuple[int, int, int] | None:
    """What tells that a file was written again (the marks file is replaced, never edited)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


class MarkStore(QObject):
    """The marks as the screen shows them (``marks``), and one thread that reads and writes the
    file, in the order asked. A write can wait 2 s for another window, so none is on the UI thread.
    A failed write leaves ``marks`` as the file has them."""

    changed = Signal()  # ``marks`` is a new object
    warned = Signal(str)  # what reading the file again had to say
    _answered = Signal(object)  # from the thread

    def __init__(self, data_dir: str | Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._data_dir = Path(data_dir)
        self._path = self._data_dir / MARKS_NAME
        stamp = _stamp(self._path)  # before the read: a write during it is read at the next look
        self.marks, self.warnings = Marks.load(self._data_dir)
        self._latest = self.marks  # this and the next: the thread's own
        self._seen = _NOT_READ if self.marks.unread else stamp
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._unanswered = 0
        self._looking = False
        self._asked: list[tuple[frozenset[str], dict[str, bool]]] = []  # changes not saved yet
        self._answered.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    @property
    def busy(self) -> bool:
        return self._unanswered > 0

    def wanted(self, key: str) -> Mark:
        """The marks a picture has once every change asked for is saved: a second press of P before
        the first is saved then unpins."""
        mark = self.marks.get(key)
        values = {"pinned": mark.pinned, "hidden": mark.hidden, "used": mark.used}
        for keys, marks in self._asked:
            if key in keys:
                values.update(marks)
                if marks.get("pinned"):
                    values["hidden"] = False
                if marks.get("hidden"):
                    values["pinned"] = False
        return Mark(**values)

    def change(
        self, keys: Iterable[str], done: Callable[[MarksError | None], None] | None = None, **marks: bool
    ) -> None:
        keys = list(keys)
        asked = (frozenset(keys), marks)
        self._asked.append(asked)

        def write() -> list[str]:
            self._latest = self._latest.change(keys, **marks)
            return []

        def finish(error: MarksError | None) -> None:
            self._asked.remove(asked)
            if done is not None:
                done(error)

        self._put(write, finish)

    def clear_used(self, done: Callable[[int, MarksError | None], None]) -> None:
        """Remove every "used" mark; ``done(how many there were, error)``."""
        count = [0]

        def write() -> list[str]:
            warnings = self._look()  # another window may have marked more
            count[0] = len(self._latest.keys("used"))
            self._latest = self._latest.clear("used")
            return warnings

        self._put(write, lambda error: done(count[0], error))

    def reload_if_changed(self) -> None:
        """Read the file again if another window wrote it. Never waits."""
        if self._looking:
            return
        self._looking = True

        def finish(_error: MarksError | None) -> None:
            self._looking = False

        self._put(self._look, finish)

    def close(self, timeout: float = CLOSE_WAIT_S) -> bool:
        """Write what was asked for, waiting up to ``timeout`` seconds. True when all is done."""
        self._closed = True
        thread = self._thread
        if thread is None:
            return True
        self._jobs.put(None)
        thread.join(timeout)
        return not thread.is_alive()

    def _put(self, work: Callable[[], list[str]], finish: Callable[[MarksError | None], None]) -> None:
        if self._closed:
            return
        self._unanswered += 1
        self._jobs.put((work, finish))
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="posematch-marks", daemon=True)
            self._thread.start()

    def _look(self) -> list[str]:
        """(The thread.) Read the marks again when the file changed; returns the warnings."""
        stamp = _stamp(self._path)
        if stamp == self._seen:
            return []
        try:
            self._path.read_bytes()
        except FileNotFoundError:
            pass
        except OSError:
            return []  # held for a moment: the marks shown stay, and the next look tries again
        marks, warnings = Marks.load(self._data_dir)
        if marks.unread:
            return []  # the same
        self._latest, self._seen = marks, stamp
        return warnings

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            work, finish = job
            warnings: list[str] = []
            error: MarksError | None = None
            try:
                warnings = work()
            except MarksError as exc:
                error = exc
            except Exception as exc:  # noqa: BLE001 - told to the user, the thread goes on
                error = MarksError(f"The mark was not saved ({exc}).")
            if error is not None:
                try:
                    self._look()  # show what the file has
                except Exception:  # noqa: BLE001
                    pass
            try:
                self._answered.emit((self._latest, warnings, finish, error))
            except (RuntimeError, TypeError):
                pass  # the window was deleted while this ran

    def _deliver(self, answer: tuple) -> None:
        marks, warnings, finish, error = answer
        self._unanswered -= 1
        new = marks is not self.marks
        self.marks = marks
        finish(error)
        if new:
            self.changed.emit()
        if warnings:
            self.warned.emit(" ".join(warnings))


def _add(menu: QMenu, text: str, slot: Callable[[], None], key: str = "") -> None:
    """An entry; ``key`` is only shown beside it (the grid itself answers the key)."""
    action = menu.addAction(f"{text}\t{key}" if key else text)
    action.triggered.connect(lambda _checked=False: slot())


class Shortlist(QObject):
    """What the main window's results and menus can do with marks, and "Save N copies"."""

    save_flipped_changed = Signal(bool)  # "Save mirrored ones flipped" was switched

    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._window = window
        self._stop: threading.Event | None = None  # of the running "Save N copies": set to stop it
        self.store = MarkStore(window.data_dir, self)
        self.store.changed.connect(self._show_marks)
        self.store.warned.connect(lambda text: window.show_note("error", text))
        window.results.selection_menu_requested.connect(self.fill_selection_menu)
        window.results.mark_key_pressed.connect(self.toggle)
        window.results.stop_button.clicked.connect(self.stop_saving)
        window.results.dragged_out.connect(lambda entry: self.mark_used([entry.key]))
        self._show_marks()

    @property
    def saving(self) -> bool:
        return self._stop is not None

    def claim_saving(self) -> threading.Event | None:
        """Take the app's one "save several" for a job (also the Batch window's): the event that
        stops it, or None while one is running. ``release_saving`` when the job has ended."""
        if self._stop is not None:
            return None
        self._stop = threading.Event()
        return self._stop

    def release_saving(self) -> None:
        self._stop = None

    def window_activated(self) -> None:
        self.store.reload_if_changed()

    def close(self) -> None:
        """For the window's end, after the hand-over jobs have finished: nothing asked for is lost."""
        handover.deliver_jobs()  # what a last copy or save marks as used
        self.store.close()

    def _show_marks(self) -> None:
        self._window.results.set_marks(self.store.marks)

    # -- marks ----------------------------------------------------------------------------
    def set_mark(self, keys: list[str], mark: str, value: bool, notify: Notify | None = None) -> None:
        tell = notify or self._window.show_note

        def done(error: MarksError | None) -> None:
            if error is not None:
                tell("error", str(error))

        self.store.change(keys, done, **{mark: value})

    def mark_used(self, keys: list[str], notify: Notify | None = None) -> None:
        """A picture was copied, saved or dragged out."""
        if keys:
            self.set_mark(keys, "used", True, notify)

    def toggle(self, mark: str, entries: list[RankedEntry]) -> None:
        """P or H: mark all of them; only when all have the mark, take it away."""
        self.set_mark([e.key for e in entries], mark, not self._all_have(entries, mark))

    def clear_all_used(self) -> None:
        def done(count: int, error: MarksError | None) -> None:
            if error is not None:
                self._window.show_note("error", str(error))
                return
            marks = "1 used mark" if count == 1 else f"{count} used marks"
            self._window.show_note("muted", f"Cleared {marks}.")

        self.store.clear_used(done)

    def _all_have(self, entries: list[RankedEntry], mark: str) -> bool:
        return all(getattr(self.store.wanted(e.key), mark) for e in entries)

    # -- the menus ------------------------------------------------------------------------
    def add_mark_actions(self, menu: QMenu, entry: RankedEntry, *, grid: bool, notify: Notify) -> None:
        """Pin, hide and the used mark of one result, after its hand-over actions. ``grid``: the
        menu of a tile, which shows the keys and offers to clear every used mark."""
        menu.addSeparator()
        mark = self.store.wanted(entry.key)
        keys = [entry.key]
        _add(menu, "Unpin" if mark.pinned else "Pin",
             lambda: self.set_mark(keys, "pinned", not mark.pinned, notify), "P" if grid else "")
        _add(menu, "Show again" if mark.hidden else "Hide",
             lambda: self.set_mark(keys, "hidden", not mark.hidden, notify), "H" if grid else "")
        if mark.used:
            _add(menu, "Clear used mark", lambda: self.set_mark(keys, "used", False, notify))
        if not grid:
            return
        if self.store.marks.keys("used"):
            _add(menu, "Clear all used marks", self.clear_all_used)
        if self.saving:
            menu.addSeparator()
            _add(menu, STOP_TEXT, self.stop_saving)

    def fill_selection_menu(self, entries: list[RankedEntry], menu: QMenu) -> None:
        """The menu of a right-click inside a selection of several tiles: it is for all of them."""
        window = self._window
        settings = window.settings
        count = len(entries)
        flip = settings.save_flipped
        mirrored = sum(1 for e in entries if e.mirrored)
        items = [handover.SaveItem(e.path, flipped=e.mirrored and flip) for e in entries]
        keys = [e.key for e in entries]
        label = f"Save {count} copies" + (f" ({mirrored} flipped)" if mirrored and flip else "")
        folder = handover.remembered_folder(settings)
        if folder:
            _add(menu, f"{label} to {handover._menu_label(folder)}", lambda: self.save(items, keys, folder))
        _add(menu, f"{label} to another folder…", lambda: self._ask_and_save(items, keys))
        if mirrored:
            action = menu.addAction(SAVE_FLIPPED_TEXT)
            action.setCheckable(True)
            action.setChecked(flip)
            action.toggled.connect(self.set_save_flipped)
        if self.saving:
            _add(menu, STOP_TEXT, self.stop_saving)
        menu.addSeparator()
        pinned, hidden = self._all_have(entries, "pinned"), self._all_have(entries, "hidden")
        _add(menu, f"Unpin {count}" if pinned else f"Pin {count}",
             lambda: self.set_mark(keys, "pinned", not pinned), "P")
        _add(menu, f"Show {count} again" if hidden else f"Hide {count}",
             lambda: self.set_mark(keys, "hidden", not hidden), "H")
        used = [e.key for e in entries if self.store.wanted(e.key).used]
        if used:
            _add(menu, "Clear used mark", lambda: self.set_mark(used, "used", False))
        if self.store.marks.keys("used"):
            _add(menu, "Clear all used marks", self.clear_all_used)

    # -- save several ---------------------------------------------------------------------
    def set_save_flipped(self, on: bool) -> None:
        """"Save mirrored ones flipped" was switched, here or in the Batch window."""
        self._window.settings.save_flipped = on
        self._window._save_settings()
        self.save_flipped_changed.emit(on)

    def _ask_and_save(self, items: list, keys: list[str]) -> None:
        if self.saving:
            self._window.show_note("error", ALREADY_SAVING)
            return
        handover._ask_folder(
            self._window, "Save copies to folder", os.path.dirname(items[0].path), self._window.settings,
            self._window._save_settings, lambda folder: self.save(items, keys, folder))

    def save(self, items: list, keys: list[str], folder: str) -> None:
        """One job for all ``items`` (``handover.SaveItem``); ``keys`` are their pictures."""
        stop = self.claim_saving()
        if stop is None:
            self._window.show_note("error", ALREADY_SAVING)
            return
        self._window.results.stop_button.setVisible(True)
        self._window.results.stop_button.setEnabled(True)
        self._show_progress(0, len(items))

        def done(result: handover.SeveralResult) -> None:
            self.release_saving()
            self._window.results.stop_button.setVisible(False)
            self._window.show_note("muted" if result.ok else "error", result.text)
            self.mark_used([keys[index] for index, _path in result.saved])

        handover.save_several(items, folder, done=done, progress=self._show_progress,
                              cancelled=stop.is_set)

    def stop_saving(self) -> None:
        if self._stop is not None:
            self._stop.set()
            self._window.results.stop_button.setEnabled(False)  # the file being written is finished

    def _show_progress(self, done: int, total: int) -> None:
        if done and self._window.error_shown():
            return  # an error can be read before the progress goes on over it
        self._window.show_note("muted", f"Saving {done} of {total}…", stay=True)
