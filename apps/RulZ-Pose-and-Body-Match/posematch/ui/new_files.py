"""The new-files notice: when the library is checked for new images, the thread that checks, and
the words for the answer. The check itself is ``library/check.py``; it only reads.

One daemon thread at a time runs checks and only the newest request counts: an older one is
cancelled and its answer dropped. A check that hangs on a drive cannot be stopped, so at most one
newer request waits behind it, however many are made, and the app closes without waiting.
"""

from __future__ import annotations

import ntpath
import threading
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal

from posematch.library.check import check_library

ACTIVATION_PAUSE_S = 60.0  # coming back to the window checks at most once in this time

Target = tuple[str | Path, str, str]  # data folder, library, engine id


def counts_text(new: int, changed: int) -> str:
    """"12 new images, 3 changed": only the parts that are not 0, "" when both are."""
    parts = []
    if new:
        parts.append(f"{new} new {'image' if new == 1 else 'images'}")
    if changed:
        parts.append(f"{changed} changed")
    return ", ".join(parts)


def unchecked_text(paths: tuple[str, ...]) -> str:
    """The sentence about sources that could not be checked, "" when there are none."""
    if not paths:
        return ""
    more = f" and {len(paths) - 1} more" if len(paths) > 1 else ""
    return f"Could not be checked: {paths[0]}{more}."


def unchecked_short(paths: tuple[str, ...], limit: int = 26) -> str:
    """The same sentence with only the end of the first path, for a panel with room for one line."""
    if not paths:
        return ""
    name = ntpath.basename(paths[0].rstrip("\\/")) or paths[0]  # (ntpath knows both separators)
    if len(name) > limit:
        name = name[:limit - 1] + "…"
    return unchecked_text((name, *paths[1:]))


class NewFiles(QObject):
    """Runs the checks. ``changed(CheckResult or None)`` says what to show (None: nothing).

    ``target()`` gives what may be checked now, or None when nothing may (switched off, no library,
    an analysis, removal or clearing is running). It is asked on the UI thread only, when a check
    starts and again when its answer arrives."""

    changed = Signal(object)
    _answered = Signal(int, object, object)  # serial, target, CheckResult or None

    def __init__(
        self, target: Callable[[], Target | None], parent: QObject | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(parent)
        self._target = target
        self._clock = clock
        self._lock = threading.Lock()
        self._serial = 0  # of the newest request: every older one is cancelled
        self._waiting: tuple[int, Target] | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self._busy: Target | None = None  # of the newest request while it is not answered
        self._started: float | None = None
        self._answered.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    # -- the rules (UI thread) ------------------------------------------------------------
    def check(self, *, keep: bool = False) -> None:
        """Check what can be checked now. The notice is taken away first, because it may be about
        an older state; ``keep`` leaves it until the answer (nothing is known to have changed)."""
        target = None if self._closed else self._target()
        if target is None:
            self.invalidate()
            return
        if not keep:
            self.changed.emit(None)
        self._started = self._clock()
        self._busy = target
        with self._lock:
            self._serial += 1
            self._waiting = (self._serial, target)
            if self._thread is None:
                thread = threading.Thread(target=self._run, name="posematch-new-files", daemon=True)
                try:
                    thread.start()
                except RuntimeError:  # no more threads: no notice
                    self._waiting = self._busy = None
                    return
                self._thread = thread

    def window_activated(self) -> None:
        """The window is active again: images may have been added meanwhile."""
        if self._started is not None and self._clock() - self._started < ACTIVATION_PAUSE_S:
            return
        if self._busy is not None and self._busy == self._target():
            return  # a slow one is still on its way: starting over would never end it
        self.check(keep=True)

    def invalidate(self) -> None:
        """What was checked is changing: cancel, and take the notice away."""
        self._cancel()
        self.changed.emit(None)

    def close(self) -> None:
        """For the window's end. Never waits: a check that hangs is left behind."""
        with self._lock:
            self._closed = True
        self._cancel()

    def _cancel(self) -> None:
        self._busy = None
        with self._lock:
            self._serial += 1
            self._waiting = None

    def _deliver(self, serial: int, target: Target, result: object) -> None:
        if serial != self._serial or self._closed:
            return
        self._busy = None
        if self._target() == target:
            self.changed.emit(result)

    # -- the thread -----------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            with self._lock:
                job, self._waiting = self._waiting, None
                if job is None:
                    self._thread = None
                    return
            serial, target = job
            try:
                result = check_library(*target, cancelled=lambda s=serial: s != self._serial)
            except Exception:  # noqa: BLE001 - library removed, database busy or damaged: no notice
                result = None
            if result is not None and result.cancelled:
                continue
            with self._lock:
                if serial == self._serial and not self._closed:
                    try:
                        self._answered.emit(serial, target, result)
                    except (RuntimeError, TypeError):
                        pass  # the window was deleted while this ran
