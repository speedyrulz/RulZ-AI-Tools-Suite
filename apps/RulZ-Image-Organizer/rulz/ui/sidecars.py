"""Keeps the XMP sidecars up to date after edits (see rulz/xmp.py): runs on its own thread with its own library
connection, a moment after the last change, and never on the UI thread."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from .. import xmp
from ..db import Database

DEBOUNCE_MS = 2000          # wait this long after an edit, so a burst of edits is one run
SCANNING_MS = 10_000        # while a scan runs (it reports changes every few seconds)


class _SyncThread(QThread):
    finished_with = Signal(object)    # xmp.SidecarResult, or None when the run failed

    def __init__(self):
        super().__init__()
        self.stop_requested = False

    def run(self):
        db = None
        result = None
        try:
            db = Database()
            result = xmp.sync(db, should_stop=lambda: self.stop_requested)
        except Exception:  # noqa: BLE001 - never take the app down for a sidecar
            traceback.print_exc()
        finally:
            if db is not None:
                try:
                    db.close()
                except Exception:  # noqa: BLE001
                    pass
        self.finished_with.emit(result)


class SidecarSync(QObject):
    """``request()`` after anything that can change a photo's names, faces or favourite; two seconds later (once
    the burst of edits is over, and no copy or move is running) the sidecars are brought up to date on a
    background thread. Does nothing while the setting is off."""

    done = Signal(object)   # the xmp.SidecarResult of a run that wrote, removed or could not write something

    def __init__(self, ctx):
        super().__init__(ctx)
        self.ctx = ctx
        self.thread: _SyncThread | None = None
        self._again = False
        self.runs = 0
        self._shut = False
        self.last = None
        self._timer = QTimer(self, singleShot=True, interval=DEBOUNCE_MS)
        self._timer.timeout.connect(self._fire)

    @property
    def running(self) -> bool:
        return self.thread is not None

    def request(self) -> None:
        """Something may have changed: sync soon (if sidecars are on)."""
        if self._shut:
            return
        try:
            if not xmp.enabled(self.ctx.db):
                return
        except Exception:  # noqa: BLE001 - a busy library: the next edit asks again
            return
        if self.thread is not None:
            self._again = True
        elif not self._timer.isActive():
            scanning = self.ctx.scanner.running and self.ctx.scanner.thread.job == "scan"
            self._timer.start(SCANNING_MS if scanning else DEBOUNCE_MS)

    def _fire(self) -> None:
        if self.thread is not None:
            self._again = True
            return
        job = self.ctx.scanner.thread.job if self.ctx.scanner.thread is not None else None
        if job in ("transfer", "remove", "regroup") or self.ctx.scanner.cancelable:
            self._timer.start(DEBOUNCE_MS)   # a file job is moving photos or writing sidecars itself
            return
        try:
            if not xmp.enabled(self.ctx.db):
                return
        except Exception:  # noqa: BLE001
            return
        t = _SyncThread()
        t.finished_with.connect(self._finished)
        t.finished.connect(self._cleanup)
        self.thread = t
        t.start()

    def _finished(self, result) -> None:
        self.runs += 1
        self.last = result
        if result is not None and (result.changed or result.failed or result.foreign):
            self.done.emit(result)

    def _cleanup(self) -> None:
        t, self.thread = self.thread, None
        if t is not None:
            t.deleteLater()
        if self._again:
            self._again = False
            self._timer.start(DEBOUNCE_MS)

    def cancel(self, wait_ms: int = 3000) -> None:
        """Sidecars were turned off: drop what is waiting and end a run in progress (at its next photo)."""
        self._timer.stop()
        self._again = False
        t = self.thread
        if t is not None:
            t.stop_requested = True
            t.wait(wait_ms)

    def shutdown(self, wait_ms: int = 5000) -> None:
        """Stop for good (the window is closing): a run in progress ends at its next photo."""
        self._shut = True
        self._timer.stop()
        self._again = False
        t = self.thread
        if t is not None:
            t.stop_requested = True
            t.wait(wait_ms)
