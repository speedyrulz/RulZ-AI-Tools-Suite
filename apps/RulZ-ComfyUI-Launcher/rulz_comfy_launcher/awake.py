"""Keeps the PC awake while a queue is running. No Qt.

Windows is asked with ``SetThreadExecutionState``: the PC does not go to sleep by itself, the screen can
still turn off. The request belongs to the thread that made it, so every call comes from the GUI thread, and
it ends with the launcher. On other systems nothing happens.
"""
from __future__ import annotations

import sys
from typing import Callable

from .afterqueue import BusyTracker

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

SILENT_LIMIT_SECONDS = 2 * 60 * 60.0   # a busy server that has not answered for this long counts no more


def _set_execution_state(flags: int) -> bool:
    """The real call. False when Windows refused it."""
    if sys.platform != "win32":
        return True
    import ctypes
    try:
        call = ctypes.WinDLL("kernel32").SetThreadExecutionState
        call.argtypes = [ctypes.c_uint32]
        call.restype = ctypes.c_uint32
        return bool(call(flags))
    except (OSError, AttributeError):
        return False


class KeepAwake:
    def __init__(self, call: Callable[[int], bool] = _set_execution_state):
        self._call = call
        self._gave_up: set[str] = set()
        self.on = False

    def update(self, enabled: bool, tracker: BusyTracker, rescue: bool = False) -> list[str]:
        """Ask for or let go of the PC, from what is known about the servers now. Returns the busy servers
        that have just gone without an answer for too long (each is returned once). ``rescue``: jobs are on
        their way to a restarted server."""
        busy = tracker.busy_ids()
        silent = {i for i in busy if tracker.silent_seconds(i) >= SILENT_LIMIT_SECONDS}
        new = [i for i in busy if i in silent and i not in self._gave_up]
        self._gave_up = silent if enabled else set()
        self._set(enabled and (rescue or len(silent) < len(busy)))
        return new if enabled else []

    def release(self) -> None:
        self._set(False)

    def _set(self, on: bool) -> None:
        if on == self.on:
            return
        done = self._call(ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS)
        self.on = on and bool(done)   # refused: asked again at the next reading
