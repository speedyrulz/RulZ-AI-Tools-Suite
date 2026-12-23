"""How much RAM Windows has available (GlobalMemoryStatusEx), for configurations that run on Windows.

The same MemInfo as wslmem.py, so the RAM bar, the low-RAM warning and the unattended checks treat both
alike. A reading is a cheap system call: the monitor reads on a timer, and ``read_once`` never blocks.
"""
from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from functools import lru_cache

from PySide6.QtCore import QObject, QTimer, Signal

from .wslmem import MemInfo


class _MemoryStatusEx(ctypes.Structure):
    # Made once: ctypes keeps every structure type that POINTER() was called with until the program ends.
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


@lru_cache(maxsize=1)
def _status_call():
    """GlobalMemoryStatusEx, looked up at the first reading (there is no WinDLL outside Windows)."""
    call = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    call.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
    call.restype = wintypes.BOOL
    return call


def read_once() -> MemInfo | None:
    """Windows' total and available physical memory now; None when it cannot be read."""
    if sys.platform != "win32":
        return None
    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not _status_call()(ctypes.byref(status)):
            return None
        total, available = int(status.ullTotalPhys) // 1024, int(status.ullAvailPhys) // 1024
    except (OSError, AttributeError, ValueError):
        return None
    if total <= 0 or available < 0:
        return None
    return MemInfo(total_kb=total, available_kb=available)


class WinMemoryMonitor(QObject):
    """Reads Windows' memory every few seconds while started. The same signals and properties as
    wslmem.WslMemoryMonitor (``start`` takes no distro)."""
    updated = Signal(object)
    unavailable = Signal(str)

    def __init__(self, interval_seconds: int = 5, parent: QObject | None = None):
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setInterval(max(1, int(interval_seconds)) * 1000)
        self._timer.timeout.connect(self._read)
        self._last: MemInfo | None = None
        self._last_at = 0.0

    @property
    def running(self) -> bool:
        return self._timer.isActive()

    @property
    def last(self) -> MemInfo | None:
        return self._last if self.running else None

    @property
    def last_age(self) -> float | None:
        if not self.running or self._last is None:
            return None
        return time.monotonic() - self._last_at

    def start(self, *_args) -> None:
        if self.running:
            return
        self._last = None
        self._timer.start()
        self._read()

    def stop(self) -> None:
        self._timer.stop()

    def _read(self) -> None:
        info = read_once()
        if info is None:
            self.unavailable.emit("Windows' memory could not be read")
            return
        self._last = info
        self._last_at = time.monotonic()
        self.updated.emit(info)
