"""How much RAM Windows has available (GlobalMemoryStatusEx), for configurations that run on Windows.

The same MemInfo as wslmem.py, so the RAM bar, the low-RAM warning and the unattended checks treat both
alike. A reading is a cheap system call: the monitor reads on a timer, and ``read_once`` never blocks.
"""
from __future__ import annotations

import sys
import time

from PySide6.QtCore import QObject, QTimer, Signal

from .wslmem import MemInfo


def read_once() -> MemInfo | None:
    """Windows' total and available physical memory now; None when it cannot be read."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _MemoryStatusEx(ctypes.Structure):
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

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
        k32.GlobalMemoryStatusEx.restype = wintypes.BOOL
        if not k32.GlobalMemoryStatusEx(ctypes.byref(status)):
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
    def last_seen(self) -> MemInfo | None:
        return self._last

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
