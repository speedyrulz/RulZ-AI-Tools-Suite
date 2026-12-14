"""A Windows process by its handle: its creation time, whether it has ended, and its exit code.

Used for the ``wsl.exe`` of a server that keeps running when the launcher closes. The launcher saves that
process's number and creation time; a launcher started later opens the process by its number again and only
uses it when the creation time is the same, so a number Windows has given to another program meanwhile is
never touched. Windows only (ctypes); elsewhere every function says "not known".
"""
from __future__ import annotations

import sys

STILL_ACTIVE = 259

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    def _fn(name, restype, *argtypes):
        func = getattr(_k32, name)
        func.restype = restype
        func.argtypes = list(argtypes)
        return func

    _OpenProcess = _fn("OpenProcess", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _CloseHandle = _fn("CloseHandle", wintypes.BOOL, wintypes.HANDLE)
    _GetProcessTimes = _fn("GetProcessTimes", wintypes.BOOL, wintypes.HANDLE, ctypes.POINTER(ctypes.c_uint64),
                           ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                           ctypes.POINTER(ctypes.c_uint64))
    _GetExitCodeProcess = _fn("GetExitCodeProcess", wintypes.BOOL, wintypes.HANDLE,
                              ctypes.POINTER(wintypes.DWORD))
    _WaitForSingleObject = _fn("WaitForSingleObject", wintypes.DWORD, wintypes.HANDLE, wintypes.DWORD)
    _TerminateProcess = _fn("TerminateProcess", wintypes.BOOL, wintypes.HANDLE, wintypes.UINT)

    _PROCESS_TERMINATE = 0x0001
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _SYNCHRONIZE = 0x00100000
    _WAIT_OBJECT_0 = 0


def creation_time(handle) -> int | None:
    """The creation time (100 ns units since 1601) of the process behind ``handle``, or None."""
    if sys.platform != "win32" or not handle:
        return None
    try:
        created, ended, kernel, user = (ctypes.c_uint64() for _ in range(4))
        if not _GetProcessTimes(wintypes.HANDLE(int(handle)), ctypes.byref(created), ctypes.byref(ended),
                                ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return int(created.value) or None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def popen_creation_time(popen) -> int | None:
    """The creation time of a ``subprocess.Popen`` child (through the handle Popen holds)."""
    return creation_time(getattr(popen, "_handle", None))


class ProcessHandle:
    """A process opened again by its number. ``open`` returns None when it cannot be opened or when its
    creation time is not the expected one (the number belongs to another program now). The handle is
    closed by ``close``, at the end of a ``with`` block, or at the latest when the object is collected."""

    def __init__(self, handle: int, pid: int):
        self._handle = handle
        self.pid = pid

    @classmethod
    def open(cls, pid: int, expected_creation: int | None) -> "ProcessHandle | None":
        if sys.platform != "win32" or not pid or not expected_creation:
            return None
        try:
            handle = _OpenProcess(_PROCESS_TERMINATE | _PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE,
                                  False, int(pid))
        except (OSError, ValueError, TypeError):
            return None
        if not handle:
            return None
        try:
            if creation_time(handle) == int(expected_creation):
                opened = cls(handle, int(pid))
                handle = None   # owned by ``opened`` now
                return opened
            return None
        except (OSError, ValueError, TypeError):
            return None
        finally:
            if handle:
                _close_quietly(handle)

    def poll(self) -> int | None:
        """The exit code once the process has ended, else None. Once the process has ended, its exit code
        is returned whatever it is, 259 (STILL_ACTIVE) too: a program may end with that number."""
        if not self._handle:
            return None
        if _WaitForSingleObject(self._handle, 0) != _WAIT_OBJECT_0:
            return None
        code = wintypes.DWORD()
        if not _GetExitCodeProcess(self._handle, ctypes.byref(code)):
            return None
        value = int(code.value)
        return value - (1 << 32) if value >= (1 << 31) else value

    def terminate(self) -> None:
        if self._handle:
            _TerminateProcess(self._handle, 1)

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            _close_quietly(handle)

    def __enter__(self) -> "ProcessHandle":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:   # never raise from a finaliser (at interpreter exit ctypes may be gone)
            pass


def _close_quietly(handle) -> None:
    try:
        _CloseHandle(handle)
    except (OSError, ValueError, TypeError, NameError):
        pass
