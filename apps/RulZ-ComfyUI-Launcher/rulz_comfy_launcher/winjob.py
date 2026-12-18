"""A Windows job object that ends its processes when the launcher exits.

Every ``wsl.exe`` the launcher starts is put into one job with
"kill on job close". If the launcher crashes or is ended from Task Manager,
Windows closes the job, ``wsl.exe`` ends, and WSL then ends the ComfyUI process
attached to it. Without this, a crash would leave servers running with nobody
reading their output.
"""
from __future__ import annotations

import contextlib
import ctypes
import sys
import threading
from ctypes import wintypes

_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JobObjectExtendedLimitInformation = 9
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class JobObject:
    """Create once and keep alive for the life of the app."""

    def __init__(self):
        self._handle = None
        self._k32 = None
        if sys.platform != "win32":
            return
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                    ctypes.c_void_p, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.AssignProcessToJobObject.restype = wintypes.BOOL
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]

            handle = k32.CreateJobObjectW(None, None)
            if not handle:
                return
            info = _ExtendedLimits()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(handle, _JobObjectExtendedLimitInformation,
                                               ctypes.byref(info), ctypes.sizeof(info)):
                k32.CloseHandle(handle)
                return
            self._k32 = k32
            self._handle = handle
        except (OSError, AttributeError):
            self._handle = None

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign(self, pid: int) -> bool:
        """Put a running process into the job. Returns False when that failed."""
        if not self._handle or not pid:
            return False
        k32 = self._k32
        process = k32.OpenProcess(_PROCESS_TERMINATE | _PROCESS_SET_QUOTA, False, int(pid))
        if not process:
            return False
        try:
            return bool(k32.AssignProcessToJobObject(self._handle, process))
        finally:
            k32.CloseHandle(process)


class ServerJob(JobObject):
    """The job of one ComfyUI that runs on Windows (wininstance.py): the process the launcher starts and
    everything it starts (a venv's python.exe starts the real interpreter as its child) end together, with
    ``terminate`` (a forced stop), or when the job is closed (``close``, or the launcher ending in any way)."""

    def __init__(self):
        super().__init__()
        if self._handle is not None:
            k32 = self._k32
            k32.TerminateJobObject.restype = wintypes.BOOL
            k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]

    def assign_handle(self, process_handle) -> bool:
        """Put a process into the job through a handle the caller holds (Popen's), never by its number."""
        if not self._handle or not process_handle:
            return False
        return bool(self._k32.AssignProcessToJobObject(self._handle, wintypes.HANDLE(int(process_handle))))

    def terminate(self, exit_code: int = 1) -> bool:
        """End every process in the job now."""
        if not self._handle:
            return False
        return bool(self._k32.TerminateJobObject(self._handle, exit_code))

    def close(self) -> None:
        """Close the job; anything still in it is ended (kill on job close)."""
        handle, self._handle = self._handle, None
        if handle:
            self._k32.CloseHandle(handle)


def resume_process(process_handle) -> bool:
    """Resume a process started with CREATE_SUSPENDED (every thread), through its handle."""
    if sys.platform != "win32" or not process_handle:
        return False
    try:
        ntdll = ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.restype = ctypes.c_long
        ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
        return ntdll.NtResumeProcess(wintypes.HANDLE(int(process_handle))) == 0
    except (OSError, AttributeError):
        return False


_DLL_DIRECTORY_LOCK = threading.Lock()


@contextlib.contextmanager
def bundle_dlls_cleared():
    """While a Windows program is started from the frozen launcher. PyInstaller's bootloader points the DLL
    search at the launcher's own folder (SetDllDirectoryW), and every child inherits that, so a ComfyUI's Python
    would look for DLLs among the launcher's first. This clears it while the child is created and then puts the
    exact earlier value back. Does nothing when run from source or off Windows."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        yield
        return
    with _DLL_DIRECTORY_LOCK:
        k32 = None
        previous = ""
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetDllDirectoryW.argtypes = [wintypes.DWORD, wintypes.LPWSTR]
            k32.GetDllDirectoryW.restype = wintypes.DWORD
            k32.SetDllDirectoryW.argtypes = [wintypes.LPCWSTR]
            k32.SetDllDirectoryW.restype = wintypes.BOOL
            buffer = ctypes.create_unicode_buffer(32768)
            if k32.GetDllDirectoryW(len(buffer), buffer):
                previous = buffer.value
            if previous:
                k32.SetDllDirectoryW(None)
        except (OSError, AttributeError):
            k32 = None
        try:
            yield
        finally:
            if k32 is not None and previous:
                k32.SetDllDirectoryW(previous)
