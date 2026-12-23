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
_JobObjectBasicProcessIdList = 3
_JobObjectExtendedLimitInformation = 9
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SYNCHRONIZE = 0x00100000
_WAIT_TIMEOUT = 0x102
_STILL_ACTIVE = 259
_ERROR_MORE_DATA = 234
_TH32CS_SNAPPROCESS = 0x2
_INVALID_HANDLE = ctypes.c_void_p(-1).value
# The console host Windows starts beside a console program goes into the same job. It is never the server and
# ends by itself once the console has no program left, so it does not count as a process of the server.
CONSOLE_HOSTS = frozenset({"conhost.exe", "openconsole.exe"})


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
            k32.QueryInformationJobObject.restype = wintypes.BOOL
            k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                      wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
            k32.IsProcessInJob.restype = wintypes.BOOL
            k32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
            k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
            k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                       ctypes.POINTER(wintypes.DWORD)]
            k32.GetProcessTimes.restype = wintypes.BOOL
            k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(ctypes.c_uint64)] * 4
            k32.WaitForSingleObject.restype = wintypes.DWORD
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]

    def process_ids(self) -> list[int]:
        """The numbers of the processes in the job now (console hosts included)."""
        if not self._handle:
            return []
        room = 64
        for _ in range(4):
            class _IdList(ctypes.Structure):
                _fields_ = [("assigned", wintypes.DWORD), ("listed", wintypes.DWORD), ("ids", ctypes.c_size_t * room)]
            data = _IdList()
            ok = self._k32.QueryInformationJobObject(self._handle, _JobObjectBasicProcessIdList, ctypes.byref(data),
                                                     ctypes.sizeof(data), None)
            if ok and data.listed >= data.assigned:
                return [int(pid) for pid in data.ids[:data.listed]]
            if not ok and ctypes.get_last_error() != _ERROR_MORE_DATA:
                return []
            room = max(room * 4, int(data.assigned) + 16)
        return []

    def members(self) -> list["MemberProcess"]:
        """The job's processes that still run, without console hosts, each held open (its number cannot go to
        another program while held) and checked to be in this job. Close each one when done."""
        found = []
        for pid in self.process_ids():
            member = self._open_member(pid)
            if member is not None:
                found.append(member)
        return found

    def _open_member(self, pid: int) -> "MemberProcess | None":
        k32 = self._k32
        handle = k32.OpenProcess(_SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return None
        member = MemberProcess(k32, handle, int(pid))
        inside = wintypes.BOOL(False)
        if not (k32.IsProcessInJob(handle, self._handle, ctypes.byref(inside)) and inside and member.running()):
            member.close()
            return None
        buffer = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buffer))
        if k32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            member.name = buffer.value.replace("/", "\\").rsplit("\\", 1)[-1].lower()
        if member.name in CONSOLE_HOSTS:
            member.close()
            return None
        times = [ctypes.c_uint64() for _ in range(4)]
        if k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            member.created = int(times[0].value)
        return member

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


class MemberProcess:
    """A process of a ServerJob, held through an open handle (ServerJob.members)."""

    def __init__(self, k32, handle, pid: int):
        self._k32 = k32
        self._handle = handle
        self.pid = pid
        self.name = ""
        self.created = 0   # creation time (FILETIME ticks); 0 = unknown

    def running(self) -> bool:
        return bool(self._handle) and self._k32.WaitForSingleObject(self._handle, 0) == _WAIT_TIMEOUT

    def wait(self, milliseconds: int) -> bool:
        """Wait up to ``milliseconds`` for it to end. True when it has ended."""
        if not self._handle:
            return True
        return self._k32.WaitForSingleObject(self._handle, max(0, int(milliseconds))) != _WAIT_TIMEOUT

    def exit_code(self) -> int | None:
        """Its exit code once it has ended; None while it runs or when unknown."""
        code = wintypes.DWORD()
        if not self._handle or not self._k32.GetExitCodeProcess(self._handle, ctypes.byref(code)):
            return None
        if code.value == _STILL_ACTIVE and self.running():
            return None
        return int(code.value)

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            self._k32.CloseHandle(handle)


class _ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


def parent_ids() -> dict[int, int]:
    """Process number -> the number of the process that started it, for every process now."""
    if sys.platform != "win32":
        return {}
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.Process32FirstW.restype = wintypes.BOOL
        k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)]
        k32.Process32NextW.restype = wintypes.BOOL
        k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)]
        k32.CloseHandle.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
    except (OSError, AttributeError):
        return {}
    snapshot = k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snapshot or snapshot == _INVALID_HANDLE:
        return {}
    found: dict[int, int] = {}
    try:
        entry = _ProcessEntry()
        entry.dwSize = ctypes.sizeof(entry)
        more = k32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            found[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
            more = k32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snapshot)
    return found


def main_member(members: list[MemberProcess], parents: dict[int, int] | None = None) -> MemberProcess | None:
    """Of a job's live processes, the one the server now runs as: the newest one not started by another live
    process of the job (after a restart through execv, the new process, whose starter has ended; not one of
    the programs it started). ``parents``: parent_ids(), or None to read it now."""
    if not members:
        return None
    parents = parent_ids() if parents is None else parents
    by_pid = {member.pid: member for member in members}

    def is_root(member: MemberProcess) -> bool:
        parent = by_pid.get(parents.get(member.pid, 0))
        # A "parent" made after the process is an unrelated process that got the old number.
        return parent is None or parent is member or (parent.created and member.created
                                                      and parent.created > member.created)

    roots = [member for member in members if is_root(member)] or members
    return max(roots, key=lambda member: member.created)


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
