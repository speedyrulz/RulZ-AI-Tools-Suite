"""winhost: runs one program inside a Windows job object that ends it, and everything it starts, with winhost.

RulZ Model Merger starts every Python program it runs on Windows (its own ComfyUI, scripts) through this file:

    python -I winhost.py [--mem-limit-bytes N] -- <program> [args...]

* winhost creates a job with "kill on job close" (and a per-process memory limit with --mem-limit-bytes) and puts
  ITSELF into it before it starts the program, so the program and everything it starts (a venv's python.exe starts
  the real interpreter as its child) are born inside the job. Nothing can slip out between start and assignment.
* Without a job, the program is never started: nothing would make sure it ever ends.
* The program gets its own hidden console (CREATE_NO_WINDOW). A Ctrl+C sent to that console (ctrlc.py) reaches the
  program, never winhost or the app. winhost turns Ctrl+C on before it starts the program (the program inherits
  that), because a parent that ignores Ctrl+C would pass that on and ComfyUI's main.py cannot be changed; winhost
  then ignores Ctrl+C itself.
* The first line on stdout is one JSON object: {"event": "winhost", "winhost_pid", "target_pid", "real_pid",
  "real_created", ...}, or {"event": "winhost-error", "message"} when the program could not be started (winhost then
  exits with 3 or 4). real_pid is the process the program really runs as: for a venv's python.exe the interpreter it
  starts. It is proven to be inside winhost's job (checked on an open handle, so a process number that passed to
  another program in between cannot be taken for it), else it is target_pid. real_created is its creation time in the
  form processInfo.ts reads from Windows (UTC, ISO 8601, 7 decimals), or null when Windows did not give it; the app
  passes it to ctrlc.py, which sends Ctrl+C only to the process with that number AND that creation time. winhost keeps
  that process open for as long as it runs, so its number cannot pass to another program before winhost ends.
* After that line, stdout and stderr carry the program's own output, relayed as it arrives (chunks, not lines, so
  \\r progress updates are not held back).
* winhost exits when its stdin closes (the app closed it, or the app is gone): the job closes and Windows ends every
  process in it. stdin must be a pipe that the parent keeps open.
* When the program ends by itself, winhost exits with the program's exit code (after a short wait for its output);
  anything the program left running ends with the job.

Rentals: ``python -I winhost.py --rental [--grace-seconds N] -- <program> [args...]`` (N default 900) hosts the engine
while it rents a machine, where ending the program at once would leave the machine running. The same first line on
stdout, then:

* A line ``stop`` on stdin sends one Ctrl+C to the program (through ctrlc.py, beside this file). The end of stdin (the
  app closed it, or the app is gone) sends it when none was delivered before, trying again while the program runs, and
  then gives the program N seconds to end by itself. After that winhost exits with 5: the job closes, and the engine's
  own backup (its reaper), which runs outside the job, takes over. Nothing else in winhost ends the program.
* Once a Ctrl+C was delivered, no other one is sent. After each attempt there is one line on stderr:
  ``RULZ_HOST_STOP {"sent": true|false, "why": "asked"|"app-gone", "exit": <exit code of ctrlc.py, -1: it did not run>}``.
* Two processes. Electron ends its direct children when it dies, so the one the app starts (stage 1) only starts the
  real host (stage 2) outside the app's job, on the same stdin, stdout and stderr, and passes its exit code on. Stage 2
  has the job, the program and everything above; "winhost_pid" is stage 2. The app being killed, or stage 1 alone,
  ends the app's side of stdin, which stage 2 sees.
* Fail closed: when Windows does not let stage 2 leave a job that ends with the app, the program is not started
  (winhost-error, exit 3). When the app is gone before the program was started, it is not started either (exit 5).
* The program's output is read all the time, also when the app is gone or does not read it: a full pipe would stop the
  engine in the middle of destroying a machine.

Standard library only (ctypes).
"""
from __future__ import annotations

import collections
import ctypes
import datetime
import json
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes

EXIT_BAD_ARGS = 2
EXIT_NO_JOB = 3
EXIT_START_FAILED = 4
EXIT_STDIN_CLOSED = 5

_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x0100
_JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x0800
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JobObjectExtendedLimitInformation = 9
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SYNCHRONIZE = 0x00100000
_EPOCH_1601 = datetime.datetime(1601, 1, 1)
_CREATE_NO_WINDOW = 0x08000000
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000
_ERROR_BROKEN_PIPE = 109
_TH32CS_SNAPPROCESS = 0x2
_INVALID_HANDLE = ctypes.c_void_p(-1).value
# The console host Windows starts beside a console program is never the program itself.
_CONSOLE_HOSTS = frozenset({"conhost.exe", "openconsole.exe"})
# How long to wait for a venv's python.exe to start the real interpreter.
_REAL_PID_WAIT_S = 5.0
# How long to wait for the program's output after it ended (a program it started may hold the pipe open).
_DRAIN_S = 2.0

# --- rentals ---
RENTAL = "--rental"
# How stage 1 tells stage 2 what it is: an argument, because the program would inherit an environment variable.
_RENTAL_STAGE_2 = "--rental-stage-2"
_GRACE = "--grace-seconds"
GRACE_DEFAULT_S = 900
STOP_MARK = "RULZ_HOST_STOP"
# How long ctrlc.py may take, and the wait between two tries once the app is gone.
_CTRLC_TIMEOUT_S = 30.0
_CTRLC_RETRY_S = 1.0
# Output waiting for an app that does not read it: more than this is left out, so the program never waits for the app.
_OUTLET_LIMIT = 16 * 1024 * 1024
# How long the end of a run waits for such an app to take the last output.
_OUTLET_FLUSH_S = 30.0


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


def _kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.QueryInformationJobObject.restype = wintypes.BOOL
    k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                              ctypes.POINTER(wintypes.DWORD)]
    k32.GetStdHandle.restype = wintypes.HANDLE
    k32.GetStdHandle.argtypes = [wintypes.DWORD]
    k32.PeekNamedPipe.restype = wintypes.BOOL
    k32.PeekNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_void_p]
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetCurrentProcess.argtypes = []
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.IsProcessInJob.restype = wintypes.BOOL
    k32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.SetConsoleCtrlHandler.restype = wintypes.BOOL
    k32.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, wintypes.BOOL]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)]
    k32.ExitProcess.restype = None
    k32.ExitProcess.argtypes = [wintypes.UINT]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(ctypes.c_uint64)] * 4
    return k32


def _create_job(k32, memory_limit: int, extra_flags: int = 0):
    handle = k32.CreateJobObjectW(None, None)
    if not handle:
        return None
    info = _ExtendedLimits()
    flags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | extra_flags
    if memory_limit > 0:
        flags |= _JOB_OBJECT_LIMIT_PROCESS_MEMORY
        info.ProcessMemoryLimit = memory_limit
    info.BasicLimitInformation.LimitFlags = flags
    if not k32.SetInformationJobObject(handle, _JobObjectExtendedLimitInformation, ctypes.byref(info),
                                       ctypes.sizeof(info)):
        k32.CloseHandle(handle)
        return None
    return handle


def format_created(filetime: int) -> str:
    """A FILETIME (100 ns steps since 1601 UTC) in the form processInfo.ts reads from Windows (whole microseconds,
    as Win32_Process gives it). The same as ctrlc.py's format_created (winhost runs with -I, so it cannot import it)."""
    when = _EPOCH_1601 + datetime.timedelta(microseconds=int(filetime) // 10)
    return f"{when:%Y-%m-%dT%H:%M:%S}.{when.microsecond:06d}0Z"


def _created(k32, handle) -> str | None:
    times = [ctypes.c_uint64() for _ in range(4)]
    if not k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
        return None
    return format_created(times[0].value)


def _open_in_job(k32, pid: int, job):
    """An open handle to ``pid`` when that process is inside ``job`` (so it is one winhost started), else None. The
    check is made on the handle: the number cannot pass to another program while it is open."""
    process = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE, False, int(pid))
    if not process:
        return None
    inside = wintypes.BOOL(False)
    if k32.IsProcessInJob(process, job, ctypes.byref(inside)) and inside.value:
        return process
    k32.CloseHandle(process)
    return None


def _children(k32, pid: int) -> list[tuple[int, str]]:
    """(pid, exe name) of every process whose parent is ``pid``."""
    snapshot = k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snapshot or snapshot == _INVALID_HANDLE:
        return []
    found = []
    try:
        entry = _ProcessEntry()
        entry.dwSize = ctypes.sizeof(entry)
        more = k32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            if int(entry.th32ParentProcessID) == int(pid):
                found.append((int(entry.th32ProcessID), str(entry.szExeFile)))
            more = k32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snapshot)
    return found


def is_venv_launcher(program: str) -> bool:
    """A venv's Scripts\\python.exe (or pythonw.exe) is a small launcher that starts the real interpreter."""
    folder = os.path.dirname(os.path.abspath(program))
    name = os.path.basename(program).lower()
    return name.startswith("python") and os.path.isfile(os.path.join(os.path.dirname(folder), "pyvenv.cfg"))


def find_real_pid(k32, popen: subprocess.Popen, launcher: bool) -> int:
    """The process the program really runs as. For a venv launcher: its first child that is a python*.exe (console
    hosts skipped), waited for a few seconds; otherwise the started process itself."""
    if not launcher:
        return int(popen.pid)
    deadline = time.monotonic() + _REAL_PID_WAIT_S
    while time.monotonic() < deadline:
        for pid, exe in _children(k32, popen.pid):
            name = exe.lower()
            if name in _CONSOLE_HOSTS:
                continue
            if name.startswith("python") and name.endswith(".exe"):
                return pid
        if popen.poll() is not None:
            break
        time.sleep(0.02)
    return int(popen.pid)


def parse_args(argv: list[str]) -> tuple[int, list[str]]:
    """``[--mem-limit-bytes N] -- program args...`` -> (memory limit or 0, program argv). Raises ValueError."""
    memory = 0
    rest = list(argv)
    if rest[:1] == ["--mem-limit-bytes"]:
        if len(rest) < 2 or not rest[1].isdigit():
            raise ValueError("--mem-limit-bytes needs a whole number of bytes")
        memory = int(rest[1])
        rest = rest[2:]
    if rest[:1] != ["--"] or len(rest) < 2:
        raise ValueError("usage: winhost.py [--mem-limit-bytes N] -- <program> [args...]")
    return memory, rest[1:]


def _say(obj: dict) -> None:
    out = sys.stdout.buffer
    out.write((json.dumps(obj) + "\n").encode("utf-8"))
    out.flush()


def _relay(source, target) -> None:
    try:
        while True:
            chunk = source.read1(65536)
            if not chunk:
                break
            target.write(chunk)
            target.flush()
    except (OSError, ValueError):
        pass


# --- rentals -------------------------------------------------------------------------------------------------
def parse_rental_args(argv: list[str]) -> tuple[bool, int, list[str]]:
    """``--rental [--grace-seconds N] -- program args...`` -> (is this stage 2, N, program argv). Raises ValueError."""
    stage2 = argv[:1] == [_RENTAL_STAGE_2]
    grace = GRACE_DEFAULT_S
    rest = list(argv[1:])
    while rest and rest[0] != "--":
        if rest[0] == "--mem-limit-bytes":
            raise ValueError("--mem-limit-bytes cannot be used with --rental: it would end the program at once")
        if rest[0] != _GRACE:
            break
        if len(rest) < 2 or not (rest[1].isascii() and rest[1].isdigit()):
            raise ValueError("--grace-seconds needs a whole number of seconds")
        grace = int(rest[1])
        rest = rest[2:]
    if rest[:1] != ["--"] or len(rest) < 2:
        raise ValueError("usage: winhost.py --rental [--grace-seconds N] -- <program> [args...]")
    return stage2, grace, rest[1:]


def _ends_with_another_program(k32) -> bool:
    """Whether this process is in a job that Windows ends when its owner does. (Explorer puts the apps it starts into
    jobs without any limit; those are harmless.) Windows shows a process only the innermost job it is in."""
    inside = wintypes.BOOL(False)
    if not k32.IsProcessInJob(k32.GetCurrentProcess(), None, ctypes.byref(inside)):
        return True
    if not inside.value:
        return False
    info = _ExtendedLimits()
    if not k32.QueryInformationJobObject(None, _JobObjectExtendedLimitInformation, ctypes.byref(info),
                                         ctypes.sizeof(info), None):
        return True
    return bool(info.BasicLimitInformation.LimitFlags & _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)


def _stdin_closed(k32) -> bool:
    """Whether stdin is a pipe whose other end is closed already and that holds nothing more to read."""
    handle = k32.GetStdHandle(0xFFFFFFF6)   # STD_INPUT_HANDLE
    ctypes.set_last_error(0)
    return not k32.PeekNamedPipe(handle, None, 0, None, None, None) and ctypes.get_last_error() == _ERROR_BROKEN_PIPE


class _Outlet:
    """Passes bytes on to the app from a thread of its own, so that nobody who hands them in ever waits for the app."""

    def __init__(self, target, limit: int = _OUTLET_LIMIT) -> None:
        self._target = target
        self._limit = limit
        self._cond = threading.Condition()
        self._chunks: collections.deque[bytes] = collections.deque()
        self._size = 0
        self._busy = False
        self._broken = False
        self._left_out = 0
        self._last = b"\n"
        threading.Thread(target=self._run, daemon=True).start()

    def _add(self, data: bytes) -> None:
        self._chunks.append(data)
        self._size += len(data)
        self._last = data[-1:]
        self._cond.notify_all()

    def put(self, data: bytes) -> None:
        with self._cond:
            if self._broken or not data:
                return
            if self._size + len(data) > self._limit:
                self._left_out += len(data)
                return
            self._note_left_out()
            self._add(data)

    def _note_left_out(self) -> None:
        if self._left_out:
            self._add(b"\n[winhost: %d bytes of output were left out here]\n" % self._left_out)
            self._left_out = 0

    def line(self, text: str) -> None:
        """One whole line, also when the program's own output stopped in the middle of one."""
        with self._cond:
            if not self._broken:
                self._add((b"" if self._last == b"\n" else b"\n") + text.encode("utf-8") + b"\n")

    def flush(self, seconds: float) -> None:
        with self._cond:
            if not self._broken:
                self._note_left_out()   # also when nothing came after it
            self._cond.wait_for(lambda: self._broken or not (self._chunks or self._busy), seconds)

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._chunks)
                data = self._chunks.popleft()
                self._size -= len(data)
                self._busy = True
            try:
                self._target.write(data)
                self._target.flush()
                broken = False
            except (OSError, ValueError):
                broken = True   # the app is gone: from now on everything is dropped, and the program goes on
            with self._cond:
                self._busy = False
                if broken:
                    self._broken = True
                    self._chunks.clear()
                    self._size = 0
                self._cond.notify_all()
                if broken:
                    return


def _drain(source, outlet: _Outlet) -> None:
    try:
        while True:
            chunk = source.read1(65536)
            if not chunk:
                return
            outlet.put(chunk)
    except (OSError, ValueError):
        pass


def _send_ctrl_c(pid: int, created: str | None) -> int:
    """ctrlc.py in a process of its own. Its exit code (0: delivered), or -1 when it did not run to its end."""
    helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ctrlc.py")
    command = [sys.executable, "-I", helper, "--send-ctrl-c", str(pid)] + (["--created", created] if created else [])
    try:
        return subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              creationflags=_CREATE_NO_WINDOW, timeout=_CTRLC_TIMEOUT_S).returncode
    except (OSError, ValueError, subprocess.SubprocessError):
        return -1


def _rental_stage_1(k32, grace: int, program: list[str]) -> int:
    """Start stage 2 outside the app's job, on the same pipes, and end with its exit code."""
    # The base interpreter: a venv's python.exe is a launcher that keeps the real one in a job that ends with it.
    base = getattr(sys, "_base_executable", None) or sys.executable
    command = [base, "-I", os.path.abspath(__file__), _RENTAL_STAGE_2, _GRACE, str(grace), "--", *program]
    try:
        host = subprocess.Popen(command, stdin=0, stdout=1, stderr=2,
                                creationflags=_CREATE_NO_WINDOW | _CREATE_BREAKAWAY_FROM_JOB)
    except PermissionError as exc:
        _say({"event": "winhost-error", "message": "Windows did not let the process that looks after the rental leave "
                                                   f"the app's job, so nothing was started ({exc})."})
        return EXIT_NO_JOB
    except (OSError, ValueError) as exc:
        _say({"event": "winhost-error", "message": f"The process that looks after the rental could not be started: {exc}"})
        return EXIT_START_FAILED
    k32.SetConsoleCtrlHandler(None, True)
    k32.ExitProcess(host.wait() & 0xFFFFFFFF)   # not sys.exit: it cannot pass on codes above 0x7FFFFFFF
    return EXIT_START_FAILED


def _rental_stage_2(k32, grace: int, program: list[str]) -> int:
    if _ends_with_another_program(k32):
        _say({"event": "winhost-error", "message": "The process that looks after the rental would end together with the "
                                                   "app (Windows kept it in the app's job), so nothing was started."})
        return EXIT_NO_JOB
    # Programs in the job may leave it: the engine's reaper must go on when this process and the program are gone.
    job = _create_job(k32, 0, _JOB_OBJECT_LIMIT_BREAKAWAY_OK)
    if not job or not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
        _say({"event": "winhost-error", "message": "Windows did not allow a job object for the process, so it was "
                                                   f"not started (error {ctypes.get_last_error()})."})
        return EXIT_NO_JOB
    out, err = _Outlet(sys.stdout.buffer), _Outlet(sys.stderr.buffer)
    if _stdin_closed(k32):
        return _leave(k32, EXIT_STDIN_CLOSED, out, err)   # the app is gone already: rent nothing

    k32.SetConsoleCtrlHandler(None, False)
    try:
        popen = subprocess.Popen(program, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 creationflags=_CREATE_NO_WINDOW)
    except (OSError, ValueError) as exc:
        out.line(json.dumps({"event": "winhost-error", "message": f"The program could not be started: {exc}"}))
        return _leave(k32, EXIT_START_FAILED, out, err)
    finally:
        k32.SetConsoleCtrlHandler(None, True)

    info, _held = _describe(k32, popen, program, job)
    target = (info["real_pid"], info["real_created"])
    # A venv's launcher swallows a Ctrl+C: while the interpreter it starts is not known, there is nobody to tell.
    unknown = is_venv_launcher(program[0]) and not info["launcher"]
    out.line(json.dumps({**info, "mem_limit": 0, "rental": True}))
    readers = [threading.Thread(target=_drain, args=(popen.stdout, out), daemon=True),
               threading.Thread(target=_drain, args=(popen.stderr, err), daemon=True)]
    for reader in readers:
        reader.start()

    delivered = False

    def stop(why: str) -> None:
        nonlocal delivered, unknown, target
        if delivered:
            return
        if unknown:
            again, _ = _describe(k32, popen, program, job)
            unknown, target = not again["launcher"], (again["real_pid"], again["real_created"])
        code = -1 if unknown else _send_ctrl_c(*target)
        delivered = code == 0
        err.line(f"{STOP_MARK} " + json.dumps({"sent": delivered, "why": why, "exit": code}))

    def listen() -> None:
        waiting = b""
        try:
            while True:
                data = sys.stdin.buffer.read1(65536)
                if not data:
                    break
                *lines, waiting = (waiting + data).split(b"\n")
                waiting = waiting[-64:]
                for line in lines:   # each one is a try of its own, also when several arrive together
                    if line.strip() == b"stop":
                        stop("asked")
        except (OSError, ValueError):
            pass
        until = time.monotonic() + grace
        while not delivered and popen.poll() is None:
            stop("app-gone")
            if delivered:
                until = time.monotonic() + grace   # it gets the whole time from the moment it knows
            elif time.monotonic() >= until:
                break
            else:
                time.sleep(min(_CTRLC_RETRY_S, max(0.0, until - time.monotonic())))
        time.sleep(max(0.0, until - time.monotonic()))
        out.flush(_DRAIN_S)
        os._exit(EXIT_STDIN_CLOSED)   # the job closes; the engine's reaper is outside it

    threading.Thread(target=listen, daemon=True).start()
    code = popen.wait()
    for reader in readers:
        reader.join(_DRAIN_S)
    return _leave(k32, code, out, err)


def _leave(k32, code: int, out: _Outlet, err: _Outlet) -> int:
    end = time.monotonic() + _OUTLET_FLUSH_S
    for outlet in (out, err):
        outlet.flush(max(0.0, end - time.monotonic()))
    k32.ExitProcess(int(code) & 0xFFFFFFFF)
    return int(code)


def rental_main(argv: list[str]) -> int:
    try:
        stage2, grace, program = parse_rental_args(argv)
    except ValueError as exc:
        _say({"event": "winhost-error", "message": str(exc)})
        return EXIT_BAD_ARGS
    if sys.platform != "win32":
        _say({"event": "winhost-error", "message": "winhost runs on Windows only"})
        return EXIT_NO_JOB
    k32 = _kernel32()
    return (_rental_stage_2 if stage2 else _rental_stage_1)(k32, grace, program)


def _describe(k32, popen: subprocess.Popen, program: list[str], job) -> tuple[dict, object]:
    """The first line about the started program, and the open handle that keeps its number from passing on."""
    launcher = is_venv_launcher(program[0])
    real = find_real_pid(k32, popen, launcher)
    # Held open until winhost ends (never closed here): the number stays this process's while winhost runs.
    held = _open_in_job(k32, real, job)
    if held is None and real != popen.pid:
        real = int(popen.pid)   # the found child is not in the job (it ended and the number passed on): not ours
        held = _open_in_job(k32, real, job)
    return {
        "event": "winhost",
        "winhost_pid": os.getpid(),
        "target_pid": int(popen.pid),
        "real_pid": int(real),
        "real_created": _created(k32, held) if held else None,
        "launcher": bool(launcher and real != popen.pid),
        "real_in_job": held is not None,
    }, held


def main(argv: list[str]) -> int:
    if argv[:1] in ([RENTAL], [_RENTAL_STAGE_2]):
        return rental_main(argv)
    try:
        memory, program = parse_args(argv)
    except ValueError as exc:
        _say({"event": "winhost-error", "message": str(exc)})
        return EXIT_BAD_ARGS
    if sys.platform != "win32":
        _say({"event": "winhost-error", "message": "winhost runs on Windows only"})
        return EXIT_NO_JOB
    k32 = _kernel32()
    job = _create_job(k32, memory)
    if not job or not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
        _say({"event": "winhost-error", "message": "Windows did not allow a job object for the process, so it was "
                                                   f"not started (error {ctypes.get_last_error()})."})
        return EXIT_NO_JOB

    # The program inherits whether Ctrl+C is ignored. Turn it on for the program, then ignore it here.
    k32.SetConsoleCtrlHandler(None, False)
    try:
        popen = subprocess.Popen(program, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 creationflags=_CREATE_NO_WINDOW)
    except (OSError, ValueError) as exc:
        _say({"event": "winhost-error", "message": f"The program could not be started: {exc}"})
        return EXIT_START_FAILED
    finally:
        k32.SetConsoleCtrlHandler(None, True)

    info, held = _describe(k32, popen, program, job)   # held stays open: see there
    _say({**info, "mem_limit": int(memory)})

    readers = [threading.Thread(target=_relay, args=(popen.stdout, sys.stdout.buffer), daemon=True),
               threading.Thread(target=_relay, args=(popen.stderr, sys.stderr.buffer), daemon=True)]
    for reader in readers:
        reader.start()

    def watch() -> None:
        # The end of the run is the program's process ending, not the end of its pipes.
        code = popen.wait()
        for reader in readers:
            reader.join(_DRAIN_S)
        try:
            sys.stdout.buffer.flush()
            sys.stderr.buffer.flush()
        except (OSError, ValueError):
            pass
        k32.ExitProcess(int(code) & 0xFFFFFFFF)   # the job closes with this process

    threading.Thread(target=watch, daemon=True).start()
    try:
        while sys.stdin.buffer.read1(65536):
            pass
    except (OSError, ValueError):
        pass
    os._exit(EXIT_STDIN_CLOSED)   # the job handle closes here: Windows ends every process in the job
    return EXIT_STDIN_CLOSED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
