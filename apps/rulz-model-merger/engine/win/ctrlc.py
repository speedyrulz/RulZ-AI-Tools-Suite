"""Ctrl+C for a program that winhost.py started, the gentle stop (taken from the RulZ ComfyUI Launcher's ctrlc.py).

Windows delivers Ctrl+C to every process attached to a console, so it is sent by this separate small process, never
by the app: ``python -I ctrlc.py --send-ctrl-c <pid> [--created <UTC time>]`` leaves its own console, attaches to the
console of ``pid``, ignores Ctrl+C itself, and sends it. The program gets KeyboardInterrupt, as in a terminal.
winhost.py gives every program its own hidden console, so nothing else (not winhost, not the app) gets it.

A process number can belong to another program once the first one has ended. With ``--created`` (the creation time
as processInfo.ts and winhost.py write it: UTC, ISO 8601 with 7 decimals), the helper first opens the process, checks
that its creation time is that one, and keeps the process open until the Ctrl+C is sent: while it is open, Windows
cannot give its number to another program. A different creation time sends nothing (exit 12).

Exit codes: 0 sent, 2 bad arguments, 9 not Windows, 10 could not attach (the process is gone or has no console),
11 could not send, 12 the process number belongs to another program now (creation time differs).

Standard library only (ctypes).
"""
from __future__ import annotations

import datetime
import re
import sys

OPTION = "--send-ctrl-c"
CREATED_OPTION = "--created"
EXIT_OK = 0
EXIT_BAD_ARGS = 2
EXIT_NOT_WINDOWS = 9
EXIT_ATTACH_FAILED = 10
EXIT_SEND_FAILED = 11
EXIT_NOT_THAT_PROCESS = 12
_CTRL_C_EVENT = 0
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SYNCHRONIZE = 0x00100000
_EPOCH_1601 = datetime.datetime(1601, 1, 1)
_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,7}))?Z$")


def parse_created(text: str) -> int | None:
    """``2026-12-21T10:39:30.1234560Z`` -> microseconds since 1601-01-01 UTC, or None when it is not that form."""
    m = _ISO.match(text)
    if not m:
        return None
    try:
        when = datetime.datetime(*(int(m.group(i)) for i in range(1, 7)))
    except ValueError:
        return None
    fraction = (m.group(7) or "").ljust(7, "0")
    delta = when - _EPOCH_1601
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + int(fraction) // 10


def format_created(filetime: int) -> str:
    """A FILETIME (100 ns steps since 1601 UTC) in the form processInfo.ts reads from Windows (whole microseconds)."""
    when = _EPOCH_1601 + datetime.timedelta(microseconds=int(filetime) // 10)
    return f"{when:%Y-%m-%dT%H:%M:%S}.{when.microsecond:06d}0Z"


def _kernel32():
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.FreeConsole.restype = wintypes.BOOL
    k32.AttachConsole.argtypes = [wintypes.DWORD]
    k32.AttachConsole.restype = wintypes.BOOL
    k32.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, wintypes.BOOL]
    k32.SetConsoleCtrlHandler.restype = wintypes.BOOL
    k32.GenerateConsoleCtrlEvent.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.GenerateConsoleCtrlEvent.restype = wintypes.BOOL
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(ctypes.c_uint64)] * 4
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return k32


def process_created(k32, handle) -> int | None:
    """The creation time (FILETIME) of an open process, or None."""
    import ctypes
    times = [ctypes.c_uint64() for _ in range(4)]
    if not k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
        return None
    return int(times[0].value)


def send_ctrl_c(pid: int, created: str | None = None) -> int:
    """Run in its own process: Ctrl+C to the console of ``pid``. Returns the exit code for the helper."""
    if sys.platform != "win32":
        return EXIT_NOT_WINDOWS
    expected = None
    if created is not None:
        expected = parse_created(created)
        if expected is None:
            return EXIT_BAD_ARGS
    k32 = _kernel32()
    handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE, False, int(pid))
    if not handle:
        return EXIT_ATTACH_FAILED   # gone (or not ours to open)
    try:
        if expected is not None:
            actual = process_created(k32, handle)
            if actual is None or actual // 10 != expected:
                return EXIT_NOT_THAT_PROCESS
        # The handle stays open from here on: the number cannot pass to another program before the Ctrl+C is sent.
        k32.FreeConsole()
        if not k32.AttachConsole(int(pid)):
            return EXIT_ATTACH_FAILED
        k32.SetConsoleCtrlHandler(None, True)   # this helper itself ignores the Ctrl+C it sends
        ok = k32.GenerateConsoleCtrlEvent(_CTRL_C_EVENT, 0)   # 0: every process on that console
        k32.FreeConsole()
        return EXIT_OK if ok else EXIT_SEND_FAILED
    finally:
        k32.CloseHandle(handle)


def main(argv: list[str]) -> int:
    """``--send-ctrl-c <pid> [--created <UTC time>]`` (argv without the program name)."""
    if len(argv) not in (2, 4) or argv[0] != OPTION or not argv[1].isdigit() or int(argv[1]) <= 0:
        return EXIT_BAD_ARGS
    created = None
    if len(argv) == 4:
        if argv[2] != CREATED_OPTION or parse_created(argv[3]) is None:
            return EXIT_BAD_ARGS
        created = argv[3]
    return send_ctrl_c(int(argv[1]), created)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
