"""Ctrl+C for a program that winhost.py started, the gentle stop (taken from the RulZ ComfyUI Launcher's ctrlc.py).

Windows delivers Ctrl+C to every process attached to a console, so it is sent by this separate small process, never
by the app: ``python -I ctrlc.py --send-ctrl-c <pid>`` leaves its own console, attaches to the console of ``pid``,
ignores Ctrl+C itself, and sends it. The program gets KeyboardInterrupt, as in a terminal. winhost.py gives every
program its own hidden console, so nothing else (not winhost, not the app) gets it.

Exit codes: 0 sent, 2 bad arguments, 9 not Windows, 10 could not attach (the process is gone or has no console),
11 could not send.

Standard library only (ctypes).
"""
from __future__ import annotations

import sys

OPTION = "--send-ctrl-c"
EXIT_OK = 0
EXIT_BAD_ARGS = 2
EXIT_NOT_WINDOWS = 9
EXIT_ATTACH_FAILED = 10
EXIT_SEND_FAILED = 11
_CTRL_C_EVENT = 0


def send_ctrl_c(pid: int) -> int:
    """Run in its own process: Ctrl+C to the console of ``pid``. Returns the exit code for the helper."""
    if sys.platform != "win32":
        return EXIT_NOT_WINDOWS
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
    k32.FreeConsole()
    if not k32.AttachConsole(int(pid)):
        return EXIT_ATTACH_FAILED
    k32.SetConsoleCtrlHandler(None, True)   # this helper itself ignores the Ctrl+C it sends
    ok = k32.GenerateConsoleCtrlEvent(_CTRL_C_EVENT, 0)   # 0: every process on that console
    k32.FreeConsole()
    return EXIT_OK if ok else EXIT_SEND_FAILED


def main(argv: list[str]) -> int:
    """``--send-ctrl-c <pid>`` (argv without the program name)."""
    if len(argv) != 2 or argv[0] != OPTION or not argv[1].isdigit() or int(argv[1]) <= 0:
        return EXIT_BAD_ARGS
    return send_ctrl_c(int(argv[1]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
