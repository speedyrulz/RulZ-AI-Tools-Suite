"""Ctrl+C for a ComfyUI that runs on Windows, the gentle stop.

Windows delivers Ctrl+C to every process attached to a console, so it is sent by a separate small process
(never the launcher itself): ``rcl --send-ctrl-c <pid>`` leaves its own console, attaches to the console of
the server, ignores Ctrl+C itself, and sends it. The server gets KeyboardInterrupt, as in a terminal.

Standard library only (ctypes): rcl.exe is built without Qt.
"""
from __future__ import annotations

import sys
from pathlib import Path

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


def helper_command(pid: int) -> list[str]:
    """The command that sends Ctrl+C to ``pid``: rcl.exe next to the frozen launcher, or from source the
    console Python (python.exe, not pythonw.exe) running rcl_main.py."""
    if getattr(sys, "frozen", False):
        return [str(Path(sys.executable).with_name("rcl.exe")), OPTION, str(int(pid))]
    python = Path(sys.executable)
    console = python.with_name("python.exe")
    if python.name.lower() == "pythonw.exe" and console.is_file():
        python = console
    script = Path(__file__).resolve().parent.parent / "rcl_main.py"
    return [str(python), str(script), OPTION, str(int(pid))]


def clear_inherited_ignore() -> None:
    """Undo an inherited "ignore Ctrl+C" in this process, so the servers it starts inherit Ctrl+C turned on
    (a launcher started from some terminals carries it). Call before starting a server."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, wintypes.BOOL]
        k32.SetConsoleCtrlHandler.restype = wintypes.BOOL
        k32.SetConsoleCtrlHandler(None, False)
    except (OSError, AttributeError):
        pass


if __name__ == "__main__":   # pragma: no cover - the helper runs through rcl
    sys.exit(main(sys.argv[1:]))
