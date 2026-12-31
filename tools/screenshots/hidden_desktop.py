"""Run a program on a Windows desktop of its own, so its windows never appear on the screen or take the focus.

    python -B hidden_desktop.py [--desktop NAME] [--log FILE] [--detach] -- PROGRAM ARG ...

Windows on that desktop are drawn as usual: QWidget.grab, Playwright, the DevTools protocol and, for WinForms, PrintWindow
can capture them. PrintWindow gets a white client area for WPF there (use RenderTargetBitmap). A program sees only the windows of its own desktop, so run a harness that looks for windows (wincap.py) with this
script too, not only the app. RULZ_BACKGROUND is removed for the program: it would open the app minimized, and a
minimized window is never drawn.

Without --detach the script waits for the program and returns its exit code. With --detach it prints the process id and
stays until the program ends, because the desktop goes away with its last process: start it in the background.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
from ctypes import wintypes as w


class STARTUPINFO(ctypes.Structure):
    _fields_ = [("cb", w.DWORD), ("lpReserved", w.LPWSTR), ("lpDesktop", w.LPWSTR), ("lpTitle", w.LPWSTR),
                ("dwX", w.DWORD), ("dwY", w.DWORD), ("dwXSize", w.DWORD), ("dwYSize", w.DWORD),
                ("dwXCountChars", w.DWORD), ("dwYCountChars", w.DWORD), ("dwFillAttribute", w.DWORD),
                ("dwFlags", w.DWORD), ("wShowWindow", w.WORD), ("cbReserved2", w.WORD), ("lpReserved2", ctypes.c_void_p),
                ("hStdInput", w.HANDLE), ("hStdOutput", w.HANDLE), ("hStdError", w.HANDLE)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", w.HANDLE), ("hThread", w.HANDLE), ("dwProcessId", w.DWORD), ("dwThreadId", w.DWORD)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--desktop", default="rulz-shots")
    ap.add_argument("--log", help="file for the program's output")
    ap.add_argument("--detach", action="store_true", help="print the process id at once, then wait")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        ap.error("no program given")
    command[0] = shutil.which(command[0]) or command[0]
    if os.path.exists(command[0]):
        command[0] = os.path.abspath(command[0])  # CreateProcess does not accept a relative path with forward slashes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.CreateDesktopW.restype = w.HANDLE
    user32.CreateDesktopW.argtypes = [w.LPCWSTR, w.LPCWSTR, ctypes.c_void_p, w.DWORD, w.DWORD, ctypes.c_void_p]
    kernel32.CreateProcessW.argtypes = [w.LPCWSTR, w.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, w.BOOL, w.DWORD,
                                        ctypes.c_void_p, w.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p]
    kernel32.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    kernel32.GetExitCodeProcess.argtypes = [w.HANDLE, ctypes.POINTER(w.DWORD)]
    desktop = user32.CreateDesktopW(a.desktop, None, None, 0, 0x10000000, None)  # GENERIC_ALL; opens an existing one
    if not desktop:
        raise ctypes.WinError(ctypes.get_last_error())
    os.environ.pop("RULZ_BACKGROUND", None)  # the program inherits this process's environment
    si = STARTUPINFO(cb=ctypes.sizeof(STARTUPINFO), lpDesktop="winsta0\\" + a.desktop, dwFlags=0x100)  # USESTDHANDLES
    import msvcrt
    out = open(a.log, "ab") if a.log else sys.stdout.buffer
    handle = msvcrt.get_osfhandle(out.fileno())
    os.set_handle_inheritable(handle, True)
    si.hStdOutput = si.hStdError = handle
    pi = PROCESS_INFORMATION()
    line = ctypes.create_unicode_buffer(subprocess.list2cmdline(command))
    if not kernel32.CreateProcessW(None, line, None, None, True, 0x08000000, None, None, ctypes.byref(si), ctypes.byref(pi)):
        raise ctypes.WinError(ctypes.get_last_error())
    if a.detach:
        print(pi.dwProcessId, flush=True)
    while kernel32.WaitForSingleObject(pi.hProcess, 500) == 0x102:  # WAIT_TIMEOUT, so that Ctrl+C is seen
        pass
    code = w.DWORD()
    kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(code))
    return ctypes.c_int32(code.value).value


if __name__ == "__main__":
    sys.exit(main())
