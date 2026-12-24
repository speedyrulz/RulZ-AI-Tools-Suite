"""Full paths of the Windows programs the launcher runs (wsl.exe, powershell.exe, nvidia-smi.exe).

A bare name is looked up in the working folder and on PATH first, so a planted ``wsl.exe`` there would run
instead of Windows' own. No Qt here, so startup.py (Qt-free on purpose) and wsl.py share it.
"""
from __future__ import annotations

import os
import sys


def system_exe(*parts: str) -> str:
    """``%SystemRoot%\\System32\\<parts>`` on Windows when it exists; the bare last part otherwise (other
    systems, and tests that run without Windows)."""
    if sys.platform != "win32":
        return parts[-1]
    root = os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows"
    path = os.path.join(root, "System32", *parts)
    return path if os.path.isfile(path) else parts[-1]


WSL_EXE = system_exe("wsl.exe")
POWERSHELL_EXE = system_exe("WindowsPowerShell", "v1.0", "powershell.exe")
