"""Small helpers around the operating system that the trainer's processes and the WebUI share: whether a process is
still there, a JSON file another process may be replacing, and the app's cache folders. No torch (the WebUI imports it).

Never `os.kill(pid, 0)` on Windows: there it terminates the process.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

try:  # a requirement of the app; the fallbacks below keep the module importable without it
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]


def is_zombie(proc) -> bool:
    """A process that ended but whose parent has not collected it. Windows has none, and `status()` there costs about
    12 ms (it walks the whole process table), which the Monitor's timer would pay on every call."""
    return sys.platform != "win32" and proc.status() == psutil.STATUS_ZOMBIE


def process_alive(pid: int, create_time: float | None = None) -> bool:
    """Whether process `pid` exists and, when `create_time` is given, is the process created at that time. A process
    whose create time cannot be read (access denied: a pid reused by an elevated or system process) is not ours: False.
    A trainer this WebUI started runs as the same user, so it can always be read."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if psutil is not None:
        try:
            proc = psutil.Process(pid)
            started = proc.create_time()  # raises AccessDenied for a pid reused by an elevated or system process
            if create_time is not None and abs(started - create_time) > 2.0:
                return False
            if is_zombie(proc):
                return False
            return proc.is_running()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False
    if sys.platform == "win32":  # pragma: no cover - psutil is a requirement
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:  # pragma: no cover
        os.kill(pid, 0)
        return True
    except ProcessLookupError:  # pragma: no cover
        return False
    except PermissionError:  # pragma: no cover
        return True


def create_time_of(pid: int) -> float | None:
    """psutil's create time of process `pid`; None when it cannot be read."""
    if psutil is None:
        return None
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def read_json(path: str | Path) -> dict | None:
    """A JSON object from a file, or None when it is missing, half-written or not an object."""
    for attempt in range(8):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            break
        except PermissionError:  # on Windows the file is briefly locked while it is replaced: look again
            if attempt == 7:
                return None
            time.sleep(0.01)
        except (OSError, ValueError):
            return None
    return data if isinstance(data, dict) else None


def cache_dir(name: str) -> Path:
    """The folder `name` for files that can be made again: in env RULZ_LLM_TRAINER_CACHE, else in %LOCALAPPDATA%/RulZ
    LLM Trainer (elsewhere ~/.cache/RulZ LLM Trainer)."""
    env = os.environ.get("RULZ_LLM_TRAINER_CACHE")
    if env:
        return Path(env) / name
    root = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    return Path(root) / "RulZ LLM Trainer" / name
