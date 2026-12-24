"""The error log, and what the user sees when the window cannot be opened.

Only the standard library is imported here: ``__main__`` needs this when an install is not complete
and PySide6 or numpy is not there. ``app`` uses the same log.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path

ERROR_LOG_NAME = "errors.log"
ERROR_LOG_MAX_BYTES = 1_000_000  # above this the log moves to errors.log.1 (one old copy is kept)


def error_log_path(data_dir: Path) -> Path:
    return Path(data_dir) / "logs" / ERROR_LOG_NAME


_error_log_lock = threading.Lock()  # two failing threads must not rotate or append at the same time


def _append_error_log(data_dir: Path, header: str, text: str) -> Path:
    path = error_log_path(data_dir)
    with _error_log_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if path.stat().st_size > ERROR_LOG_MAX_BYTES:
                os.replace(path, path.with_name(ERROR_LOG_NAME + ".1"))
        except FileNotFoundError:
            pass
        except OSError:
            pass  # the old log cannot be moved now: keep appending to it, the error is not lost
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {header}\n{text}\n")
    return path


def background_mode() -> bool:
    """RULZ_BACKGROUND=1 (also true/yes/on): an agent is testing the app, so its window opens minimized on
    the taskbar and nothing raises or activates it. Unset, or any other value: off."""
    return os.environ.get("RULZ_BACKGROUND", "").strip().lower() in ("1", "true", "yes", "on")


def log_failed_start(exc: BaseException, data_dir: Path | None) -> str:
    """Write the traceback of a failed start to the error log; return what to tell the user. Never raises."""
    log = None
    if data_dir is not None:
        try:
            text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            log = _append_error_log(data_dir, "The app could not start", text)
        except Exception:  # noqa: BLE001 - the user still gets the message
            pass
    message = f"RulZ Pose and Body Match could not start.\n\n{type(exc).__name__}: {exc}"
    if isinstance(exc, ImportError) and not getattr(sys, "frozen", False):
        message += "\n\nThe install is not complete: run install.bat again."
    if log is not None:
        message += f"\n\nDetails are in {log}"
    return message


def _default_data_dir() -> Path | None:
    """The default data folder, or None. ``datadir.py`` is loaded by its path, because importing the
    ``posematch.library`` package needs numpy, which may be what is missing."""
    try:
        file = Path(__file__).resolve().parents[1] / "library" / "datadir.py"
        spec = importlib.util.spec_from_file_location("_posematch_datadir", file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.default_data_dir()
    except Exception:  # noqa: BLE001 - there is no log then, only the message
        return None


def _native_box(message: str) -> None:
    import ctypes

    ctypes.windll.user32.MessageBoxW(None, message, "RulZ Pose and Body Match", 0x10)  # an error icon


def report_failed_import(exc: Exception) -> bool:
    """``ui.app`` could not be imported, so there is no Qt to show it with: log it and, under pythonw
    (no console), show a Windows message box. False when a console is there to show the traceback."""
    message = log_failed_start(exc, _default_data_dir())
    if sys.stderr is not None:
        return False
    if sys.platform == "win32" and not background_mode():
        _native_box(message)
    return True
