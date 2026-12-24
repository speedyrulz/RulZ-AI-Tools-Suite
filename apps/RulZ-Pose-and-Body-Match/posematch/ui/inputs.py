"""Pasted input images: saved under <data dir>/inputs/, deleted when the input changes or the app closes.

Nothing is ever written next to the user's own images. Only files this app made are ever deleted:
the name is exactly ``pasted-<pid>-<time_ns>.png``. At close the app deletes its own files (its
pid); at start it deletes the pattern files of processes that are no longer running (a crash left
them). A second copy of the app on the same data folder keeps its files, and a folder, a link or
any other file in ``inputs`` is never touched.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

from posematch.library.datadir import INPUTS_NAME

_PATTERN = re.compile(r"pasted-(\d+)-(\d+)\.png")
_STILL_ACTIVE = 259
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def inputs_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / INPUTS_NAME


def pid_running(pid: int) -> bool:
    """Is a process with this pid running? When this cannot be told (no access, no ctypes
    support), True: a file is kept rather than deleted. Never signals the process."""
    try:
        if os.name != "nt":
            os.stat(f"/proc/{int(pid)}")
            return True
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            # 87 = invalid parameter: no such process. Anything else (access denied): assume running.
            return ctypes.get_last_error() != 87
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    except FileNotFoundError:
        return False  # POSIX: no /proc entry
    except Exception:
        return True


def _is_link(folder: Path) -> bool:
    try:
        return folder.is_symlink() or folder.is_junction()
    except OSError:
        return True


def clean_folder(folder: Path, pattern: re.Pattern[str], *, own_only: bool) -> int:
    """Delete the files in ``folder`` whose whole name matches ``pattern`` (its first group is the
    pid that made the file); return how many were deleted. Never raises. See ``clean_inputs`` for
    the rules; ``handover.clean_handover`` follows the same ones."""
    if _is_link(folder):
        return 0
    try:
        entries = list(folder.iterdir())
    except OSError:
        return 0
    me = os.getpid()
    removed = 0
    for entry in entries:
        match = pattern.fullmatch(entry.name)
        if not match:
            continue
        pid = int(match.group(1))
        if own_only:
            if pid != me:
                continue
        elif pid == me or pid_running(pid):
            continue
        try:
            if entry.is_symlink() or not entry.is_file():
                continue
            entry.unlink()
            removed += 1
        except OSError:
            pass
    try:
        folder.rmdir()  # only succeeds when empty
    except OSError:
        pass
    return removed


def clean_inputs(data_dir: str | Path, *, own_only: bool = False) -> int:
    """Delete this app's pasted images; return how many files were deleted. Never raises.

    ``own_only`` (at close): only files of this process. Otherwise (at start): the files whose
    process is not running. Nothing else is deleted; nothing at all when ``inputs`` is a link.
    The folder is removed only when it is empty afterwards."""
    return clean_folder(inputs_dir(data_dir), _PATTERN, own_only=own_only)


def is_own_pasted(path: str | Path, data_dir: str | Path) -> bool:
    """Is ``path`` a regular file ``pasted-<this pid>-<n>.png`` straight in this data folder's
    ``inputs`` folder? Only such a file may be deleted while the app runs."""
    try:
        file = Path(path)
        match = _PATTERN.fullmatch(file.name)
        if not match or int(match.group(1)) != os.getpid():
            return False
        folder = inputs_dir(data_dir)
        if _is_link(folder) or os.path.normcase(os.path.abspath(file.parent)) != os.path.normcase(os.path.abspath(folder)):
            return False
        return file.is_file() and not file.is_symlink()
    except (OSError, ValueError):
        return False


def delete_own_pasted(path: str | Path, data_dir: str | Path) -> bool:
    """Delete a pasted image of this process that is no longer the input. Anything else is left
    alone; a file that cannot be deleted is ignored (it goes at close). Never raises."""
    if not is_own_pasted(path, data_dir):
        return False
    try:
        Path(path).unlink()
        return True
    except OSError:
        return False


# For PNG, Qt's "quality" is only how hard it compresses: 80 is light. The pixels are the same, and a
# 12 MP photo is saved 3 to 5 times faster than with the default (the window waits for it).
_PNG_QUALITY = 80


def save_pasted_image(image, data_dir: str | Path) -> Path:
    """Save a QImage from the clipboard as PNG under the inputs folder. Raises OSError."""
    folder = inputs_dir(data_dir)
    if _is_link(folder):
        raise OSError(f"{folder} is a link; pasted images are not saved through it")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"pasted-{os.getpid()}-{time.time_ns()}.png"
    if not image.save(str(path), "PNG", _PNG_QUALITY):
        raise OSError(f"could not save the pasted image to {path}")
    return path
