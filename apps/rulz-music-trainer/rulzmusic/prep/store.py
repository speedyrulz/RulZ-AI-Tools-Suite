"""What the prep job and the WebUI share about a dataset's files: one lock, atomic writes, and the rule for which songs
still need preparing. Standard library only, so the WebUI can import it without the prep job's dependencies.

Both sides read, change and write the same files (a song's sidecars, its `<name>.json` and its `.rulz_prep` record), so
every such read-modify-write runs inside `dataset_lock(dataset)`: a lock file `<dataset>/.rulz_prep/.lock`, created
with `O_CREAT | O_EXCL` and holding the owner's pid. A lock whose pid is dead is taken over; others are waited for.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

STORE_DIR = ".rulz_prep"
LOCK_NAME = ".lock"
LOCK_TIMEOUT = 30.0  # seconds to wait for another holder (the holds are short: one write at a time)
EMPTY_LOCK_STALE = 5.0  # an unreadable or empty lock file is stale after this many seconds

ANALYSIS_FIELDS = ("bpm", "keyscale", "duration")
LYRICS_FIELDS = ("lyrics", "language")
CAPTION_FIELDS = ("caption",)

_held = threading.local()  # lock path -> how deep this thread holds it (the lock is re-entrant per thread)


# ----------------------------------------------------------------------------------------------------------------
# The lock
# ----------------------------------------------------------------------------------------------------------------

LOCK_STALE = 600.0  # seconds: a hold lasts well under a second, so an older lock is left over even when another
#                    program has its owner's process number now


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":  # os.kill(pid, 0) would terminate the process there
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.GetLastError() == 5  # access denied: it exists
        try:
            code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _read_owner(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None


def _folder_clock(folder: Path) -> float:
    """The time a file written there now gets: a network drive's clock can differ from this computer's."""
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".clock-") as f:
        return os.stat(f.name).st_mtime


def _take_over_if_stale(path: Path) -> bool:
    """Remove a lock whose owner is gone; True when it was removed (or already gone)."""
    owner = _read_owner(path)
    if owner is None:  # empty (just created, not written yet) or garbage: stale only when it is old
        try:
            if time.time() - path.stat().st_mtime < EMPTY_LOCK_STALE:
                return False
        except FileNotFoundError:
            return True
        except OSError:
            return False
    elif _pid_alive(owner):
        try:
            made = path.stat().st_mtime
            if time.time() - made < LOCK_STALE or _folder_clock(path.parent) - made < LOCK_STALE:
                return False
        except FileNotFoundError:
            return True
        except OSError:
            return False
    if _read_owner(path) != owner:  # replaced while we looked
        return False
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        return False
    return True


def _acquire(path: Path, timeout: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError) as e:
            # PermissionError: the folder cannot be written. On Windows also a lock file that is being deleted: that one
            # is gone in a moment, so it is tried again until the deadline.
            denied = isinstance(e, PermissionError)
            late = time.monotonic() >= deadline
            if denied and (sys.platform != "win32" or (late and not path.exists())):
                raise PermissionError(f"cannot write in {path.parent}: check the permissions of this folder") from e
            if _take_over_if_stale(path) and not denied:
                continue
            if late:
                owner = _read_owner(path)
                raise TimeoutError(f"the dataset is busy (locked by process {owner or '?'}): try again in a moment, "
                                   f"or delete {path} when nothing else works on this dataset")
            time.sleep(0.02)
            continue
        try:
            os.write(fd, str(os.getpid()).encode("ascii"))
        finally:
            os.close(fd)
        return


def _release(path: Path) -> None:
    if _read_owner(path) not in (os.getpid(), None):
        return  # not ours any more: leave it
    for attempt in range(5):
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.02 * (attempt + 1))


def dataset_lock(dataset: str | Path, timeout: float | None = None):
    """Hold the dataset's lock while the body runs (see `file_lock`)."""
    return file_lock(Path(dataset).resolve() / STORE_DIR / LOCK_NAME, timeout)


@contextlib.contextmanager
def file_lock(path: Path, timeout: float | None = None):
    """Hold the lock file `path` while the body runs (re-entrant within a thread). TimeoutError when another holder
    keeps it for `timeout` seconds (default `LOCK_TIMEOUT`); a dead holder's lock is taken over."""
    key = str(path)
    depths = _held.__dict__.setdefault("depths", {})
    if depths.get(key):
        depths[key] += 1
        try:
            yield
        finally:
            depths[key] -= 1
        return
    _acquire(path, LOCK_TIMEOUT if timeout is None else timeout)
    depths[key] = 1
    try:
        yield
    finally:
        depths[key] = 0
        _release(path)


# ----------------------------------------------------------------------------------------------------------------
# Atomic writes
# ----------------------------------------------------------------------------------------------------------------

def temp_name(path: Path) -> Path:
    """A temp file next to `path` that no other writer uses (pid and a random part). The name is short and does not
    hold the target's: a song's name may already be as long as the file system allows."""
    return path.with_name(f".{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def json_bytes(data: Any, **options: Any) -> bytes:
    """`data` as readable UTF-8 JSON. Text that UTF-8 cannot hold (a file name in another encoding, on Linux) is written
    with \\u escapes instead, and reads back the same."""
    try:
        return json.dumps(data, ensure_ascii=False, **options).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(data, ensure_ascii=True, **options).encode("ascii")


def song_in_dataset(dataset: str | Path, audio: str | Path) -> tuple[Path, Path]:
    """The dataset folder (resolved) and the song's path under it. A song that is a link to a file elsewhere keeps its
    own place in the dataset: its sidecars, record and stems belong to the link. Compare the two with `relative_to`: a
    song outside the dataset is returned resolved."""
    root = Path(dataset).resolve()
    song = Path(os.path.abspath(audio))
    for base in (root, Path(os.path.abspath(dataset))):
        if song.is_relative_to(base):
            return root, root / song.relative_to(base)
    real = song.parent.resolve() / song.name
    return root, real if real.is_relative_to(root) else song.resolve()


def atomic_write(path: Path, payload: bytes) -> None:
    """Write `payload` to `path` through a uniquely named temp file and `os.replace`."""
    tmp = temp_name(path)
    try:
        tmp.write_bytes(payload)
        for attempt in range(6):  # on Windows a reader can briefly lock the target
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


# ----------------------------------------------------------------------------------------------------------------
# Which songs need preparing (the job and the WebUI's "Prepare missing only" agree on this)
# ----------------------------------------------------------------------------------------------------------------

def wanted_fields(lyrics: bool, captions: bool, analysis: bool) -> set[str]:
    fields: set[str] = set()
    if analysis:
        fields |= set(ANALYSIS_FIELDS)
    if lyrics:
        fields |= set(LYRICS_FIELDS)
    if captions:
        fields |= set(CAPTION_FIELDS)
    return fields


def record_is_current(record: dict | None, audio: Path) -> bool:
    """True when the record belongs to the audio as it is now (same size and modification time)."""
    if not record:
        return False
    try:
        stat = Path(audio).stat()
    except OSError:
        return False
    return record.get("audio_size") == stat.st_size and record.get("audio_mtime_ns") == stat.st_mtime_ns


def fields_to_prepare(record: dict | None, audio: Path, wanted: Iterable[str], redo: bool = False) -> set[str]:
    """The wanted fields a song still needs: all of them when it has no record or its audio changed; else each field
    that is missing or `failed` (every one on a redo). A field the user dismissed is never asked for again."""
    wanted = set(wanted)
    if not record_is_current(record, audio):
        return wanted
    need = set()
    fields: dict[str, Any] = (record or {}).get("fields") or {}
    for field in wanted:
        entry = fields.get(field)
        if isinstance(entry, dict) and entry.get("status") == "dismissed":
            continue
        if redo or not isinstance(entry, dict) or entry.get("status") == "failed":
            need.add(field)
    return need
