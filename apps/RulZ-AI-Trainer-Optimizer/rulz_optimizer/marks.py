"""The user's own Good / OK / Bad mark per run: marks.json in the app's config folder.

A mark is keyed by the run's history id (the trainer's run_id) when it is known, else by its run of the folder
(`folder:` + the resolved folder path + `@` + the whole seconds of the folder's config.yaml time, see folder_run_key;
older marks.json files have the per-folder `folder:<path>` key). Each entry keeps the mark and what it was given for:
{"mark", "folder", "job", "started", "time"}; a folder mark's "started" is the folder's config.yaml time (config_time),
which ties it to one run of that folder. Written atomically; a damaged file is moved aside before the next write
and never silently overwritten.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

from . import settings

MARKS = ('good', 'ok', 'bad')
MARKS_NAME = 'marks.json'
FOLDER_PREFIX = 'folder:'  # a key made from a run folder (no history id known)
RUN_TIME_SEP = '@'  # between a folder key and its run's config.yaml time (folder_run_key)
REPLACE_TRIES = 6  # on Windows a reader (a virus scanner) can hold the file open for a moment
READ_TRIES = 5  # likewise for reading before a write: a locked file is not a damaged one

_lock = threading.Lock()


class MarksUnreadable(OSError):
    """marks.json is there but stayed locked or unreadable: nothing was written."""


def marks_path() -> Path:
    return settings.config_dir() / MARKS_NAME


def folder_key(folder) -> str:
    """'folder:' + the resolved folder path (letter case folded on Windows), the same however the path was written."""
    try:
        resolved = Path(folder).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        resolved = Path(folder)
    return FOLDER_PREFIX + os.path.normcase(str(resolved))


def folder_run_key(folder, started) -> str:
    """The key of one run of a folder: folder_key(folder) + '@' + the whole seconds of its config.yaml time (config_time),
    so a re-run of the job name in the same folder (a new config.yaml time) gets its own mark; folder_key(folder)
    alone (the older per-folder key) when there is no time."""
    number = started if isinstance(started, (int, float)) and not isinstance(started, bool) else None
    if number is None or not math.isfinite(number):
        return folder_key(folder)
    return f'{folder_key(folder)}{RUN_TIME_SEP}{int(number)}'


def split_run_key(key: str) -> tuple[str, int | None]:
    """(the folder part, the time) of a folder_run_key; (key, None) for any other key. The time is after the LAST '@'
    and all digits (a folder path may itself hold '@')."""
    head, sep, tail = str(key).rpartition(RUN_TIME_SEP)
    if sep and head.startswith(FOLDER_PREFIX) and tail.isdigit():
        return head, int(tail)
    return str(key), None


def status_run_id(status) -> str | None:
    """The run_id of a parsed status.json (the trainer writes it at the start = the history record id); None when
    there is none or status is not a mapping."""
    rid = status.get('run_id') if isinstance(status, dict) else None
    # true / false is no id (bool is an int)
    return str(rid) if isinstance(rid, (str, int)) and not isinstance(rid, bool) and str(rid).strip() else None


def run_id_of(folder) -> str | None:
    """The run_id in a run folder's status.json; None when there is none or the file cannot be read."""
    try:
        data = json.loads((Path(folder) / 'status.json').read_text(encoding='utf-8', errors='replace'))
    except (OSError, ValueError):
        return None
    return status_run_id(data)


def config_time(folder) -> float | None:
    """The mtime (epoch seconds) of the folder's config.yaml, which the trainer saves as a run starts: a folder mark is
    kept with it so it stays on that run when the job name is run again in the same folder. None without the file."""
    try:
        return float(os.stat(Path(folder) / 'config.yaml').st_mtime)
    except (OSError, ValueError):
        return None


def _parse(text: str) -> dict:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError('not a JSON object')
    return {str(k): v for k, v in data.items() if isinstance(v, dict) and v.get('mark') in MARKS}


def load_marks(path: Path | None = None) -> dict:
    """{key: {"mark", "folder", "job", "started", "time"}}. A missing, damaged or unreadable file gives {} (a damaged
    one is left where it is; the next write moves it aside)."""
    path = Path(path) if path is not None else marks_path()
    try:
        return _parse(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, UnicodeError, RecursionError):
        return {}


def get_mark(key: str, path: Path | None = None) -> str | None:
    entry = load_marks(path).get(str(key))
    return entry.get('mark') if entry else None


def _read_for_write(path: Path) -> dict:
    """The current marks for a change. A missing file is {}; a damaged one is moved aside (marks.unreadable-<time>.json)
    and {} returned; one that stays locked raises MarksUnreadable (nothing is written over it)."""
    text = None
    for attempt in range(READ_TRIES):
        try:
            text = path.read_text(encoding='utf-8')
            break
        except FileNotFoundError:
            return {}
        except UnicodeDecodeError:
            text = None
            break
        except PermissionError as e:
            if attempt == READ_TRIES - 1:
                raise MarksUnreadable(f'{path.name} could not be read: {e}') from e
            time.sleep(0.05 * (attempt + 1))
        except OSError as e:
            raise MarksUnreadable(f'{path.name} could not be read: {e}') from e
    if text is not None:
        try:
            return _parse(text)
        except (ValueError, RecursionError):
            pass
    _move_aside(path)
    return {}


def _move_aside(path: Path) -> Path:
    stamp = time.strftime('%Y%m%d-%H%M%S')
    target = path.with_name(f'marks.unreadable-{stamp}.json')
    n = 1
    while target.exists():
        n += 1
        target = path.with_name(f'marks.unreadable-{stamp}-{n}.json')
    _replace(path, target)
    return target


def _replace(src, dst) -> None:
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix='marks-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
        _replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def set_mark(key: str, mark: str | None, *, folder='', job: str = '', started=None, path: Path | None = None,
             replaces: str | None = None) -> None:
    """Give the run `key` the mark (one of MARKS), or clear it with None. `replaces`: an older key that held this run's
    mark (a per-folder key shown for this run), removed in the same write. Raises ValueError for an empty key or an
    unknown mark, MarksUnreadable / OSError when the file cannot be read or written (nothing is lost)."""
    key = str(key or '').strip()
    if not key:
        raise ValueError('A mark needs a run.')
    if mark is not None and mark not in MARKS:
        raise ValueError(f'Unknown mark {mark!r}.')
    path = Path(path) if path is not None else marks_path()
    old = str(replaces or '').strip()
    with _lock:
        data = _read_for_write(path)
        dropped = data.pop(old, None) is not None if old and old != key else False
        if mark is None:
            if key not in data:
                if dropped:
                    _write(path, data)
                return
            data.pop(key)
        else:
            number = started if isinstance(started, (int, float)) and not isinstance(started, bool) else None
            data[key] = {'mark': mark, 'folder': str(folder or ''), 'job': str(job or ''), 'started': number,
                         'time': datetime.now().replace(microsecond=0).isoformat()}
        _write(path, data)
