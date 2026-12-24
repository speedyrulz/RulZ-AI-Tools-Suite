"""Small JSON files the app keeps beside settings.json (marks.json, flaws.json, races.json, people.json): written whole
and atomically; a damaged file is moved aside before the next write and never silently overwritten; a locked one is
never taken for a damaged one."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

REPLACE_TRIES = 6  # on Windows a reader (a virus scanner) can hold the file open for a moment
READ_TRIES = 5  # likewise for reading before a write: a locked file is not a damaged one


class StoreUnreadable(OSError):
    """The file is there but stayed locked or unreadable: nothing was written."""


def read(path: Path, parse: Callable[[str], dict]) -> dict:
    """parse(the file's text). A missing, damaged or unreadable file gives {} (a damaged one is left where it is; the
    next write moves it aside)."""
    try:
        return parse(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, UnicodeError, RecursionError):
        return {}


def read_for_write(path: Path, parse: Callable[[str], dict], unreadable: type[OSError] = StoreUnreadable) -> dict:
    """The current data for a change. A missing file is {}; a damaged one is moved aside (<name>.unreadable-<time>.json)
    and {} returned; one that stays locked raises `unreadable` (nothing is written over it)."""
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
                raise unreadable(f'{path.name} could not be read: {e}') from e
            time.sleep(0.05 * (attempt + 1))
        except OSError as e:
            raise unreadable(f'{path.name} could not be read: {e}') from e
    if text is not None:
        try:
            return parse(text)
        except (ValueError, RecursionError):
            pass
    _move_aside(path)
    return {}


def _move_aside(path: Path) -> Path:
    stamp = time.strftime('%Y%m%d-%H%M%S')
    target = path.with_name(f'{path.stem}.unreadable-{stamp}.json')
    n = 1
    while target.exists():
        n += 1
        target = path.with_name(f'{path.stem}.unreadable-{stamp}-{n}.json')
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


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f'{path.stem}-', suffix='.tmp')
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


class Store:
    """One such file: a {key: entry} mapping. parse_entry(entry) returns the cleaned entry, or None to leave it out (a
    hand-edited file may hold anything). path() is asked on every use (tests move the config folder)."""

    def __init__(self, path: Callable[[], Path], parse_entry: Callable[[object], object | None]):
        self.path, self.parse_entry = path, parse_entry
        self.lock = threading.Lock()

    def _parse(self, text: str) -> dict:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError('not a JSON object')
        cleaned = {str(k): self.parse_entry(v) for k, v in data.items()}
        return {k: v for k, v in cleaned.items() if v is not None}

    def load(self) -> dict:
        return read(self.path(), self._parse)

    def change(self, edit: Callable[[dict], None]) -> dict:
        """edit(the current data) changes it in place, then it is written when it differs. Returns the new data. Raises
        StoreUnreadable / OSError when the file cannot be read or written (nothing is lost)."""
        path = self.path()
        with self.lock:
            data = read_for_write(path, self._parse)
            before = json.dumps(data, sort_keys=True)
            edit(data)
            if json.dumps(data, sort_keys=True) != before:
                write(path, data)
            return data
