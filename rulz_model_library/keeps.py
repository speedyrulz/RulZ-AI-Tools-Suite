"""The duplicate groups the user keeps on purpose, per file content (SHA-256), in <data folder>/keep-both.json.

{"version": 1, "items": {sha256: {"locations": [[kind, path], ...], "marked_at": float}}}; a location is a record's
real_id (batch.physical: D:\\x and WSL's /mnt/d/x are one). A group is kept only while every present copy of it is at a
stored location (kept()): a new, moved or renamed copy makes the whole group count again, and nothing follows a file.
The guarantees are those of notes.py: outside the index (a rebuild never touches it), every write is atomic and keeps
the previous file as keep-both.json.bak first, and a damaged, newer or unreadable file makes the store read-only, is
never overwritten and holds no mark. notes.json and overrides.json are not touched. Nothing here looks at a model file.

Public API (thread-safe):
    KeepStore(folder)
    .revision -> int              goes up with every change of the marks.
    .kept(groups) -> set          groups: {sha256: the locations its copies have now}; the hashes whose every location
                                  is stored.
    .set(sha, locations) -> None  keeps exactly these locations for sha (two or more), replacing an earlier mark.
    .remove(sha) -> bool          False when there was no mark.
                                  Both raise ValueError with a sentence for the user (read-only, invalid, not saved).
    .items(), .status(), .restore_backup()    as in notes.NotesStore.
"""
from __future__ import annotations

import json
import math
import time

from .notes import _SHA, ShaStore, _clean_sha

FILE_NAME = 'keep-both.json'
VERSION = 1


def _location_ok(loc) -> bool:
    return (isinstance(loc, list) and len(loc) == 2 and all(isinstance(x, str) and x for x in loc)
            and (loc[0] in ('win', 'wsl') or loc[0].startswith('wsl:')))


def _locations_ok(locations) -> bool:
    return (isinstance(locations, list) and len(locations) >= 2 and all(_location_ok(x) for x in locations)
            and len({tuple(x) for x in locations}) == len(locations))


def _parse(raw: bytes) -> dict[str, dict]:
    try:
        data = json.loads(raw.decode('utf-8-sig'))
    except (ValueError, RecursionError):
        raise ValueError('it is not valid JSON')
    if not isinstance(data, dict) or not isinstance(data.get('items'), dict):
        raise ValueError('it does not have the expected shape')
    version = data.get('version')
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError('it has no version number')
    if version > VERSION:
        raise ValueError('it was written by a newer version of the app')
    if version != VERSION or set(data) != {'version', 'items'}:
        raise ValueError('it does not have the expected shape')
    items: dict[str, dict] = {}
    for key, e in data['items'].items():
        if not _SHA.fullmatch(key) or not isinstance(e, dict):
            raise ValueError('it has an entry that is not a file hash')
        if set(e) != {'locations', 'marked_at'}:
            raise ValueError('it has an entry with missing or unknown fields')
        at = e['marked_at']
        if not _locations_ok(e['locations']) or isinstance(at, bool) or not isinstance(at, (int, float)):
            raise ValueError('it has an entry with the wrong kind of value')
        try:
            at = float(at)
        except OverflowError:
            raise ValueError('it has an entry with the wrong kind of value')
        if not math.isfinite(at):
            raise ValueError('it has an entry with the wrong kind of value')
        items[key] = {'locations': e['locations'], 'marked_at': at}
    return items


def _copy(entry: dict) -> dict:
    return {'locations': [list(x) for x in entry['locations']], 'marked_at': entry['marked_at']}


class KeepStore(ShaStore):
    FILE = FILE_NAME
    VERSION = VERSION
    NAME = 'keep-on-purpose marks'
    SUBJECT = 'kept-on-purpose'
    PLURAL = 'the groups you keep on purpose'
    READ_ONLY = 'What you keep on purpose cannot be changed this time: %s'
    BACKUP_FAILED = 'Your choice could not be saved: the backup could not be written (%s). Nothing was changed.'
    SAVE_FAILED = 'Your choice could not be saved (%s). Nothing was changed.'
    _parse = staticmethod(_parse)
    _copy = staticmethod(_copy)

    def __init__(self, folder) -> None:
        self._revision = 0
        super().__init__(folder)

    @property
    def revision(self) -> int:
        return self._revision

    def kept(self, groups: dict) -> set:
        with self._lock:
            return {sha for sha, now in groups.items()
                    if sha in self._items and set(now) <= {tuple(x) for x in self._items[sha]['locations']}}

    def set(self, sha, locations) -> None:
        with self._lock:
            if self._read_only():
                raise ValueError(self.READ_ONLY % self._detail)
            key = _clean_sha(sha)
            new = sorted(list(x) for x in set(locations))
            # checked like a read: a mark that could not be read back would make the whole file damaged
            if key is None or not _locations_ok(new):
                raise ValueError('These copies cannot be kept on purpose.')
            items = dict(self._items)
            items[key] = {'locations': new, 'marked_at': time.time()}
            self._save(items)
            self._items = items
            self._revision += 1

    def remove(self, sha) -> bool:
        with self._lock:
            if self._read_only():
                raise ValueError(self.READ_ONLY % self._detail)
            key = _clean_sha(sha)
            if key not in self._items:
                return False
            items = dict(self._items)
            del items[key]
            self._save(items)
            self._items = items
            self._revision += 1
            return True

    def restore_backup(self) -> None:
        with self._lock:
            super().restore_backup()
            self._revision += 1
