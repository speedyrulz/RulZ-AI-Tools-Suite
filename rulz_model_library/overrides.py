"""The base model and the kind the user set by hand, per file content (SHA-256), in <data folder>/overrides.json.

{"version": 1, "items": {sha256: {"kind": str, "base_model": str, "updated_at": float}}}; '' means automatic. The
guarantees are those of notes.py: outside the index (a rebuild never touches it), renames, moves and copies share one
entry, every write is atomic and keeps the previous file as overrides.json.bak first, and a damaged, newer or unreadable
file makes the store read-only and is never overwritten. notes.json is never touched.

Public API (thread-safe):
    OverridesStore(folder)
    .revision -> int              goes up with every change of the entries.
    .get(sha) -> dict             {'kind', 'base_model', 'updated_at'}; '' and 0.0 for a SHA-256 with no entry.
    .set(sha, kind=None, base_model=None) -> dict
                                  None leaves a field, '' sets it back to automatic. An entry with both '' is removed.
                                  ValueError with a sentence for the user (read-only, invalid value, not saved).
    .items(), .status(), .restore_backup(), .copy_to(old, new)    as in notes.NotesStore.
"""
from __future__ import annotations

import json
import time

from . import headers
from .notes import _SHA, ShaStore, _clean_sha

FILE_NAME = 'overrides.json'
VERSION = 1
MAX_BASE_MODEL = 60
KINDS = tuple(dict.fromkeys(headers.FOLDER_KINDS.values())) + ('other',)  # what `kind` can be, besides ''


def clean_base_model(value) -> str:
    """The base model name as it is stored. ValueError (a sentence) when it is not one short printable line."""
    if not isinstance(value, str):
        raise ValueError('The base model must be text.')
    value = value.strip()
    if len(value) > MAX_BASE_MODEL:
        raise ValueError('A base model name can be at most %d characters long.' % MAX_BASE_MODEL)
    if not value.isprintable():
        raise ValueError('A base model name must be one line of ordinary characters.')
    return value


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
    items: dict[str, dict] = {}
    for key, e in data['items'].items():
        if not _SHA.match(key) or not isinstance(e, dict):
            raise ValueError('it has an entry that is not a file hash')
        if set(e) != {'kind', 'base_model', 'updated_at'}:
            raise ValueError('it has an entry with missing or unknown fields')
        kind, base, upd = e['kind'], e['base_model'], e['updated_at']
        if (not isinstance(kind, str) or not isinstance(base, str) or isinstance(upd, bool)
                or not isinstance(upd, (int, float))):
            raise ValueError('it has an entry with the wrong kind of value')
        if kind and kind not in KINDS:
            raise ValueError('it has a kind this version does not know')
        try:
            ok = clean_base_model(base) == base
        except ValueError:
            ok = False
        if not ok:
            raise ValueError('it has a base model name that is not allowed')
        items[key] = {'kind': kind, 'base_model': base, 'updated_at': float(upd)}
    return items


class OverridesStore(ShaStore):
    FILE = FILE_NAME
    VERSION = VERSION
    NAME = 'overrides'
    SUBJECT = 'base models and kinds'
    PLURAL = 'the base models and kinds you set'
    READ_ONLY = 'The base models and kinds you set are read-only this time: %s'
    BACKUP_FAILED = 'Your choice could not be saved: the backup could not be written (%s). Nothing was changed.'
    SAVE_FAILED = 'Your choice could not be saved (%s). Nothing was changed.'
    _parse = staticmethod(_parse)
    _copy = staticmethod(dict)

    def __init__(self, folder) -> None:
        self._revision = 0
        super().__init__(folder)

    @property
    def revision(self) -> int:
        return self._revision

    def get(self, sha) -> dict:
        with self._lock:
            e = self._items.get(_clean_sha(sha) or '')
            return dict(e) if e else {'kind': '', 'base_model': '', 'updated_at': 0.0}

    def set(self, sha, kind=None, base_model=None) -> dict:
        with self._lock:
            if self._read_only():
                raise ValueError(self.READ_ONLY % self._detail)
            key = _clean_sha(sha)
            if key is None:
                raise ValueError('This file has no checksum yet, so nothing can be set for it.')
            if kind is not None and kind != '' and (not isinstance(kind, str) or kind not in KINDS):
                raise ValueError('That is not a kind of model this app knows.')
            if base_model is not None:
                base_model = clean_base_model(base_model)
            entry = self.get(key)
            new = dict(entry, kind=entry['kind'] if kind is None else kind,
                       base_model=entry['base_model'] if base_model is None else base_model)
            if new == entry:
                return entry
            new['updated_at'] = time.time()
            items = dict(self._items)
            if new['kind'] or new['base_model']:
                items[key] = new
            else:
                items.pop(key, None)
            self._save(items)
            self._items = items
            self._revision += 1
            return dict(new)

    def copy_to(self, old_sha, new_sha) -> str:
        with self._lock:
            out = super().copy_to(old_sha, new_sha)
            if out == 'copied':
                self._revision += 1
            return out

    def restore_backup(self) -> None:
        with self._lock:
            super().restore_backup()
            self._revision += 1
