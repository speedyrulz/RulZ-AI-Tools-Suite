"""Notes, tags and a favourite flag per file content (SHA-256), kept in <data folder>/notes.json.

Guarantees:
- Stored outside the index, so an index rebuild never touches it. Keyed by SHA-256: renames, moves and identical
  copies share one entry.
- Every write is atomic (temp file + os.replace) and keeps the previous content as notes.json.bak, written first: if
  the backup cannot be written the save is refused (ValueError) and nothing changes. The first save needs no backup.
- Every entry must have exactly note, tags, favourite and updated_at with the right types; any other shape makes the
  whole file damaged.
- A missing file is an empty store. A file that cannot be read now or is damaged (not JSON, wrong shape, written by
  a newer version) makes the store read-only for this run: it is never overwritten, moved or repaired on its own.
  Only restore_backup(), called on purpose, replaces a damaged file (the damaged one is kept as
  notes.json.broken-<time>).
- Nothing here writes outside the data folder given to NotesStore. No failure here may reach a scan or file action:
  callers show the sentence of the ValueError (or status()) and carry on.

Public API (all thread-safe, one lock):
    NotesStore(folder)            folder: the app's data folder (a Path or str). Reads the file once, now.
    .get(sha) -> dict             {'note': str, 'tags': [str], 'favourite': bool, 'updated_at': float}; the defaults
                                  for a SHA-256 with no entry (or one that is not a SHA-256). A copy: edit freely.
    .set(sha, note=None, tags=None, favourite=None) -> dict
                                  Changes only the fields that are given; returns the new entry. Raises ValueError
                                  with a sentence for the user when the store is read-only, the SHA-256 is invalid,
                                  a field is invalid (note over 4,000 characters, a tag over 40 characters, more
                                  than 20 tags) or the file could not be written (nothing changes then).
    .set_many(shas, favourite=None, add_tags=(), remove_tags=()) -> {'changed': [sha], 'over_limit': [sha]}
                                  One change to many entries, on top of what each one has, saved once (so
                                  notes.json.bak is the state before all of it). See the method.
    .all_tags() -> list[str]      every tag in use, case-insensitively unique, sorted.
    .favourites() -> set[str]     the SHA-256s that are favourites.
    .items() -> dict              {sha: entry} copy of everything.
    .status() -> dict             {'state': 'ok'|'missing'|'unreadable'|'damaged', 'detail': str, 'read_only': bool,
                                  'backup_ok': bool}. backup_ok: notes.json.bak exists and reads cleanly.
    .restore_backup() -> None     Only when the file is damaged and backup_ok: keeps the damaged file as
                                  notes.json.broken-<time>, puts the backup in its place and makes the store
                                  writable. Raises ValueError (sentence) otherwise.
Module helpers: normalize_tags(list) -> list[str] (raises ValueError), MAX_NOTE, MAX_TAG, MAX_TAGS.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path

from . import config

log = logging.getLogger(__name__)

FILE_NAME = 'notes.json'
VERSION = 1
MAX_NOTE = 4000
MAX_TAG = 40
MAX_TAGS = 20
_SHA = re.compile(r'^[0-9a-f]{64}$')
READ_TRIES = 3
READ_DELAY = 0.05


def _clean_sha(sha) -> str | None:
    if not isinstance(sha, str):
        return None
    sha = sha.strip().lower()
    return sha if _SHA.match(sha) else None


def normalize_tags(tags) -> list[str]:
    """Trim, drop empty ones and case-insensitive duplicates (the first spelling stays), sort for display. Raises
    ValueError with a sentence when tags is not a list, a tag is over 40 characters or there are over 20 tags."""
    if isinstance(tags, (str, bytes)) or not isinstance(tags, (list, tuple, set, frozenset)):
        raise ValueError('Tags must be a list of words.')
    seen: dict[str, str] = {}
    for t in tags:
        if not isinstance(t, str):
            raise ValueError('Each tag must be text.')
        t = ' '.join(t.split())
        if not t:
            continue
        if len(t) > MAX_TAG:
            raise ValueError('A tag can be at most %d characters long.' % MAX_TAG)
        seen.setdefault(t.casefold(), t)
    if len(seen) > MAX_TAGS:
        raise ValueError('A file can have at most %d tags.' % MAX_TAGS)
    return sorted(seen.values(), key=lambda s: (s.casefold(), s))


def _empty(entry: dict) -> bool:
    return not entry['note'] and not entry['tags'] and not entry['favourite']


def _parse(raw: bytes) -> dict[str, dict]:
    """The items of a notes file. Raises ValueError (with a short reason) for anything that is not exactly our shape."""
    try:
        data = json.loads(raw.decode('utf-8-sig'))
    except (ValueError, UnicodeDecodeError):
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
        if not isinstance(key, str) or not _SHA.match(key) or not isinstance(e, dict):
            raise ValueError('it has an entry that is not a file hash')
        if set(e) != {'note', 'tags', 'favourite', 'updated_at'}:
            raise ValueError('it has an entry with missing or unknown fields')
        note, tags, fav, upd = e['note'], e['tags'], e['favourite'], e['updated_at']
        if (not isinstance(note, str) or not isinstance(tags, list) or not all(isinstance(t, str) for t in tags)
                or not isinstance(fav, bool) or isinstance(upd, bool) or not isinstance(upd, (int, float))):
            raise ValueError('it has an entry with the wrong kind of value')
        items[key] = {'note': note, 'tags': list(tags), 'favourite': fav, 'updated_at': float(upd)}
    return items


def _copy(entry: dict) -> dict:
    return {'note': entry['note'], 'tags': list(entry['tags']), 'favourite': entry['favourite'],
            'updated_at': entry['updated_at']}


class ShaStore:
    """One JSON file {'version', 'items': {sha256: entry}} in the data folder, with the guarantees in this module's
    docstring (atomic, the .bak first, a damaged, newer or unreadable file is never overwritten). NotesStore and
    overrides.OverridesStore say what an entry is (_parse, _copy) and name their file in the sentences."""

    FILE = ''
    VERSION = 1
    NAME = ''  # in a log line: 'notes'
    SUBJECT = ''  # 'The %s file ...'
    PLURAL = ''  # 'There is no clean backup of %s to restore.'
    READ_ONLY = ''  # 'Notes are read-only this time: %s'
    BACKUP_FAILED = ''  # both with one %s: the reason
    SAVE_FAILED = ''

    def __init__(self, folder) -> None:
        self._dir = Path(folder)
        self._path = self._dir / self.FILE
        self._bak = self._dir / (self.FILE + '.bak')
        self._lock = threading.RLock()
        self._items: dict[str, dict] = {}
        self._raw: bytes | None = None  # what is on disk now, as far as we know
        self._bak_cache: tuple | None = None  # (.bak mtime_ns, size, ok): status() does not parse the backup again
        self._state = 'missing'
        self._detail = ''
        self._load()

    @staticmethod
    def _parse(raw: bytes) -> dict[str, dict]:
        """The items of a file's bytes. Raises ValueError (a short reason) for anything not exactly our shape."""
        raise NotImplementedError

    @staticmethod
    def _copy(entry: dict) -> dict:
        raise NotImplementedError

    # ---- reading

    def _read_file(self) -> bytes | None:
        """The bytes, None when the file is not there. Raises OSError when it cannot be read (after a few tries)."""
        last: OSError | None = None
        for attempt in range(READ_TRIES):
            try:
                return self._path.read_bytes()
            except FileNotFoundError:
                if os.path.lexists(self._path):  # a link to nothing: it is there but unreadable
                    last = OSError('the file is a link that leads nowhere')
                else:
                    return None
            except OSError as e:
                last = e
            if attempt + 1 < READ_TRIES:
                time.sleep(READ_DELAY)
        raise last if last is not None else OSError('unreadable')

    def _load(self) -> None:
        try:
            raw = self._read_file()
        except OSError as e:
            self._state, self._detail = 'unreadable', 'The %s file cannot be read right now (%s).' % (self.SUBJECT, e)
            log.warning('%s file unreadable: %s', self.NAME, e)
            return
        if raw is None:
            self._state, self._detail = 'missing', ''
            return
        try:
            self._items = self._parse(raw)
        except ValueError as e:
            self._state = 'damaged'
            self._detail = 'The %s file is damaged (%s). It was not changed.' % (self.SUBJECT, e)
            log.warning('%s file damaged: %s', self.NAME, e)
            return
        self._raw, self._state, self._detail = raw, 'ok', ''

    def _read_only(self) -> bool:
        return self._state in ('unreadable', 'damaged')

    def _backup_ok(self) -> bool:
        """Does the .bak file read cleanly? Parsed again only when the file's mtime or size changed (or after a save
        or a restore), not on every status() call."""
        try:
            st = os.stat(self._bak)
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            self._bak_cache = None
            return False
        if self._bak_cache is not None and self._bak_cache[:2] == stamp:
            return self._bak_cache[2]
        try:
            self._parse(self._bak.read_bytes())
            ok = True
        except (OSError, ValueError):
            ok = False
        self._bak_cache = (stamp[0], stamp[1], ok)
        return ok

    # ---- public

    def status(self) -> dict:
        with self._lock:
            return {'state': self._state, 'detail': self._detail, 'read_only': self._read_only(),
                    'backup_ok': self._backup_ok()}

    def items(self) -> dict:
        with self._lock:
            return {k: self._copy(v) for k, v in self._items.items()}

    def copy_to(self, old_sha, new_sha) -> str:
        """Copy the entry of old_sha (the note, tags and favourite flag) to new_sha when new_sha has none (the old entry
        stays: other copies may still have the old contents). Returns 'copied', 'none' (the old hash has nothing to
        copy, or the two are the same) or 'exists' (the new hash already has an entry: nothing is copied). ValueError
        when the store is read-only or the file cannot be saved."""
        with self._lock:
            old, new = _clean_sha(old_sha), _clean_sha(new_sha)
            if old is None or new is None or old == new or old not in self._items:
                return 'none'
            if self._read_only():
                raise ValueError(self.READ_ONLY % self._detail)
            if new in self._items:
                return 'exists'
            entry = self._copy(self._items[old])
            entry['updated_at'] = time.time()
            items = dict(self._items)
            items[new] = entry
            self._save(items)
            self._items = items
            return 'copied'

    def _save(self, items: dict) -> None:
        raw = (json.dumps({'version': self.VERSION, 'items': items}, indent=1, sort_keys=True) + '\n').encode('utf-8')
        if self._raw is not None:  # the backup comes first; without it the save is refused
            try:
                config._write_atomic(self._bak, self._raw)
            except OSError as e:
                log.exception('could not write the backup of the %s', self.NAME)
                raise ValueError(self.BACKUP_FAILED % (e.strerror or e))
        try:
            config._write_atomic(self._path, raw)
        except OSError as e:
            log.exception('could not save the %s', self.NAME)
            raise ValueError(self.SAVE_FAILED % (e.strerror or e))
        self._raw = raw
        self._bak_cache = None  # the backup was rewritten: look at it again
        self._state, self._detail = 'ok', ''

    def restore_backup(self) -> None:
        with self._lock:
            if self._state != 'damaged':
                raise ValueError('The %s file is not damaged, so there is nothing to restore.' % self.SUBJECT)
            try:
                raw = self._bak.read_bytes()
                items = self._parse(raw)
            except (OSError, ValueError):
                raise ValueError('There is no clean backup of %s to restore.' % self.PLURAL)
            kept = config._free_name(self._path, '.broken-%s' % time.strftime('%Y%m%d-%H%M%S'))
            try:
                shutil.copyfile(self._path, kept)
            except FileNotFoundError:
                pass
            except OSError as e:
                raise ValueError('The damaged %s file could not be kept aside (%s). Nothing was changed.'
                                 % (self.SUBJECT, e.strerror or e))
            try:
                config._write_atomic(self._path, raw)
            except OSError as e:
                raise ValueError('The backup could not be put back (%s). Nothing was changed.' % (e.strerror or e))
            self._items, self._raw = items, raw
            self._bak_cache = None
            self._state, self._detail = 'ok', ''


class NotesStore(ShaStore):
    FILE = FILE_NAME
    VERSION = VERSION
    NAME = 'notes'
    SUBJECT = 'notes'
    PLURAL = 'the notes'
    READ_ONLY = 'Notes are read-only this time: %s'
    BACKUP_FAILED = 'Your notes could not be saved: the backup could not be written (%s). Nothing was changed.'
    SAVE_FAILED = 'The notes could not be saved (%s). Nothing was changed.'

    @staticmethod
    def _parse(raw: bytes) -> dict[str, dict]:
        return _parse(raw)

    @staticmethod
    def _copy(entry: dict) -> dict:
        return _copy(entry)

    def get(self, sha) -> dict:
        with self._lock:
            e = self._items.get(_clean_sha(sha) or '')
            return _copy(e) if e else {'note': '', 'tags': [], 'favourite': False, 'updated_at': 0.0}

    def favourites(self) -> set:
        with self._lock:
            return {k for k, v in self._items.items() if v['favourite']}

    def all_tags(self) -> list:
        with self._lock:
            seen: dict[str, str] = {}
            for e in self._items.values():
                for t in e['tags']:
                    seen.setdefault(t.casefold(), t)
            return sorted(seen.values(), key=lambda s: (s.casefold(), s))

    def set(self, sha, note=None, tags=None, favourite=None) -> dict:
        with self._lock:
            if self._read_only():
                raise ValueError('Notes are read-only this time: %s' % self._detail)
            key = _clean_sha(sha)
            if key is None:
                raise ValueError('This file has no checksum yet, so a note cannot be attached to it.')
            if note is not None:
                if not isinstance(note, str):
                    raise ValueError('A note must be text.')
                note = note.strip()
                if len(note) > MAX_NOTE:
                    raise ValueError('A note can be at most %d characters long.' % MAX_NOTE)
            if tags is not None:
                tags = normalize_tags(tags)
            if favourite is not None and not isinstance(favourite, bool):
                raise ValueError('The favourite flag must be yes or no.')
            old = self._items.get(key)
            entry = _copy(old) if old else {'note': '', 'tags': [], 'favourite': False, 'updated_at': 0.0}
            changed = False
            for field, value in (('note', note), ('tags', tags), ('favourite', favourite)):
                if value is not None and entry[field] != value:
                    entry[field] = value
                    changed = True
            if not changed:
                return _copy(entry)
            entry['updated_at'] = time.time()
            items = dict(self._items)
            if _empty(entry):
                items.pop(key, None)
            else:
                items[key] = entry
            self._save(items)
            self._items = items
            return _copy(entry)

    def set_many(self, shas, favourite=None, add_tags=(), remove_tags=()) -> dict:
        """Set or clear the favourite flag, add tags and remove tags for many SHA-256s in one save. Unlike set(), the
        tags are added to and taken from what each entry has; they match without case, an entry keeps the spelling it
        has and a tag another entry already uses is added in that spelling. An entry that would get more than MAX_TAGS
        tags is left as it is altogether and listed in 'over_limit'; the others are saved. Raises ValueError, with
        nothing written, when the store is read-only, a SHA-256, a tag or the flag is invalid or the file cannot be
        saved. No write when nothing changes. Returns {'changed': [sha], 'over_limit': [sha]}."""
        with self._lock:
            if self._read_only():
                raise ValueError(self.READ_ONLY % self._detail)
            keys = []
            for sha in shas:
                key = _clean_sha(sha)
                if key is None:
                    raise ValueError('This file has no checksum yet, so a note cannot be attached to it.')
                keys.append(key)
            if favourite is not None and not isinstance(favourite, bool):
                raise ValueError('The favourite flag must be yes or no.')
            add = normalize_tags(add_tags)
            drop = {t.casefold() for t in normalize_tags(remove_tags)}
            used = {t.casefold(): t for t in self.all_tags()}
            add = [used.get(t.casefold(), t) for t in add]
            items = dict(self._items)
            changed, over = [], []
            now = time.time()
            for key in dict.fromkeys(keys):
                old = self._items.get(key)
                entry = _copy(old) if old else {'note': '', 'tags': [], 'favourite': False, 'updated_at': 0.0}
                tags = [t for t in entry['tags'] if t.casefold() not in drop]
                have = {t.casefold() for t in tags}
                new = [t for t in add if t.casefold() not in have]
                if new and len(have) + len(new) > MAX_TAGS:
                    over.append(key)
                    continue
                if new or len(tags) != len(entry['tags']):
                    tags = sorted(tags + new, key=lambda s: (s.casefold(), s))
                else:
                    tags = entry['tags']
                fav = entry['favourite'] if favourite is None else favourite
                if tags == entry['tags'] and fav == entry['favourite']:
                    continue
                entry.update(tags=tags, favourite=fav, updated_at=now)
                if _empty(entry):
                    items.pop(key, None)
                else:
                    items[key] = entry
                changed.append(key)
            if changed:
                self._save(items)
                self._items = items
            return {'changed': changed, 'over_limit': over}
