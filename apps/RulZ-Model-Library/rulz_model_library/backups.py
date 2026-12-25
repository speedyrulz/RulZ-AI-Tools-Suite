"""0.16.0: verified backup of chosen models to a folder on another drive. See docs/contract.md, "0.16.0".

What this module promises:
- An original is only ever read.
- Nothing on the backup drive is overwritten or deleted, except the partial copies fsops.op_copy made itself during a
  copy that failed, and an empty folder made for that copy.
- "Backed up" (state 'ok') means: copied, read back, flushed, and seen again under its final name on the right drive.
- A drive that is not connected never turns a result into 'missing' or 'changed'.
- No backup file ever becomes a library row (headers.in_backup and the marker file keep every scan out).

On the drive: <parent>/RulZ-Model-Backup/ with the marker rulz-backup.json (which backup this is) and one folder per
content, <first 16 hex of the SHA-256>[-2..-9]/, holding the model, its side files and backup.rulz-manifest. Everything
read from the drive is untrusted. The records are in <data folder>/backups.json (BackupStore).

The functions take the Library and use its internals; service.py has the thin public methods."""
from __future__ import annotations

import errno
import hashlib
import json
import logging
import ntpath
import os
import re
import shutil
import stat
import threading
import time
from pathlib import Path

from . import __version__, batch, config, fsops, headers, inbox, wsl, wslhost
from .fileops import OpFailed

log = logging.getLogger(__name__)

OP = 'backup-batch'  # one run of many files; each file is its own action with op and kind 'backup'
CHECK = 'backup-check'
COPY_BACK = 'copy-back'  # kind 'copy_back'
BATCH_OPS = (OP, CHECK)

STORE_NAME = 'backups.json'
VERSION = 1  # of backups.json, the marker and the manifests
MANIFEST = 'backup.rulz-manifest'
MANIFEST_MAX = 1024 * 1024
MARKER_MAX = 4096
MAX_FILES = 64  # side files of one manifest
STATES = ('ok', 'unconfirmed', 'unchecked', 'missing', 'changed', 'error')
USABLE = ('connected', 'read_only')
ID = re.compile(r'[0-9a-f]{32}\Z')
FOLDER = re.compile(r'[0-9a-f]{16}(?:-[2-9])?\Z')
FAT_MAX = (1 << 32) - 1  # the largest file FAT32 takes
FAT_NAMES = ('FAT', 'FAT12', 'FAT16', 'FAT32')
FAT_FROM = 315619200 * 10 ** 9  # 1980-01-02 UTC: a day after the first time FAT and exFAT can store, for any time zone
FAT_TO = 4354732800 * 10 ** 9  # 2107-12-31 UTC
DRIVE_REMOTE, DRIVE_CDROM = 4, 5
READ_TRIES = 3
SAVE_EVERY = 5.0  # seconds between two writes of the results of a check
READ_DELAY = 0.05

LOOK = {
    'off': 'No backup folder is chosen.',
    'connected': 'The backup drive is connected.',
    'not_connected': 'The backup drive is not connected. Earlier results stay as they are.',
    'other_drive': 'The folder at this place is not the backup folder chosen here. Nothing is read or written there. '
                   'Connect the right drive, or choose the folder again.',
    'copied_drive': 'This drive holds a copy of the backup folder: it has the same identity but is another drive. Give '
                    'it its own identity to use it.',
    'needs_marker': 'The file that identifies this backup folder (rulz-backup.json) is missing or damaged. Confirm '
                    'that this is your backup folder to use it again.',
    'read_only': 'The backup drive is connected, but the last write to it was refused. Checking and copying back work. '
                 'A new backup tries to write again.',
}
NOT_CONNECTED = 'Not connected: the backup drive is not there. Nothing was changed, and earlier results stay.'
FINISH = 'It matches its SHA-256, but the last steps of the backup did not finish. Back it up again: the copy is ' \
         'then read and recorded.'
MISMATCH = ('The copy does not match the SHA-256 stored for this file, so it was removed and nothing was recorded. The '
            'original may have changed or be damaged, or a disk or the memory made a mistake: run Re-check on the '
            'original. Do not hash it again: that would accept what is there now.')
UNSEEN = ('WSL cannot see this drive. Run wsl --shutdown with the drive plugged in and try again, or copy back to a '
          'Windows folder.')
ROW_REFUSAL = 'This file is in a backup folder: the app does not change backups.'


# ------------------------------------------------------------------ what is asked of the system (tests replace these)

def drive_type(path: str) -> int:
    """GetDriveTypeW of the drive of path (2 removable, 3 fixed, 4 network, 5 CD); 0 when unknown or not on Windows."""
    if not fsops.IS_WINDOWS:
        return 0
    try:
        import ctypes
        return int(ctypes.windll.kernel32.GetDriveTypeW(os.path.splitdrive(os.path.abspath(path))[0] + '\\'))
    except (AttributeError, OSError, ValueError):
        return 0


def is_there(path: str) -> bool:
    """The folder can be reached now."""
    return os.path.isdir(path)


def volume_of(path: str) -> int:
    """The number of the volume that holds path (st_dev: on Windows its serial number, of which Python before 3.12 gives
    only the low 32 bits, so only those count). OSError when it is not there."""
    dev = int(os.stat(path).st_dev)
    return dev & 0xFFFFFFFF if fsops.IS_WINDOWS else dev


def fs_name(path: str) -> str:
    """The file system of the volume that holds path in capitals ('NTFS', 'EXFAT', 'FAT32'; '' when unknown)."""
    try:
        return (fsops.volume_info(path)[0] or '').upper()
    except OSError:
        return ''


def same_drive(lib, row: dict, src: str, folder: str) -> bool:
    """The file is on the drive of the backup folder: the same volume, the same drive letter, or a file of WSL's own
    disk when that disk's file is on that drive. (Two partitions of one physical disk are not recognised.)"""
    if volume_of(src) == volume_of(folder):
        return True
    mine = ntpath.splitdrive(ntpath.normcase(folder))[0]
    how, path = batch.physical(row['side'], row.get('real_path') or row['path'], batch._distros(lib))
    if how == 'win':
        return bool(mine) and ntpath.splitdrive(path)[0] == mine
    host = lib._wsl_host()
    return bool(mine and host) and ntpath.splitdrive(ntpath.normcase(str(host.get('vhdx') or '')))[0] == mine


# ------------------------------------------------------------------ keeping the app out of backup folders

def folder_refusal(lib, side: str, path: str, what: str = 'That folder') -> str:
    """Why a folder cannot be a source, the inbox, a workflow folder or the target of a move: it is a backup folder or
    in one, as written or where it really leads ('' = it is not). Looks at the disk."""
    if headers.in_backup(path):
        return '%s is in a backup folder (%s): the app keeps out of those.' % (what, headers.BACKUP_DIR)
    forms = [f for f in ((lib._mnt_to_win(path) if side == 'wsl' else ''), lib._local_path(side, path)) if f]
    for form in forms:
        try:
            real = os.path.realpath(form)
        except (OSError, ValueError):
            continue
        if headers.under_backup(real):
            return '%s leads into a backup folder (%s): the app keeps out of those.' % (what, real)
    return ''


def row_refusal(row: dict) -> str:
    """Why no action may touch a row an older version listed inside a backup folder ('' = it is not in one)."""
    return ROW_REFUSAL if headers.in_backup(row.get('path')) or headers.in_backup(row.get('real_path')) else ''


# ------------------------------------------------------------------ checking what is read

def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_time(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x < 1e12


def _good_name(name) -> bool:
    """A plain file name both systems take that is not one of this module's own or a partial copy."""
    try:
        fsops.check_segment(name)
        name.encode('utf-8')
    except (fsops.OpError, UnicodeEncodeError):
        return False
    return name.lower() not in (MANIFEST, headers.BACKUP_MARKER) and not fsops.PARTIAL.search(name)


def _good_sha(sha) -> bool:
    return isinstance(sha, str) and bool(fsops.HEX64.match(sha))


def _good_content(sha, d: dict) -> bool:
    """name, size, files, kind and origin of a stored item or a manifest: a model file name, side file names that are
    neither model names nor given twice, and the right types."""
    name, files, origin = d.get('name'), d.get('files'), d.get('origin')
    if not (_good_sha(sha) and _good_name(name) and fsops.model_ext(name) and _is_int(d.get('size'))
            and d['size'] >= 0 and isinstance(files, list) and len(files) <= MAX_FILES
            and isinstance(d.get('kind'), str) and len(d['kind']) <= 40):
        return False
    if not (isinstance(origin, dict) and set(origin) == {'side', 'path'} and origin['side'] in ('win', 'wsl')
            and isinstance(origin['path'], str)):
        return False
    seen = {name.lower()}
    for f in files:
        if not (isinstance(f, dict) and set(f) == {'name', 'size', 'sha256'} and _good_name(f['name'])
                and not fsops.model_ext(f['name']) and f['name'].lower() not in seen and _is_int(f['size'])
                and f['size'] >= 0 and _good_sha(f['sha256'])):
            return False
        seen.add(f['name'].lower())
    return True


def _clean_text(s: str) -> str:
    """Text shown to the user: control characters and lone surrogates as '?'."""
    return re.sub('[\x00-\x1f\x7f\ud800-\udfff]', '?', s)


# ------------------------------------------------------------------ backups.json

ITEM_KEYS = {'folder', 'name', 'size', 'files', 'kind', 'origin', 'copied_at', 'checked_at', 'state', 'uncached',
             'finished', 'error'}  # finished: the last steps (manifest, flush, seen again) were done


def _copy_item(it: dict) -> dict:
    return dict(it, files=[dict(f) for f in it['files']], origin=dict(it['origin']))


def _parse_store(raw: bytes) -> dict:
    """The places of a backups.json. ValueError (a short reason) for anything that is not exactly our shape."""
    try:
        data = json.loads(raw.decode('utf-8-sig'))
    except (ValueError, RecursionError):
        raise ValueError('it is not valid JSON')
    if not isinstance(data, dict) or not isinstance(data.get('places'), dict):
        raise ValueError('it does not have the expected shape')
    if not _is_int(data.get('version')):
        raise ValueError('it has no version number')
    if data['version'] > VERSION:
        raise ValueError('it was written by a newer version of the app')
    places: dict = {}
    for bid, p in data['places'].items():
        if not (ID.match(bid) and isinstance(p, dict) and set(p) == {'volume', 'items', 'partials'}
                and (p['volume'] is None or _is_int(p['volume'])) and isinstance(p['items'], dict)
                and isinstance(p['partials'], list) and all(_good_partial(x) for x in p['partials'])):
            raise ValueError('it has an entry that is not a backup folder')
        for sha, it in p['items'].items():
            if not (isinstance(it, dict) and set(it) == ITEM_KEYS and _good_content(sha, it)
                    and isinstance(it['folder'], str) and FOLDER.match(it['folder']) and it['folder'][:16] == sha[:16]
                    and _is_time(it['copied_at']) and _is_time(it['checked_at']) and it['state'] in STATES
                    and isinstance(it['uncached'], bool) and isinstance(it['finished'], bool)
                    and isinstance(it['error'], str)):
                raise ValueError('it has an entry with missing, unknown or wrong values')
        places[bid] = {'volume': p['volume'], 'items': {s: _copy_item(i) for s, i in p['items'].items()},
                       'partials': list(p['partials'])}
    return places


def _good_partial(rel) -> bool:
    """'<content folder>/<file>.rulz-partial-<id>', the only form recorded."""
    if not isinstance(rel, str) or rel.count('/') != 1:
        return False
    folder, name = rel.split('/')
    try:
        fsops.check_segment(name)
    except fsops.OpError:
        return False
    return bool(FOLDER.match(folder) and fsops.PARTIAL.search(name))


class BackupStore:
    """backups.json, after notes.NotesStore: read once at start, every write atomic with the previous content kept as
    backups.json.bak first. A file that cannot be read, is damaged or was written by a newer version is never written
    over: then changes live in memory for this run only (saved() is False), and restore_backup() or rebuild() put a good
    file in its place, keeping the damaged one as backups.json.broken-<time>. All methods are thread-safe. `revision`
    grows with every change."""

    def __init__(self, folder) -> None:
        self._path = Path(folder) / STORE_NAME
        self._bak = self._path.with_name(STORE_NAME + '.bak')
        self._lock = threading.RLock()
        self._places: dict = {}
        self._raw: bytes | None = None
        self._state, self._detail = 'missing', ''
        self.revision = 0
        self._load()

    def _load(self) -> None:
        for attempt in range(READ_TRIES):
            try:
                raw = self._path.read_bytes()
                break
            except FileNotFoundError:
                if not os.path.lexists(self._path):
                    return
                self._detail = 'The backup list is a link that leads nowhere.'
            except OSError as e:
                self._detail = 'The backup list cannot be read right now (%s).' % e
            if attempt + 1 < READ_TRIES:
                time.sleep(READ_DELAY)
        else:
            self._state = 'unreadable'
            log.warning('%s: %s', STORE_NAME, self._detail)
            return
        try:
            self._places = _parse_store(raw)
        except ValueError as e:
            self._state, self._detail = 'damaged', 'The backup list is damaged (%s). It was not changed.' % e
            log.warning('%s is damaged: %s', STORE_NAME, e)
            return
        self._raw, self._state, self._detail = raw, 'ok', ''

    def _backup(self) -> dict | None:
        try:
            return _parse_store(self._bak.read_bytes())
        except (OSError, ValueError):
            return None

    @property
    def read_only(self) -> bool:
        return self._state in ('unreadable', 'damaged')

    def status(self) -> dict:
        """{'state': ok|missing|unreadable|damaged, 'detail', 'read_only', 'backup_ok'}."""
        with self._lock:
            return {'state': self._state, 'detail': self._detail, 'read_only': self.read_only,
                    'backup_ok': self._state == 'damaged' and self._backup() is not None}

    # ---- reading

    def knows(self, bid: str) -> bool:
        with self._lock:
            return bid in self._places

    def items(self, bid: str) -> dict:
        with self._lock:
            return {s: _copy_item(i) for s, i in (self._places.get(bid) or {'items': {}})['items'].items()}

    def volume(self, bid: str):
        with self._lock:
            return (self._places.get(bid) or {}).get('volume')

    def partials(self, bid: str) -> list:
        with self._lock:
            return list((self._places.get(bid) or {}).get('partials') or [])

    # ---- changing (ValueError with a sentence when the file cannot be written: nothing changes then)

    def set_place(self, bid: str, volume, items: dict | None = None) -> None:
        """The volume of a backup folder and, with items, its records (partials stay)."""
        def change(place: dict) -> None:
            place['volume'] = volume
            if items is not None:
                place['items'] = {s: _copy_item(i) for s, i in items.items()}
        self._change(bid, change)

    def put(self, bid: str, sha: str, item: dict, done=()) -> None:
        """Store one record and take the partials `done` off the list."""
        def change(place: dict) -> None:
            place['items'][sha] = _copy_item(item)
            place['partials'] = [p for p in place['partials'] if p not in done]
        self._change(bid, change)

    def put_many(self, bid: str, items: dict) -> None:
        """Store several records in one write."""
        self._change(bid, lambda place: place['items'].update({s: _copy_item(i) for s, i in items.items()}))

    def put_new(self, bid: str, items: dict) -> None:
        """Store the records of contents the list does not have; the ones it has stay, whenever they were made."""
        self._change(bid, lambda place: place.update(items=dict({s: _copy_item(i) for s, i in items.items()},
                                                                **place['items'])))

    def add_partials(self, bid: str, rels) -> None:
        self._change(bid, lambda place: place.update(partials=place['partials'] + [r for r in rels
                                                                                    if r not in place['partials']]))

    def drop_partials(self, bid: str, rels) -> None:
        if set(rels) & set(self.partials(bid)):
            self._change(bid, lambda place: place.update(partials=[p for p in place['partials'] if p not in rels]))

    def _change(self, bid: str, change) -> None:
        with self._lock:
            old = self._places.get(bid) or {'volume': None, 'items': {}, 'partials': []}
            place = {'volume': old['volume'], 'items': dict(old['items']), 'partials': list(old['partials'])}
            change(place)
            places = dict(self._places)
            places[bid] = place
            if not self.read_only:
                self._save(places)
            self._places = places
            self.revision += 1

    def _save(self, places: dict) -> None:
        raw = (json.dumps({'version': VERSION, 'places': places}, indent=1, sort_keys=True) + '\n').encode('utf-8')
        try:
            if self._raw is not None:  # the previous content first: without it nothing is written
                config._write_atomic(self._bak, self._raw)
            config._write_atomic(self._path, raw)
        except OSError as e:
            log.exception('could not save %s', STORE_NAME)
            raise ValueError('The backup list could not be saved (%s).' % (e.strerror or e))
        self._raw, self._state, self._detail = raw, 'ok', ''

    # ---- the ways out of a damaged file

    def _replace(self, places: dict) -> None:
        kept = config._free_name(self._path, '.broken-%s' % time.strftime('%Y%m%d-%H%M%S'))
        try:
            shutil.copyfile(self._path, kept)
        except FileNotFoundError:
            pass
        except OSError as e:
            raise ValueError('The damaged backup list could not be kept aside (%s). Nothing was changed.'
                             % (e.strerror or e))
        self._raw = None  # the .bak is not replaced by what is written now
        self._save(places)
        self._places = places
        self.revision += 1

    def _need_damaged(self) -> None:
        if self._state != 'damaged':
            raise ValueError('The backup list is not damaged, so there is nothing to restore.')

    def restore_backup(self) -> None:
        """The previous version (backups.json.bak) takes the place of a damaged file. ValueError otherwise."""
        with self._lock:
            self._need_damaged()
            places = self._backup()
            if places is None:
                raise ValueError('There is no clean earlier version of the backup list to restore.')
            self._replace(places)

    def rebuild(self, bid: str, volume, items: dict) -> None:
        """A new list with this one backup folder takes the place of a damaged file."""
        with self._lock:
            self._need_damaged()
            self._replace({bid: {'volume': volume, 'items': {s: _copy_item(i) for s, i in items.items()},
                                 'partials': []}})


# ------------------------------------------------------------------ the marker and the manifests on the drive

def _read_small(path: str, limit: int) -> bytes:
    """A small plain file. FileNotFoundError when it is not there, another OSError when it cannot be read now,
    ValueError when it is a link, not a regular file or too long."""
    lst = os.lstat(path)
    if not stat.S_ISREG(lst.st_mode) or fsops._is_reparse(lst) or lst.st_size > limit:
        raise ValueError('not a small plain file')
    with open(path, 'rb') as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError('not a small plain file')
    return raw


def _load_json(raw: bytes) -> dict:
    try:
        data = json.loads(raw.decode('utf-8'))
    except (ValueError, RecursionError):
        raise ValueError('not JSON')
    if not isinstance(data, dict):
        raise ValueError('not an object')
    return data


def read_marker(folder: str) -> tuple:
    """('ok', id), ('missing', ''), ('damaged', '') or ('newer', ''). OSError when it cannot be read now."""
    try:
        data = _load_json(_read_small(os.path.join(folder, headers.BACKUP_MARKER), MARKER_MAX))
    except FileNotFoundError:
        return 'missing', ''
    except ValueError:
        return 'damaged', ''
    if _is_int(data.get('version')) and data['version'] > VERSION:
        return 'newer', ''
    bid = data.get('id')
    if data.get('version') != VERSION or not isinstance(bid, str) or not ID.match(bid):
        return 'damaged', ''
    return 'ok', bid


def _write_new(path: str, data: dict) -> None:
    """A new small file, whole or not there at all: written and flushed under a name of its own, then renamed.
    FileExistsError when something has that name: it is never replaced."""
    if os.path.lexists(path):
        raise FileExistsError(errno.EEXIST, 'it exists already', path)
    tmp = '%s.%s.new' % (path, os.urandom(6).hex())
    with open(tmp, 'xb') as f:
        try:
            f.write((json.dumps(data, indent=1, sort_keys=True) + '\n').encode('utf-8'))
            f.flush()
            os.fsync(f.fileno())
            f.close()  # Windows renames only a closed file
            fsops.rename_noreplace(tmp, path)
        except BaseException:
            f.close()
            try:
                os.remove(tmp)  # the file this call made
            except OSError:
                pass
            raise


def _sync_dir(folder: str) -> None:
    """Flush the names in a folder (Linux; Windows does it with the files)."""
    if fsops.IS_WINDOWS:
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _set_aside(path: str) -> None:
    """Keep a damaged file of ours as <name>.broken-<time>."""
    if os.path.lexists(path):
        kept = config._free_name(Path(path), '.broken-%s' % time.strftime('%Y%m%d-%H%M%S'))
        fsops.rename_noreplace(path, str(kept))


def write_marker(folder: str, bid: str) -> None:
    """Write the marker. One that is there is kept as rulz-backup.json.broken-<time>, never replaced."""
    path = os.path.join(folder, headers.BACKUP_MARKER)
    _set_aside(path)
    _write_new(path, {'version': VERSION, 'id': bid})
    _sync_dir(folder)


def read_manifest(folder: str) -> dict | None:
    """The manifest of a content folder, or None when there is none that can be trusted (missing, damaged, of a newer
    version, for another content than the folder's name says, or naming anything but plain files next to it)."""
    try:
        data = _load_json(_read_small(os.path.join(folder, MANIFEST), MANIFEST_MAX))
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return None
    sha = data.get('sha256')
    if data.get('version') != VERSION or not _good_content(sha, data) \
            or os.path.basename(folder)[:16] != sha[:16] or not _is_int(data.get('mtime_ns')) \
            or not _is_time(data.get('copied_at')):
        return None
    out = {k: data[k] for k in ('sha256', 'name', 'size', 'files', 'kind', 'origin', 'mtime_ns', 'copied_at')}
    out['kind'] = _clean_text(out['kind'])
    out['origin'] = {'side': data['origin']['side'], 'path': _clean_text(data['origin']['path'])[:4096]}
    return out


def _is_newer(path: str) -> bool:
    """The file says it was written by a newer version of the app."""
    try:
        version = _load_json(_read_small(path, MANIFEST_MAX)).get('version')
    except (FileNotFoundError, ValueError):
        return False
    return _is_int(version) and version > VERSION


def content_folders(path: str) -> list:
    """The names of the content folders in the backup folder (plain folders named like one). OSError when unreadable."""
    with os.scandir(path) as it:
        return sorted(e.name for e in it if FOLDER.match(e.name) and fsops._plain_dir(e.path))


def read_manifests(path: str) -> dict:
    """{sha256: item, state 'unchecked'} from the manifests on the drive. When two folders say they hold one content,
    the newest that has a file of the right size counts. OSError when the drive cannot be read. After it the caller
    looks whether the right drive is still there: one that goes away meanwhile gives fewer records."""
    found: dict = {}
    for name in content_folders(path):
        folder = os.path.join(path, name)
        try:
            m = read_manifest(folder)
        except OSError as e:
            log.warning('the backup manifest in %s cannot be read: %s', folder, e)
            continue
        if m is None:
            continue
        there = _plain_size(os.path.join(folder, m['name'])) == m['size']
        rank = (there, m['copied_at'], name)
        if m['sha256'] not in found or found[m['sha256']][0] < rank:
            found[m['sha256']] = (rank, {
                'folder': name, 'name': m['name'], 'size': m['size'], 'files': m['files'], 'kind': m['kind'],
                'origin': m['origin'], 'copied_at': float(m['copied_at']), 'checked_at': 0.0, 'state': 'unchecked',
                'uncached': False, 'finished': True, 'error': ''})
    return {sha: it for sha, (_rank, it) in found.items()}


def _plain_size(path: str) -> int:
    """The size of a plain regular file; -1 for anything else (missing, a link, a folder)."""
    try:
        lst = os.lstat(path)
    except OSError:
        return -1
    return lst.st_size if stat.S_ISREG(lst.st_mode) and not fsops._is_reparse(lst) else -1


def _only_markers(path: str) -> bool:
    """Nothing in the folder but this app's marker files (an interrupted set-up)."""
    with os.scandir(path) as it:
        return all(e.name.lower().startswith(headers.BACKUP_MARKER) for e in it)


# ------------------------------------------------------------------ is the right drive there?

def current_place(lib) -> dict:
    s = lib._settings
    return {'path': s.backup_path, 'id': s.backup_id}


def connection(lib, place: dict | None = None) -> str:
    """The state of the backup folder now (the keys of LOOK). Reads the marker each time. Blocks for a drive that has
    to wake up."""
    now = current_place(lib)
    state = _connection(lib, place or now)
    if place is None or place == now:
        lib._backup_known = state
    return state


def _connection(lib, place: dict) -> str:
    path, bid = place['path'], place['id']
    if not path:
        return 'off'
    if not is_there(path):
        return 'not_connected'
    if not fsops._plain_dir(path):
        return 'other_drive' if is_there(path) else 'not_connected'
    try:
        how, got = read_marker(path)
        if how in ('missing', 'damaged'):
            mine = bool(read_manifests(path)) or (how == 'damaged' and _only_markers(path))
            return 'needs_marker' if mine else 'other_drive'
        if how == 'newer' or got != bid:
            return 'other_drive'
        known = lib._backups.volume(bid)
        if known is not None and volume_of(path) != known:
            return 'copied_drive'
    except OSError:
        return 'not_connected'
    return 'read_only' if lib._backup_read_only == path else 'connected'


def need_usable(lib, place: dict) -> None:
    """OpFailed('not_connected') unless the right backup folder is there now."""
    state = connection(lib, place)
    if state not in USABLE:
        raise OpFailed('not_connected', NOT_CONNECTED if state == 'not_connected' else LOOK[state])


def look(lib) -> dict:
    """What the page shows about the backup folder: {'state', 'message', 'path', 'free', 'total', 'leftovers':
    [{'path', 'size'}], 'store'}. leftovers: unfinished copies on the drive, only listed, never deleted by the app.
    Changes nothing. Blocks: off the UI loop."""
    place = current_place(lib)
    state = connection(lib)
    out = {'state': state, 'message': LOOK[state], 'path': place['path'], 'free': None, 'total': None,
           'leftovers': [], 'store': lib._backups.status()}
    if state in ('off', 'not_connected'):
        return out
    try:
        usage = shutil.disk_usage(place['path'])
        out.update(free=int(usage.free), total=int(usage.total))
        if state in USABLE:
            out['leftovers'] = leftovers(lib, place)
    except OSError:
        out.update(state='not_connected', message=LOOK['not_connected'], leftovers=[])
        lib._backup_known = 'not_connected'
    return out


def leftovers(lib, place: dict) -> list:
    """The partial copies on the drive: the recorded ones that are there and any file named like one in a content
    folder. OSError when the drive cannot be read."""
    path = place['path']
    found = {}
    for name in content_folders(path):
        with os.scandir(os.path.join(path, name)) as it:
            for e in it:
                if fsops.PARTIAL.search(e.name):
                    found['%s/%s' % (name, e.name)] = e.path
    for rel in lib._backups.partials(place['id']):
        full = os.path.join(path, *rel.split('/'))
        if os.path.lexists(full):
            found[rel] = full
    return [{'path': full, 'size': max(0, _plain_size(full))} for _rel, full in sorted(found.items())]


def _forget_gone_partials(lib, place: dict) -> list:
    """Take the recorded partials that are gone off the list; only to be called when the right drive is there. The ones
    still on it."""
    here = lib._backups.partials(place['id'])
    left = [r for r in here if os.path.lexists(os.path.join(place['path'], *r.split('/')))]
    if connection(lib, place) not in USABLE:
        return here
    try:
        lib._backups.drop_partials(place['id'], [r for r in here if r not in left])
    except ValueError:
        pass  # they stay listed until the next time
    return left


def items(lib) -> dict:
    """{sha256: record} of the current backup folder. When backups.json cannot be used or does not know this folder, the
    manifests on the connected drive give 'unchecked' records (kept in backups.json when it can be written)."""
    place = current_place(lib)
    if not place['path']:
        return {}
    if not lib._backups.knows(place['id']) and connection(lib) in USABLE:
        _learn(lib, place)
    return lib._backups.items(place['id'])


def _learn(lib, place: dict) -> None:
    """Take the backups on the drive that the list does not have into it, as 'unchecked': all of a folder that is new
    to it, and later the ones another PC made or that could not be read the first time. Known records stay."""
    try:
        known = lib._backups.items(place['id'])
        new = {s: i for s, i in read_manifests(place['path']).items() if s not in known}
        if lib._backups.knows(place['id']):
            if new and connection(lib, place) in USABLE:
                lib._backups.put_new(place['id'], new)
            return
        volume = volume_of(place['path'])
        if connection(lib, place) in USABLE:
            lib._backups.set_place(place['id'], volume, new)
    except (OSError, ValueError) as e:
        log.warning('the backup folder could not be read into the backup list: %s', e)


# ------------------------------------------------------------------ choosing the folder

def _check_change(lib) -> None:
    """(settings changes) Not while the app closes or an action runs."""
    if lib._closed:
        raise ValueError('The app is closing.')
    if lib._act['running']:
        raise ValueError('A file action is running: wait for it to finish.')


def _save_place(lib, path: str, bid: str) -> None:
    import dataclasses
    with lib._lock:
        _check_change(lib)
        new = dataclasses.replace(lib._settings, backup_path=path, backup_id=bid)
        lib._write_settings(new)
        lib._settings = new
        lib._backup_read_only = ''
        lib._backup_known = ''


def _check_place(lib, parent: str) -> str:
    """The path of the backup folder for the folder the user chose, or ValueError with the refusal."""
    if parent.startswith(('\\\\', '//')) or drive_type(parent) == DRIVE_REMOTE:
        raise ValueError('A network folder cannot be the backup folder: choose a folder on a drive of this PC.')
    if drive_type(parent) == DRIVE_CDROM:
        raise ValueError('A CD or DVD drive cannot hold the backup folder.')
    if not os.path.isdir(parent):
        raise ValueError('That folder does not exist: %s' % parent)
    is_it = headers.in_backup(os.path.basename(parent))
    if headers.in_backup(os.path.dirname(parent) if is_it else parent):
        raise ValueError('That folder is inside a backup folder: choose the folder that holds it.')
    path = parent if is_it else os.path.join(parent, headers.BACKUP_DIR)
    if fsops.outside_test_root(path):
        raise ValueError('Test run: the backup folder %s is outside the test folders.' % path)
    p = path
    while True:
        if os.path.lexists(p) and not fsops._plain_dir(p):
            raise ValueError('%s is a link or junction, or not a folder: give the real folder.' % p)
        up = os.path.dirname(p)
        if up == p:
            break
        p = up
    if any(s.lower() == fsops.HOLDING_NAME for s in re.split(r'[\\/]', path)):
        raise ValueError('The backup folder cannot be in a holding folder.')
    try:
        mine = inbox._forms(path)
    except inbox.Unresolvable as e:
        raise ValueError('%s It cannot hold the backup folder.' % e)

    def overlap(side: str, other: str) -> bool:
        return bool(inbox._overlap_any(mine, inbox._other_forms(lib, side, other)))

    s = lib._settings
    for r in s.roots:
        if overlap(r.side, r.path):
            raise ValueError('The backup folder cannot be in or around the source %s, which is scanned.' % r.label)
    for f in s.workflow_folders:
        if overlap(f.side, f.path):
            raise ValueError('The backup folder cannot be in or around the workflow folder %s.' % f.label)
    if s.inbox_path and overlap('win', s.inbox_path):
        raise ValueError('The backup folder cannot be in or around the Downloads inbox.')
    if overlap('win', str(lib._dir)):
        raise ValueError("The backup folder cannot be in or around the app's own data folder.")
    holdings = [lib._holding_override('win')] + list(lib._known_holdings().get('win') or [])
    if any(h and overlap('win', h) for h in holdings):
        raise ValueError('The backup folder cannot be in or around a holding folder.')
    return path


def set_folder(lib, parent: str) -> dict:
    """See Library.set_backup_folder."""
    lib._refuse_if_inert()
    parent = (parent or '').strip()
    if not parent:
        raise ValueError('Choose a folder.')
    if not parent.startswith(('\\\\', '//')):
        parent = lib._full_win_path(parent)
    with lib._backup_cfg_lock:
        _check_change(lib)
        path = _check_place(lib, parent)
        try:
            bid = _prepare_folder(lib, path)
        except (OSError, fsops.OpError) as e:
            raise ValueError('The backup folder %s could not be made or read (%s).'
                             % (path, getattr(e, 'strerror', '') or e))
        _save_place(lib, path, bid)
        if connection(lib) in USABLE:
            _learn(lib, current_place(lib))
        return look(lib)


def _prepare_folder(lib, path: str) -> str:
    """Make the folder and its marker, or take the one that is there. The id to store: the marker's, or, when the marker
    is missing or damaged and the folder is a backup, the one known for this path or a new one (nothing is written
    then: use_folder does, after the user confirmed)."""
    made = False
    if not os.path.lexists(path):
        os.mkdir(path)
        made = True
    how, bid = read_marker(path)
    if how == 'ok':
        return bid
    if how == 'newer':
        raise ValueError('That backup folder was made by a newer version of RulZ Model Library: update the app first.')
    now = current_place(lib)
    fresh = os.urandom(16).hex()
    keep = now['id'] if now['path'] and inbox._norm(now['path']) == inbox._norm(path) else fresh
    if read_manifests(path) or (how == 'damaged' and _only_markers(path)):
        return keep
    if not _only_markers(path):
        raise ValueError('There is a folder %s already that is not a backup of this app. It was left alone: choose '
                         'another place.' % path)
    try:
        write_marker(path, fresh)  # an empty folder holds none of the backups known under the old id
    except (OSError, fsops.OpError):
        if made:
            try:
                os.rmdir(path)  # only when empty
            except OSError:
                pass
        raise
    return fresh


def use_folder(lib, new: bool = False) -> dict:
    """See Library.use_backup_folder."""
    lib._refuse_if_inert()
    with lib._backup_cfg_lock:
        _check_change(lib)
        place = current_place(lib)
        state = connection(lib)
        if state == 'copied_drive' and not new:
            raise ValueError('This drive holds a copy of the backup folder. Give it its own identity to use it.')
        if state != ('copied_drive' if new else 'needs_marker'):
            raise ValueError('Nothing to do: %s' % LOOK[state])
        try:
            known = lib._backups.volume(place['id'])
            # the records go with the volume they were made on: another one is read as a new backup folder
            mine = not new and (known is None or known == volume_of(place['path'])) \
                and bool(read_manifests(place['path']))
        except OSError:
            raise ValueError(NOT_CONNECTED)
        bid = place['id'] if mine else os.urandom(16).hex()
        try:
            write_marker(place['path'], bid)
        except (OSError, fsops.OpError) as e:
            raise ValueError('The backup folder could not be written to (%s).' % (getattr(e, 'strerror', '') or e))
        _save_place(lib, place['path'], bid)
        place = current_place(lib)
        try:
            if lib._backups.knows(bid):
                lib._backups.set_place(bid, volume_of(place['path']))
            else:
                _learn(lib, place)
        except OSError:
            pass  # gone again: look() says so
        return look(lib)


def turn_off(lib) -> None:
    """See Library.turn_off_backup."""
    lib._refuse_if_inert()
    with lib._backup_cfg_lock:
        _save_place(lib, '', '')


def rebuild_store(lib) -> None:
    """See Library.rebuild_backup_store."""
    lib._refuse_if_inert()
    with lib._backup_cfg_lock:
        _check_change(lib)
        lib._backups._need_damaged()
        place = current_place(lib)
        if connection(lib) not in USABLE:
            raise ValueError('Connect the backup drive first: the list is made from what is on it.')
        try:
            found, volume = read_manifests(place['path']), volume_of(place['path'])
            if connection(lib) not in USABLE:
                raise ValueError(NOT_CONNECTED)
            lib._backups.rebuild(place['id'], volume, found)
        except OSError as e:
            raise ValueError('The backup folder could not be read (%s). Nothing was changed.' % (e.strerror or e))


def restore_store(lib) -> None:
    """See Library.restore_backup_store."""
    lib._refuse_if_inert()
    with lib._backup_cfg_lock:
        _check_change(lib)
        lib._backups.restore_backup()


# ------------------------------------------------------------------ the list

STATUS = {'ok': 'backed_up'}  # the other states are shown as they are; no record: 'none'


def _by_sha(records: list) -> dict:
    """{sha256: records} of the files with a finished hash that are not in the Downloads inbox."""
    out: dict = {}
    for r in records:
        if r['sha256'] and r['hash_state'] == 'done' and r['root_id'] != inbox.ROOT_ID:
            out.setdefault(r['sha256'], []).append(r)
    return out


def _reason(recs: list, favourite: bool) -> str:
    if any(r.get('run') for r in recs):
        return 'trained'
    if favourite:
        return 'favourite'
    if any(r.get('hf') for r in recs):
        return 'other'
    civ = next((r['civitai'] for r in recs if r.get('civitai')), None)
    if civ is None:
        return 'not_looked_up'
    return 'not_on_civitai' if civ.get('not_found') else 'other'


def _first(recs: list) -> list:
    """The copies of one content in the order they are considered: files before links, Windows before WSL."""
    return sorted(recs, key=lambda r: (bool(r['is_link']), r['side'] != 'win', len(r['path']), r['key']))


def list_all(lib) -> dict:
    """See Library.backup_list."""
    state = connection(lib)
    stored = items(lib)
    records = [r for r in lib._assemble()[0] if r['root_id'] != inbox.ROOT_ID]
    by_sha = _by_sha(records)
    fav = lib._notes.favourites()
    hf_roots = {r.id for r in lib._roots_all() if r.kind == 'hf_cache'}
    out = []

    def entry(sha: str, item: dict | None, **kw) -> dict:
        e = {'sha256': sha, 'key': '', 'name': '', 'path': '', 'side': '', 'size': 0, 'kind': '', 'copies': 0,
             'in_library': False, 'reason': 'other', 'favourite': sha in fav, 'default': False, 'why_not': '',
             'status': 'none', 'backup_name': '', 'folder': '', 'copied_at': 0.0, 'checked_at': 0.0,
             'origin': None, 'uncached': False, 'error': ''}
        if item is not None:
            e.update(status=STATUS.get(item['state'], item['state']), backup_name=item['name'], folder=item['folder'],
                     origin=dict(item['origin']), copied_at=item['copied_at'],
                     checked_at=item['checked_at'], uncached=item['uncached'], error=item['error'],
                     name=item['name'], path=item['origin']['path'],
                     side=item['origin']['side'], size=item['size'], kind=item['kind'])
        e.update(kw)
        return e

    for sha, recs in by_sha.items():
        r = _first(recs)[0]
        item = stored.get(sha)
        why = 'In a Hugging Face cache only: it can be downloaded again.' \
            if all(x['root_id'] in hf_roots for x in recs) else ''
        reason = _reason(recs, sha in fav)
        out.append(entry(sha, item, key=r['key'], name=r['name'], path=r['path'], side=r['side'], size=r['size'],
                         kind=r['kind'], copies=len(recs), in_library=True, reason=reason, why_not=why,
                         default=reason in ('trained', 'favourite') and not why
                         and (item is None or item['state'] != 'ok')))
    for r in records:
        if not (r['sha256'] and r['hash_state'] == 'done'):
            out.append(entry('', None, key=r['key'], name=r['name'], path=r['path'], side=r['side'], size=r['size'],
                             kind=r['kind'], copies=1, in_library=True, reason=_reason([r], False),
                             why_not='Hash it first: a backup is checked against the hash.'))
    for sha, item in stored.items():
        if sha not in by_sha:
            out.append(entry(sha, item))
    out.sort(key=lambda e: (e['name'].lower(), e['path'], e['sha256']))
    return {'state': state, 'connected': state in USABLE, 'message': LOOK[state], 'items': out,
            'store': lib._backups.status()}


# ------------------------------------------------------------------ planning

def _source(lib, row: dict) -> str:
    """The real file of a row as this process opens it: a drive letter where there is one, else the WSL share."""
    real = row.get('real_path') or row['path']
    if row['side'] == 'win':
        return real
    return (lib._mnt_to_win(real) if fsops.IS_WINDOWS else '') or lib._local_path('wsl', real)


def _healthy(lib, rec: dict, sha: str, folder: str) -> tuple:
    """(row, source path, its os.stat) of a copy that may be backed up; ValueError with why not."""
    row = lib._index.get(rec['key'])
    if row is None:
        raise ValueError('That file is not in the library any more.')
    if row['root_id'] == inbox.ROOT_ID:
        raise ValueError('In the Downloads inbox: sort it from the Inbox tab first.')
    why = lib._refusal(row)
    if why:
        raise ValueError(why)
    if not lib._hash_ok(row) or row['sha256'] != sha:
        raise ValueError('Its hash is not current: hash it again first.')
    flags = [f for f in batch.problem_flags(lib, row) if f != 'unsafe pickle']
    if flags:
        raise ValueError('It has a problem (%s): a damaged file is not backed up.' % ', '.join(flags))
    src = _source(lib, row)
    if not src or not fsops.model_ext(os.path.basename(src)):
        raise ValueError('This is a link to a file that does not have a model name: it cannot be backed up.')
    try:
        st = os.stat(src)
        same = same_drive(lib, row, src, folder)
    except OSError as e:
        raise ValueError('The file cannot be read now (%s).' % (e.strerror or e))
    if st.st_size != int(row['size']):
        raise ValueError('The file changed on disk since the last scan: rescan first.')
    if same:
        raise ValueError('It is on the same drive as the backup folder: that would not protect it.')
    return row, src, st


def _pick(lib, sha: str, recs: list, folder: str) -> tuple:
    why = ''
    for rec in _first(recs):
        try:
            return _healthy(lib, rec, sha, folder)
        except ValueError as e:
            why = why or str(e)
    raise ValueError(why or 'No file with these contents is in the library any more.')


def _taken(sha: str, avoid) -> frozenset:
    """The names in avoid that this content could get (the plan of a large library keeps no more per file)."""
    return frozenset(n for n in [sha[:16]] + ['%s-%d' % (sha[:16], i) for i in range(2, 10)] if n in avoid)


def _slot(path: str, sha: str, size: int, avoid, skip) -> tuple:
    """(the first free content folder name or '', the model files of the right size in the taken ones: they are read
    first, for one can be this very content). avoid: the names given to other files of the plan; skip: folders whose
    file is known to be another content or damaged."""
    same = []
    for n in range(1, 10):
        name = sha[:16] if n == 1 else '%s-%d' % (sha[:16], n)
        folder = os.path.join(path, name)
        if name in avoid:
            continue
        if not os.path.lexists(folder):
            return name, same
        if name in skip or not fsops._plain_dir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            full = os.path.join(folder, f)
            if fsops.model_ext(f) and _good_name(f) and _plain_size(full) == size:
                same.append({'folder': name, 'name': f, 'ident': fsops.ident_of(full)})
    return '', same


def _fat_problem(fs: str, files: list) -> str:
    for f in files:
        name = re.split(r'[\\/]', f['path'])[-1]
        if fs in FAT_NAMES and int(f['size'] or 0) > FAT_MAX:
            return 'The backup drive is formatted as %s, which holds no file of 4 GB or more (%s). Use a drive ' \
                   'formatted as exFAT or NTFS.' % (fs, name)
        t = (f.get('ident') or {}).get('mtime_ns')
        if (fs in FAT_NAMES or fs == 'EXFAT') and t is not None and not FAT_FROM <= t <= FAT_TO:
            return 'The date of %s cannot be stored on this drive (%s keeps dates from 1980 to 2107). Use a drive ' \
                   'formatted as NTFS.' % (name, fs)
    return ''


def _plan_one(lib, place: dict, stored: dict, sha: str, recs: list, fs: str, avoid) -> dict:
    """The info dict of one content for Library._run_one; ValueError or OpFailed with the refusal. stored: the records
    of this backup folder."""
    path = place['path']
    item = stored.get(sha)
    if item is not None and item['state'] == 'ok':
        raise ValueError('It is backed up already.')
    row, src, st = _pick(lib, sha, recs, path)
    if not _good_name(os.path.basename(src)):
        raise ValueError('Its name cannot be used on the backup drive: rename it first.')
    skip = {i['folder'] for s, i in stored.items() if s != sha or i['state'] == 'changed'}
    folder, same = _slot(path, sha, st.st_size, avoid, skip)
    if not folder and not same:
        raise ValueError('The backup folder holds too many other folders for this content (%s): look at them and '
                         'remove what is not needed.' % sha[:16])
    req = {'op': 'copy', 'src': src, 'dest_dir': os.path.join(path, folder or sha[:16]), 'op_id': os.urandom(6).hex(),
           'roots': [os.path.dirname(src)], 'dest_roots': [path], 'expect_size': st.st_size,
           'expect_mtime': st.st_mtime, 'sha256': sha, 'dest_must_exist': True}
    info = {'op': 'backup', 'kind': 'backup', 'side': 'win', 'row': row, 'name': os.path.basename(src), 'sha': sha,
            'place': place, 'folder': folder, 'same': same, 'avoid': _taken(sha, avoid), 'req': req, 'no_copy': '',
            'partials': [], 'warnings': [], 'shared': ''}
    try:
        plan = lib._op('win', dict(req, dry_run=True))
        info.update(files=plan['files'], target=plan['target'], partials=plan['partials'],
                    shared=plan.get('shared') or '')
        names = [os.path.basename(f['target']) for f in plan['files']]
        if not all(_good_name(n) for n in names) or len({n.lower() for n in names}) < len(names) \
                or len(names) > MAX_FILES + 1 or \
                not all(_good_partial('%s/%s' % (sha[:16], os.path.basename(p))) for p in plan['partials']):
            raise OpFailed('invalid', 'Its name, or the name of one of its side files, is too long or cannot be used '
                                      'on the backup drive: rename it first.')
        why = _fat_problem(fs, plan['files'])
        if why:
            raise OpFailed('invalid', why)
    except OpFailed as e:
        if not same:
            raise
        # the file is probably there already: that one is read and recorded, but no new copy can be made
        info.update(req=None, no_copy=e.message, partials=[],
                    target=os.path.join(path, same[0]['folder'], same[0]['name']),
                    files=[{'path': src, 'target': '', 'size': st.st_size, 'model': True,
                            'ident': fsops.ident_of(src)}])
    if same:
        info['warnings'].append('A file of the same size is in the backup folder already (%s). It is read first; when '
                                'it is this file it is recorded, else a new copy is made next to it.'
                                % ', '.join('%s/%s' % (s['folder'], s['name']) for s in same))
    if info['shared']:
        info['warnings'].append('The side files (previews, notes) are shared with %s and are not backed up with this '
                                'file.' % info['shared'])
    if 'unsafe pickle' in batch.problem_flags(lib, row):
        info['warnings'].append('The pickle check found unsafe code in this file. The backup is an exact copy, so it '
                                'holds the same code.')
    return info


def _sig(info: dict) -> list:
    return [info['sha'], info['row']['key'], info['target'], info['folder'], bool(info['req']),
            [[s['folder'], s['name'], s['ident']] for s in info['same']],
            [[f['path'], f['size'], f['ident'], bool(f['model'])] for f in info['files']]]


def _need_store(lib) -> None:
    if lib._backups.read_only:
        raise ValueError('The backup list cannot be used (%s), so no new backup is made: restore or rebuild it first. '
                         'Checking and copying back still work.' % lib._backups.status()['detail'])


def plan(lib, shas) -> tuple:
    """(answer, infos): see Library.backup_plan."""
    lib._refuse_if_inert()
    shas = list(dict.fromkeys(s for s in (shas or []) if isinstance(s, str) and s))
    if not shas:
        raise ValueError('Choose at least one file.')
    place = current_place(lib)
    state = connection(lib)
    if state not in USABLE:
        raise ValueError(NOT_CONNECTED if state == 'not_connected' else LOOK[state])
    _need_store(lib)
    stored = items(lib)  # a folder the list does not know yet is read first
    by_sha = _by_sha(lib._assemble()[0])
    fs = fs_name(place['path'])
    out, infos, avoid, total = [], [], set(), 0
    try:
        free = int(shutil.disk_usage(place['path']).free)
    except OSError:
        raise ValueError(NOT_CONNECTED)
    for sha in shas:
        e = {'sha256': sha, 'key': '', 'name': '', 'path': '', 'side': '', 'size': 0, 'target': '', 'files': [],
             'already_there': False, 'refusal': '', 'warnings': [], 'included': False}
        out.append(e)
        recs = by_sha.get(sha) or []
        if recs:
            r = _first(recs)[0]
            e.update(key=r['key'], name=r['name'], path=r['path'], side=r['side'], size=r['size'])
        try:
            info = _plan_one(lib, place, stored, sha, recs, fs, avoid)
            size = sum(int(f['size'] or 0) for f in info['files'])
            if not info['same'] and free < total + size + fsops.FREE_MARGIN:
                raise ValueError('Not enough free space on the backup drive for this file and the ones before it in '
                                 'the list (plus 1 GiB).')
        except (ValueError, OpFailed) as err:
            e['refusal'] = getattr(err, 'message', None) or str(err)
            continue
        except OSError as err:
            e['refusal'] = 'The file or the backup drive cannot be read now (%s).' % (err.strerror or err)
            continue
        if not info['same']:
            total += size
        if info['folder']:
            avoid.add(info['folder'])
        e.update(key=info['row']['key'], name=info['name'], path=info['row']['path'], side=info['row']['side'],
                 size=size, target=info['target'], already_there=bool(info['same']), included=True,
                 warnings=list(info['warnings']),
                 files=[{'path': f['path'], 'size': f['size'], 'model': f['model']} for f in info['files']])
        infos.append(info)
    if infos and connection(lib) not in USABLE:
        raise ValueError(NOT_CONNECTED)
    raw = json.dumps([place['id'], place['path'], [_sig(i) for i in infos]], sort_keys=True, default=str)
    answer = {'items': out, 'included': len(infos), 'refused': len(out) - len(infos), 'total_bytes': total,
              'free': free, 'warnings': [], 'fingerprint': hashlib.sha256(raw.encode('utf-8')).hexdigest()}
    return answer, infos


# ------------------------------------------------------------------ running

def _start_worker(lib, op: str, name: str, total: int, target, args) -> None:
    if not lib._take_slot(op, name):
        lib._check_idle()
        raise ValueError('Another file action is running: wait for it to finish.')
    with lib._lock:
        lib._act.update(batch_done=0, batch_total=total)
    t = threading.Thread(target=target, args=args, name='ml-action', daemon=True)
    lib._act_thread = t
    t.start()


def start(lib, shas, fingerprint: str | None) -> None:
    """See Library.backup_run."""
    from .service import PlanChanged
    lib._refuse_if_inert()
    if not fingerprint:
        raise ValueError('Confirm the plan first: a backup needs the fingerprint of the plan you were shown.')
    lib._check_idle()
    answer, infos = plan(lib, shas)
    if answer['fingerprint'] != fingerprint:
        raise PlanChanged()
    if not infos:
        raise ValueError('None of these files can be backed up.')
    refused = [{'sha256': i['sha256'], 'name': i['name'], 'path': i['path'], 'why': i['refusal']}
               for i in answer['items'] if not i['included']]
    _start_worker(lib, OP, _files(len(infos)), len(infos), run, (lib, os.urandom(6).hex(), infos, refused))


def _files(n: int) -> str:
    return '%d file%s' % (n, '' if n == 1 else 's')


def _stopped(lib) -> str:
    if lib._shutdown.is_set():
        return 'Stopped: the app is closing.'
    return 'Cancelled.' if lib._act_cancel.is_set() else ''


def _finish(lib, op: str, bid: str, ok: bool, code: str, message: str, last: dict) -> None:
    """The end of a worker: the action's end line, the status and the slot."""
    lib._log_action({'event': 'end', 'action': bid, 'op': op, 'ok': ok, 'code': code, 'message': message,
                     'result': last})
    lib._current_aid = lib._current_batch = None
    (log.info if ok else log.warning)('%s %s %s: %s', op, bid, 'done' if ok else 'stopped', message)
    with lib._lock:
        lib._act.update(running=False, phase='', message=message if ok else '', error='' if ok else message,
                        error_code=code, last=dict(last, op=op, ok=ok, code=code, message=message, time=time.time(),
                                                   key=None, from_key=None))
        lib._act.pop('batch_done', None)
        lib._act.pop('batch_total', None)
    lib._files_changed()
    lib._start_pickle_check()
    lib._release_index()


def run(lib, bid: str, infos: list, refused: list) -> None:
    """The worker of a backup: per file in order, stop on Cancel or closing, plan again (it must be the confirmed plan),
    then the single-action body (_run_one -> do_backup). The first failure stops; finished backups stay recorded."""
    done: list = []
    ok, code, message, stop, why = True, '', '', None, ''
    place = infos[0]['place']
    lib._current_batch = bid
    lib._log_action({'event': 'start', 'action': bid, 'op': OP, 'kind': OP, 'side': 'win',
                     'paths': [i['row']['path'] for i in infos],
                     'sizes': [sum(int(f['size'] or 0) for f in i['files']) for i in infos], 'target': place['path'],
                     'targets': [i['target'] for i in infos], 'partials': [], 'entries': []})
    try:
        fs = fs_name(place['path'])
        for n, confirmed in enumerate(infos):
            stop, path = confirmed['sha'], confirmed['row']['path']
            why = _stopped(lib)
            if why:
                ok, code, message = False, 'cancelled', why
                break
            with lib._lock:
                lib._act.update(name=confirmed['name'], batch_done=n, phase='')
            try:
                need_usable(lib, place)
                info = _plan_one(lib, place, lib._backups.items(place['id']), stop,
                                 _by_sha(lib._assemble()[0]).get(stop) or [], fs, confirmed['avoid'])
                if _sig(info) != _sig(confirmed):
                    raise OpFailed('changed', 'It changed since you looked: make a new plan.')
            except (ValueError, OpFailed, OSError) as e:
                ok, code, why = False, getattr(e, 'code', '') or 'changed', getattr(e, 'message', '') or str(e)
                if code != 'not_connected' and connection(lib, place) not in USABLE:
                    code, why = 'not_connected', NOT_CONNECTED
                message = '%s was not backed up: %s' % (path, why)
                break

            def allowed() -> None:
                stopped = _stopped(lib)
                if stopped:
                    raise OpFailed('cancelled', stopped)
                need_usable(lib, place)

            one_ok, one_msg, one_code, result = lib._run_one(info, batch=bid, before=allowed)
            if not one_ok:
                ok, code, why = False, one_code or 'os', one_msg
                message = '%s: %s' % (path, one_msg)
                break
            stop = None
            done.append({'sha256': info['sha'], 'name': info['name'], 'path': path, 'to': result['path'],
                         'adopted': result['adopted'], 'note': result['note']})
            with lib._lock:
                lib._act['batch_done'] = n + 1
        else:
            message = 'Backed up %s.' % _files(len(done))
    except Exception as e:
        log.exception('the backup %s failed', bid)
        ok, code, message = False, 'os', str(e) or 'The backup failed.'
        why = message
    if not ok and done:
        message += ' %s backed up before this stay%s recorded.' % (_files(len(done)), 's' if len(done) == 1 else '')
    have = {d['sha256'] for d in done}
    not_done = [{'sha256': i['sha'], 'name': i['name'], 'path': i['row']['path'],
                 'why': (why or message) if i['sha'] == stop else 'Not started: the backup stopped before this file.'}
                for i in infos if i['sha'] not in have]
    _finish(lib, OP, bid, ok, code, message, {'done': done, 'not_done': not_done, 'refused': refused,
                                              'total': len(infos)})


def do_backup(lib, info: dict) -> tuple:
    """One content (the _do_ step of an action of kind 'backup'): (result, message), or OpFailed."""
    place, sha = info['place'], info['sha']
    need_usable(lib, place)
    got = _adopt(lib, info)
    if got is not None:
        return got
    if info['req'] is None:
        raise OpFailed('nospace', 'The file in the backup folder is not this one, and no new copy can be made: %s'
                       % info['no_copy'])
    if not info['folder']:
        raise OpFailed('exists', 'The files in the backup folder are not this one, and every folder name for this '
                                 'content is taken (%s).' % sha[:16])
    folder = os.path.join(place['path'], info['folder'])
    try:
        os.mkdir(folder)  # never with its parents: a drive that is gone must not get a new backup folder
    except FileExistsError:
        raise OpFailed('changed', 'A folder %s appeared in the backup folder: make a new plan.' % info['folder'])
    except OSError as e:
        raise _write_failed(lib, place, e)
    rels = ['%s/%s' % (info['folder'], os.path.basename(p)) for p in info['partials']]
    try:
        lib._backups.add_partials(place['id'], rels)
        need_usable(lib, place)  # the folder was made on the right drive
        sizes = [int(f['size'] or 0) for f in info['files']]
        with lib._lock:
            lib._act.update(phase='copy', done=0, total=2 * sum(sizes) + sum(sizes[1:]), _base=0)
        res = lib._op('win', lib._bound(info), cancel=lib._act_cancel, track=True)
    except (OpFailed, ValueError) as e:
        raise _copy_failed(lib, place, folder, e)
    lib._backup_read_only = ''
    copied = [{'name': os.path.basename(c['path']), 'size': c['size'], 'sha256': c['sha256']} for c in res['copied']]
    source = next(s for s in res['sources'] if s['name'] == os.path.basename(info['req']['src']))
    item = {'folder': info['folder'], 'name': copied[0]['name'], 'size': copied[0]['size'], 'files': copied[1:],
            'kind': _kind_of(info), 'origin': {'side': info['row']['side'], 'path': _clean_text(info['row']['path'])},
            'copied_at': time.time(), 'checked_at': time.time(), 'state': 'ok', 'uncached': bool(res.get('uncached')),
            'finished': True, 'error': ''}
    with lib._lock:
        lib._act['phase'] = 'confirming'
    _record(lib, place, sha, _unfinished(item), rels)
    try:
        _write_new(os.path.join(folder, MANIFEST), _manifest(sha, item, source['mtime_ns']))
        _flush(folder, [c['name'] for c in copied])
        _seen_again(lib, place, item)
    except (OSError, OpFailed, fsops.OpError) as e:
        raise _not_confirmed(lib, place, sha, item, rels, e)
    _record(lib, place, sha, item, rels)
    _forget_gone_partials(lib, place)
    note = 'Its side files are shared with %s and were not backed up.' % info['shared'] if info['shared'] else ''
    return {'path': os.path.join(folder, item['name']), 'adopted': False, 'note': note, 'sha256': sha}, \
        ' '.join(filter(None, ['Backed up to %s.' % folder, note]))


def _kind_of(info: dict) -> str:
    return _clean_text(str(info['row'].get('kind') or ''))[:40]


def _manifest(sha: str, item: dict, mtime_ns: int) -> dict:
    return {'version': VERSION, 'sha256': sha, 'name': item['name'], 'size': item['size'], 'files': item['files'],
            'kind': item['kind'], 'origin': item['origin'], 'mtime_ns': mtime_ns, 'copied_at': item['copied_at'],
            'app': __version__}


def _flush(folder: str, names: list) -> None:
    """Ask the system to put the final files and their names on the disk (a file is opened for writing for that on
    Windows; nothing is written into it)."""
    for n in names:
        with open(os.path.join(folder, n), 'r+b' if fsops.IS_WINDOWS else 'rb') as f:
            os.fsync(f.fileno())
    _sync_dir(folder)
    _sync_dir(os.path.dirname(folder))


def _seen_again(lib, place: dict, item: dict) -> None:
    """OpFailed unless the right drive is there and shows every file of the record with its size."""
    need_usable(lib, place)
    folder = os.path.join(place['path'], item['folder'])
    for f in [item] + item['files']:
        if _plain_size(os.path.join(folder, f['name'])) != f['size']:
            raise OpFailed('unconfirmed', '%s is not there with its size any more' % f['name'])


def _unfinished(item: dict) -> dict:
    """What is recorded before the last steps: whatever ends them (a crash, the drive pulled out), no later check takes
    this for a finished backup."""
    return dict(item, state='unconfirmed', finished=False, checked_at=0.0,
                error='The last steps of this backup did not finish. Back it up again: the copy is then read and '
                      'recorded.')


def _record(lib, place: dict, sha: str, item: dict, rels) -> None:
    try:
        lib._backups.put(place['id'], sha, item, rels)
    except ValueError as e:
        raise OpFailed('store', 'The file is on the backup drive, but it could not be recorded: %s '
                                'Back it up again later: the copy is then read and recorded.' % e)


def _errno_of(e) -> OSError | None:
    """The system error behind a failure, when there is one."""
    seen = 0
    while e is not None and seen < 5:
        if isinstance(e, OSError):
            return e
        e, seen = e.__cause__ or e.__context__, seen + 1
    return None


def _write_failed(lib, place: dict, e: OSError) -> OpFailed:
    """A write to the backup drive that the system refused, told from a drive that is gone, full or read-only."""
    if connection(lib, place) not in USABLE:
        return OpFailed('not_connected', NOT_CONNECTED)
    if e.errno == errno.ENOSPC or getattr(e, 'winerror', None) in (39, 112):
        return OpFailed('nospace', 'The backup drive is full.')
    if e.errno in (errno.EROFS, errno.EACCES, errno.EPERM) or getattr(e, 'winerror', None) == 19:
        lib._backup_read_only = place['path']
        connection(lib, place)
        return OpFailed('read_only', 'The backup drive cannot be written to (%s). Nothing was copied.'
                        % (e.strerror or e))
    return OpFailed('os', 'The backup drive could not be written to (%s).' % (e.strerror or e))


def _copy_failed(lib, place: dict, folder: str, e) -> OpFailed:
    """What to say when a copy failed, after tidying up. op_copy's own word that its partial is gone is not believed:
    only the right drive, looked at now, says so."""
    code, message = getattr(e, 'code', 'store'), getattr(e, 'message', None) or str(e)
    if connection(lib, place) not in USABLE:
        return OpFailed('not_connected', 'The backup drive was disconnected during the copy. The original is '
                                         'untouched. An unfinished copy may be on that drive: it is listed when the '
                                         'drive is connected again.')
    try:
        os.rmdir(folder)  # the folder made for this copy, only when it is empty
    except OSError:
        pass
    left = [r for r in _forget_gone_partials(lib, place) if r.split('/')[0] == os.path.basename(folder)]
    cause = _errno_of(e)
    if code == 'mismatch':
        code, message = 'backup-mismatch', MISMATCH
    elif cause is not None and (cause.errno == errno.ENOSPC or getattr(cause, 'winerror', None) in (39, 112)):
        code, message = 'nospace', 'The backup drive is full. Nothing was recorded for this file.'
    if left:
        message += ' An unfinished copy is still on the backup drive: %s.' % ', '.join(left)
    return OpFailed(code, message)


def _not_confirmed(lib, place: dict, sha: str, item: dict, rels, e) -> OpFailed:
    """After a copy that was read back but whose last steps failed."""
    if connection(lib, place) not in USABLE:
        return OpFailed('not_connected', 'The file was copied, but the backup drive was disconnected before that could '
                                         'be confirmed, so it does not count as backed up. Back it up again when the '
                                         'drive is connected: the copy is then read and recorded.')
    why = getattr(e, 'message', None) or getattr(e, 'strerror', None) or str(e)
    message = 'Copied, not confirmed (%s). Back it up again: the copy is then read and recorded.' % why
    try:
        lib._backups.put(place['id'], sha, dict(item, state='unconfirmed', finished=False, checked_at=0.0,
                                                     error=message), rels)
    except ValueError as err:
        message += ' %s' % err
    return OpFailed('unconfirmed', message)


def _adopt(lib, info: dict):
    """A model file already on the drive that is this very content, read now: record it. (result, message), or None when
    none is. Nothing on the drive changes except a manifest where there was none."""
    place, sha = info['place'], info['sha']
    for s in info['same']:
        folder = os.path.join(place['path'], s['folder'])
        size = int(s['ident']['size'])
        with lib._lock:
            lib._act.update(phase='verify', done=0, total=size, _base=0)
        try:
            got, _n, uncached = _hash_disk(os.path.join(folder, s['name']), lib._act_cancel,
                                           lambda n: lib._progress_add(n, 'verify'))
            if got != sha:
                continue
            files, notes = _adopt_files(folder, s['name'], sha, lib._act_cancel)
        except OSError as e:
            if connection(lib, place) not in USABLE:
                raise OpFailed('not_connected', NOT_CONNECTED)
            log.warning('a file in the backup folder cannot be read, a new copy is made: %s', e)
            continue
        wanted = {re.split(r'[\\/]', f['target'] or '')[-1].lower() for f in info['files'][1:]}
        lost = sorted(wanted - {f['name'].lower() for f in files})
        if lost:
            notes.append('These side files are not part of that backup: %s.' % ', '.join(lost))
        item = {'folder': s['folder'], 'name': s['name'], 'size': size, 'files': files, 'kind': _kind_of(info),
                'origin': {'side': info['row']['side'], 'path': _clean_text(info['row']['path'])},
                'copied_at': time.time(), 'checked_at': time.time(), 'state': 'ok', 'uncached': uncached,
                'finished': True, 'error': ''}
        _record(lib, place, sha, _unfinished(item), ())
        try:
            old = read_manifest(folder)
            if old is not None and old['sha256'] == sha:
                item['copied_at'] = float(old['copied_at'])
            elif old is not None or _is_newer(os.path.join(folder, MANIFEST)):
                notes.append('The description file of that backup is not for this version of the app or for another '
                             'file, and was left alone.')
            else:
                _set_aside(os.path.join(folder, MANIFEST))  # a damaged one: without a good one no other PC finds it
                _write_new(os.path.join(folder, MANIFEST), _manifest(sha, item, info['files'][0]['ident']['mtime_ns']))
            try:
                _flush(folder, [s['name']] + [f['name'] for f in files])
            except PermissionError:
                pass  # a read-only file: it was just read back from the disk
            _seen_again(lib, place, item)
        except (OSError, OpFailed, fsops.OpError) as e:
            raise _not_confirmed(lib, place, sha, item, (), e)
        _record(lib, place, sha, item, ())
        _forget_gone_partials(lib, place)
        note = ' '.join(notes)
        return {'path': os.path.join(folder, s['name']), 'adopted': True, 'note': note, 'sha256': sha}, \
            ' '.join(filter(None, ['It was in the backup folder already (%s): read, compared and recorded.' % folder,
                                   note]))
    return None


def _adopt_files(folder: str, name: str, sha: str, cancel) -> tuple:
    """(side files that count as backed up, notes). The ones a good manifest names and that still match it; without one,
    the side files next to the model as they are."""
    m = read_manifest(folder)
    notes, files = [], []
    if m is not None and m['sha256'] == sha and m['name'] == name:
        for f in m['files']:
            full = os.path.join(folder, f['name'])
            if _plain_size(full) == f['size'] and _hash_disk(full, cancel)[0] == f['sha256']:
                files.append(dict(f))
            else:
                notes.append('The side file %s in it is missing or changed.' % f['name'])
        return files, notes
    try:
        sides = fsops.side_files(os.path.join(folder, name))[0]
    except fsops.OpError as e:
        raise OSError(e.message)
    for full, _suffix in sides[:MAX_FILES]:
        if _good_name(os.path.basename(full)) and _plain_size(full) >= 0:
            got, n, _u = _hash_disk(full, cancel)
            files.append({'name': os.path.basename(full), 'size': n, 'sha256': got})
    return files, notes


# ------------------------------------------------------------------ reading a backup

def _hash_disk(path: str, cancel=None, progress=None) -> tuple:
    """(sha256, bytes read, uncached) of a file read from the disk (fsops._open_verify; see fsops.copy_verify for what
    uncached means). OpFailed('cancelled') or OSError."""
    h = hashlib.sha256()
    buf = bytearray(fsops.CHUNK)
    view = memoryview(buf)
    got = 0
    with fsops._open_verify(path) as f:
        while True:
            if cancel is not None and cancel.is_set():
                raise OpFailed('cancelled', 'Cancelled.')
            n = fsops._readinto(f, buf, 'verify')
            if not n:
                break
            h.update(view[:n])
            got += n
            if progress:
                progress(n)
        uncached = bool(getattr(f, 'uncached', True))
    return h.hexdigest(), got, uncached


def _check_file(folder: str, f: dict, cancel, progress) -> tuple:
    """(state, error, uncached) of one file of a backup: size and SHA-256 only, never its times."""
    path = os.path.join(folder, f['name'])
    try:
        lst = os.lstat(path)
        if not stat.S_ISREG(lst.st_mode) or fsops._is_reparse(lst):
            return 'changed', '%s is not a plain file any more.' % f['name'], False
        if lst.st_size != f['size']:
            return 'changed', '%s has another size.' % f['name'], False
        sha, got, uncached = _hash_disk(path, cancel, progress)
    except (FileNotFoundError, NotADirectoryError):
        return 'missing', '%s is not in the backup folder any more.' % f['name'], False
    except OSError as e:
        return 'error', '%s could not be read (%s).' % (f['name'], e.strerror or e), False
    if got != f['size'] or sha != f['sha256']:
        return 'changed', '%s does not match its SHA-256 any more.' % f['name'], uncached
    return 'ok', '', uncached


def _check_item(place: dict, sha: str, item: dict, cancel, progress) -> tuple:
    """(state, error, uncached) of one backup: 'missing' only for the model itself; a side file that is gone or does not
    match makes it 'changed'."""
    folder = os.path.join(place['path'], item['folder'])
    if os.path.lexists(folder) and not fsops._plain_dir(folder):
        return 'changed', 'The folder %s is a link or not a folder.' % item['folder'], False
    state, error, uncached = _check_file(folder, dict(name=item['name'], size=item['size'], sha256=sha), cancel,
                                         progress)
    if state != 'ok':
        return state, error, uncached
    for f in item['files']:
        state, error, un = _check_file(folder, f, cancel, progress)
        uncached = uncached and un
        if state != 'ok':
            return ('changed' if state == 'missing' else state), 'The model is fine, but its side file %s' % error, \
                uncached
    return 'ok', '', uncached


def start_check(lib, shas=None) -> None:
    """See Library.backup_check."""
    lib._refuse_if_inert()
    lib._check_idle()
    place = current_place(lib)
    state = connection(lib)
    if state not in USABLE:
        raise ValueError(NOT_CONNECTED if state == 'not_connected' else LOOK[state])
    if shas is None:
        _learn(lib, place)
    stored = items(lib)
    wanted = list(stored) if shas is None else list(dict.fromkeys(shas))
    todo = [(s, stored[s]) for s in wanted if s in stored]
    if not todo:
        raise ValueError('There is no backup to check.')
    todo.sort(key=lambda x: (x[1]['checked_at'], x[1]['name'].lower()))
    _start_worker(lib, CHECK, '%d backup%s' % (len(todo), '' if len(todo) == 1 else 's'), len(todo), run_check,
                  (lib, os.urandom(6).hex(), place, todo))


def run_check(lib, bid: str, place: dict, todo: list) -> None:
    """The worker of a check. A result that is not good is looked at a second time, and stored only when the right drive
    is still there after it. A read error never replaces 'changed'. Writes nothing to the drive."""
    good, bad, unfinished = [], [], 0
    ok, code, message = True, '', ''
    lib._current_batch = bid
    lib._log_action({'event': 'start', 'action': bid, 'op': CHECK, 'kind': CHECK, 'side': 'win',
                     'paths': [os.path.join(place['path'], i['folder'], i['name']) for _s, i in todo],
                     'sizes': [i['size'] for _s, i in todo], 'target': '', 'partials': [], 'entries': []})
    with lib._lock:
        lib._act.update(phase='verify', done=0, _base=0,
                        total=sum(i['size'] + sum(f['size'] for f in i['files']) for _s, i in todo))
    seen, saved = 0, time.monotonic()
    results: dict = {}  # confirmed on the right drive, not in the list yet

    def save() -> None:
        if results:
            lib._backups.put_many(place['id'], results)
            results.clear()

    try:
        for n, (sha, item) in enumerate(todo):
            stopped = _stopped(lib)
            if stopped:
                raise OpFailed('cancelled', stopped)
            with lib._lock:
                lib._act.update(name=item['name'], batch_done=n, done=seen, phase='verify')
            need_usable(lib, place)
            result = _check_item(place, sha, item, lib._act_cancel, lambda k: lib._progress_add(k, 'verify'))
            if result[0] != 'ok':
                need_usable(lib, place)  # not there any more: nothing is stored for this one
                result = _check_item(place, sha, item, lib._act_cancel, None)
                if result[0] != 'ok':
                    need_usable(lib, place)
            state, error, uncached = result
            if state == 'ok' and not item['finished']:  # only a backup does the last steps: they write to the drive
                item = dict(item, state='unconfirmed', checked_at=time.time(), uncached=uncached, error=FINISH)
            elif state != 'error':
                item = dict(item, state=state, error=error, checked_at=time.time(), uncached=uncached)
            elif item['state'] != 'changed':
                item = dict(item, state='error', error=error)
            results[sha] = item
            if time.monotonic() - saved > SAVE_EVERY:  # the whole list is written each time: not after every file
                save()
                saved = time.monotonic()
            if state == 'ok':
                good.append(sha)
                unfinished += item['state'] == 'unconfirmed'
            else:
                bad.append({'sha256': sha, 'name': item['name'], 'state': item['state'], 'error': error})
            seen += item['size'] + sum(f['size'] for f in item['files'])
        save()
        message = 'Checked %d backup%s: all are good.' % (len(good), '' if len(good) == 1 else 's')
        if unfinished:
            message += ' %s still not confirmed: back up again to finish.' % _files(unfinished)
        if bad:
            ok, code = False, 'backup-bad'
            message = '%d of %d backup%s not good: %s' % (len(bad), len(todo), ' is' if len(bad) == 1 else 's are',
                                                          ' '.join(b['error'] for b in bad[:5]))
    except (OpFailed, ValueError) as e:
        ok, code, message = False, getattr(e, 'code', 'store'), getattr(e, 'message', None) or str(e)
        message += ' %d of %d were checked.' % (len(good) + len(bad), len(todo))
    except Exception as e:
        log.exception('the check of the backups %s failed', bid)
        ok, code, message = False, 'os', str(e) or 'The check failed.'
    try:
        save()  # what was checked before it stopped
    except ValueError as e:
        if str(e) not in message:
            message += ' %s' % e
    _finish(lib, CHECK, bid, ok, code, message, {'done': good, 'bad': bad, 'total': len(todo)})


# ------------------------------------------------------------------ copy back

def _inputs(sha: str, root_id: str, folder: str, new_name: str) -> dict:
    return {'op': COPY_BACK, 'sha256': sha or '', 'root_id': root_id or '', 'folder': folder or '',
            'new_name': new_name or ''}


def plan_copy_back(lib, sha: str, root_id: str, folder: str, new_name: str = '') -> dict:
    """The info dict of a copy back; ValueError or OpFailed with the refusal."""
    lib._refuse_if_inert()
    place = current_place(lib)
    state = connection(lib)
    if state not in USABLE:
        raise ValueError(NOT_CONNECTED if state == 'not_connected' else LOOK[state])
    item = items(lib).get(sha or '')
    if item is None:
        raise ValueError('There is no backup of that file in this backup folder.')
    dest, dest_dir = lib._move_dest(root_id, folder)
    home = os.path.join(place['path'], item['folder'])
    src = os.path.join(home, item['name'])
    if not fsops._plain_dir(home) or _plain_size(src) != item['size']:
        need_usable(lib, place)
        raise ValueError('The backup of this file is missing or changed: run Check on it.')
    runner = dest.side
    if runner == 'wsl':
        src, home = lib._to_mnt(src), lib._to_mnt(home)
        st = lib._op('wsl', {'op': 'stat', 'path': src, 'roots': [home]})
        if not st.get('exists') or int(st.get('size') or 0) != item['size']:
            raise OpFailed('unseen', UNSEEN)
        mtime = float(st['mtime'])
    else:
        mtime = os.stat(src).st_mtime
    manifest = read_manifest(os.path.join(place['path'], item['folder']))
    req = {'op': 'copy', 'src': src, 'dest_dir': dest_dir, 'op_id': os.urandom(6).hex(), 'roots': [home],
           'dest_roots': lib._action_roots(dest.side), 'expect_size': item['size'], 'expect_mtime': mtime,
           'sha256': sha, 'skip_existing_sides': True}
    if new_name:
        req['new_name'] = new_name
    if manifest is not None and manifest['sha256'] == sha:
        req['mtime_ns'] = manifest['mtime_ns']
    got = lib._op(runner, dict(req, dry_run=True))
    warnings = []
    if item['state'] != 'ok':
        warnings.append('The last result for this backup is "%s". It is checked against its SHA-256 while it is '
                        'copied, and only a copy that matches is kept.' % item['state'])
    there = {re.split(r'[\\/]', f['path'])[-1].lower() for f in got['files']}
    there |= {n.lower() for n in got.get('skipped_sides') or []}
    lost = [f['name'] for f in item['files'] if f['name'].lower() not in there] if not new_name else \
        [f['name'] for f in item['files'] if _plain_size(os.path.join(place['path'], item['folder'], f['name'])) < 0]
    if lost:
        warnings.append('These side files of the backup cannot be copied back (gone, or shared with another model '
                        'there): %s.' % ', '.join(lost))
    if got.get('skipped_sides'):
        warnings.append('Already there, so not copied back: %s.' % ', '.join(got['skipped_sides']))
    if dest.side == 'wsl' and not wsl.mnt_to_win(dest_dir):
        short = wslhost.shortfall(sum(int(f['size'] or 0) for f in got['files']), lib._wsl_host())
        if short:
            warnings.append(short)
    warnings.append('Rescan %s afterwards to list the file.' % dest.label)
    return {'op': COPY_BACK, 'kind': 'copy_back', 'side': dest.side, 'runner': runner, 'row': None, 'req': req,
            'name': item['name'], 'target': got['target'], 'cross': True, 'needs_hash': False, 'dest': dest,
            'dest_dir': dest_dir, 'item': item, 'place': place, 'warnings': warnings, 'partials': got['partials'],
            'skipped': got.get('skipped_sides') or [],
            'files': [{'path': f['path'], 'target': f['target'], 'size': f['size'], 'model': f['model'],
                       'ident': f.get('ident')} for f in got['files']]}


def copy_back_plan(lib, sha: str, root_id: str, folder: str, new_name: str = '') -> dict:
    """See Library.copy_back_plan."""
    return lib._plan_answer(COPY_BACK, _inputs(sha, root_id, folder, new_name),
                            lambda: plan_copy_back(lib, sha, root_id, folder, new_name))


def start_copy_back(lib, sha: str, root_id: str, folder: str, new_name: str, fingerprint: str | None) -> None:
    """See Library.copy_back."""
    from .service import PlanChanged
    lib._refuse_if_inert()
    if not fingerprint:
        raise ValueError('Confirm the plan first: copying back needs the fingerprint of the plan you were shown.')
    lib._check_idle()
    try:
        info = plan_copy_back(lib, sha, root_id, folder, new_name)
    except OpFailed as e:
        raise ValueError(e.message)
    if lib._fingerprint(info, _inputs(sha, root_id, folder, new_name)) != fingerprint:
        raise PlanChanged()
    lib._launch(info)


def do_copy_back(lib, info: dict) -> tuple:
    """The _do_ step of a copy back: (result, message), or OpFailed. The backup is only read."""
    place, dest, item = info['place'], info['dest'], info['item']
    need_usable(lib, place)
    sizes = [int(f['size'] or 0) for f in info['files']]
    with lib._lock:
        lib._act.update(phase='copy', done=0, total=2 * sum(sizes) + sum(sizes[1:]), _base=0)
    try:
        res = lib._tracked_copy(info['runner'], lib._bound(info))
    except OpFailed as e:
        if connection(lib, place) not in USABLE:
            raise OpFailed('not_connected', 'The backup drive was disconnected during the copy: nothing was copied '
                                            'back. %s' % e.message)
        if e.code == 'mismatch':
            raise OpFailed('backup-mismatch', 'The backup does not match its SHA-256, so nothing was copied back: run '
                                              'Check on it.')
        raise
    with lib._lock:
        lib._restored[(dest.side, info['target'])] = dest.id
    message = 'Copied back to %s and compared with its SHA-256. Rescan %s to list it.' % (info['dest_dir'], dest.label)
    if info['skipped']:
        message += ' Already there, so not copied back: %s.' % ', '.join(info['skipped'])
    known = {f['name'].lower(): f['sha256'] for f in item['files']}
    off = [re.split(r'[\\/]', c['from'])[-1] for c in res.get('copied') or [] if not c.get('model')
           and known.get(re.split(r'[\\/]', c['from'])[-1].lower()) != c.get('sha256')]
    if off:
        message += ' These side files are not as they were backed up: %s.' % ', '.join(off)
    return {'path': info['target'], 'sha256': info['req']['sha256'],
            'files': [c['path'] for c in res.get('copied') or []]}, message


# ------------------------------------------------------------------ the Missing view

def by_name(lib) -> dict:
    """{file name in lower case: [record with 'sha256']} of the backups that can be copied back, by the name on the
    drive and the name the file had."""
    out: dict = {}
    for sha, it in items(lib).items():
        if it['state'] in ('missing', 'changed'):
            continue
        names = {it['name'].lower(), re.split(r'[\\/]', it['origin']['path'])[-1].lower()}
        for n in names - {''}:
            out.setdefault(n, []).append(dict(it, sha256=sha))
    return out


NEW_KINDS = ('style_model', 'model_patch', 'latent_upscaler', 'audio_encoder', 'hypernetwork', 'gligen', 'photomaker',
             'ipadapter')  # the kinds of 0.18.0


def for_missing(found: dict, name: str, directory: str) -> dict | None:
    """The backup of a model a workflow misses, for its row ('backup' there), or None. The kind of the folder the
    workflow names must be the backup's when both are known."""
    want = headers.FOLDER_KINDS.get((directory or '').lower())
    if want in NEW_KINDS:
        want = None  # a backup made before 0.18.0 has the kind its header suggested for such a file
    known = set(headers.FOLDER_KINDS.values())
    hits = [i for i in found.get(name.lower()) or []
            if not (want and i['kind'] in known and i['kind'] != want)]
    if not hits:
        return None
    it = min(hits, key=lambda i: (i['state'] != 'ok', -i['checked_at'], i['folder']))
    return {k: it[k] for k in ('sha256', 'name', 'size', 'state', 'copied_at', 'checked_at')}
