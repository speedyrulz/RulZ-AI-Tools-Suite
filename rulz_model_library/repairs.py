"""0.17.0: repair a file flagged "Changed on disk" from a healthy copy. See docs/contract.md, "0.17.0".

What this module promises:
- Nothing is ever overwritten. The damaged file goes to Holding and stays there until the user empties that entry.
- The healthy copy (a file of the library or a backup) is only read.
- The damaged file is not touched before a complete replacement, read back and equal to the expected SHA-256, lies next
  to it and the record of the repair is on the disk (repairs.json, RepairStore).
- After a crash, a kill or a lost answer the app looks (fsops repair-swap, which can always run again) and finishes,
  undoes, or says what is where. "Repaired" and "nothing changed" are only said after having looked.
- While a repair is open, the expected SHA-256 and the flag stay: nothing else acts on the file (refusal_for), no scan
  or distro change drops its rows, it is not hashed or re-checked, its Holding entry is not restored or emptied.

Words used here: E = the expected SHA-256, X = the one the re-check found, a record = one open repair.
The functions take the Library and use its internals; service.py has the thin public methods."""
from __future__ import annotations

import json
import logging
import ntpath
import os
import posixpath
import re
import threading
import time
from pathlib import Path

from . import backups, batch, config, fsops, headers, inbox, verify, wsl, wslhost
from .fileops import OpFailed
from .index import same_stat

log = logging.getLogger(__name__)

OP = 'repair'  # the op of action_status, of the action log and of a held entry's reason
STORE_NAME = 'repairs.json'
VERSION = 1
MAX_LINKS_LOOK = 200  # files of the same size looked at to name the other hard links of a damaged file

OPEN = ('A repair of this file is not finished: see the message at the top of the page. Until then nothing else can be '
        'done with it.')
OPEN_ROOT = 'A repair of a file in %s is not finished: see the message at the top of the page. Finish or stop it first.'
OPEN_REBUILD = ('A repair is not finished: see the message at the top of the page. The index is needed until it is '
                'finished or stopped.')
OPEN_ENTRY = ('This entry belongs to a repair that is not finished: see the message at the top of the page. Finish or '
              'stop that first.')
EMPTY_WARNING = ('This is the damaged file of a repair. Empty it only when the repaired file works, or when no part of '
                 'the damaged one is needed any more.')
EMPTY_ALL = ('It is the damaged file of a repair, which is kept until you empty it yourself, so Empty all leaves it '
             'out.')
NO_LOCK = 'Another copy of the app may be using this library, so nothing is repaired here.'
STORE_BAD = ('The list of open repairs (%s) cannot be used, so no repair can start: %s')
NO_FLAG = 'This file has no "Changed on disk" result any more, so there is nothing to repair.'
DONOR_GONE = 'That healthy copy cannot be used any more: choose another one.'
GAVE_WRONG = 'Gave wrong contents at the last try'  # the status of a copy that failed in this run of the app
LINK = 'This is a link: repair the file it points to.'
PENDING_REBUILD = ('A rebuild of the index is waiting for the next start: restart the app (or cancel the rebuild) '
                   'first.')
RESTART_COMFYUI = 'If ComfyUI has this model loaded, restart it.'
MAYBE_MEMORY = ('The drive did not allow reads that go past its memory, so what was read back may have come from '
                'memory and not from the disk.')
IN_PLACE = 'The damaged file is in its place, as it was.'
NOT_TOUCHED = 'The file was not touched.'
WSL_ONLY = ("The only healthy copy is on WSL's own disk, and a file of Windows is not repaired straight from there: "
            'back up that copy first (Backup tab), then repair from the backup.')
STEPS = ('The damaged file is read once more. Then the healthy copy is copied next to it and read back.',
         'The damaged file goes to Holding, where it stays until you empty it yourself: %s',
         'The good copy gets the name of the file. Nothing is overwritten.')
BACKUP_STATUS = {'ok': 'Backup, checked and fine', 'unchecked': 'Backup, not checked yet',
                 'unconfirmed': 'Backup, its last steps did not finish', 'error': 'Backup, could not be read last time',
                 'changed': 'Backup, did not match at its last check'}
# state of an open repair -> what the page says; %(path)s, %(held)s, %(partial)s, %(why)s
# %(damaged)s: what is known of the damaged file when nothing was looked at
TEXTS = {
    'waiting': 'A repair of %(path)s was cut off and has not been looked at yet. The complete copy is at %(partial)s '
               'and the damaged file %(damaged)s.',
    'unclear': 'The last step of the repair of %(path)s gave no clear answer (%(why)s), so it is not known whether it '
               'finished. Everything is left as it is: the damaged file %(damaged)s, and the complete copy (when '
               'it was not used yet) is at %(partial)s.',
    'busy': 'The repair of %(path)s could not be looked at: another run of this step is still working on it. '
            'The damaged file %(damaged)s, and the complete copy (when it was not used yet) is at %(partial)s.',
    'unreachable': 'The repair of %(path)s is not finished, and its folder cannot be reached now (%(why)s), so '
                   'it is not known what is where: the damaged file %(damaged)s, and the complete copy (when it '
                   'was not used yet) is at %(partial)s. Connect the drive (or start WSL) and try again.',
    'stuck': 'The repair of %(path)s stopped half way (%(why)s). The damaged file is %(held)s. The complete copy is '
             '%(partial)s.',
    'other-file': 'Another file is at %(path)s now, so it was left alone (%(why)s). The damaged file is '
                  '%(held)s. The complete copy is %(partial)s.',
    'name-taken': 'Another file took the name %(path)s. The damaged file is %(held)s. The complete copy is '
                  '%(partial)s.',
    'moved-away': 'There is no file at %(path)s any more, and the complete copy is gone too: the repair probably '
                  'finished, and the repaired file was moved, renamed or deleted since. Nothing was changed now. The '
                  'damaged file is %(held)s.',
    'repaired': '%(path)s is repaired, but the library list does not show the file yet, so its flag is not cleared: '
                'rescan its folder.',
    'index': '%(path)s is repaired, but the library list could not be updated (%(why)s), so its flag is not cleared.',
    'back': '%(path)s was not repaired: the damaged file is in its place. The library list does not show it yet: '
            'rescan its folder.',
}
RESULT_STATES = ('repaired', 'undone', 'put-back')  # what is left is the index: a scan may be needed first
FINISHED = ('repaired', 'index')  # the good file was put in place: no step that can move a file runs any more
UNSAVED = ' %s The app still treats this repair as open and does nothing else with the file. Try again later.'
ENDED = {'repaired': '%(path)s is repaired.', 'back': '%(path)s was not repaired: the damaged file is in its place.'}
AT_START = 'repairs-at-start'  # Library.dismiss_notice: the result of the look at the start was seen
SEVERAL = 'several'  # the code of a look at the start that ended differently for several repairs
NOT_RUN = ('busy', 'unsupported', 'unsafe')  # codes of a last step that was refused before it did anything
FLAG_CLEARED = 'Its "Changed on disk" flag is cleared. ' + RESTART_COMFYUI
STAYS_OPEN = ' The repair stays open.'
FORGOTTEN = ('Its old re-check result and SHA-256 were taken out of the library list, so that nothing says that it is '
             'the damaged file or the good one: the app hashes it again as it is.')


class DonorGone(ValueError):
    """The chosen healthy copy cannot be used any more, and there are others: look the copies up again."""
    code = 'donor-gone'


def volume(folder: str):
    """The number of the volume a folder is on (Windows: it stays the same after a restart), else None."""
    return backups.volume_of(folder) if fsops.IS_WINDOWS else None


# ------------------------------------------------------------------ the record

def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _pm(side: str):
    """The path rules of a side."""
    return posixpath if side == 'wsl' or not fsops.IS_WINDOWS else ntpath


def _good_record(r) -> bool:
    """A record this version can act on: every field there with its type, and the partial's own name. path is spelled
    as in the library list (the folder of a source can hold '//' or, on Windows, '/'); partial is normalised."""
    if not isinstance(r, dict):
        return False
    texts = ('distro', 'root_id', 'root_path', 'key', 'path', 'real_path', 'partial', 'holding', 'donor')
    if not all(isinstance(r.get(k), str) and '\0' not in r[k] for k in texts):
        return False
    if not isinstance(r.get('id'), str) or not fsops.OP_ID.match(r['id']) or not isinstance(r.get('nonce'), str) \
            or not fsops.NONCE.match(r['nonce']) or r.get('side') not in ('win', 'wsl'):
        return False
    if any(not isinstance(r.get(k), str) or not fsops.HEX64.match(r[k]) for k in ('expected', 'found')) \
            or r['expected'] == r['found']:
        return False
    part = r.get('partial_ident')
    if not fsops._ident_ok(r.get('ident')) or not fsops._ident_ok(part) \
            or not (part.get('gen') is None or _is_int(part.get('gen'))):
        return False
    others = r.get('others', [])
    if not isinstance(others, list) or not all(isinstance(x, str) for x in others):
        return False
    if not _is_int(r.get('size')) or not _is_num(r.get('mtime')) or not _is_num(r.get('time')) \
            or not (r.get('volume') is None or _is_int(r['volume'])):
        return False
    if not isinstance(r.get('keys'), list) or not all(isinstance(k, str) for k in r['keys']):
        return False
    result = r.get('result')
    if not isinstance(result, dict) or not all(isinstance(result.get(k), str)
                                               for k in ('state', 'why', 'held', 'partial')):
        return False
    if result['state'] not in TEXTS and result['state'] not in RESULT_STATES:
        return False
    pm = _pm(r['side'])
    partial, path = (pm.normcase(pm.normpath(r[k])) for k in ('partial', 'path'))
    return bool(r['path'] and r['holding'] and fsops.PARTIAL.search(r['partial'])
                and partial.startswith(path + pm.normcase(fsops.REPAIR_SUFFIX)))


def _parse(raw: bytes) -> list:
    try:
        data = json.loads(raw.decode('utf-8'))
    except (ValueError, RecursionError):
        raise ValueError('it is not JSON')
    if not isinstance(data, dict) or not _is_int(data.get('version')):
        raise ValueError('it is not a list of repairs')
    if data['version'] > VERSION:
        raise ValueError('it was written by a newer version of the app')
    records = data.get('repairs')
    if data['version'] != VERSION or not isinstance(records, list) or not all(_good_record(r) for r in records) \
            or len({r['id'] for r in records}) != len(records):
        raise ValueError('a record in it is not valid')
    return records


class RepairStore:
    """repairs.json, after backups.BackupStore: read once at start, every write atomic and flushed with the previous
    content kept as repairs.json.bak first. A file that cannot be read, is damaged or was written by a newer version is
    never written over: read_only, and no repair starts. All methods are thread-safe."""

    def __init__(self, folder) -> None:
        self._path = Path(folder) / STORE_NAME
        self._bak = self._path.with_name(STORE_NAME + '.bak')
        self._lock = threading.RLock()
        self._records: dict = {}
        self._raw: bytes | None = None
        self._state, self._detail = 'missing', ''
        self._load()

    def _load(self) -> None:
        for attempt in range(backups.READ_TRIES):
            try:
                raw = self._path.read_bytes()
                break
            except FileNotFoundError:
                if not os.path.lexists(self._path):
                    return
                self._detail = 'It is a link that leads nowhere.'
            except OSError as e:
                self._detail = 'It cannot be read right now (%s).' % e
            if attempt + 1 < backups.READ_TRIES:
                time.sleep(backups.READ_DELAY)
        else:
            self._state = 'unreadable'
            log.warning('%s: %s', STORE_NAME, self._detail)
            return
        try:
            self._records = {r['id']: r for r in _parse(raw)}
        except ValueError as e:
            self._state = 'damaged'
            self._detail = 'It is damaged or not from this version (%s). It was not changed.' % e
            log.warning('%s cannot be used: %s', self._path, e)
            return
        self._raw, self._state, self._detail = raw, 'ok', ''

    @property
    def read_only(self) -> bool:
        return self._state in ('unreadable', 'damaged')

    def status(self) -> dict:
        """{'state': ok|missing|unreadable|damaged, 'detail', 'read_only', 'path'}."""
        with self._lock:
            return {'state': self._state, 'detail': self._detail, 'read_only': self.read_only,
                    'path': str(self._path)}

    def __bool__(self) -> bool:
        return bool(self._records)

    def all(self) -> list:
        with self._lock:
            return [dict(r) for r in self._records.values()]

    def get(self, rid: str) -> dict | None:
        with self._lock:
            r = self._records.get(rid)
            return dict(r) if r else None

    def put(self, record: dict) -> None:
        """Write one record to the disk. ValueError when it cannot be: nothing changes then."""
        if not _good_record(record):
            raise ValueError('The record of the repair is not valid.')
        with self._lock:
            self._save(dict(self._records, **{record['id']: json.loads(json.dumps(record))}))

    def update(self, record: dict) -> None:
        """put() for a record that is there: it counts in memory also when it cannot be written (ValueError)."""
        try:
            self.put(record)
        except ValueError:
            with self._lock:
                self._records = dict(self._records, **{record['id']: dict(record)})
            raise

    def remove(self, rid: str) -> None:
        """Take one record off the disk. ValueError when that cannot be written: it stays in memory too, and with it
        everything an open repair stops."""
        with self._lock:
            if rid in self._records:
                self._save({k: r for k, r in self._records.items() if k != rid})

    def _save(self, records: dict) -> None:
        if self.read_only:
            raise ValueError(STORE_BAD % (self._path, self._detail))
        raw = (json.dumps({'version': VERSION, 'repairs': list(records.values())}, indent=1, sort_keys=True)
               + '\n').encode('utf-8')
        try:
            if self._raw is not None:  # the previous content first: without it nothing is written
                config._write_atomic(self._bak, self._raw)
            config._write_atomic(self._path, raw)
        except OSError as e:
            log.exception('could not save %s', STORE_NAME)
            raise ValueError('The list of open repairs could not be saved (%s).' % (e.strerror or e))
        if fsops.IS_WINDOWS:  # the replace itself: flushing the file writes the drive's log of names (NTFS)
            try:
                fsops._patient(lambda: fsops._flush_file(str(self._path)), str(self._path))
            except (OSError, fsops.OpError) as e:
                log.warning('%s was written but could not be flushed: %s', STORE_NAME, e)
        fsops._sync_folder(str(self._path.parent))
        self._raw, self._state, self._detail = raw, 'ok', ''
        self._records = records


# ------------------------------------------------------------------ what an open repair stops

def _forms(lib, side: str, path: str, real: str) -> set:
    """The physical forms of a file (batch.physical), without a look at the disk."""
    distros = batch._distros(lib)
    out = {batch.physical(side, p, distros, long_names=False) for p in (path, real)}
    out.discard(('', ''))
    return out


def _record_forms(lib, rec: dict) -> set:
    return _forms(lib, rec['side'], rec['path'], rec['real_path'])


def _twins(lib, forms: set) -> list:
    """The index rows that are this very file, spelled from Windows or from WSL, or a link to it (light rows)."""
    return [r for r in lib._index.light_rows() if _forms(lib, r['side'], r['path'], r['real_path']) & forms]


def refusal_for(lib, row: dict) -> str:
    """Why nothing may act on this row ('' = no open repair of it)."""
    if not lib._repairs:
        return ''
    forms = _forms(lib, row['side'], row['path'], row.get('real_path') or '')
    return OPEN if any(row.get('key') in r['keys'] or _record_forms(lib, r) & forms for r in lib._repairs.all()) else ''


def entry_refusal(lib, entry: dict) -> str:
    """Why this holding entry may not be restored or emptied: it is an open repair's."""
    nonce = entry.get('nonce')
    return OPEN_ENTRY if nonce and any(r['nonce'] == nonce for r in lib._repairs.all()) else ''


def check_roots(lib, new) -> None:
    """ValueError when these settings drop, turn off or move a source with an open repair. The Downloads inbox is not
    among the sources of the settings: see check_inbox."""
    for rec in lib._repairs.all():
        if rec['root_id'] == inbox.ROOT_ID:
            continue
        now = lib._root_by_id(rec['root_id'])
        if now is None or not now.enabled:
            continue
        then = next((r for r in new.roots if r.id == rec['root_id']), None)
        if then is None or not then.enabled or (then.side, then.path) != (now.side, now.path):
            raise ValueError(OPEN_ROOT % now.label)


def check_inbox(lib) -> None:
    """ValueError when the inbox may not be turned off or moved: a repair of a file in it is open."""
    if any(rec['root_id'] == inbox.ROOT_ID for rec in lib._repairs.all()):
        raise ValueError(OPEN_ROOT % inbox.ROOT_LABEL)


def keep_keys(lib) -> list:
    """The rows no scan and no distro change may drop."""
    return sorted({k for r in lib._repairs.all() for k in [r['key']] + r['keys']})


def sync_blocks(lib) -> None:
    """The files of the open repairs stay out of the hash queue and the re-check, for as long as they are open."""
    want = set()
    for rec in lib._repairs.all():
        want.add((rec['side'], rec['real_path']))
        want |= {(r['side'], r['real_path']) for r in _twins(lib, _record_forms(lib, rec))}
    with lib._repair_lock:
        have = lib._repair_blocks
        for real in want - have:
            lib._hash.release(*real, timeout=0)
        for real in have - want:
            lib._hash.unblock(*real)
        lib._repair_blocks = want


def open_list(lib) -> list:
    """See Library.repair_open. From memory only."""
    out = []
    for rec in sorted(lib._repairs.all(), key=lambda r: r['time']):
        if rec['id'] in lib._repair_busy:
            continue
        out.append({'id': rec['id'], 'name': _base(rec['side'], rec['path']), 'path': rec['path'],
                    'held_path': rec['result']['held'], 'text': _text(rec),
                    'state': 'unsaved' if rec['result'].get('unsaved') else rec['result']['state'],
                    'can_try': bool(lib._may_repair and not lib._closed)})
    return out


def _base(side: str, path: str) -> str:
    return _pm(side).basename(path)


def _text(rec: dict) -> str:
    res = rec['result']
    state = 'back' if res['state'] in ('undone', 'put-back') else res['state']
    looked = state not in ('waiting', 'unclear', 'busy', 'unreachable')
    text = TEXTS[state]
    if res.get('unsaved'):  # nothing is left to do but to take it off the list
        text = ENDED.get('repaired' if state in FINISHED else state, text) + UNSAVED % '%(unsaved)s'
    return text % {
        'unsaved': res.get('unsaved') or '',
        'damaged': 'was last seen in Holding: %s' % res['held'] if res['held'] else
                   'is in its place or in Holding (%s)' % rec['holding'],
        'path': rec['path'], 'why': res['why'] or 'no reason given',
        'held': 'in Holding: %s' % res['held'] if res['held'] else 'not in Holding',
        'partial': ('at %s' % res['partial'] if res['partial'] else 'not there any more') if looked else rec['partial']}


# ------------------------------------------------------------------ where a healthy copy can come from

def _row_to_repair(lib, key: str) -> dict:
    """The index row a repair of this file works on, or ValueError with the refusal. A WSL file under /mnt/<x> that is
    also listed on the Windows side is repaired there."""
    lib._refuse_if_inert()
    row = lib._index.get(key or '')
    if row is None:
        raise ValueError('That file is not in the library any more.')
    if not lib._may_repair:
        raise ValueError(NO_LOCK)
    st = lib._repairs.status()
    if st['read_only']:
        raise ValueError(STORE_BAD % (st['path'], st['detail']))
    if lib.index_rebuild_pending():
        raise ValueError(PENDING_REBUILD)
    found = _changed(lib, row)
    if not found:
        raise ValueError(refusal_for(lib, row) or NO_FLAG)
    row, why = _place_of(lib, row)
    if why:
        raise ValueError(why)
    return dict(row, found=found)


def _place_of(lib, row: dict, quick: bool = False) -> tuple:
    """(the row a repair of this one works on, with the expected SHA-256; why it cannot be repaired, '' = it can).
    quick: see Library._refusal."""
    out = dict(row, expected=row['sha256'])
    if row.get('is_link'):
        return out, LINK
    if row['side'] == 'wsl' and lib._mnt_to_win(row['real_path']):
        for r in _twins(lib, _forms(lib, 'wsl', row['path'], row['real_path'])):
            if r['side'] == 'win' and not r['is_link'] and same_stat(r['size'], r['mtime'], row['size'], row['mtime']):
                other = lib._index.get(r['key'])
                if other is not None and not lib._refusal(other, quick=quick):
                    return dict(other, expected=row['sha256']), ''
    return out, lib._refusal(row, quick=quick)


def cannot(lib, row: dict) -> str:
    """Why a repair of this file (a row or a record) would be refused, as far as that is known without a look at a
    drive ('' = not known to be). An open repair of it first."""
    return refusal_for(lib, row) or _place_of(lib, row, quick=True)[1]


def _changed(lib, row: dict) -> str:
    """The SHA-256 a valid 'changed' result found ('' = there is none)."""
    vres = verify.valid_result(row, lib._index.get_verify(row['side'], row['real_path']))
    found = (vres or {}).get('found') or ''
    return found if vres and vres['state'] == 'changed' and fsops.HEX64.match(found) and found != row['sha256'] else ''


def _look_at(lib, side: str, paths: list) -> dict:
    """{path: identity or None} as this side sees them now (WSL: one agent run)."""
    pm = posixpath if side == 'wsl' else os.path
    req = {'op': 'hold-plan', 'requests': [], 'idents': paths, 'roots': sorted({pm.dirname(p) for p in paths})}
    return lib._op(side, req)['idents'] if paths else {}


def _same_file(a, b) -> bool:
    return bool(a and b and a['ino'] and (a['dev'], a['ino']) == (b['dev'], b['ino']))


def _source_path(lib, side: str, row: dict) -> str:
    """The path of a library file as the damaged file's side reads it ('' = it cannot)."""
    path = row['real_path'] if row.get('is_link') else row['path']
    if row['side'] == side:
        return path
    if side == 'win':
        return lib._mnt_to_win(row['real_path'] or path)
    try:
        return lib._to_mnt(path)
    except ValueError:
        return ''


def _find(lib, row: dict) -> tuple:
    """(donors, why) for a row of _row_to_repair. donors: usable healthy copies in order, each with what repair_donors
    shows, 'read' (its path on the damaged file's side) and 'ident'; why: what to say when there is none."""
    side, sha, notes = row['side'], row['expected'], []
    mine = _forms(lib, side, row['path'], row['real_path'])
    taken, found, wsl_only = [mine], [], False
    for light in sorted(lib._index.light_rows(), key=lambda r: r['side'] != side):  # the names of its own side first
        if light['sha256'] != sha or light['size'] != row['size'] or not lib._hash_ok(light):
            continue
        root = lib._root_by_id(light['root_id'])
        if root is None or not root.enabled or root.kind == config.INBOX_KIND or root.id == inbox.ROOT_ID \
                or headers.in_backup(light['path']) or headers.in_backup(light['real_path']) \
                or (light['side'] == 'wsl' and not lib._active):
            continue
        forms = _forms(lib, light['side'], light['path'], light['real_path'])
        if any(forms & t for t in taken) or refusal_for(lib, light):
            continue
        full = lib._index.get(light['key'])
        flags = batch.problem_flags(lib, full) if full is not None else ['gone']
        if set(flags) - {'unsafe pickle'}:
            continue
        read = _source_path(lib, side, full)
        if not read:
            wsl_only = wsl_only or (side == 'win' and light['side'] == 'wsl')
            continue
        taken.append(forms)
        vres = verify.valid_result(full, lib._index.get_verify(full['side'], full['real_path']))
        checked = bool(vres and vres['state'] == 'ok')
        found.append({'id': 'lib:' + full['key'], 'kind': 'library', 'path': full['path'], 'source': root.label,
                      'side': full['side'], 'read': read, 'row': full, 'warnings':
                      ['The check for unsafe code marked this copy as dangerous, so the repaired file would be too.']
                      if 'unsafe pickle' in flags else [],
                      'status': 'Its last re-check was fine' if checked else
                      'It had the right SHA-256 when it was hashed',
                      'order': (full['side'] != side, not checked, root.kind == 'hf_cache', full['path'])})
    found.sort(key=lambda d: d['order'])
    seen = _look_at(lib, side, [row['path']] + [d['read'] for d in found])
    donors = [dict(d, ident=seen.get(d['read'])) for d in found
              if seen.get(d['read']) and seen[d['read']]['size'] == row['size']
              and not _same_file(seen[d['read']], seen.get(row['path']))]
    backup, note, looked = _from_backup(lib, row, seen.get(row['path']))
    if backup is not None:
        donors.append(backup)
    if note:
        notes.append(note)
    donors = [dict(d, failed=_gave_wrong(lib, d)) for d in donors]
    donors = [dict(d, status='%s · %s' % (GAVE_WRONG, d['status'])) if d['failed'] else d
              for d in sorted(donors, key=lambda d: d['failed'])]
    if wsl_only and not donors:
        notes.insert(0, WSL_ONLY)
    elif not donors:
        notes.insert(0, 'No healthy copy was found. Looked at: the other files of the library with the SHA-256 this '
                        'file should have%s.' % (', and the backup folder' if looked else ''))
    return donors, ' '.join(notes)


def _gave_wrong(lib, donor: dict) -> bool:
    """This very file did not give the expected contents to a repair in this run of the app."""
    then, now = lib._repair_failed.get(donor['id']), donor['ident']
    return bool(then) and all(then[k] == now[k] for k in ('size', 'mtime_ns', 'ino'))


def _from_backup(lib, row: dict, mine) -> tuple:
    """(donor or None, note, whether the backup folder was looked at) of the backup of these contents."""
    place = backups.current_place(lib)
    state = backups.connection(lib)
    if state == 'off':
        return None, 'No backup folder is chosen.', False
    if state not in backups.USABLE:
        return None, backups.LOOK[state], False
    item = backups.items(lib).get(row['expected'])
    if item is None:
        return None, 'There is no backup of this content.', True
    home = os.path.join(place['path'], item['folder'])
    path = os.path.join(home, item['name'])
    if item['state'] == 'missing' or item['size'] != row['size'] or not fsops._plain_dir(home) \
            or backups._plain_size(path) != row['size']:
        return None, 'The backup of this content is missing or has another size: run Check on it (Backup tab).', True
    read = path
    if row['side'] == 'wsl':
        try:
            read = lib._to_mnt(path)
            ident = _look_at(lib, 'wsl', [read])[read]
        except (ValueError, OpFailed):
            ident = None
        if ident is None or ident['size'] != row['size']:
            return None, backups.UNSEEN, True
    else:
        ident = _look_at(lib, 'win', [read])[read]
    if ident is None or _same_file(ident, mine):
        return None, 'The backup of this content cannot be used.', True
    warnings = []
    if item['state'] != 'ok':
        warnings.append('This backup was not found to be fine at its last check. It is compared with its SHA-256 while '
                        'it is copied, and only a copy that matches is used.')
    return {'id': 'backup:' + row['expected'], 'kind': 'backup', 'path': path, 'source': 'Backup', 'side': 'win',
            'status': BACKUP_STATUS.get(item['state'], 'Backup'), 'warnings': warnings, 'read': read, 'ident': ident,
            'row': None}, '', True


def donors(lib, key: str) -> dict:
    """See Library.repair_donors."""
    out = {'ok': False, 'refusal': '', 'file': None, 'donors': [], 'none_text': ''}
    try:
        row = _row_to_repair(lib, key)
        out['file'] = {k: row[k] for k in ('key', 'name', 'path', 'side', 'size')}
        found, why = _find(lib, row)
    except (ValueError, OpFailed) as e:
        out['refusal'] = getattr(e, 'message', None) or str(e)
        return out
    except Exception as e:  # never let a dialog crash
        log.exception('looking for a healthy copy failed')
        out['refusal'] = str(e) or 'Looking for a healthy copy failed.'
        return out
    out['donors'] = [dict({k: d[k] for k in ('id', 'kind', 'path', 'source', 'side', 'status', 'warnings')},
                          **({'failed': True} if d['failed'] else {})) for d in found]
    out.update(ok=True, none_text='' if found else why)
    return out


# ------------------------------------------------------------------ the plan

def _links_warning(lib, row: dict, nlink: int, ident: dict) -> str:
    """The damaged file has more names (hard links): only this one is repaired."""
    if nlink <= 1:
        return ''
    mine = _forms(lib, row['side'], row['path'], row['real_path'])
    same = [r['path'] for r in lib._index.light_rows()
            if r['side'] == row['side'] and r['size'] == row['size'] and not r['is_link']
            and not _forms(lib, r['side'], r['path'], r['real_path']) & mine][:MAX_LINKS_LOOK]
    seen = _look_at(lib, row['side'], [row['path']] + same)
    known = [p for p in same if _same_file(seen.get(p), seen.get(row['path']))]
    return ('This file has %d names on the disk (hard links). Only this name gets the good contents: the others keep '
            'the damaged ones%s.' % (nlink, ' (%s)' % ', '.join(known) if known else ''))


def _make_plan(lib, key: str, donor_id: str) -> dict:
    """The info dict of a repair (dry runs, nothing changes); ValueError or OpFailed with the refusal."""
    row = _row_to_repair(lib, key)
    found, why = _find(lib, row)
    donor = next((d for d in found if d['id'] == donor_id), None)
    if donor is None:
        if found:
            raise DonorGone(DONOR_GONE)
        raise ValueError(('That healthy copy cannot be used any more. %s' % why).strip())
    side = row['side']
    pm = posixpath if side == 'wsl' else os.path
    req = {'op': 'repair-stage', 'path': row['path'], 'roots': lib._action_roots(side),
           'all_roots': lib._all_roots(side), 'expect_size': row['size'], 'expect_mtime': row['mtime'],
           'donor': donor['read'], 'donor_roots': [pm.dirname(donor['read'])], 'expected': row['expected'],
           'found': row['found'], 'holding': lib._holding_override(side), 'root_id': row['root_id'],
           'op_id': os.urandom(6).hex()}
    got = lib._op(side, dict(req, dry_run=True))
    if side == 'wsl':
        problem = lib._win_holding_problem(got['holding'], create=False)
        if problem:
            raise OpFailed('unsafe', problem)
    req.update(ident=got['ident'], donor_ident=got['donor_ident'])
    warnings = list(donor['warnings'])
    links = _links_warning(lib, row, got['nlink'], got['ident'])
    if links:
        warnings.append(links)
    if side == 'wsl' and not wsl.mnt_to_win(row['path']):
        short = wslhost.shortfall(row['size'], lib._wsl_host())
        if short:
            warnings.append(short)
    root = lib._root_by_id(row['root_id'])
    return {'op': OP, 'kind': OP, 'side': side, 'row': row, 'root': root, 'name': row['name'], 'target': row['path'],
            'req': req, 'donor': donor, 'holding': got['holding'], 'size': row['size'], 'free': got['free'],
            'warnings': warnings, 'cross': False, 'partials': [got['partial']],
            'files': [{'path': row['path'], 'size': row['size'], 'model': True, 'ident': got['ident']}],
            'log': {'donor': donor['path'], 'holding': got['holding']}}


def _sign(lib, info: dict, key: str, donor_id: str) -> str:
    req = info['req']
    inputs = {'op': OP, 'key': key, 'donor': donor_id, 'path': info['donor']['path'], 'expected': req['expected'],
              'found': req['found'], 'donor_ident': req['donor_ident'], 'holding': info['holding']}
    return lib._fingerprint(info, inputs)


def plan(lib, key: str, donor_id: str) -> dict:
    """See Library.repair_plan."""
    out = {'ok': False, 'refusal': '', 'from': '', 'target': '', 'holding': '', 'size': 0, 'free': None, 'warnings': [],
           'steps': [], 'fingerprint': '', 'code': ''}
    try:
        info = _make_plan(lib, key, donor_id)
    except (ValueError, OpFailed) as e:
        out['refusal'] = getattr(e, 'message', None) or str(e)
        out['code'] = getattr(e, 'code', '')
        return out
    except Exception as e:
        log.exception('planning a repair failed')
        out['refusal'] = str(e) or 'Planning the repair failed.'
        return out
    out.update({'ok': True, 'from': info['donor']['path'], 'target': info['target'], 'holding': info['holding'],
                'size': info['size'], 'free': info['free'], 'warnings': info['warnings'],
                'steps': [STEPS[0], STEPS[1] % info['holding'], STEPS[2]],
                'fingerprint': _sign(lib, info, key, donor_id)})
    return out


# ------------------------------------------------------------------ running

def _set_slot_free(lib, **status) -> None:
    with lib._lock:
        lib._act.update(running=False, phase='', **status)


def _run_in_slot(lib, name: str, target, args) -> None:
    """Start a worker in the action slot this thread has taken."""
    t = threading.Thread(target=target, args=(lib,) + args, name='ml-action', daemon=True)
    lib._act_thread = t
    t.start()


def start(lib, key: str, donor_id: str, fingerprint: str | None) -> None:
    """See Library.repair. The plan is made again while no other action or scan can start."""
    from .service import PlanChanged
    lib._refuse_if_inert()
    if not fingerprint:
        raise ValueError('Confirm the plan first: a repair needs the fingerprint of the plan you were shown.')
    lib._check_idle()
    row = lib._index.get(key or '')
    if not lib._take_slot(OP, (row or {}).get('name') or ''):
        lib._check_idle()
        raise ValueError('Another file action is running: wait for it to finish.')
    try:
        with lib._lock:
            lib._act['phase'] = 'check'
        try:
            info = _make_plan(lib, key, donor_id)
        except OpFailed as e:
            raise ValueError(e.message)
        if _sign(lib, info, key, donor_id) != fingerprint:
            raise PlanChanged()
        _run_in_slot(lib, info['name'], _worker, (info,))
    except BaseException:
        _set_slot_free(lib)
        raise


def _end(lib, ok: bool, message: str, code: str, result: dict | None, key: str | None, **more) -> None:
    """The status after a repair, a look at one, or its end. more: further keys of `last`."""
    result = result or {}
    last = {'op': OP, 'ok': ok, 'code': code, 'message': message, 'time': time.time(), 'key': key if ok else None,
            'from_key': key, 'holding_id': result.get('holding_id') or '', 'held_path': result.get('held') or '',
            **more}
    _set_slot_free(lib, message=message if ok else '', error='' if ok else message, error_code=code, last=last)


def _worker(lib, info: dict) -> None:
    ok, message, code, result = False, '', 'os', None
    try:
        ok, message, code, result = lib._run_one(info)
        if ok:
            code = (result or {}).get('code') or ''
        else:  # what a failed repair left in Holding
            result = info.get('left')
    finally:
        _end(lib, ok, message, code, result, info['row']['key'])
        lib._start_pickle_check()
        lib._release_index()


def do_repair(lib, info: dict) -> tuple:
    """The _do_ step of a repair: (result, message), or OpFailed. _run_one holds the damaged file out of the hash queue;
    its other rows are held out here."""
    row, held_out = info['row'], []
    with batch._pinned(lib, lib._active):
        try:
            for r in _twins(lib, _forms(lib, row['side'], row['path'], row['real_path'])):
                real = (r['side'], r['real_path'])
                if real != (row['side'], row['real_path']) and real not in held_out:
                    held_out.append(real)
                    if not lib._hash.release(*real, timeout=_release_timeout()):
                        raise OpFailed('busy', 'The file is still being hashed: try again in a moment.')
            return _stage_and_swap(lib, info)
        finally:
            sync_blocks(lib)
            for real in held_out:
                lib._hash.unblock(*real)


def _release_timeout() -> float:
    from . import service
    return service.HASH_RELEASE_TIMEOUT


def _stage_and_swap(lib, info: dict) -> tuple:
    side, row, donor = info['side'], info['row'], info['donor']
    req = lib._ready_holding(side, info['req'], info['holding'])
    with lib._lock:
        lib._act.update(phase='check', done=0, total=3 * int(row['size']), _base=0)
    try:
        if donor['kind'] == 'backup':
            backups.need_usable(lib, backups.current_place(lib))
        got = lib._tracked_copy(side, req)
    except OpFailed as e:
        raise _stage_failed(lib, donor, e)
    if got.get('result') == 'healthy':
        return _healthy(lib, info, got)
    if got.get('result') != 'staged':
        raise OpFailed('unclear', 'The copy gave no clear answer. The file itself was not touched yet.')
    stopped = backups._stopped(lib)
    if stopped:
        raise OpFailed('cancelled', '%s %s%s' % (stopped, NOT_TOUCHED, _drop_staged(lib, side, req, got)))
    lib._repair_busy.add(req['op_id'])
    try:
        try:
            rec = _new_record(lib, info, req, got)
            lib._repairs.put(rec)
        except Exception as e:
            log.exception('the record of a repair could not be written')
            raise OpFailed('os', 'Not repaired: %s %s%s' % (e, NOT_TOUCHED, _drop_staged(lib, side, req, got)))
        lib._bump_extra()
        with lib._lock:
            lib._act['phase'] = 'place'
        lib._repair_failed.pop(donor['id'], None)
        result, message = _look(lib, rec, fresh=True, info=info)
        notes = [MAYBE_MEMORY] if not got.get('uncached') and result['state'] == 'repaired' else []
        return result, ' '.join([message] + notes)
    finally:
        lib._repair_busy.discard(req['op_id'])
        lib._bump_extra()


def _new_record(lib, info: dict, req: dict, got: dict) -> dict:
    side, row = info['side'], info['row']
    twins = _twins(lib, _forms(lib, side, row['path'], row['real_path']))
    return {'id': req['op_id'], 'nonce': os.urandom(16).hex(), 'side': side,
            'distro': lib._active if side == 'wsl' else '',
            'volume': volume(os.path.dirname(row['path'])) if side == 'win' else None, 'root_id': row['root_id'],
            'root_path': info['root'].path, 'key': row['key'], 'keys': [r['key'] for r in twins], 'path': row['path'],
            'real_path': row['real_path'], 'expected': req['expected'], 'found': req['found'], 'ident': got['ident'],
            'size': int(row['size']), 'mtime': row['mtime'], 'partial': got['partial'],
            'partial_ident': got['partial_ident'], 'holding': info['holding'], 'donor': info['donor']['path'],
            'others': list(got.get('others') or []), 'time': time.time(),
            'result': {'state': 'waiting', 'why': '', 'held': '', 'partial': got['partial']}}


def _stage_failed(lib, donor: dict, e: OpFailed) -> OpFailed:
    """The refusal of the long part, in the words of a repair. That part only reads the damaged file."""
    code, text = e.code, e.message
    if donor['kind'] == 'backup' and backups.connection(lib) not in backups.USABLE:
        return OpFailed('not_connected', 'The backup drive is not connected. %s %s' % (NOT_TOUCHED, text))
    if code == 'repair-donor':
        lib._repair_failed[donor['id']] = donor['ident']
        text += '%s The copy that was used: %s. %s' % (
            '' if text.endswith('.') else '.', donor['path'],
            'Run Check on that copy in the Backup tab, or choose another one.' if donor['kind'] == 'backup' else
            'Choose another healthy copy.')
    if NOT_TOUCHED not in text:
        text += ('' if text.endswith('.') else '.') + ' ' + NOT_TOUCHED
    return OpFailed(code, text)


def _drop_staged(lib, side: str, req: dict, got: dict) -> str:
    """Remove the staged copy of a repair that stops before its record is written. A note when it stays."""
    who = got['partial_ident']
    ask = {'op': 'cleanup-partial', 'path': got['partial'], 'roots': req['roots'], 'dev': who['dev'], 'ino': who['ino']}
    if who.get('gen') is not None:
        ask['gen'] = who['gen']
    try:
        lib._op(side, ask)
    except OpFailed as e:
        log.warning('could not remove the staged copy %s: %s', got['partial'], e.message)
        return ' The complete copy is still at %s (%s).' % (got['partial'], e.message)
    return ''


def _healthy(lib, info: dict, got: dict) -> tuple:
    """The damaged file reads as it should now: nothing was written. The flag goes when the read came from the disk."""
    message = 'The file reads correctly now, so nothing was changed.'
    if got.get('uncached_file'):
        rec = {'side': info['side'], 'path': info['row']['path'], 'real_path': info['row']['real_path'],
               'expected': info['req']['expected'], 'found': info['req']['found']}
        try:
            _index_step(lib, rec, got, healthy=True)
        except Exception as e:
            log.exception('the re-check result could not be updated')
            message += ' Its flag could not be cleared (%s): press Hash again on the Problems tab.' % e
    else:
        message += ' ' + MAYBE_MEMORY + ' Press Hash again on the Problems tab later.'
    return {'code': 'healthy', 'path': info['row']['path'], 'state': 'healthy'}, message + \
        ' A file that reads wrong once and right later points to trouble with the memory or the drive.'


# ------------------------------------------------------------------ the short part, and the look at an open repair

def _unreachable(lib, rec: dict) -> str:
    """Why the place of this record cannot be looked at now ('' = it can)."""
    if rec['side'] == 'wsl':
        if not lib._active:
            return 'WSL did not answer' if lib._unanswered else 'WSL is not available'
        if rec['distro'] != lib._active:
            return 'it is in the WSL distro %s, and the app uses %s' % (rec['distro'], lib._active)
        return ''
    if rec['volume'] is not None:
        try:
            if volume(os.path.dirname(rec['path'])) != rec['volume']:
                return 'another drive is at its place'
        except OSError as e:
            return e.strerror or str(e)
    return ''


def _swap(lib, rec: dict, fresh: bool = False, stop: bool = False) -> dict:
    """fsops repair-swap (or repair-stop) for this record, on its side. OpFailed: nothing is known; when its code is
    in NOT_RUN, nothing was done either."""
    side = rec['side']
    req = {'op': 'repair-stop' if stop else 'repair-swap', 'fresh': fresh, 'root_id': rec['root_id'],
           'others': rec.get('others') or [], 'not_placed': bool(rec['result'].get('not_placed')),
           'roots': [rec['root_path']], 'all_roots': sorted({rec['root_path'], *lib._all_roots(side)})}
    req.update({k: rec[k] for k in ('path', 'partial', 'ident', 'partial_ident', 'holding', 'nonce', 'expected',
                                    'found')})
    if side == 'wsl':
        problem = lib._win_holding_problem(rec['holding'], create=True)
        if problem:
            raise OpFailed('unsafe', problem)
    got = lib._op(side, req, track=not fresh)
    if not isinstance(got, dict) or got.get('result') not in ('repaired', 'undone', 'put-back', 'name-taken',
                                                              'other-file', 'moved-away', 'stuck', 'unreachable',
                                                              'unclear', 'stopped'):
        raise OpFailed('unclear', 'no clear answer')
    return got


def _keep(lib, rec: dict, state: str, why: str = '', held: str | None = None, partial: str | None = None,
          out: dict | None = None) -> None:
    """The repair stays open: what is known of it goes into its record (best effort: the record itself is there). held
    and partial None: nothing was looked at, so what an earlier look found stays."""
    before = rec['result']
    rec['result'] = {'state': state, 'why': str(why)[:500], 'held': before['held'] if held is None else held,
                     'partial': before['partial'] if partial is None else partial,
                     'holding_id': (out or before).get('holding_id') or '',
                     'not_placed': bool(before.get('not_placed'))}
    if out is not None:
        rec['result'].update(size=out.get('size'), mtime=out.get('mtime'))
    _update(lib, rec)


def _update(lib, rec: dict) -> None:
    try:
        lib._repairs.update(rec)
    except ValueError as e:
        log.warning('the record of the repair of %s could not be updated: %s', rec['path'], e)


def _look(lib, rec: dict, fresh: bool = False, info: dict | None = None) -> tuple:
    """Run the short part for this record and act on what it says: (result, message) when the file is repaired, else
    OpFailed. The record goes only when the library list is right again. A repair that is known to have ended (FINISHED,
    or only its record could not be removed) never runs that part again: it could undo what the user did since."""
    if rec['result'].get('unsaved'):
        return _look_ended(lib, rec, info)
    why = _unreachable(lib, rec)
    if rec['result']['state'] in FINISHED:
        return _look_finished(lib, rec, why, info)
    if why:
        _keep(lib, rec, 'unreachable', why)
        raise OpFailed('unclear', _text(rec))
    known = bool(rec['result'].get('not_placed'))  # the last step is known to have failed
    try:
        if known:  # this run may do it, and be cut off: the disk must not go on saying that it was not done
            rec['result'] = dict(rec['result'], state='waiting', not_placed=False)
            _update(lib, rec)
            out = _swap(lib, dict(rec, result=dict(rec['result'], not_placed=True)), fresh)
        else:
            out = _swap(lib, rec, fresh)
    except OpFailed as e:
        rec['result']['not_placed'] = known and e.code in NOT_RUN
        gone = e.code == 'unsupported' and rec['side'] == 'wsl'
        state = 'busy' if e.code == 'busy' else 'unreachable' if gone else 'unclear'
        _keep(lib, rec, state, e.message)
        raise OpFailed('unclear', _text(rec))
    state, held, partial = out['result'], out.get('held') or '', out.get('partial') or ''
    log.info('repair of %s: %s (%s)', rec['path'], state, out.get('why') or '')
    rec['result']['not_placed'] = bool(out.get('not_placed'))
    if not held and out.get('unsure'):  # it was not seen, which does not mean that it is not there
        held = rec['result']['held']
    if state in ('unreachable', 'unclear'):  # not enough was seen: what the record says stays
        _keep(lib, rec, state, out.get('why') or '')
        _result(rec, info)
        raise OpFailed('unclear', _text(rec))
    if held:
        lib._remember_holdings(rec['side'], [rec['holding']])
    _keep(lib, rec, state, out.get('why') or '', held, partial, out)
    result = _result(rec, info)
    if state in RESULT_STATES:
        return _settle(lib, rec, out, result)
    text = _text(rec)
    if (state == 'name-taken' and held and not partial) or state == 'moved-away':  # nothing is left to do
        raise OpFailed(state, text + ' Rescan its folder.' + _close_unknown(lib, rec))
    if state == 'other-file' and not held and not partial:  # changed by another program before it was touched
        raise OpFailed('changed', 'Not repaired: %s was changed by another program meanwhile, so it was left alone. '
                                  'Rescan its folder.%s' % (rec['path'], _close_unknown(lib, rec)))
    raise OpFailed({'name-taken': 'name-taken', 'stuck': 'stuck', 'other-file': 'stuck'}.get(state, 'unclear'), text)


def _result(rec: dict, info: dict | None) -> dict:
    """What the action log and `last` get of this repair, from its record; info['left'] has it for a failure."""
    res = rec['result']
    result = {'state': res['state'], 'path': rec['path'], 'held': res['held'], 'holding': rec['holding'],
              'holding_id': res.get('holding_id') or '', 'from': rec['donor']}
    if info is not None:
        info['left'] = result
    return result


def _look_finished(lib, rec: dict, why: str, info: dict | None) -> tuple:
    """The good file is known to have been put in place: only the library list is left (_settle)."""
    res = rec['result']
    result = _result(rec, info)
    if why:
        raise OpFailed('index', '%s is repaired, but the library list cannot be updated now (%s).' % (rec['path'], why))
    out = {'result': 'repaired', 'size': res.get('size'), 'mtime': res.get('mtime'),
           'holding_id': res.get('holding_id'), 'partial': res['partial']}
    _keep(lib, rec, 'repaired', out=out)
    return _settle(lib, rec, out, result)


def _look_ended(lib, rec: dict, info: dict | None) -> tuple:
    """Nothing is left of this repair but its record, which could not be removed."""
    result, state = _result(rec, info), rec['result']['state']
    if _close(lib, rec):
        raise OpFailed('os', _text(rec))
    text = _text(rec) if state in ('name-taken', 'moved-away', 'other-file') else \
        ENDED['repaired' if state in FINISHED else 'back'] % rec
    if state in FINISHED:
        return result, text
    raise OpFailed({'name-taken': 'name-taken', 'moved-away': 'moved-away', 'other-file': 'changed'}.get(state, 'os'),
                   text)


def _settle(lib, rec: dict, out: dict, result: dict) -> tuple:
    """repaired, undone or put-back: the library list first, then the record."""
    state, partial = out['result'], out.get('partial') or ''
    with lib._lock:
        lib._act['phase'] = 'record'
    left = ' The complete copy is still at %s and could not be removed.' % partial if partial else ''
    try:
        done = _index_step(lib, rec, out)
    except Exception as e:
        log.exception('the library list could not be updated after a repair')
        if state == 'repaired':
            _keep(lib, rec, 'index', str(e), result['held'], partial, out)
        raise OpFailed('index', _text(rec) + left)
    text = _text(rec)
    if done:
        left += _close(lib, rec)
    if state == 'repaired':
        where = ' The damaged file is in Holding (%s) until you empty it yourself.' % rec['holding'] \
            if result['held'] else ''
        if out.get('unsure'):
            where = ' It is not known whether the damaged file is in Holding (%s)%s: %s.' % (
                rec['holding'], ', where it was last seen: %s' % result['held'] if result['held'] else '',
                out['unsure'])
        if not done:
            return result, text + where + left
        return result, 'Repaired from %s.%s %s%s' % (rec['donor'], where, RESTART_COMFYUI, left)
    why = out.get('why') or 'it was stopped'
    code = out.get('code') or 'os'
    raise OpFailed('os' if code == 'put-back' else code,
                   'Not repaired: %s%s %s%s' % (why, '' if why.endswith('.') else '.', IN_PLACE, left))


def _close(lib, rec: dict) -> str:
    """Take the record of an ended repair off the list: ''. When that cannot be written, the record stays, in memory
    too: the file must not be renamed or moved in the app while the disk still says that a repair of it is open. Then
    the text for the message; Try again, a scan and the next start try once more."""
    try:
        lib._repairs.remove(rec['id'])
    except ValueError as e:
        log.warning('the ended repair of %s stays in the list: %s', rec['path'], e)
        rec['result'] = dict(rec['result'], unsaved=str(e))
        try:
            lib._repairs.update(rec)
        except ValueError:
            pass
        return UNSAVED % e
    rec['result'].pop('unsaved', None)
    if rec['root_id'] == inbox.ROOT_ID:
        inbox.drop_rows_when_off(lib)
    return ''


def _close_unknown(lib, rec: dict) -> str:
    """_close() of a repair whose file has another file's contents, or none, now: the old re-check result must not be
    accepted for them. When that cannot be written the repair stays open."""
    try:
        _forget(lib, rec)
    except Exception as e:
        log.exception('the old re-check result could not be dropped')
        return ' The library list could not be updated (%s).%s' % (e, STAYS_OPEN)
    return _close(lib, rec)


def _forget(lib, rec: dict) -> list:
    """It is not known what the file holds: its SHA-256 and its re-check result go, for all its rows, so "Accept the
    new contents" cannot store the hash of the damaged contents for others. Returns the keys; raises when it cannot be
    written."""
    rows = _twins(lib, _record_forms(lib, rec))
    lib._index.forget_contents({(rec['side'], rec['real_path'])} | {(r['side'], r['real_path']) for r in rows})
    lib._bump_extra()
    return [r['key'] for r in rows]


def _index_step(lib, rec: dict, out: dict, healthy: bool = False) -> bool:
    """Make the library list say what is true, for every row of the file whose size and time are the ones it has on the
    disk (out): the expected SHA-256, and 'ok' for a repaired file or 'changed' for one that has its damaged contents.
    False: no row shows the file as it is, so a scan has to list it first. Raises when a write did not go through."""
    good = healthy or out['result'] == 'repaired'
    expected, found = rec['expected'], rec['expected'] if good else rec['found']
    keys = []
    for light in _twins(lib, _forms(lib, rec['side'], rec['path'], rec['real_path'])):
        if not same_stat(light['size'], light['mtime'], out['size'], out['mtime']):
            continue
        row = lib._index.get(light['key'])
        real = (row['side'], row['real_path'])
        if row['sha256'] != expected or not verify.hash_is_current(row):
            if not lib._index.set_hash(*real, expected, row['size'], row['mtime']):
                raise RuntimeError('the SHA-256 of %s was not taken' % row['path'])
        if not lib._index.put_verify(*real, row['size'], row['mtime'], expected, found, 'ok' if good else 'changed'):
            raise RuntimeError('the re-check result of %s was not taken' % row['path'])
        keys.append(row['key'])
    if good and keys:
        lib._index.forget_pickle(keys)
    if keys:
        lib._bump_extra()
        return True
    return not healthy and lib._root_by_id(rec['root_id']) is None  # its source is gone: there is no list to correct


def after_scan(lib, read: set) -> None:
    """At the end of a scan: finish the repairs that only waited for the list. read: the sources seen completely."""
    for rec in lib._repairs.all():
        res = rec['result']
        if rec['id'] in lib._repair_busy or not lib._may_repair:
            continue
        if res.get('unsaved'):
            _close(lib, rec)
            continue
        if not _is_int(res.get('size')) or not _is_num(res.get('mtime')) \
                or res['state'] not in RESULT_STATES + ('index',) or _unreachable(lib, rec):
            continue
        out = {'result': 'repaired' if res['state'] == 'index' else res['state'], 'size': res['size'],
               'mtime': res['mtime']}
        try:
            done = _index_step(lib, rec, out)
        except Exception:
            log.exception('the library list could not be updated for the repair of %s', rec['path'])
            continue
        if not done and rec['root_id'] in read:
            done = not _still_so(rec, out)  # changed, moved or deleted since: the scan has what is there now
        if done:
            log.info('the repair of %s is finished', rec['path'])
            _close(lib, rec)
    sync_blocks(lib)
    lib._bump_extra()


def _still_so(rec: dict, out: dict) -> bool:
    """The file still has the size and time it had after the repair. Only told for a file this process can look at."""
    if rec['side'] == 'wsl' and fsops.IS_WINDOWS:
        return False  # the scan has just listed it with other values, or not at all
    try:
        st = os.stat(rec['path'])
    except OSError:
        return False
    return same_stat(st.st_size, st.st_mtime, out['size'], out['mtime'])


# ------------------------------------------------------------------ after a crash, Try again, Stop tracking

def take_at_start(lib) -> bool:
    """(In Library.__init__, before any other thread.) Open repairs of an earlier run: nothing else acts, scans or reads
    the inbox before they have been looked at."""
    if not lib._may_repair or not lib._repairs:
        return False
    lib._repair_busy = {r['id'] for r in lib._repairs.all()}
    return lib._take_slot(OP, 'an unfinished repair')


def recover(lib) -> None:
    """The worker of take_at_start. What it found is said like the result of an action."""
    looked = []
    try:
        if not lib._wait_startup():
            return
        for rec in lib._repairs.all():
            if lib._shutdown.is_set():
                break
            looked.append((rec, _again(lib, rec)))
    except Exception:
        log.exception('looking at the unfinished repairs failed')
    finally:
        _after_look(lib, set(lib._repair_busy))
        if looked:
            _publish(lib, looked)
        else:
            _set_slot_free(lib)
        lib._start_pickle_check()
        lib._release_index()


def _publish(lib, looked: list) -> None:
    """`last` after the look at the start: every repair that was looked at, in one message. The slot was taken before
    anything else could run, so no other result is replaced. at_start: the page says it also when it was opened later,
    until the user closes it (Library.dismiss_notice(AT_START))."""
    oks, codes = [x[0] for _rec, x in looked], [x[2] for _rec, x in looked]
    result = next((x[3] for _rec, x in looked if (x[3] or {}).get('holding_id')), None)
    same = len(set(oks)) == 1 and len(set(codes)) == 1
    _end(lib, all(oks), ' '.join(x[1] for _rec, x in looked), codes[0] if same else '' if all(oks) else SEVERAL,
         result, looked[0][0]['key'] if len(looked) == 1 else None, at_start=True)


def _after_look(lib, ids: set) -> None:
    lib._repair_busy -= ids
    try:
        sync_blocks(lib)
    except Exception:
        log.exception('the hash queue could not be told about the open repairs')
    lib._files_changed()
    lib._bump_extra()


def _reading(lib, total: int) -> None:
    """The amount of a look at an open repair: it may read whole files."""
    with lib._lock:
        lib._act.update(phase='look', done=0, total=int(total), _base=0)


def _again(lib, rec: dict) -> tuple:
    """One more look at an open repair, as an action of its own in the log: (ok, message, code, result)."""
    aid = os.urandom(6).hex()
    lib._current_aid = aid
    lib._log_action({'event': 'start', 'action': aid, 'op': OP, 'kind': OP, 'side': rec['side'], 'paths': [rec['path']],
                     'sizes': [rec['size']], 'target': rec['path'], 'partials': [rec['partial']], 'entries': [],
                     'donor': rec['donor'], 'holding': rec['holding'], 'again': True})
    info: dict = {}
    ok, message, code, result = False, '', '', None
    try:
        with batch._pinned(lib, lib._active):
            sync_blocks(lib)
            _reading(lib, 2 * rec['size'])  # the staged copy, then the file once it is in place
            result, message = _look(lib, rec, info=info)
        ok = True
    except OpFailed as e:
        code, message, result = e.code, e.message, info.get('left')
    except Exception as e:
        log.exception('looking at the repair of %s failed', rec['path'])
        code, message = 'unclear', str(e)
    finally:
        lib._log_action({'event': 'end', 'action': aid, 'op': OP, 'ok': ok, 'code': code, 'message': message,
                         'result': result})
        lib._current_aid = None
        (log.info if ok else log.warning)('repair of %s, looked at again: %s', rec['path'], message)
    return ok, message, code, result


def _hash_anew(lib, keys: list) -> None:
    """Hash the files _forget took the SHA-256 of, when the app hashes by itself."""
    if keys and lib._settings.hash_auto:
        try:
            lib._start_hash(keys)
        except Exception:
            log.exception('the file of a repair that was given up could not be queued for hashing')


def _take_for(lib, rid: str) -> dict:
    lib._refuse_if_inert()
    if not lib._may_repair:
        raise ValueError(NO_LOCK)
    lib._check_idle()
    rec = lib._repairs.get(rid or '')
    if rec is None:
        raise ValueError('That repair is not open any more.')
    if not lib._take_slot(OP, _base(rec['side'], rec['path'])):
        lib._check_idle()
        raise ValueError('Another file action is running: wait for it to finish.')
    lib._repair_busy.add(rec['id'])
    return rec


def _start_for(lib, rid: str, body) -> None:
    rec = _take_for(lib, rid)

    def work(lib_) -> None:
        ok, message, code, result = False, '', 'os', None
        try:
            ok, message, code, result = body(lib_, rec)
        except Exception as e:
            log.exception('the repair of %s could not be handled', rec['path'])
            message = str(e) or 'The repair could not be handled.'
        finally:
            _after_look(lib_, {rec['id']})
            _hash_anew(lib_, (result or {}).get('forgotten') or [])
            _end(lib_, ok, message, code, result, rec['key'])
            lib_._start_pickle_check()
            lib_._release_index()

    try:
        _run_in_slot(lib, rec['path'], work, ())
    except BaseException:
        lib._repair_busy.discard(rec['id'])
        _set_slot_free(lib)
        raise


def try_again(lib, rid: str) -> None:
    """See Library.repair_try_again."""
    _start_for(lib, rid, _again)


def stop(lib, rid: str) -> None:
    """See Library.repair_stop."""
    _start_for(lib, rid, _stop)


def _stop(lib, rec: dict) -> tuple:
    """Give the repair up: (ok, message, code, result). The file is read first (fsops repair-stop). It is the good one:
    the library list says so. It is the damaged one: its expected SHA-256 and its flag stay. Anything else, or not
    known: the old re-check result and SHA-256 go, so that they are not accepted for other contents. The staged copy
    goes only when the file has the good or the damaged contents, or another file has its name and the damaged one is in
    Holding. When the list cannot be written the repair stays open, and its record says what this look found."""
    state, res = rec['result']['state'], rec['result']
    if res.get('unsaved'):  # ended: only its record is left
        text = [ENDED['repaired' if state in FINISHED else 'back'] % rec] + _held_text(rec, None) \
            if state in RESULT_STATES + FINISHED else [_text(dict(rec, result=dict(res, unsaved='')))]
        return _end_stop(lib, rec, text, res['held'], res.get('holding_id'))
    if state in FINISHED and _is_int(res.get('size')) and _is_num(res.get('mtime')):  # known to be repaired
        try:
            if _index_step(lib, rec, {'result': 'repaired', 'size': res['size'], 'mtime': res['mtime']}):
                return _end_stop(lib, rec, [ENDED['repaired'] % rec, FLAG_CLEARED] + _held_text(rec, None),
                                 res['held'], res.get('holding_id'))
        except Exception:
            log.exception('the library list could not be updated for a repair that is given up')
    _reading(lib, rec['size'])
    why, out = _unreachable(lib, rec), None
    if not why:
        try:
            with batch._pinned(lib, lib._active):
                out = _swap(lib, rec, stop=True)
            if out['result'] == 'unreachable':
                out, why = None, out.get('why') or ''
        except OpFailed as e:
            if e.code == 'busy':
                return False, e.message, 'busy', None
            why = e.message
    found = out['found'] if out is not None else ''
    unsure = out is None or bool(out.get('unsure'))  # where the damaged file is
    held = (out['held'] if out is not None else '') or (res['held'] if unsure else '')
    if unsure:
        lib._remember_holdings(rec['side'], [rec['holding']])
    if out is None:
        text = ['It could not be looked at (%s). These are the places it used: the file %s, the complete copy %s, the '
                'holding folder %s.' % (why, rec['path'], rec['partial'], rec['holding'])]
        if state in FINISHED:
            text.insert(0, 'The last look found the file repaired.')
    else:
        text = [_STOPPED[found] % rec['path']]
        if found == 'unread':
            text = [text[0] + ' (%s).' % (out.get('found_why') or 'no reason given')]
        if found == 'good' and not out.get('uncached', True):
            text.append(MAYBE_MEMORY)
    text += _held_text(rec, out)
    if out is not None and out.get('partial'):
        text.append('The complete copy is at %s.' % out['partial'])
        if found == 'gone':
            text.append('To use it, rename it to %s.' % _pm(rec['side']).basename(rec['path']))
    elif out is not None:
        text.append('The complete copy next to it (%s) was removed.' % rec['partial'] if out.get('removed') else
                    'The complete copy is not there any more (it was at %s).' % rec['partial'])
    if out is not None:
        _keep(lib, rec, state, res['why'], held, out.get('partial') or '')
    forgotten: list = []
    try:
        if found in ('good', 'damaged'):
            text += _list_after_stop(lib, rec, out, found == 'good')
        else:
            forgotten = _forget(lib, rec)
            text.append('If a file comes back there, the app takes it as it is: its old re-check result and SHA-256 '
                        'were taken out of the library list.' if found == 'gone' else FORGOTTEN)
    except Exception as e:
        log.exception('the library list could not be updated for a repair that is given up')
        if found == 'good':  # from now on only the list is left to do
            _keep(lib, rec, 'index', str(e), held, out.get('partial') or '', dict(out, result='repaired'))
        return False, '%s The library list could not be updated (%s).%s' % (' '.join(text), e, STAYS_OPEN), 'index', \
            {'held': held}
    return _end_stop(lib, rec, text, held, (out or {}).get('holding_id'), forgotten)


_STOPPED = {'good': 'The file %s is repaired: it reads as it should.',
            'damaged': 'The file %s is in its place with its damaged contents.',
            'other': 'The file at %s has other contents now: it is neither the damaged file nor the good one.',
            'unread': 'There is a file at %s, and it is not known whether it is the damaged one or the good one: it '
                      'could not be read',
            'gone': 'The file %s is not there.'}


def _held_text(rec: dict, out: dict | None) -> list:
    """Where the damaged file is, after Stop tracking. out None: from the record only."""
    seen = rec['result']['held']  # by an earlier look
    if out is None:
        return ['The damaged file was last seen in Holding: %s.' % seen] if seen else []
    if out['held']:
        return ['The damaged file is in Holding: %s.' % out['held']]
    if out.get('unsure'):
        return ['It is not known whether the damaged file is in Holding (%s)%s: %s.' % (
            rec['holding'], ', where it was last seen: %s' % seen if seen else '', out['unsure'])]
    if seen:
        return ['The damaged file is not in Holding any more (it was at %s).' % seen]
    return [] if out['found'] == 'damaged' else ['The damaged file was not found in Holding (%s).' % rec['holding']]


def _list_after_stop(lib, rec: dict, out: dict, good: bool) -> list:
    """The library list says what the file was found to be. When that cannot be written for the good file, _forget;
    raises when nothing can be written, or for the damaged file, whose expected SHA-256 is needed."""
    try:
        if _index_step(lib, rec, dict(out, result='repaired' if good else 'put-back')):
            return [FLAG_CLEARED if good else
                    'It stays flagged as "Changed on disk", so it can be repaired again.']
    except Exception as e:
        log.exception('the re-check result could not be updated for a repair that is given up')
        if not good:
            raise
        _forget(lib, rec)
        return ['The library list could not be updated (%s), so its SHA-256 and re-check result were taken out of it: '
                'hash the file again.' % e]
    return ['The library list does not show it like this yet: rescan its folder.']


def _end_stop(lib, rec: dict, text: list, held: str, holding_id, forgotten=()) -> tuple:
    try:
        lib._repairs.remove(rec['id'])
    except ValueError as e:
        return False, '%s %s%s' % (' '.join(text), e, STAYS_OPEN), 'os', {'held': held}
    message = 'This repair is not followed any more. %s The SHA-256 the file should have is %s.' \
              % (' '.join(text), rec['expected'])
    lib._log_action({'event': 'repair-stopped', 'path': rec['path'], 'message': message})
    log.warning('the repair of %s was given up: %s', rec['path'], message)
    if held:
        lib._remember_holdings(rec['side'], [rec['holding']])
    if rec['root_id'] == inbox.ROOT_ID:
        inbox.drop_rows_when_off(lib)
    return True, message, 'stopped', {'held': held, 'holding_id': holding_id or '', 'forgotten': list(forgotten)}
