"""The transfers that have not ended well yet, in transfers.json beside the settings: after a restart they are shown as
interrupted, with a Retry button.

Kept from the start of a job until it ended well, was cleared or dismissed. What it was to do (``redo``) is not a
transfer's spec that could simply run again: ui/retry.py looks at the Hub and the disk anew and asks before it starts.
There is never a token in it, only the name of the account.

Beside them stand the transfers on a vast.ai instance that the app follows (ui/follows.py), under "follows": 1.20 to
1.24 read only "items" and leave them out when they write the file.

And, under "holds", what repo_guard.py holds back: repos whose old files may still be being deleted, and repos where
something of a write may still arrive. A card that is cleared does not take them away. They are written whenever they
change, and a deletion waits for that (``Store.flush``) before it is sent.

This module does not import NiceGUI. All reading and writing happens in one thread of its own."""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import hub, repo_guard
from .alerts import without_tokens
from .config import aside, write_private
from .platform_utils import config_dir

try:
    import msvcrt
except ImportError:
    msvcrt = None
    import fcntl

log = logging.getLogger('rulz_hf_manager')

VERSION = 1
MAX_ITEMS = 100
MAX_AGE = 30 * 24 * 3600
MAX_BYTES = 16 * 1024 * 1024  # of the whole file: an upload of 20,000 files takes about 3.5 MB
BEAT = 60.0  # seconds after which the lock file gets a new date while a job runs: so the next start knows until when
AGAIN_AFTER = 2.0  # seconds until the next look whether another copy of the app has ended
WRITE_AGAIN_AFTER = 30.0  # and until a failed write is tried again
FLUSH_LIMIT = 5.0  # seconds that a deletion waits for its note
MAX_SHAS = 1000  # in one hold: as many files as one deletion can have

# Why there is no Retry. The ones in KEPT are shown after a restart all the same, to say that they did not end.
NO_RETRY = {
    'browser': 'Files sent through the browser are not kept. Start it again yourself.',
    'mirror': 'No Retry, because Mirror deletes files. Start it again yourself.',
    'sync': 'No Retry, because it deletes files. Open Sync and preview it again.',
    'sync_down': 'No Retry for this direction. Open Sync and preview it again.',
    'zip': 'Start it again yourself.',
    'bulk': 'No Retry. Refresh My Hub to see which repos are done.',
    'purge': 'Nothing was deleted: it was not sent yet. Open the storage report to start again.',
    'purge_sent': 'It may have been sent before the app ended. Open the storage report to see which files are gone, '
                  'and upload nothing to this repo before that.',
    'lost': 'Start it again yourself.',  # what was saved cannot be used
}
KEPT = {'browser', 'mirror', 'sync', 'sync_down', 'bulk', 'purge', 'purge_sent', 'lost'}

# --------------------------------------------------------------------------------------------------
# What to do again
# --------------------------------------------------------------------------------------------------
# A folder in ``paths`` ends in "/". ``files``: [local file, path on the Hub, size, last change in ns] at the start.
# ``left_out``: the paths on the Hub of those that were gone from this computer at the last Retry.

_ARGS = {
    'download': {'paths', 'target', 'since'},
    'upload': {'files', 'message', 'create_pr', 'card', 'left_out'},
    'push': {'local_dir', 'dest', 'message', 'create_pr', 'count', 'size', 'digest'},
    'sync_up': {'local_dir', 'remote', 'include', 'exclude', 'count', 'size', 'digest'},
    'copy_to': {'paths', 'dest_kind', 'dest_id', 'dest_folder', 'dest_revision'},
}


def make(op: str, kind: str, repo_id: str, revision: str | None, **args: Any) -> dict:
    if set(args) != _ARGS[op]:
        raise TypeError(f'{op} takes {sorted(_ARGS[op])}, not {sorted(args)}')
    if 'message' in args:
        args['message'] = without_tokens(args['message'])
    return {'op': op, 'kind': kind, 'repo_id': repo_id, 'revision': revision, **args}


def paths_of(entries: list[hub.Entry]) -> list[str]:
    return [e.path + '/' if e.is_dir else e.path for e in entries]


def files_of(pairs: list[tuple[str | Path, str]]) -> list[list]:
    """For ``files``. Reads the disk: call it off the event loop."""
    return [[str(Path(src).absolute()), dest, *hub.file_state(src)] for src, dest in pairs]


LAST_TIME = 3e10  # about the year 2920: Windows knows no date after 3000, and drawing the list would fail


def _text(v: Any, limit: int = 4096) -> bool:
    return isinstance(v, str) and len(v) <= limit and '\0' not in v


def _shown(text: str) -> str:
    """``text`` without half characters (a file name on Linux can hold them): no page with one can be sent."""
    return text.encode('utf-8', 'replace').decode('utf-8')


def _remote(v: Any) -> bool:
    """A path on the Hub, without anything that would lead out of the repo."""
    return _text(v) and bool(v) and not any(part in {'', '.', '..'} for part in v.split('/'))


def _folder(v: Any) -> bool:
    return v == '' or (_text(v) and (not v.strip('/') or _remote(v.strip('/'))))


def _local(v: Any) -> bool:
    return _text(v) and bool(v) and Path(v).is_absolute()


def _time(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < LAST_TIME  # (never true for NaN)


def _count(v: Any, least: int = 0) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and least <= v < 2 ** 63


def _id(v: Any) -> bool:
    return _text(v, 300) and hub._ID_RE.fullmatch(v) is not None and _remote(v)


def _revision(v: Any) -> bool:
    return v is None or _remote(v)


def _all(v: Any, good: Callable[[Any], bool], at_least: int = 0) -> bool:
    return isinstance(v, list) and len(v) >= at_least and all(good(x) for x in v)


def _file(v: Any) -> bool:
    return (isinstance(v, list) and len(v) == 4 and _local(v[0]) and _remote(v[1])
            and (v[2] is None or _count(v[2]))
            and (v[3] is None or _count(v[3], -2 ** 64)))  # (a file without a date is of 1601 on Windows)


def _path(v: Any) -> bool:
    return isinstance(v, str) and _remote(v[:-1] if v.endswith('/') else v)


_GOOD: dict[str, Callable[[Any], bool]] = {
    'kind': lambda v: v in hub.KINDS, 'repo_id': _id, 'revision': _revision,
    'paths': lambda v: _all(v, _path, 1), 'target': _local, 'since': lambda v: v is None or _time(v),
    'files': lambda v: _all(v, _file, 1), 'message': _text, 'create_pr': lambda v: isinstance(v, bool),
    'card': lambda v: v is None or _local(v), 'left_out': lambda v: _all(v, _remote),
    'local_dir': _local, 'dest': _folder, 'count': _count, 'size': _count, 'digest': _text,
    'remote': _folder, 'include': lambda v: _all(v, _text), 'exclude': lambda v: _all(v, _text),
    'dest_kind': lambda v: v in hub.KINDS, 'dest_id': _id, 'dest_folder': _folder, 'dest_revision': _revision,
}


def checked(redo: Any) -> dict | None:
    """``redo`` as it came out of the file, or None when it is not exactly what ``make`` builds: it says where to write
    on this computer and on the Hub, and anything can have written the file."""
    try:
        op = redo['op']
        if set(redo) != {'op', 'kind', 'repo_id', 'revision'} | _ARGS[op]:
            return None
        if not all(_GOOD[k](v) for k, v in redo.items() if k != 'op'):
            return None
    except (TypeError, KeyError, ValueError):
        return None
    if op == 'sync_up' and redo['kind'] != 'bucket':
        return None
    return redo


# --------------------------------------------------------------------------------------------------
# The items of the file
# --------------------------------------------------------------------------------------------------

STATES = ('queued', 'running', 'error', 'cancelled', 'interrupted')


def item(job: Any, status: str) -> dict:
    """What is kept of ``job``. The lists in it are shared, not copied: nobody changes them."""
    ended = status in ('error', 'cancelled')
    return {'mark': job.mark, 'title': without_tokens(job.title)[:1000], 'icon': job.icon, 'status': status,
            'text': without_tokens(job.error or job.message)[:4000] if ended else '', 'created': job.created,
            'started': job.started, 'finished': job.finished, 'user': job.account, 'no_retry': job.no_retry,
            'redo': job.redo, 'parts': {} if ended else job.parts, 'tried': job.tried, 'mentioned': job.mentioned,
            'seen': job.seen, 'writes': _writes(job)}


def _writes(job: Any) -> tuple[str, str] | None:
    """(kind, id) of what this job uploads to, as far as that is known."""
    if job.redo:
        return _written(job.redo)
    # (``repo`` alone does not tell: a download names one too.)
    return job.repo if job.no_retry in ('browser', 'mirror') else None


def _written(redo: dict) -> tuple[str, str] | None:
    if redo['op'] == 'copy_to':
        return redo['dest_kind'], redo['dest_id']
    return None if redo['op'] == 'download' else (redo['kind'], redo['repo_id'])


def _stub(i: dict) -> dict:
    """The item without what can be big: after a restart it says what did not end, without a Retry."""
    return {**i, 'parts': {}, 'redo': None, 'no_retry': 'lost' if i['redo'] else i['no_retry']}


def _parts(v: Any) -> dict[str, list[str]]:
    """{folder: [names]} of unfinished files; nothing when anything in it could mean another place."""
    if not isinstance(v, dict) or not all(_local(folder) and _all(names, _part_name) for folder, names in v.items()):
        return {}
    return v


def _part_name(v: Any) -> bool:
    return _text(v) and not set(v) & set('/' if os.sep == '/' else '/\\:')


def _read_item(raw: Any) -> dict | None:
    """An item of the file, with only what is as expected; None for one that cannot be shown."""
    if not isinstance(raw, dict):
        return None
    mark, title, status = raw.get('mark'), raw.get('title'), raw.get('status')
    if not (isinstance(mark, str) and re.fullmatch('[0-9a-f]{8}', mark) and _text(title) and title
            and status in STATES and _time(raw.get('created'))):
        return None
    times = {k: raw.get(k) if _time(raw.get(k)) else None for k in ('created', 'started', 'finished')}
    redo, why = checked(raw.get('redo')), raw.get('no_retry')
    return {'mark': mark, 'title': _shown(title), 'icon': raw['icon'] if _text(raw.get('icon'), 40) else 'sync',
            # Written while it waited or ran: the app ended before that could be changed.
            'status': 'interrupted' if status in ('queued', 'running') else status,
            'text': _shown(raw['text']) if _text(raw.get('text')) else '', **times,
            'user': _shown(raw['user']) if _text(raw.get('user'), 200) else None,
            'no_retry': '' if redo else why if isinstance(why, str) and why in NO_RETRY else 'lost',
            'redo': redo, 'parts': _parts(raw.get('parts')),
            'tried': raw.get('tried') is not False,  # when in doubt it was: that only means one more warning
            'mentioned': raw.get('mentioned') is True, 'seen': raw.get('seen') is True}


_HOLD = {'what', 'kind', 'repo', 'uid', 'shas', 'until'}  # as repo_guard.holds gives it


def _read_hold(raw: Any) -> dict | None:
    """A hold of the file; None for one that is not exactly as ``repo_guard.holds`` gives it. That its time is not too
    far away is seen to by who takes it over."""
    if not isinstance(raw, dict) or not _HOLD <= set(raw):
        return None
    h = {k: raw[k] for k in _HOLD}
    shas = h['shas'] is None or (_all(h['shas'], _sha, 1) and len(h['shas']) <= MAX_SHAS)
    if not (h['what'] in ('purge', 'write') and h['kind'] in repo_guard.KINDS and _id(h['repo'])
            and _text(h['uid'], 200) and shas and _time(h['until'])):
        return None
    return h


def _sha(v: Any) -> bool:
    return isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) is not None


def _cut_off(raw: dict, alive: float) -> dict | None:
    """The hold for a write that ran when the app was killed: nobody saw how it ended. ``raw``: its item, which can be
    read. ``alive``: when that app is last known to have run."""
    if raw['status'] != 'running' or not _time(raw.get('started')):
        return None
    writes, redo = raw.get('writes'), checked(raw.get('redo'))
    if not (_all(writes, _text) and len(writes) == 2):
        writes = _written(redo) if redo else None  # (so was it before 1.26)
    return _read_hold({'what': 'write', 'kind': writes[0], 'repo': writes[1], 'uid': '', 'shas': None,
                       'until': max(raw['started'], alive) + repo_guard.LATE}) if writes else None


FOLLOW_KINDS = ('send', 'save')


def follow(kind: str, transfer: str, title: str, instance: int | None, host: str | None, port: int | None,
           user: str | None, since: float) -> dict:
    """What is kept of a followed transfer. The instance is named by vast.ai's id; the address is kept only when there
    is none, since that is all that tells then whether it is the same machine."""
    if instance:
        host = port = user = None
    return {'kind': kind, 'id': transfer, 'title': without_tokens(title)[:1000], 'instance': instance or None,
            'host': host.lower() if host else None, 'port': port, 'user': user, 'since': since}


def follow_key(f: dict) -> tuple:
    return f['instance'], f['host'], f['port'], f['user'], f['id']


def _read_follow(raw: Any) -> dict | None:
    """A followed transfer of the file; None for one that is not exactly what ``follow`` builds: nothing is guessed
    about the machine."""
    try:
        f = {k: raw[k] for k in ('kind', 'id', 'title', 'instance', 'host', 'port', 'user', 'since')}
    except (TypeError, KeyError):
        return None
    by_id = _count(f['instance'], 1) and f['host'] is f['port'] is f['user'] is None
    by_address = (f['instance'] is None and _text(f['host'], 300) and f['host'] and _count(f['port'], 1)
                  and _text(f['user'], 100) and f['user'])
    if not (f['kind'] in FOLLOW_KINDS and _text(f['id'], 200) and re.fullmatch(r'[\w-][\w.-]*', f['id'])
            and _text(f['title']) and f['title'] and _time(f['since']) and (by_id or by_address)):
        return None
    return {**f, 'title': _shown(f['title'])}


class _Newer(Exception):
    """The file was written by a newer version of the app."""


def _parse(data: bytes, now: float,
           alive: float = 0.0) -> tuple[dict[str, dict], bool, dict[tuple, dict], list[dict]]:
    """(the items by mark, whether all of them could be used, the followed transfers, the holds). Any exception but
    _Newer: it is damaged. ``alive``: see ``_cut_off``."""
    content = json.loads(data)
    version = content['v']  # first: a newer version may keep its items in another shape
    if not isinstance(version, (int, float)) or isinstance(version, bool) or not version >= VERSION:
        raise ValueError('no version')
    if version > VERSION:
        raise _Newer
    if not isinstance(content['items'], list):
        raise ValueError('no list of transfers')
    raws = content.get('holds')
    holds = [h for h in map(_read_hold, raws if isinstance(raws, list) else []) if h]
    items, whole = {}, True
    for raw in content['items']:
        i = _read_item(raw)
        if i is None or (raw.get('redo') is not None and i['redo'] is None):
            whole = False
        if i is not None and _when(i) >= now - MAX_AGE:
            items[i['mark']] = i
        if i is not None and (hold := _cut_off(raw, alive)):
            holds.append(hold)
    raws = content.get('follows')
    follows = [f for f in map(_read_follow, raws if isinstance(raws, list) else []) if f and _young(f, now)]
    return items, whole, {follow_key(f): f for f in follows}, holds


def _young(f: dict, now: float) -> bool:
    return f['since'] >= now - MAX_AGE


def _when(i: dict) -> float:
    return max(i['created'], i['started'] or 0, i['finished'] or 0)


def _order(i: dict) -> tuple:
    """The ones to keep first: what waits or runs in the order it came, then the latest to end."""
    return (0, i['created']) if i['status'] in ('queued', 'running') else (1, -_when(i))


# --------------------------------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------------------------------

def _take(path: Path) -> int | None:
    """Lock ``path`` for this process until ``_let_go`` or its end, however it ends. None: another process has it.
    OSError: this folder cannot lock files (some network drives), or the file cannot be made."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if msvcrt:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        os.close(fd)
        if e.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):  # (Windows says EACCES)
            return None
        raise OSError(e.errno, f'the settings folder cannot lock files ({e})') from e
    return fd


def _let_go(fd: int) -> None:
    try:
        if msvcrt:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)


def _last_alive(path: Path, now: float) -> float:
    """When the app that wrote ``path`` is last known to have run, by the dates of this file and its lock file."""
    dates = []
    for p in (path, path.with_suffix('.lock')):
        with contextlib.suppress(OSError):
            dates.append(p.stat().st_mtime)
    return min(now, max(dates, default=0.0) + BEAT)


def _to_disk(path: Path) -> None:
    """What was written there survives a power cut from now on."""
    with path.open('r+b') as f:
        os.fsync(f.fileno())


NOT_NOTED = 'It must be noted in the settings folder first, and that does not work: '


def _reason(e: Exception) -> str:
    said = getattr(e, 'strerror', None) or without_tokens(hub.friendly_error(e))
    return said if said.endswith(('.', '!', '?')) else f'{said}.'


def _dumps(i: dict) -> str:
    return json.dumps(i, separators=(',', ':'))


class Store:
    """The items, and the thread that reads and writes the file.

    Two copies of the app can run on the same settings (on ports far apart). Only the one that holds the lock file reads
    and writes: what the other one runs is not interrupted, and its file is not written over. The second copy keeps its
    items in memory, looks every two seconds whether the first has ended, and takes over then.

    Where files cannot be locked at all, nobody can tell whether another copy runs. Then nothing is read or saved, as in
    a second copy: transfers and Retry work until the app ends, and the log says it once. To save without the lock could
    write over the other copy's list."""

    def __init__(self) -> None:
        self.items: dict[str, dict] = {}  # an item is replaced, never changed
        self._follows: dict[tuple, dict] = {}  # by follow_key
        self._over: set[tuple] = set()  # follows dropped before the file was read: what it says of them is old
        self._texts: dict[str, tuple[dict, str]] = {}  # mark -> an item and its JSON
        self._cond = threading.Condition()
        self._dirty = self._ending = False
        self._loaded = False  # the file has been read
        self._why_not = 'The app is still starting. Try again in a moment.'  # why nothing is saved; '': it is
        self._changes = 0  # counts the changes
        self._tried = 0  # so many of them were in the last write
        self._failed = ''  # why that failed
        self._sure = False  # the next write must be on the disk, not only with the system
        self._thread: threading.Thread | None = None
        self._told: set[str] = set()

    def start(self, found: Callable[[list[dict]], Any]) -> None:
        """At app startup. ``found`` gets the items of earlier runs, newest first, in the store's thread."""
        repo_guard.on_change = self._holds_changed
        self._thread = threading.Thread(target=self._run, args=(found,), name='unfinished', daemon=True)
        self._thread.start()

    def put(self, new: dict) -> None:
        with self._cond:
            self.items[new['mark']] = new
            self._changed()

    def change(self, mark: str, **fields: Any) -> None:
        """For an item that is still there: what comes late must not bring back one that is over."""
        with self._cond:
            if mark in self.items and any(self.items[mark][k] != v for k, v in fields.items()):
                self.items[mark] = {**self.items[mark], **fields}
                self._changed()

    def drop(self, mark: str) -> None:
        with self._cond:
            if self.items.pop(mark, None) is not None:
                self._changed()

    def keep_only(self, marks: set[str]) -> None:
        with self._cond:
            if set(self.items) - marks:
                self.items = {k: v for k, v in self.items.items() if k in marks}
                self._changed()

    def follows(self) -> dict[tuple, dict]:
        with self._cond:
            return dict(self._follows)

    def put_follow(self, f: dict) -> None:
        with self._cond:
            self._follows[follow_key(f)] = f
            self._changed()

    def drop_follow(self, key: tuple) -> None:
        with self._cond:
            if not self._loaded:
                self._over.add(key)
            if self._follows.pop(key, None) is not None:
                self._changed()

    def _changed(self) -> None:
        self._dirty = True
        self._changes += 1
        self._cond.notify_all()

    def _holds_changed(self) -> None:
        with self._cond:
            self._changed()

    def at_once(self) -> threading.Condition:
        """``with store.at_once():`` what changes in there, holds too, is in one and the same write."""
        return self._cond

    def why_not(self) -> str:
        """Why nothing is saved, in a sentence; '' while this copy of the app keeps the file."""
        with self._cond:
            return self._why_not

    def flush(self, limit: float = FLUSH_LIMIT) -> str:
        """Write everything, and wait until it is on the disk. '' then, else why it is not, in a sentence."""
        with self._cond:
            self._sure = True
            self._changed()
            number = self._changes
            self._cond.wait_for(lambda: self._why_not or self._tried >= number, limit)
            if self._tried >= number:
                return self._failed and NOT_NOTED + self._failed
            return self._why_not or f'{NOT_NOTED}It takes too long.'

    def close(self, limit: float) -> None:
        """At app shutdown: write what is not written yet, and let another copy have the file. Blocks."""
        with self._cond:
            self._ending = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(limit)

    # ---------------------------------------------------------------- in the thread

    def _say_once(self, text: str, *args: Any) -> None:
        if text not in self._told:
            self._told.add(text)
            log.warning(text, *args)

    def _run(self, found: Callable[[list[dict]], Any]) -> None:
        path, lock = config_dir() / 'transfers.json', None
        try:
            while True:
                try:
                    if lock is None:
                        lock = _take(path.with_suffix('.lock'))
                        if lock is None:
                            self._say_once('Another copy of the app keeps the list of unfinished transfers')
                            self._nothing_saved('Another copy of this app runs on the same settings and must be closed '
                                                'first.')
                    earlier, follows, holds = (None, {}, []) if lock is None else self._read(path)
                except _Newer:
                    self._nothing_saved('A newer version of this app has used these settings, so this one cannot note '
                                        'in its list what it deletes.')
                    log.warning('%s is of a newer version of the app: left as it is, and nothing is saved', path)
                    return
                except OSError as e:
                    self._say_once('Unfinished transfers cannot be saved now: %s', e)
                    self._nothing_saved(NOT_NOTED + _reason(e))
                    earlier, follows, holds = None, {}, []
                if holds:
                    from . import purge  # not at the top: it is built on this module
                    purge.take_over(holds)  # before anything is written, which that also sees to (``on_change``)
                with self._cond:
                    if earlier is not None:
                        self.items = {**earlier, **self.items}
                        self._dirty = self._dirty or not self._over.isdisjoint(follows)
                        self._follows = {**{k: f for k, f in follows.items() if k not in self._over}, **self._follows}
                        self._loaded = True
                        self._why_not = ''
                        break
                    if self._ending or self._cond.wait_for(lambda: self._ending, AGAIN_AFTER):
                        return
            found(sorted(earlier.values(), key=lambda i: i['created'], reverse=True))
            self._write_changes(path)
        except Exception:  # noqa: BLE001  (transfers go on without it)
            log.warning('Unfinished transfers are not saved any more', exc_info=True)
            self._nothing_saved(f'{NOT_NOTED}Start the app again.')
        finally:
            if not self.why_not():
                self._nothing_saved('The app is closing.')
            if lock is not None:
                _let_go(lock)

    def _nothing_saved(self, why: str) -> None:
        with self._cond:
            self._why_not = why
            self._cond.notify_all()

    def _read(self, path: Path) -> tuple[dict[str, dict], dict[tuple, dict], list[dict]]:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return {}, {}, []
        now = time.time()
        try:
            items, whole, follows, holds = _parse(data, now, _last_alive(path, now))
        except _Newer:
            raise
        except Exception as e:  # noqa: BLE001  (whatever is wrong with it: the next start would find the same)
            log.warning('%s is damaged (%r): kept aside, starting a new one', path, e)
            items, whole, follows, holds = {}, False, {}, []
        if (items or holds) and not whole:
            log.warning('Part of %s is damaged: a copy is kept aside, and the rest goes on', path)
            with contextlib.suppress(OSError):  # a copy: until the rest is written again, this file is all there is
                shutil.copy2(path, aside(path, 'broken'))
            with self._cond:
                self._dirty = True  # at once
        elif not whole:
            path.replace(aside(path, 'broken'))
            with self._cond:
                self._dirty = self._dirty or bool(follows)  # they were only in the file that is aside now
        return items, follows, holds

    def _write_changes(self, path: Path) -> None:
        while True:
            with self._cond:
                works = any(i['status'] in ('queued', 'running') for i in self.items.values())
                if self._failed and not self._ending:  # sooner when something changes
                    self._cond.wait_for(lambda: self._dirty or self._ending, WRITE_AGAIN_AFTER)
                elif not self._failed:
                    self._cond.wait_for(lambda: self._dirty or self._ending, BEAT if works else None)
                if works:
                    with contextlib.suppress(OSError):  # (then the date of the file itself must do)
                        os.utime(path.with_suffix('.lock'))
                if not self._dirty and not self._failed:
                    if self._ending:
                        return  # the app ends, and everything is written
                    continue
                self._dirty = False
                items, follows, last = list(self.items.values()), list(self._follows.values()), self._ending
                holds, number, sure, self._sure = repo_guard.holds(), self._changes, self._sure, False
            failed = ''
            try:
                write_private(path, self._content(items, follows, holds))
                if sure:
                    _to_disk(path)
            except Exception as e:  # noqa: BLE001  (whatever it is, the next change is tried again)
                self._say_once('Unfinished transfers could not be saved: %r', e)
                failed = _reason(e)
            with self._cond:
                self._tried, self._failed = number, failed
                self._cond.notify_all()
            if failed and last:
                return

    def _content(self, items: list[dict], follows: list[dict], holds: list[dict] | tuple = ()) -> str:
        """The file: one item a line, no more than it may hold."""
        oldest = time.time() - MAX_AGE
        kept = [i for i in items if i['status'] in ('queued', 'running') or _when(i) >= oldest]
        kept = sorted(kept, key=_order)[:MAX_ITEMS]
        texts = {}
        for i in kept:
            known = self._texts.get(i['mark'])
            texts[i['mark']] = known if known and known[0] is i else (i, _dumps(i))
        self._texts = texts
        lines = [text for _i, text in texts.values()]
        if sum(len(text) + 2 for text in lines) > MAX_BYTES:
            lines = self._shorter(kept, lines)
        followed = sorted((f for f in follows if _young(f, time.time())), key=lambda f: -f['since'])[:MAX_ITEMS]
        more = ',"follows":[\n' + ',\n'.join(map(_dumps, followed)) + '\n]' if followed else ''
        if holds:
            more += ',"holds":[\n' + ',\n'.join(map(_dumps, holds)) + '\n]'
        return f'{{"v":{VERSION},"items":[\n' + ',\n'.join(lines) + f'\n]{more}}}\n'

    def _shorter(self, items: list[dict], lines: list[str]) -> list[str]:
        """When not everything fits: the first ones whole, and of the others what a card needs."""
        stubs = [_dumps(_stub(i)) for i in items]
        out, room, later = [], MAX_BYTES, sum(len(stub) + 2 for stub in stubs)
        for i, text, stub in zip(items, lines, stubs):
            later -= len(stub) + 2
            if len(text) + 2 > room - later and i['parts']:
                text = _dumps({**i, 'parts': {}})
            if len(text) + 2 > room - later:
                self._say_once('Too many files in "%s": its Retry is gone after a restart', i['title'])
                text = stub
            out.append(text)
            room -= len(text) + 2
        return out
