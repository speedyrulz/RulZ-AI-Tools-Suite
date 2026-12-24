"""The transfers that have not ended well yet, in transfers.json beside the settings: after a restart they are shown as
interrupted, with a Retry button.

Kept from the start of a job until it ended well, was cleared or dismissed. What it was to do (``redo``) is not a
transfer's spec that could simply run again: ui/retry.py looks at the Hub and the disk anew and asks before it starts.
There is never a token in it, only the name of the account.

This module does not import NiceGUI. All reading and writing happens in one thread of its own."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import hub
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
AGAIN_AFTER = 2.0  # seconds until the next look whether another copy of the app has ended
WRITE_AGAIN_AFTER = 30.0  # and until a failed write is tried again

# Why there is no Retry. The ones in KEPT are shown after a restart all the same, to say that they did not end.
NO_RETRY = {
    'browser': 'Files sent through the browser are not kept. Start it again yourself.',
    'mirror': 'No Retry, because Mirror deletes files. Start it again yourself.',
    'sync': 'No Retry, because it deletes files. Open Sync and preview it again.',
    'sync_down': 'No Retry for this direction. Open Sync and preview it again.',
    'zip': 'Start it again yourself.',
    'lost': 'Start it again yourself.',  # what was saved cannot be used
}
KEPT = {'browser', 'mirror', 'sync', 'sync_down', 'lost'}

# --------------------------------------------------------------------------------------------------
# What to do again
# --------------------------------------------------------------------------------------------------
# A folder in ``paths`` ends in "/". ``files``: [local file, path on the Hub, size, last change in ns] at the start.

_ARGS = {
    'download': {'paths', 'target', 'since'},
    'upload': {'files', 'message', 'create_pr', 'card'},
    'push': {'local_dir', 'dest', 'message', 'create_pr', 'count', 'size', 'digest'},
    'sync_up': {'local_dir', 'remote', 'include', 'exclude'},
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


def _text(v: Any, limit: int = 4096) -> bool:
    return isinstance(v, str) and len(v) <= limit and '\0' not in v


def _remote(v: Any) -> bool:
    """A path on the Hub, without anything that would lead out of the repo."""
    return _text(v) and bool(v) and not any(part in {'', '.', '..'} for part in v.split('/'))


def _folder(v: Any) -> bool:
    return v == '' or (_text(v) and (not v.strip('/') or _remote(v.strip('/'))))


def _local(v: Any) -> bool:
    return _text(v) and bool(v) and Path(v).is_absolute()


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def _count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _id(v: Any) -> bool:
    return _text(v, 300) and hub._ID_RE.fullmatch(v) is not None and _remote(v)


def _revision(v: Any) -> bool:
    return v is None or _remote(v)


def _all(v: Any, good: Callable[[Any], bool], at_least: int = 0) -> bool:
    return isinstance(v, list) and len(v) >= at_least and all(good(x) for x in v)


def _file(v: Any) -> bool:
    return (isinstance(v, list) and len(v) == 4 and _local(v[0]) and _remote(v[1])
            and all(x is None or _count(x) for x in v[2:]))


def _path(v: Any) -> bool:
    return isinstance(v, str) and _remote(v[:-1] if v.endswith('/') else v)


_GOOD: dict[str, Callable[[Any], bool]] = {
    'kind': lambda v: v in hub.KINDS, 'repo_id': _id, 'revision': _revision,
    'paths': lambda v: _all(v, _path, 1), 'target': _local, 'since': lambda v: v is None or _number(v),
    'files': lambda v: _all(v, _file, 1), 'message': _text, 'create_pr': lambda v: isinstance(v, bool),
    'card': lambda v: v is None or _local(v),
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
            'redo': job.redo, 'parts': {} if ended else job.parts}


def _parts(v: Any) -> dict[str, list[str]]:
    """{folder: [names]} of unfinished files; nothing when anything in it could mean another place."""
    if not isinstance(v, dict) or not all(_local(folder) and _all(names, _part_name) for folder, names in v.items()):
        return {}
    return v


def _part_name(v: Any) -> bool:
    return _text(v) and not set(v) & set('/' if os.sep == '/' else '/\\:')


def _read_item(raw: Any, now: float) -> dict | None:
    """An item of the file, with only what is as expected; None for one that is too old or cannot be shown."""
    if not isinstance(raw, dict):
        return None
    mark, title, status = raw.get('mark'), raw.get('title'), raw.get('status')
    if not (isinstance(mark, str) and re.fullmatch('[0-9a-f]{8}', mark) and _text(title) and title
            and status in STATES and _number(raw.get('created'))):
        return None
    times = {k: raw.get(k) if _number(raw.get(k)) else None for k in ('created', 'started', 'finished')}
    if _when(times) < now - MAX_AGE:
        return None
    redo, why = checked(raw.get('redo')), raw.get('no_retry')
    return {'mark': mark, 'title': title, 'icon': raw['icon'] if _text(raw.get('icon'), 40) else 'sync',
            # Written while it waited or ran: the app ended before that could be changed.
            'status': 'interrupted' if status in ('queued', 'running') else status,
            'text': raw['text'] if _text(raw.get('text')) else '', **times,
            'user': raw['user'] if _text(raw.get('user'), 200) else None,
            'no_retry': '' if redo else why if isinstance(why, str) and why in NO_RETRY else 'lost',
            'redo': redo, 'parts': _parts(raw.get('parts'))}


class _Newer(Exception):
    """The file was written by a newer version of the app."""


def _parse(data: bytes, now: float) -> dict[str, dict]:
    """The items by mark. ValueError when the file is damaged."""
    try:
        content = json.loads(data)
    except RecursionError as e:
        raise ValueError('nested too deep') from e
    if not isinstance(content, dict) or not _count(content.get('v')) or not isinstance(content.get('items'), list):
        raise ValueError('not a list of transfers')
    if content['v'] > VERSION:
        raise _Newer
    items = (_read_item(raw, now) for raw in content['items'])
    return {i['mark']: i for i in items if i}


def _when(i: dict) -> float:
    return max(i['created'], i['started'] or 0, i['finished'] or 0)


def _order(i: dict) -> tuple:
    """The ones to keep first: what waits or runs in the order it came, then the latest to end."""
    return (0, i['created']) if i['status'] in ('queued', 'running') else (1, -_when(i))


# --------------------------------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------------------------------

def _take(path: Path) -> int | None:
    """Lock ``path`` for this process until ``_let_go`` or its end, however it ends. None: another process has it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if msvcrt:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _let_go(fd: int) -> None:
    try:
        if msvcrt:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)


class Store:
    """The items, and the thread that reads and writes the file.

    Two copies of the app can run on the same settings (on ports far apart). Only the one that holds the lock file reads
    and writes: what the other one runs is not interrupted, and its file is not written over. The second copy keeps its
    items in memory, looks every two seconds whether the first has ended, and takes over then."""

    def __init__(self) -> None:
        self.items: dict[str, dict] = {}  # an item is replaced, never changed
        self._texts: dict[str, tuple[dict, str]] = {}  # mark -> an item and its JSON
        self._cond = threading.Condition()
        self._dirty = self._ending = False
        self._thread: threading.Thread | None = None
        self._told: set[str] = set()

    def start(self, found: Callable[[list[dict]], Any]) -> None:
        """At app startup. ``found`` gets the items of earlier runs, newest first, in the store's thread."""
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

    def _changed(self) -> None:
        self._dirty = True
        self._cond.notify_all()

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
                    earlier = None if lock is None else self._read(path)
                except _Newer:
                    log.warning('%s is of a newer version of the app: left as it is, and nothing is saved', path)
                    return
                except OSError as e:
                    self._say_once('Unfinished transfers cannot be saved now: %s', e)
                    earlier = None
                with self._cond:
                    if earlier is not None:
                        self.items = {**earlier, **self.items}
                        break
                    if self._ending or self._cond.wait_for(lambda: self._ending, AGAIN_AFTER):
                        return
            found(sorted(earlier.values(), key=lambda i: i['created'], reverse=True))
            self._write_changes(path)
        except Exception:  # noqa: BLE001  (transfers go on without it)
            log.warning('Unfinished transfers are not saved any more', exc_info=True)
        finally:
            if lock is not None:
                _let_go(lock)

    def _read(self, path: Path) -> dict[str, dict]:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return {}
        try:
            return _parse(data, time.time())
        except ValueError as e:
            log.warning('%s is damaged (%s): kept aside, starting a new one', path, e)
            path.replace(aside(path, 'broken'))
            return {}

    def _write_changes(self, path: Path) -> None:
        failed = False
        while True:
            with self._cond:
                if failed and not self._ending:  # sooner when something changes
                    self._cond.wait_for(lambda: self._dirty or self._ending, WRITE_AGAIN_AFTER)
                elif not failed:
                    self._cond.wait_for(lambda: self._dirty or self._ending)
                if not self._dirty and not failed:
                    return  # the app ends, and everything is written
                self._dirty = False
                items, last = list(self.items.values()), self._ending
            try:
                write_private(path, self._content(items))
                failed = False
            except (OSError, ValueError) as e:
                self._say_once('Unfinished transfers could not be saved: %s', e)
                failed = True
                if last:
                    return

    def _content(self, items: list[dict]) -> str:
        """The file: one item a line, no more than it may hold."""
        oldest = time.time() - MAX_AGE
        lines, texts, room = [], {}, MAX_BYTES
        for i in sorted(items, key=_order)[:MAX_ITEMS]:
            if i['status'] not in ('queued', 'running') and _when(i) < oldest:
                continue
            known = self._texts.get(i['mark'])
            text = known[1] if known and known[0] is i else json.dumps(i, separators=(',', ':'))
            if len(text) > room and i['parts']:
                text = json.dumps({**i, 'parts': {}}, separators=(',', ':'))
            if len(text) > room:
                self._say_once('Too many files in "%s": its Retry is gone after a restart', i['title'])
                continue
            texts[i['mark']] = i, text
            room -= len(text)
            lines.append(text)
        self._texts = texts
        return f'{{"v":{VERSION},"items":[\n' + ',\n'.join(lines) + '\n]}\n'
