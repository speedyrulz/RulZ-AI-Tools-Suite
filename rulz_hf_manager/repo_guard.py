"""Keeps this app's own writes to a repo and the deletion of its old files (purge.py) apart. A file that nothing uses
can be in use again a moment later: an upload of the same content sends nothing, its commit only names the file.

``writing`` stands around every write of this app into a model, dataset or Space, ``purging`` around a deletion. A
transfer writes in a process of its own, so for it ``writing`` stands in the app, around that process. When it is not
certain that a deletion is over, ``close`` keeps the repo closed to writes for a while, and a write that ended badly
keeps deletions away. Both must outlive the app: ``holds`` gives them for transfers.json, ``on_change`` says when they
changed, and purge.py brings them back at the next start. Only this process is seen here; what else can write is asked
about by purge.py.

Also loaded by ``hub`` and by a transfer's own process: it imports nothing of the app."""

from __future__ import annotations

import copy
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager

KINDS = ('model', 'dataset', 'space')  # a bucket has no old files, so nothing is kept apart there
LATE = 600.0  # seconds in which the Hub may still save what a write that ended badly had sent
CLOSED = 3600.0  # and in which it may still delete the files of a request whose end nobody saw

Key = tuple[str, str]  # kind, name in one case


class RepoBusy(Exception):
    """Nothing was done: the repo is being written to, or its old files are being deleted. Its text says which."""
    clear_no = True


def clear_no(e: BaseException) -> bool:
    """Whether it is certain after this error that nothing was changed, and that nothing will be: the Hub refused it, or
    it was never sent. An error that knows it says so (``clear_no``). Anything else (no answer, a failing Hub) can come
    after the change was made."""
    said = getattr(e, 'clear_no', None)
    if said is not None:
        return said is True
    status = getattr(getattr(e, 'response', None), 'status_code', None)
    return 400 <= (status or 0) < 500 and status != 408


class _Purge:
    """Old files are being deleted. ``is_it``: see ``purging``."""

    def __init__(self, name: str, is_it: Callable[[str], bool] | None) -> None:
        self.name, self.is_it = name, is_it

    def refuse(self, other: str = '') -> None:
        raise RepoBusy(f'Old files are being deleted from {self.name} right now{self._also(other)}. Wait until that '
                       'has ended.')

    @staticmethod
    def _also(other: str) -> str:
        return f', and {other} may be the same repo' if other else ''


class _Closed(_Purge):
    """They may still be being deleted. ``shas``: which ones; None: not known."""

    def __init__(self, kind: str, name: str, is_it: Callable[[str], bool] | None, uid: str,
                 shas: frozenset[str] | None, until: float) -> None:
        super().__init__(name, is_it)
        self.key, self.uid, self.shas, self.until = _key(kind, name), uid, shas, until

    def refuse(self, other: str = '') -> None:
        sooner = '' if self.shas is None else (', or until a storage report without a warning does not list them any '
                                              'more')
        raise RepoBusy(f'Old files may still be being deleted from {self.name}{self._also(other)}. Wait until '
                       f'{clock(self.until - time.monotonic())}{sooner}.')


_lock = threading.Lock()
_purges: dict[Key, _Purge] = {}
_closed: list[_Closed] = []
_writes: Counter[Key] = Counter()
_ended_badly: dict[Key, float] = {}  # -> until when (monotonic) something of it may still come
_names: dict[Key, str] = {}  # as it was written last
on_change: Callable[[], None] | None = None  # called whenever ``holds`` has other content, in any thread


def _key(kind: str, repo_id: str) -> Key:
    return kind, repo_id.casefold()


def clock(left: float, form: str = '%H:%M') -> str:
    """'14:05', the minute in which ``left`` seconds are surely over."""
    return time.strftime(form, time.localtime(time.time() + left + 59))


@contextmanager
def _state() -> Iterator[None]:
    """Under the lock, and without what is over. Tells ``on_change`` afterwards, when no lock is held."""
    try:
        with _lock:
            before, now = (list(_closed), dict(_ended_badly)), time.monotonic()
            _closed[:] = [c for c in _closed if c.until > now]
            for key in [k for k, until in _ended_badly.items() if until <= now]:
                del _ended_badly[key]
            try:
                yield
            finally:
                changed = before != (_closed, _ended_badly)
    finally:
        if changed and on_change is not None:
            on_change()


def holds() -> list[dict]:
    """What outlives the app, with the time of day: 'purge' for a repo that is closed to writes, 'write' for one that is
    closed to deletions."""
    with _lock:
        now, ahead = time.monotonic(), time.time() - time.monotonic()
        return [{'what': 'purge', 'kind': c.key[0], 'repo': c.name, 'uid': c.uid,
                 'shas': None if c.shas is None else sorted(c.shas), 'until': c.until + ahead}
                for c in _closed if c.until > now] + [
                {'what': 'write', 'kind': key[0], 'repo': _names[key], 'uid': '', 'shas': None, 'until': until + ahead}
                for key, until in _ended_badly.items() if until > now]


@contextmanager
def writing(kind: str, repo_id: str, repeats: bool = False) -> Iterator[None]:
    """Around a write. Raises ``RepoBusy`` before anything is sent while old files of that repo are, or may be, being
    deleted. Can be nested. ``repeats``: a request that got no answer is sent again in there, so also after a clear no
    the first one may still be at work."""
    if kind not in KINDS:
        yield
        return
    key = _key(kind, repo_id)
    others: set[_Purge] = set()  # of the same kind under another name, and not of this repo
    while True:
        with _state():
            if key in _purges:
                _purges[key].refuse()
            for closed in _closed:
                if closed.key == key:
                    closed.refuse()
            ask = [p for k, p in (*_purges.items(), *((c.key, c) for c in _closed))
                   if k[0] == kind and p.is_it is not None and p not in others]
            if not ask:
                _writes[key] += 1
                _names[key] = repo_id
                break
        for purge in ask:  # (asks the Hub: not under the lock)
            if purge.is_it(repo_id):
                purge.refuse(repo_id)
            others.add(purge)
    try:
        yield
    except BaseException as e:
        if repeats and not isinstance(e, RepoBusy) or not clear_no(e):
            ended_badly(kind, repo_id)
        raise  # (after a clear no, what an earlier write left behind still counts)
    finally:
        with _lock:
            _writes[key] -= 1
            if not _writes[key]:
                del _writes[key]


@contextmanager
def purging(kind: str, repo_id: str, is_it: Callable[[str], bool] | None = None) -> Iterator[None]:
    """Around a deletion of old files, from before the last look at the repo until after the check of the result.
    ``is_it``: whether another name means this repo too, or may (after a rename, the Hub takes the old one as well)."""
    key = _key(kind, repo_id)
    with _lock:
        if key in _purges:
            _purges[key].refuse()
        _purges[key] = _Purge(repo_id, is_it)
    try:
        yield
    finally:
        with _lock:
            del _purges[key]


def ended_badly(kind: str, repo_id: str, left: float = LATE) -> None:
    """A write into this repo ended, and for ``left`` seconds something of it may still come."""
    if kind not in KINDS or left <= 0:
        return
    key = _key(kind, repo_id)
    with _state():
        _names.setdefault(key, repo_id)
        _ended_badly[key] = max(_ended_badly.get(key, 0.0), time.monotonic() + min(left, LATE))


def late(kind: str, repo_id: str) -> float:
    """For how many seconds something may still come of a write into this repo that ended badly."""
    with _lock:
        return max(0.0, _ended_badly.get(_key(kind, repo_id), 0.0) - time.monotonic())


def close(kind: str, repo_id: str, is_it: Callable[[str], bool] | None = None, uid: str = '',
          shas: frozenset[str] | None = None, left: float = CLOSED) -> _Closed | None:
    """Old files of this repo may still be being deleted: nothing is written to it for ``left`` seconds, or until
    ``looked`` finds that none of ``shas`` is there any more (None: not known which, so only the time counts). Another
    deletion is not held back. ``is_it``: as for ``purging``. What it returns is for ``settle``."""
    if left <= 0:
        return None
    closed = _Closed(kind, repo_id, is_it, uid, shas, time.monotonic() + min(left, CLOSED))
    with _state():
        _closed.append(closed)
    return closed


def settle(closed: _Closed, shas: frozenset[str]) -> None:
    """The result was looked at: only ``shas`` may still go, and their time begins now. None of them: it is open."""
    with _state():
        _closed[:] = [c for c in _closed if c is not closed]
        if shas:
            again = copy.copy(closed)
            again.shas, again.until = shas, time.monotonic() + CLOSED
            _closed.append(again)


def looked(kind: str, uid: str, listed: frozenset[str]) -> None:
    """The whole list of large files of the repo with this id (the Hub's own) was read, and this is in it. Not to be
    called when a file in use is missing from it: then others can be missing too."""
    with _state():
        _closed[:] = [c for c in _closed if not (c.key[0] == kind and uid and c.uid == uid and c.shas is not None
                                                 and not c.shas & listed)]


def busy(kind: str, repo_id: str) -> str:
    """Why old files of this repo cannot be deleted now, as far as this app's own writes go: '' or a sentence."""
    key = _key(kind, repo_id)
    with _state():
        if _writes[key]:
            return f'This app is writing to {repo_id} right now. Wait until that has ended.'
        if key not in _ended_badly:
            return ''
        left = _ended_badly[key] - time.monotonic()
    return (f'The last write of this app to {repo_id} failed or was cut off, and the Hub may still save part of it. '
            f'Wait until {clock(left)}.')


def others(kind: str) -> list[str]:
    """The names of all repos of this kind that ``busy`` has something to say about."""
    with _state():
        return sorted(_names[k] for k in {*_writes, *_ended_badly} if k[0] == kind)
