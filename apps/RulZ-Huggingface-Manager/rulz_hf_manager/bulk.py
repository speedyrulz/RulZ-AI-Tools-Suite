"""One action on many repos: delete, make private, make public, download. No NiceGUI here; the button, the questions and
the list of results are in ui/bulk.py.

A delete is for good and "make public" shows private files to everybody, so what counts here is which repos are touched
and that the result is true. An action works on the ``Item``s the user confirmed and on nothing else. Each repo is
looked up right before it is deleted or made public: it must still have that name and be that same repo (``Item.uid``).
What cannot be checked is left alone. A result says "deleted" or "private now" only when the Hub said so."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from huggingface_hub import errors as hf_errors

from . import hub, space, unfinished
from .alerts import without_tokens
from .platform_utils import disk_room

log = logging.getLogger('rulz_hf_manager')

MAX_CHANGES = 200  # repos in one delete or change of visibility: every one of them is listed by name
MAX_DOWNLOADS = unfinished.MAX_ITEMS  # as many waiting downloads as are known again after a restart
LOOK_AT_ONCE = 8

DONE, SAME, LEFT, FAILED, UNKNOWN, UNTRIED = 'done', 'same', 'left', 'failed', 'unknown', 'untried'
ORDER = (FAILED, UNKNOWN, LEFT, UNTRIED, DONE, SAME)  # in the list of results: first what needs a look
WORDS = {
    'delete': {DONE: 'deleted'},
    'private': {DONE: 'private now'},
    'public': {DONE: 'public now', SAME: 'public already'},
    'download': {DONE: 'started', LEFT: 'not started'},
}
_WORDS = {LEFT: 'left alone', FAILED: 'failed', UNKNOWN: 'not known', UNTRIED: 'not tried'}

Stop = Callable[[], bool]
Tell = Callable[[int, 'Item'], None]


@dataclass(frozen=True)
class Item:
    """One ticked repo, as the dialog lists it."""
    kind: str
    id: str
    visibility: str = ''
    size: int | None = None
    hidden: bool = False  # the name filter hides its row
    uid: str = ''  # the Hub's own id, looked up before the user was asked (see look_first)


@dataclass(frozen=True)
class Result:
    item: Item
    outcome: str
    text: str = ''


@dataclass
class Report:
    """What became of each repo. Filled while the action runs: what has no result was not tried."""
    action: str
    items: list[Item]
    results: list[Result] = field(default_factory=list)
    before: list[Result] = field(default_factory=list)  # ticked too, but left out of the question, which said so
    stopped: str = ''  # why it ended before the last repo
    cancelled: bool = False

    def add(self, item: Item, outcome: str, text: str = '') -> None:
        self.results.append(Result(item, outcome, text))

    def groups(self) -> list[tuple[str, str, list[Result]]]:
        """(outcome, what to call it, the repos), for each outcome there is."""
        rows = [*self.before, *self.results, *(Result(i, UNTRIED) for i in self.untried)]
        found = [(o, [r for r in rows if r.outcome == o]) for o in ORDER]
        return [(o, WORDS[self.action].get(o) or _WORDS[o], some) for o, some in found if some]

    def summary(self) -> str:
        return ', '.join(f'{len(some)} {word}' for _, word, some in self.groups()) + '.'

    @property
    def untried(self) -> list[Item]:
        had = {(r.item.kind, r.item.id) for r in self.results}
        return [i for i in self.items if (i.kind, i.id) not in had]

    @property
    def all_good(self) -> bool:
        return not self.untried and all(r.outcome in (DONE, SAME) for r in self.results)

    @property
    def plain(self) -> bool:
        """The summary says it all: no repo has a word of its own."""
        return self.all_good and not any(r.text for r in self.results)


class _Over(Exception):
    """The rest is not tried. ``result``: (outcome, text) of the repo it happened with; None: that was not tried too."""

    def __init__(self, why: str, result: tuple[str, str] | None = None) -> None:
        super().__init__(why)
        self.result = result


class _Leave(Exception):
    """This repo is left alone; its text says why."""


class _Cancelled(_Over):
    pass


# --------------------------------------------------------------------------------------------------
# What an error means
# --------------------------------------------------------------------------------------------------

def _status(e: BaseException) -> int | None:
    return getattr(getattr(e, 'response', None), 'status_code', None)


def ends_all(e: BaseException) -> str:
    """Why nothing more is asked for after this error: a refused token or too many requests. '' for any other."""
    status = _status(e)
    if status == 401:  # (the library calls most of these "repository not found")
        return 'Your token was rejected (401). Check it in Settings.'
    return hub.friendly_error(e) if status == 429 else ''


def _refused(e: BaseException) -> bool:
    """A clear no: nothing was changed. Anything else (no answer, a failing Hub) can come after the change was made."""
    return isinstance(e, hub.OtherRepo) or 400 <= (_status(e) or 0) < 500 and _status(e) != 408


def reason(e: BaseException) -> str:
    said = (getattr(e, 'server_message', None) or '').strip()
    if _status(e) in (402, 403) and said:  # e.g. no room left for private files, or a plan without them
        said = without_tokens(said.splitlines()[0])[:300].rstrip('.')
        return f'The Hub refused it ({_status(e)}): {said}.'
    if _status(e) == 404:
        return 'Not found, or your token cannot access it.'
    said = without_tokens(hub.friendly_error(e)).rstrip()
    return said if said.endswith(('.', '!', '?')) else f'{said}.'  # another sentence can follow


# --------------------------------------------------------------------------------------------------
# Before the question: the repos as they are now
# --------------------------------------------------------------------------------------------------

def look_first(action: str, items: list[Item], listed_at: float | None, stop: Stop, tell: Tell) \
        -> tuple[list[Item], list[Result]]:
    """Before a delete or "make public" is asked about: (the repos it is for, as they are now, and the others with the
    reason). ``listed_at``: when the list they were ticked in was read. Raises when the token is refused or the Hub is
    asked too often."""
    ready: list[Item] = []
    others: list[Result] = []

    def look(item: Item) -> hub.Seen | Exception:
        try:
            return hub.look_at(item.kind, item.id)
        except Exception as e:  # noqa: BLE001  (told for this repo)
            return e

    for some in hub.chunks(items, LOOK_AT_ONCE):
        if stop():
            break
        tell(len(ready) + len(others), some[0])
        for item, seen in zip(some, hub.each(look, some, LOOK_AT_ONCE)):
            if isinstance(seen, Exception):
                if ends_all(seen):
                    raise hub.FriendlyError(ends_all(seen))
                others.append(Result(item, LEFT, _not_looked_up(seen)))
            elif why := _another(item, seen):
                others.append(Result(item, LEFT, why))
            elif listed_at and seen.created and seen.created.timestamp() > listed_at:
                others.append(Result(item, LEFT, 'It was made after this list was read. Refresh the list first.'))
            elif action == 'public' and seen.visibility == 'public':
                others.append(Result(item, SAME))
            else:
                ready.append(replace(item, uid=seen.uid, visibility=seen.visibility or item.visibility,
                                     size=item.size if seen.size is None else seen.size))
    return ready, others


def _not_looked_up(e: Exception) -> str:
    return reason(e) if _status(e) in (403, 404) else f'It could not be looked up. {reason(e)}'


def _another(item: Item, seen: hub.Seen) -> str:
    if seen.id != item.id:
        return f'It is called {seen.id} now. Refresh the list first.'
    return '' if seen.uid else 'The Hub did not say which repo this is.'


# --------------------------------------------------------------------------------------------------
# The changes, one repo after the other
# --------------------------------------------------------------------------------------------------

def run(report: Report, stop: Stop, tell: Tell) -> None:
    """Do it for ``report.items``. One failure does not stop the rest; a refused token, too many requests and ``stop``
    do. Never raises."""
    step = {'delete': _delete, 'private': _private, 'public': _public}[report.action]
    for n, item in enumerate(report.items):
        try:
            if stop():
                raise _Cancelled('Cancelled.')
            tell(n, item)
            report.add(item, *step(item, stop))
        except _Leave as e:
            report.add(item, LEFT, str(e))
        except _Over as e:
            if e.result:
                report.add(item, *e.result)
            report.stopped, report.cancelled = str(e), isinstance(e, _Cancelled)
            return
        except Exception as e:  # noqa: BLE001  (a fault of the app: this one may have been changed, so it says so)
            log.warning('Bulk action, %s %s', item.kind, item.id, exc_info=True)
            report.add(item, UNKNOWN, f'Something went wrong here: {reason(e)}')


def _check(item: Item, stop: Stop) -> hub.Seen:
    """Right before a change that cannot be taken back: is it still the repo that was confirmed?"""
    try:
        seen = hub.look_at(item.kind, item.id)
    except Exception as e:  # noqa: BLE001
        if why := ends_all(e):
            raise _Over(why, (LEFT, f'It could not be looked up. {why}')) from e
        raise _Leave(_not_looked_up(e)) from e
    if why := _another(item, seen):
        raise _Leave(why)
    if seen.uid != item.uid:
        raise _Leave('It was deleted and made anew since you were asked. This is another repo.')
    if stop():
        raise _Cancelled('Cancelled.')
    return seen


def _send(change: Callable[..., None], *args: Any) -> Exception | None:
    try:
        with hub.only_this_repo():
            change(*args)
    except Exception as e:  # noqa: BLE001
        log.info('Bulk action, %s: %s', args[:2], reason(e))
        if why := ends_all(e):
            raise _Over(why, (FAILED, why)) from e
        if isinstance(e, hub.OtherRepo):
            raise _Leave(f'{e} Refresh the list first.') from e
        return e
    return None


_LATER = 'Look again in a few minutes.'  # the Hub may still be at work on a change that it gave no answer to


def _delete(item: Item, stop: Stop) -> tuple[str, str]:
    _check(item, stop)
    error = _send(hub.delete_repo, item.kind, item.id)
    if error is None:
        return DONE, ''
    if _refused(error):
        return FAILED, reason(error)
    try:  # no clear answer: is it still there?
        seen = hub.look_at(item.kind, item.id)
    except Exception as e:  # noqa: BLE001
        if _status(e) == 404:  # (also said of a repo that this token may not see any more)
            return UNKNOWN, f'{reason(error)} It is probably deleted: the Hub does not find it any more.'
        result = UNKNOWN, f'{reason(error)} It may be deleted: that could not be checked.'
        if why := ends_all(e):
            raise _Over(why, result) from e
        return result
    if (seen.id, seen.uid) == (item.id, item.uid):
        return UNKNOWN, f'{reason(error)} It was still there right after that, but it may still be deleted. {_LATER}'
    if seen.uid and seen.uid != item.uid:
        return UNKNOWN, f'{reason(error)} Another repo is there now.'
    now = f'It is called {seen.id} now.' if seen.id != item.id else 'It could not be checked whether it is still there.'
    return UNKNOWN, f'{reason(error)} {now} {_LATER}'


def _private(item: Item, stop: Stop) -> tuple[str, str]:
    # Without a look before it: a list that is out of date must not leave one public.
    return _set_visibility(item, 'private')


def _public(item: Item, stop: Stop) -> tuple[str, str]:
    if _check(item, stop).visibility == 'public':
        return SAME, ''
    return _set_visibility(item, 'public')


def _set_visibility(item: Item, target: str) -> tuple[str, str]:
    error = _send(hub.set_private, item.kind, item.id, target == 'private')
    if error is not None and _status(error) == 404:
        return FAILED, reason(error)
    now = ''
    try:
        seen = hub.look_at(item.kind, item.id)
        if seen.id == item.id:
            now, unread = seen.visibility, 'The Hub did not say it clearly.'
        else:
            unread = f'It is called {seen.id} now.'
    except Exception as e:  # noqa: BLE001
        unread = reason(e)
        if why := ends_all(e):
            result = (FAILED, reason(error)) if error and _refused(error) else \
                (UNKNOWN, f'It could not be checked whether it is {target} now.')
            raise _Over(why, result) from e
    if now == target:
        return DONE, f'It is {target}, but this change went wrong: {reason(error)}' if error else ''
    if now and error and not _refused(error):
        return UNKNOWN, (f'{reason(error)} It was still {now} right after that, but it may still become {target}. '
                         f'{_LATER}')
    if now:
        return FAILED, f'{reason(error)} It is still {now}.' if error else \
            f'The Hub took the change, but it was still {now} right after that.'
    if error and _refused(error):
        return FAILED, f'{reason(error)} What it is now could not be checked.'
    return UNKNOWN, f'It could not be checked whether it is {target} now. {reason(error) if error else unread}'


# --------------------------------------------------------------------------------------------------
# Downloads: what each repo takes, before the first one starts
# --------------------------------------------------------------------------------------------------

@dataclass
class Download:
    item: Item
    fs: hub.RemoteFS
    entries: list[hub.Entry]  # the top of the repo: files and folders
    target: Path
    need: space.Need
    note: str = ''


def _same_folder(path: str | Path) -> str:
    """The same text for two paths that can be one folder: Windows and macOS do not tell a from A, and Windows drops
    dots and spaces at the end of a name."""
    return '/'.join(part.rstrip('. ') for part in str(path).replace('\\', '/').casefold().split('/'))


def targets_of(jobs: Iterable[Any]) -> dict[str, tuple[str, str]]:
    """{folder: the repo whose files go there} of the downloads that run or wait."""
    return {_same_folder(j.redo['target']): (j.redo['kind'], j.redo['repo_id'])
            for j in jobs if j.active and j.redo and j.redo['op'] == 'download'}


def folder_taken(item: Item, target: Path, targets: dict[str, tuple[str, str]]) -> str:
    """Why ``item`` cannot be downloaded into ``target`` now, '' when it can: one download at a time in a folder."""
    who = targets.get(_same_folder(target.absolute()))
    if who is None:
        return ''
    if who == (item.kind, item.id):
        return 'It is being downloaded already, or a part of it.'
    return f'It would go into the same folder as {who[1]}. Download it afterwards.'


def places_left(jobs: Iterable[Any]) -> int:
    """How many more downloads can be started, so that all are known again after a restart."""
    return max(0, MAX_DOWNLOADS - sum(j.active and (j.redo is not None or j.no_retry in unfinished.KEPT) for j in jobs))


def look_at_downloads(items: list[Item], folder: Callable[[str, str], Path], jobs: Iterable[Any], stop: Stop,
                      tell: Tell) -> tuple[list[Download], Report]:
    """List the files of each repo, one repo after the other, and sum up what they take: (what can be downloaded, a
    report with the reason for each of the others). ``folder(kind, id)``: where a repo goes."""
    report = Report('download', items)
    ready: list[Download] = []
    targets = targets_of(jobs)
    for n, item in enumerate(items):
        if stop():
            report.stopped, report.cancelled = 'Cancelled.', True
            break
        tell(n, item)
        target = folder(item.kind, item.id)
        if why := folder_taken(item, target, targets):
            report.add(item, LEFT, why)
            continue
        try:
            fs = hub.open_fs(item.kind, item.id)
            entries = fs.list_dir('')
        except Exception as e:  # noqa: BLE001
            if why := ends_all(e):
                report.add(item, LEFT, why)
                report.stopped = why
                break
            empty = isinstance(e, hf_errors.RevisionNotFoundError)  # not even a first commit
            report.add(item, LEFT, 'It is empty.' if empty else reason(e))
            continue
        if all(e.path == '.gitattributes' for e in entries):  # the Hub puts that one into every new repo
            report.add(item, LEFT, 'It is empty.')
            continue
        need, note = space.Need(), ''
        try:
            files = fs.files_for_download(entries)
            need = (space.bucket_need if fs.is_bucket else space.repo_need)(files, target)
        except Exception as e:  # noqa: BLE001
            if why := ends_all(e):
                report.add(item, LEFT, why)
                report.stopped = why
                break
            log.info('Size of %s not known: %s', item.id, e)  # as for one repo: it starts, and says what is wrong
            note = f'Its size could not be looked up, so the free space was not checked for it. {reason(e)}'
        targets[_same_folder(target.absolute())] = item.kind, item.id
        ready.append(Download(item, fs, entries, target, need, note))
    return ready, report


def total(ready: list[Download]) -> space.Need:
    return space.Need(*(sum(numbers) for numbers in zip(*(d.need for d in ready))))


def by_drive(ready: list[Download], root: Path) -> list[tuple[Path, list[Download]]]:
    """The downloads that share a drive, with a folder on it: ``root``, or that of one of them where a link in between
    leads to another drive. (Reads the disks: not on the event loop.)"""
    here = disk_room(root)
    drives: dict[str, tuple[Path, list[Download]]] = {}
    for d in ready:
        room = disk_room(d.target)
        volume = room.volume if room else ''
        drives.setdefault(volume, (root if here and here.volume == volume else d.target, []))[1].append(d)
    return list(drives.values())


# --------------------------------------------------------------------------------------------------
# For the dialogs
# --------------------------------------------------------------------------------------------------

def why_not(namespace: str | None, namespaces: list[str], token_role: str) -> str:
    """Why repos of ``namespace`` cannot be deleted or changed; '' when they may be. (The Hub has the last word: a role
    in an organization, or a token for some repos only, is not known here.)"""
    if not namespaces:
        return 'Add a token with write access in Settings first.'
    if (namespace or '').casefold() not in {n.casefold() for n in namespaces}:  # it can be typed, in any case
        return 'Only for your own repos and those of your organizations.'
    if token_role == 'read':
        return 'Your token can only read. Add one with write access in Settings.'
    return ''


def sizes(items: list[Item]) -> str:
    known = [i.size for i in items if i.size is not None]
    text = hub.human_size(sum(known)) if known else ''
    if unknown := len(items) - len(known):
        text += f'{" and " if text else ""}{unknown} of unknown size'
    return text


def jobs_with(items: list[Item], jobs: Iterable[Any]) -> list[str]:
    """The titles of this app's running or waiting jobs that read or change one of these repos."""
    ids = {(i.kind, i.id) for i in items}

    def touches(job: Any) -> bool:
        redo = job.redo or {}
        return bool(ids & {job.repo, (redo.get('kind'), redo.get('repo_id')),
                           (redo.get('dest_kind'), redo.get('dest_id'))})
    return [j.title for j in jobs if j.active and touches(j)]


def counted(items: list[Item]) -> str:
    """'2 models, 1 bucket'"""
    kinds = Counter(i.kind for i in items)
    return ', '.join(f'{kinds[k]} {hub.KIND_LABEL[k].lower()}{"s" if kinds[k] != 1 else ""}'
                     for k in hub.KINDS if kinds[k])
