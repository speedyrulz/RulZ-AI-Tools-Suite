"""Deletes old large files of a repo for good: files of the storage report (storage.py) that the user ticked. No
NiceGUI here; the questions and the result are in ui/purge.py.

This is the one thing in the app that nothing brings back, so:
- only what was confirmed goes, and only while a new report, made right before, says the same of it as the one the user
  saw. Any difference, and anything that cannot be found out, ends it before something is sent;
- nothing may write to the repo meanwhile: a commit can put an old file in use again. What this app writes itself is
  held back (repo_guard.py), the attached vast.ai instance is asked, and for the rest the user answers;
- the history stays as it is, so every branch, tag and pull request keeps its commit;
- it is sent once. Whatever the answer was, the Hub is asked afterwards what is there, and only a file that its list
  does not show any more is called gone. While one may still go, the app writes nothing to the repo: an upload of the
  same content would only name the file that disappears. That is on the disk before anything is sent, so it also holds
  when the app ends at any moment after it."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from huggingface_hub.utils import get_session, hf_raise_for_status

from . import bulk, hub, remote_agent, repo_guard, storage, vast
from .storage import BigFile, Report, Stop, Stopped, Tell

log = logging.getLogger('rulz_hf_manager')

MAX = 1000  # as many as the Hub takes in one request, and there is only one
AFTER_WAITS = (2.0, 4.0, 8.0, 15.0, 30.0)  # seconds between the looks at the result: the Hub may need a while
AFTER_LIMIT = 120.0  # and no new look begins later than this

Alarm = tuple[str, list[str]]  # a text, and the names it is about


class NothingSent(Exception):
    """It ended before anything was sent. Its text says why."""


class NoAnswer(NothingSent):
    """The attached vast.ai instance does not say what it does."""


@dataclass(frozen=True)
class Order:
    """What the user confirmed, as the dialog showed it."""
    shown: Report
    chosen: tuple[BigFile, ...]
    conn: vast.Conn | None = None  # the instance that was attached then
    silent: bool = False  # it did not answer, the dialog said so, and the user went on


@dataclass
class Result:
    """What became of it. Filled while it runs; also the ``report`` of its job (as bulk.Report is for a bulk action)."""
    kind: str
    repo_id: str
    files: tuple[BigFile, ...]
    action: str = 'purge'
    sent: bool = False
    stopped: str = ''  # nothing was sent: why
    cancelled: bool = False  # by the user, or by the end of the app
    refusal: str = ''  # the Hub said clearly no
    unclear: str = ''  # it gave no clear answer
    unchecked: str = ''  # why the (last) look at the result failed
    seen: bool = False  # one look came through: what follows is from the last one that did
    doubtful: bool = False  # the list misses a file in use: so what else is not in it may be there all the same
    gone: list[BigFile] = field(default_factory=list)  # not in the Hub's list any more
    left: list[BigFile] = field(default_factory=list)  # refused, and still in the list
    unknown: list[BigFile] = field(default_factory=list)  # still in the list, which may change
    warnings: list[Alarm] = field(default_factory=list)  # something may be lost that should not be
    notes: list[str] = field(default_factory=list)  # good to know
    closed_until: str = ''  # until then the app writes nothing to the repo, because of ``pending``. With the day: the
    # card in Activity says it for weeks.

    @property
    def pending(self) -> list[BigFile]:
        """The files that the Hub may still delete."""
        if not self.sent or self.refusal:
            return []
        return [f for f in self.files if self.doubtful or f not in self.gone]

    @property
    def keep_off(self) -> str:
        if not self.pending:
            return ''
        if self.doubtful:
            return ('The Hub\'s list is not complete, so more may still be deleted. Do not upload or copy anything to '
                    'this repo until a storage report without a warning does not list the chosen files. This app '
                    f'refuses to do it until then, or until {self.closed_until}.')
        return ('Do not upload or copy anything to this repo until a storage report without a warning does not list '
                f'{"this file" if len(self.pending) == 1 else "these files"} any more: a new copy of the same content '
                f'could be deleted too. This app refuses to do it until then, or until {self.closed_until}.')

    @property
    def all_good(self) -> bool:
        return (self.sent and self.seen and len(self.gone) == len(self.files)
                and not (self.refusal or self.unchecked or self.warnings))

    def summary(self) -> str:
        if not self.sent:
            return f'Nothing was deleted. {self.stopped}'
        said = [text + (f' {", ".join(names[:3])}{"..." if len(names) > 3 else "."}' if names else '')
                for text, names in self.warnings]
        if self.refusal:
            said.append(self.refusal)
        if self.unclear and not self.all_good:
            said.append(f'The Hub gave no clear answer: {self.unclear}')
        if self.gone:
            said.append(f'Gone for good: {amount(self.gone)}.')
        if self.left:
            said.append(f'Not deleted: {amount(self.left)}.')
        if self.unknown:
            said.append(f'Still there: {amount(self.unknown)}. {LATER}')
        if self.unchecked:
            said.append(('The last look at the result failed. ' if self.seen else NOT_CHECKED) + self.unchecked)
            if not self.seen:
                said.append('Open the storage report in a few minutes to see which files are gone.')
        if self.keep_off:
            said.append(self.keep_off)
        return ' '.join(said)


LATER = 'It may still be deleted. Look again in a few minutes.'
NOT_CHECKED = 'It was sent to the Hub, but the result could not be checked. '


def count(n: int, one: str, many: str = '') -> str:
    return f'{n:,} {one if n == 1 else many or one + "s"}'


def amount(files: Iterable[BigFile]) -> str:
    """'3 files, 5.0 GB'"""
    files = list(files)
    return f'{count(len(files), "file")}, {hub.human_size(sum(f.size for f in files))}'


def ref_name(ref: str) -> str:
    """'branch main', for 'refs/heads/main'"""
    for start, word in (('refs/heads/', 'branch'), ('refs/tags/', 'tag'), ('refs/pr/', 'pull request')):
        if ref.startswith(start):
            return f'{word} {ref.removeprefix(start)}'
    return ref


# --------------------------------------------------------------------------------------------------
# Whether it may be done
# --------------------------------------------------------------------------------------------------

def why_not(report: Report, namespaces: list[str], token_role: str) -> str:
    """Why no file of this report can be deleted; '' when they may be."""
    if report.kind not in storage.KINDS:
        return 'Buckets keep no old files.'
    if why := bulk.why_not(report.repo_id.split('/')[0], namespaces, token_role):
        return why
    if not report.trusted:
        return 'The Hub\'s two lists do not agree, so it is not certain that these files are unused.'
    return ''


def why_not_these(report: Report, chosen: Iterable[BigFile]) -> str:
    chosen = list(chosen)
    if not chosen:
        return 'No file is ticked.'
    if len(chosen) > MAX:
        return f'At most {MAX:,} files at a time. Ticked: {len(chosen):,}.'
    known = {f.sha: f for f in report.old}
    if len({f.sha for f in chosen}) < len(chosen) or any(known.get(f.sha) != f for f in chosen):
        return 'What is ticked is not in this report. Press "Check again".'
    return ''


def _same_repo(kind: str, name: str, uid: str, other: str) -> str | None:
    """Whether ``other``, a repo of the same kind, is the one with this name and id: None when it is not. Else what to
    say about that. The Hub takes an old name too, so a job that began before a rename writes here."""
    if other.casefold() == name.casefold():
        return ''
    try:
        its = hub.look_at(kind, other).uid
    except Exception as e:  # noqa: BLE001
        if bulk._status(e) == 404:
            return None
        return f' ({other} may be this repo under another name. That could not be looked up: {bulk.reason(e)})'
    known = bool(its and uid)
    if known and its != uid:
        return None
    return f' ({other} {"is" if known else "may be"} this repo under another name.)'


def _means(kind: str, name: str, uid: str) -> Callable[[str], bool]:
    """For repo_guard: whether another name means this repo, or may."""
    return lambda other: _same_repo(kind, name, uid, other) is not None


def take_over(holds: Iterable[dict]) -> None:
    """What an earlier run of the app held back (``repo_guard.holds``, read from the file) is held back again. No longer
    than it can be: this computer's clock may have been set back."""
    for h in holds:
        kind, name, left = h['kind'], h['repo'], h['until'] - time.time()
        if h['what'] == 'purge':
            shas = None if h['shas'] is None else frozenset(h['shas'])
            repo_guard.close(kind, name, _means(kind, name, h['uid']), h['uid'], shas, left)
        else:
            repo_guard.ended_badly(kind, name, left)


def look_for_writers(order: Order, jobs: Callable[[], Iterable[Any]], stop: Stop) -> None:
    """Raise ``NothingSent`` when something writes to the repo, or when that cannot be told; ``NoAnswer`` when only the
    attached instance does not say it. ``jobs``: this app's jobs, without the one that asks."""
    shown = order.shown
    names: dict[str, str | None] = {}

    def same(other: str) -> str | None:
        if stop():
            raise Stopped
        if other not in names:
            names[other] = _same_repo(shown.kind, shown.repo_id, shown.uid, other)
        return names[other]

    for other in (shown.repo_id, *repo_guard.others(shown.kind)):
        if (why := repo_guard.busy(shown.kind, other)) and (note := same(other)) is not None:
            raise NothingSent(why + note)
    for job in jobs():
        for kind, other in bulk.repos_of(job) if job.active else ():
            if kind == shown.kind and (note := same(other)) is not None:
                raise NothingSent(f'This app is still busy with the repo: "{job.title}". Wait until that has ended.'
                                  f'{note}')
    now = vast.attached()  # its newest address
    if (now or order.conn) and not vast.same_instance(now, order.conn):
        raise NothingSent('The attached vast.ai instance is not the one it was when you were asked. Start again.')
    if now is None:
        return
    try:
        saves = _saves_of(vast.shared_jobs(now, fresh=True))
    except Exception as e:  # noqa: BLE001
        log.info('Old files: the instance did not say what it does: %s', e)
        if order.silent:
            return
        raise NoAnswer(f'The attached vast.ai instance ({now.title}) did not say whether it saves to this repo. '
                       f'{bulk.reason(e)}') from e
    for title, kind, other, left in saves:
        if kind == shown.kind and (note := same(other)) is not None:
            raise NothingSent((f'The vast.ai instance is saving to this repo: "{title}". Wait until that has ended.'
                               if left is None else
                               f'A save of the vast.ai instance to this repo failed or was cut off, and the Hub may '
                               f'still save part of it: "{title}". Wait until {repo_guard.clock(left)}.') + note)


def _saves_of(answer: dict) -> list[tuple[str, str, str, float | None]]:
    """(title, kind, repo id, None) of each save that waits or runs on an instance, and of each that ended badly a
    moment ago, with the seconds in which something of it may still come. Raises when that cannot be read."""
    now = answer.get('now') or time.time()  # by the clock of the instance, which wrote the times below
    saves = []
    for st in answer['jobs']:
        if not vast.is_upload(st):
            continue
        left = None
        if st.get('state') in remote_agent.FINAL:
            if st['state'] == 'done' or not (st.get('started') or st.get('pid')):  # (its process never got to work)
                continue
            ended = st.get('finished') or st.get('last_seen')
            left = repo_guard.LATE - (max(0.0, now - ended) if ended is not None else 0.0)
            if left <= 0:
                continue
        saves.append((str(st.get('title') or st['id']), str(st['target']['kind']), str(st['target']['repo']), left))
    return saves


def _still_true(order: Order, fresh: Report) -> None:
    """Raise ``NothingSent`` unless the new report says the same of the repo and of each chosen file."""
    shown, again = order.shown, 'Press "Check again" and choose anew.'
    if fresh.uid != shown.uid:
        raise NothingSent(f'This is another repo now: it was deleted and made anew. {again}')
    if fresh.repo_id != shown.repo_id:
        raise NothingSent(f'The repo is called {fresh.repo_id} now. Open its page again.')
    if changed := _changed(shown.refs, fresh.refs):
        raise NothingSent(f'The repo has changed since the report was made ({", ".join(changed[:5])}). {again}')
    if not fresh.trusted:
        raise NothingSent('The Hub\'s two lists do not agree now, so it is not certain that these files are unused. '
                          f'{again}')
    old = {f.sha: f for f in fresh.old}
    for f in order.chosen:
        now, name = old.get(f.sha), f'"{f.name or f.sha[:12]}"'
        if f.sha in fresh.places:
            raise NothingSent(f'{name} is in use now. {again}')
        if now is None:
            raise NothingSent(f'{name} is not among the files that nothing uses any more. {again}')
        if (now.size, now.pushed) != (f.size, f.pushed):
            raise NothingSent(f'{name} has another size or date now, so it was uploaded again. {again}')


def _changed(before: dict[str, str], now: dict[str, str]) -> list[str]:
    """The names of the refs that are new, gone, or at another commit."""
    return [ref_name(r) for r in sorted({*before, *now}) if before.get(r) != now.get(r)]


# --------------------------------------------------------------------------------------------------
# Doing it
# --------------------------------------------------------------------------------------------------

def run(order: Order, result: Result, jobs: Callable[[], Iterable[Any]], stop: Stop, closing: Stop, tell: Tell,
        about_to_send: Callable[[], bool], note: Callable[[Callable[[], None]], str]) -> None:
    """Do it, and fill ``result``. Never raises. ``stop``: the user cancelled it, or the app is closing; ``closing``:
    only the latter, which is all that ends the look at the result. ``about_to_send``: from here on it cannot be
    cancelled; False when it already was. ``note(close)``: does ``close()``, and returns when that and the fact that it
    may have been sent are on the disk: ''. Else why they are not."""
    shown = order.shown
    means, closed = _means(shown.kind, shown.repo_id, shown.uid), []

    def close() -> None:
        closed.append(repo_guard.close(shown.kind, shown.repo_id, means, shown.uid,
                                       frozenset(f.sha for f in order.chosen)))
    try:
        ident = hub.whoami()
        if why := (why_not(shown, ident.namespaces if ident else [], ident.token_role if ident else '')
                   or why_not_these(shown, order.chosen)):
            raise NothingSent(why)
        with repo_guard.purging(shown.kind, shown.repo_id, means):
            tell('Looking whether something writes to the repo', 0, 0)
            look_for_writers(order, jobs, stop)
            fresh = storage.look(shown.kind, shown.repo_id, stop, tell)
            _still_true(order, fresh)
            tell('Looking whether something writes to the repo', 0, 0)
            look_for_writers(order, jobs, stop)
            if storage.refs_now(fresh.kind, fresh.repo_id, stop) != (fresh.repo_id, fresh.uid, fresh.refs):
                raise NothingSent('The repo changed while it was looked at. Press "Check again" and choose anew.')
            if not about_to_send():
                raise Stopped
            try:
                if why := note(close):
                    raise NothingSent(why)
                if closing():  # (that took a moment)
                    raise Stopped
                result.sent = True  # before it is: whatever happens from here on, it may have arrived
                tell('Deleting', 0, 0)
                error = _send(fresh, [f.sha for f in order.chosen])
                _look_after(fresh, result, error, closing, tell)
            finally:  # before writes are let in again
                if result.pending:
                    result.closed_until = repo_guard.clock(repo_guard.CLOSED, '%Y-%m-%d %H:%M')
                for c in closed:
                    repo_guard.settle(c, frozenset(f.sha for f in result.pending))
    except Exception as e:  # noqa: BLE001
        if result.sent:  # a fault of the app
            log.warning('Old files of %s: the look at the result failed', shown.repo_id, exc_info=True)
            result.unchecked = bulk.reason(e)
        elif isinstance(e, Stopped):
            result.cancelled, result.stopped = True, 'The app was closing.' if closing() else 'Cancelled.'
        else:
            known = isinstance(e, (NothingSent, storage.NoReport, repo_guard.RepoBusy))
            log.info('Old files of %s: nothing sent: %s', shown.repo_id, e, exc_info=not known)
            result.stopped = str(e) if known else bulk.reason(e)


def _send(repo: Report, shas: list[str]) -> Exception | None:
    """The request, once. No layer below repeats a POST, and a redirect is refused (``only_this_repo``)."""
    check = storage._Check(repo.kind, repo.repo_id, lambda: False, storage._nobody)  # its address and its headers
    try:
        with hub.only_this_repo(), hub._changes_listings():
            # rewriteHistory must be said: without it the Hub rewrites every commit that names one of the files.
            hf_raise_for_status(get_session().post(f'{check.base}/lfs-files/batch', headers=check.headers, json={
                'deletions': {'sha': shas, 'rewriteHistory': False}}))
    except Exception as e:  # noqa: BLE001
        log.info('Old files of %s: %s', repo.repo_id, bulk.reason(e))
        return e
    return None


class _Replaced(Exception):
    """Another repo has the name now."""


def _look_after(before: Report, result: Result, error: Exception | None, closing: Stop, tell: Tell) -> None:
    """What the Hub has now. It may still be at work, so it is asked again while a file is there that may still go."""
    if error is not None and bulk._refused(error):
        result.refusal = bulk.reason(error)
    elif error is not None:
        result.unclear = bulk.reason(error)
    chosen = {f.sha for f in result.files}
    began, found, failed = time.monotonic(), None, ''
    try:
        for wait in (*AFTER_WAITS, None):
            tell('Looking at the result', 0, 0)
            try:
                found, failed = _state(before, closing), ''
            except storage.NoReport as e:
                failed = str(e)
            # (A file in use that is missing: looked at again too, before that is said.)
            over = not failed and before.in_use <= found[0] and (result.refusal or not chosen & found[0])
            if over or wait is None or time.monotonic() - began > AFTER_LIMIT:
                break
            tell('Waiting for the Hub', 0, 0)
            until = time.monotonic() + wait
            while (left := until - time.monotonic()) > 0:
                if closing():
                    raise Stopped
                time.sleep(min(left, 0.1))
    except Stopped:
        failed = 'The app was closing.'
    except _Replaced:
        found, failed = None, 'Another repo has this name now.'
    result.unchecked = failed
    if found is None:
        return
    result.seen = True
    listed, refs, name = found
    result.gone = [f for f in result.files if f.sha not in listed]
    still = [f for f in result.files if f.sha in listed]
    result.left, result.unknown = (still, []) if result.refusal else ([], still)
    if name != before.repo_id:
        result.notes.append(f'The repo is called {name} now.')
    _look_at_used(before, result, listed)
    _look_at_refs(before, result, refs, name, closing)


def _state(before: Report, closing: Stop) -> tuple[frozenset[str], dict[str, str], str]:
    """(the names in the list of large files, the refs, the name of the repo). The refs last: a commit that comes while
    this is read should be seen."""
    listed = storage.listed_now(before.kind, before.repo_id, closing)
    name, uid, refs = storage.refs_now(before.kind, before.repo_id, closing)
    if uid != before.uid:
        raise _Replaced
    if before.in_use <= listed:
        repo_guard.looked(before.kind, uid, listed)
    return listed, refs, name


def _look_at_used(before: Report, result: Result, listed: frozenset[str]) -> None:
    lost = sorted(before.places[sha] + (sha,) for sha in before.in_use - listed)
    result.doubtful = bool(lost)
    if lost:
        result.warnings.append((
            f'{count(len(lost), "file")} in use {"is" if len(lost) == 1 else "are"} not in the Hub\'s list of large '
            'files any more, though not chosen. Look whether you can still download:',
            [f'{path} ({ref_name(ref)}), sha256 {sha[:12]}' for ref, path, sha in lost]))
    elif before.places:
        n = len(before.places)
        result.notes.append('The large file in use is still in the Hub\'s list.' if n == 1 else
                            f'All {n:,} large files in use are still in the Hub\'s list.')


def _look_at_refs(before: Report, result: Result, refs: dict[str, str], name: str, closing: Stop) -> None:
    """Nothing here moves a ref, so one that did was moved by somebody, meanwhile. Its new version can use a file that
    is gone now, or may go."""
    known = set(before.refs.values())
    gone, going = {f.sha for f in result.gone}, {f.sha for f in result.unknown}
    if refs == before.refs:
        result.notes.append('Every branch, tag and pull request has the same commit as before.')
        return
    for ref in sorted(before.refs.keys() - refs.keys()):
        result.notes.append(f'Somebody deleted {ref_name(ref)} meanwhile.')
    for ref in sorted(r for r in refs if before.refs.get(r) != refs[r]):
        what = f'Somebody {"changed" if ref in before.refs else "made"} {ref_name(ref)} meanwhile.'
        # (All files of the commits before were in use, so none of them was chosen.)
        if refs[ref] in known or not (gone or going):
            result.notes.append(what)
            continue
        try:
            files = storage.large_files_of(before.kind, name, ref_name(ref), refs[ref], closing)
        except (storage.NoReport, Stopped) as e:
            result.warnings.append((f'{what} It could not be checked whether it uses a deleted file. '
                                    f'{e if str(e) else "The app was closing."}', []))
            continue
        lost = sorted(path for sha, path in files if sha in gone)
        losing = sorted(path for sha, path in files if sha in going)
        if lost:
            yet = ', but not yet (see below)' if result.pending else ''
            result.warnings.append((f'{what} This version has lost the content of files that were deleted. Upload them '
                                    f'again{yet}:', lost))
        if losing:
            result.warnings.append((f'{what} This version uses files that may still be deleted. Look again in a few '
                                    'minutes:', losing))
        if not lost and not losing:
            result.notes.append(f'{what} It uses none of the deleted files.')
