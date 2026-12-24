"""Follows: Activity jobs that watch a transfer on a vast.ai instance, one per transfer whichever tab asks.

The transfer runs on without the app, so its follow is remembered (``unfinished.Store.follows``) until its outcome is
known: after a restart of the app it is followed again, and its alert still comes. Only while the same instance is
attached; what belongs to another one waits for it, up to 30 days. A follow that loses sight of its transfer ends as
"interrupted" and says so, never as a failure: the transfer may well have come through. The app then asks for it some
more times by itself, as after a restart.

Everything but the work itself runs on the event loop, so two tabs, a tab and the start of the app, or an answer of the
instance that comes late cannot make two follows of one transfer."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from nicegui import background_tasks

from .. import unfinished, vast
from ..jobs import Job, JobCancelled, JobInterrupted, manager, own_thread

log = logging.getLogger('rulz_hf_manager')

UNKNOWN = 'The instance does not know this transfer any more.'
NOT_REACHED = 'The instance could not be reached. Look on the vast.ai page.'
START_AFTER = 2.0  # seconds: the window comes first
WAITS = (15, 30, 60, 120, 180)  # between the tries after a start; each try can take a minute itself
ENDED = ('done', 'error', 'cancelled', 'stopped')
KEY_PROBLEMS = (vast.KeyRefused, vast.HostKeyChanged)  # waiting changes no key

_following: dict[tuple, Job] = {}  # see _key; the jobs that run, and those that lost sight of their transfer
_asking: asyncio.Task | None = None  # see begin
_again = False  # a follow was lost while a round of tries ran: that round starts over
_blind: dict[tuple, int] = {}  # how often in a row a follow was lost before it had any status
BLIND = 3  # then it is left alone: an instance that answers but refuses to be watched would be asked without end


def _key(conn: vast.Conn | None, job_id: str) -> tuple:
    """Names one transfer on one machine, as the file does (``unfinished.follow_key``). An instance attached by its id
    and one attached by its address are not taken for the same: the address may be another rental's by now."""
    if conn is None:
        return None, None, None, None, job_id
    return unfinished.follow_key(_note(conn, job_id, '', False, 0))


def _note(conn: vast.Conn, job_id: str, title: str, saves: bool, since: float) -> dict:
    return unfinished.follow('save' if saves else 'send', job_id, title, conn.instance_id, conn.host, int(conn.port),
                             conn.user, since)


def running(conn: vast.Conn | None, job_id: str) -> Job | None:
    """The job that follows this transfer now."""
    job = _following.get(_key(conn, job_id))
    return job if job is not None and job.active else None


def start(job_id: str, title: str, conn: vast.Conn | None, saves: bool,
          submit: Callable[[Callable[[Job], Any]], Job] | None = None, *, since: float | None = None,
          found: dict | Exception | None = None) -> Job:
    """Follow a transfer that ``running`` does not know. ``submit`` makes the job of a page; without it nobody is told
    but the Activity list and the alerts. For one of an earlier run of the app: ``since``, when its follow began, and
    ``found``, how it ended meanwhile (its status, or why the instance could not be asked)."""
    key = _key(conn, job_id)
    lost = False  # the connection went while it was watched

    def known() -> None:
        _blind.pop(key, None)
        if not manager.closing:  # else no alert comes through any more: the next start tells it
            manager.store.drop_follow(key)

    def work(job: Job) -> str:
        nonlocal lost
        if since is not None:
            job.started = since
        job.set(message='Starting on the instance...' if since is None else 'Asking the instance...')
        if isinstance(found, dict):
            st = found
        else:
            try:
                if found is not None:
                    raise found
                st = vast.follow(job_id, job, conn)
            except Exception as e:  # noqa: BLE001  (whatever it is, it says nothing about the transfer)
                if not isinstance(e, vast.VastError):
                    log.warning('Following "%s" failed', title, exc_info=True)
                if found is None and not isinstance(e, KEY_PROBLEMS):  # (found: that was the last try)
                    _blind[key] = 0 if job.progress is not None else _blind.get(key, 0) + 1
                    lost = _blind[key] <= BLIND
                raise JobInterrupted(NOT_REACHED, _why(e)) from e
        if not vast.is_known(st):
            known()
            raise JobInterrupted(UNKNOWN)
        if found is not None:
            vast.report(job, st)  # its files and size, as on the card of one that was followed to its end
        job.took = vast.transfer_seconds(st)
        known()
        try:
            outcome = vast.describe_outcome(st)
        except vast.TransferCancelled as e:
            raise JobCancelled(str(e), changed=False) from e
        if saves:  # stays on the finished job in the Activity panel: what was checked, or what is NOT saved
            job.warning = ' '.join(outcome.splitlines()[1:])  # for the Windows alert: every tab may be closed
            job.set(message=job.warning or outcome, detail='')
        return outcome

    if conn is not None:
        manager.store.put_follow(_note(conn, job_id, title, saves, time.time() if since is None else since))
    old = _following.pop(key, None)
    job = submit(work) if submit else manager.submit(title, work, icon='cloud_upload', limited=False)
    if old is not None and old.status == 'interrupted':  # it lost sight of this transfer: one card is enough
        old.removed = None
        manager.dismiss(old)
    for k in [k for k, j in _following.items() if not j.active and j.status != 'interrupted']:
        del _following[k]
    _following[key] = job

    def removed() -> None:
        if _following.get(key) is job:  # and not a later follow of the same transfer
            del _following[key]
            manager.store.drop_follow(key)
    job.removed = removed
    job.ended = lambda: begin() if lost else None
    return job


def _why(e: Exception) -> str:
    from .vast_page import error_text  # here: that module imports this one

    return error_text(e, vast.attached())


def forget(conn: vast.Conn, job_id: str) -> None:
    """The transfer was taken out of the instance's list."""
    key = _key(conn, job_id)
    if running(conn, job_id) is None:
        manager.store.drop_follow(key)
        if (lost := _following.pop(key, None)) is not None:
            lost.removed = None
            manager.dismiss(lost)


# --------------------------------------------------------------------------------------------------
# Again after a restart
# --------------------------------------------------------------------------------------------------

def _waiting(conn: vast.Conn | None) -> list[dict]:
    """The remembered transfers of this very instance that nobody follows now."""
    if conn is None:
        return []
    return [f for key, f in manager.store.follows().items()
            if key == _key(conn, f['id']) and running(conn, f['id']) is None]


def heard(conn: vast.Conn, jobs: Any, asked: float, had: frozenset[str] = frozenset()) -> None:
    """``conn`` answered with its transfer list, asked for at ``asked`` (monotonic): follow again what is remembered of
    it. A page calls this with every list it reads, so that an instance that was off at the start, or is attached again
    later, is caught up with then. ``had``: the marks of follows known to be older than the question, whatever the
    clocks say (those of Windows move in steps of 16 ms)."""
    now = vast.attached()  # its newest address
    if not isinstance(jobs, list) or now is None or _key(conn, '') != _key(now, ''):
        return
    states = {st.get('id'): st for st in jobs if isinstance(st, dict)}
    began = time.time() - (time.monotonic() - asked)
    for f in _waiting(now):
        lost = _following.get(_key(now, f['id']))
        # This list may be older than the transfer.
        if lost is not None and lost.mark not in had and lost.created >= began:
            continue
        st = states.get(f['id'], {'state': 'stopped'})
        start(f['id'], f['title'], now, f['kind'] == 'save', since=f['since'],
              found=st if st.get('state') in ENDED else None)


def begin() -> None:
    """At the start of the app, once the file has been read, and when a follow lost its connection. One round of tries
    at a time: it looks each time at all that is waiting, and begins anew for what was lost while it ran."""
    global _asking, _again
    _again = True
    if _asking is None or _asking.done():
        _asking = background_tasks.create(_ask_again(), name='follows')


async def _ask_again() -> None:
    """Ask the attached instance, in one call, for the remembered transfers that nobody follows. In a thread of its own:
    an instance that is off, or a computer that sleeps, holds up nothing else."""
    global _again
    await asyncio.sleep(START_AFTER)
    waits = [*WAITS, None]
    while True:
        if _again:
            _again, waits = False, [*WAITS, None]
        wait = waits.pop(0)
        conn = vast.attached()  # each time anew: only what the user has attached now is ever asked
        if not _waiting(conn) or manager.closing:
            return
        asked, had, why = time.monotonic(), frozenset(j.mark for j in _following.values()), None
        try:
            answer = await own_thread(lambda: vast.shared_jobs(conn, fresh=True, timeout=60), 'follows')  # noqa: B023
            if not isinstance(answer.get('jobs'), list):
                raise vast.VastError('The instance gave no answer the app understands.')
        except Exception as e:  # noqa: BLE001
            log.info('Followed transfers: %s', e)
            why = e
        else:
            heard(conn, answer['jobs'], asked, had)
            if not _again:
                return
            wait = WAITS[0]  # lost while the instance was being asked: this answer may be older than that
        if isinstance(why, KEY_PROBLEMS) or wait is None and not _again:
            break
        await asyncio.sleep(wait or WAITS[0])
    now = vast.attached()
    if now is not None and _key(now, '') == _key(conn, ''):
        for f in _waiting(now):
            if _key(now, f['id']) not in _following:  # else its card says it already
                start(f['id'], f['title'], now, f['kind'] == 'save', since=f['since'], found=why)
