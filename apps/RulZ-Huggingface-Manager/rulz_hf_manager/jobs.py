"""Background jobs (uploads, downloads, moves...) with progress shown in the Activity drawer."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import logging
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nicegui import background_tasks, run
from nicegui.server import Server

from . import alerts, hub, repo_guard, transfers, unfinished
from .hub import friendly_error

log = logging.getLogger('rulz_hf_manager')


NOT_STARTED = 'Not started: the app was closing.'
INTERRUPTED = 'Interrupted: the app closed while this ran.'
INTERRUPTED_EARLY = 'Interrupted: the app closed before this started.'
CLOSE_LIMIT = 6.0  # seconds the end of the app may wait here: the tray gives all of it 10


class JobCancelled(Exception):
    """The user cancelled the job. Not a failure: its text (what is true now) is shown in grey. ``changed``: it may have
    done part of its work on the Hub or the disk, so what a page shows of that may be old."""

    def __init__(self, text: str = 'Cancelled.', changed: bool = True) -> None:
        super().__init__(text)
        self.changed = changed
        self.clear_no = not changed  # see repo_guard


class JobInterrupted(Exception):
    """The job stopped watching work that goes on elsewhere, and does not know how that ends. Neither a success nor a
    failure: no alert, and the card says the text. ``detail``: why."""

    def __init__(self, text: str, detail: str = '') -> None:
        super().__init__(text)
        self.detail = detail


def _quit_was_given() -> bool:
    """The server was told to stop (Quit, Ctrl+C). It first waits for its open requests, and a big file on its way to
    the browser can take minutes; only then do the shutdown hooks run, and with them ``JobManager.close``."""
    return bool(getattr(getattr(Server, 'instance', None), 'should_exit', False))


@dataclass
class Job:
    id: int
    title: str
    icon: str = 'sync'
    # queued | running | done | error | cancelled | interrupted (see JobInterrupted; also one of an earlier run)
    status: str = 'queued'
    progress: float | None = None
    message: str = ''
    detail: str = ''
    error: str = ''
    created: float = field(default_factory=time.time)
    # The same moment, to tell what came first: time.time can be set back, and on Windows it and time.monotonic move in
    # steps of 16 ms.
    clock: float = field(default_factory=time.perf_counter, repr=False)
    started: float | None = None
    finished: float | None = None
    result: Any = None
    limited: bool = True  # False: a follow that only watches work on an instance (ending the app does not stop that work)
    result_is_dir: bool = False  # set by the worker thread when fn returns: result is a folder (Path.is_dir touches the disk)
    need_bytes: int = 0  # disk space a download still needs when it starts (see space.py); 0: not known, or none
    written_bytes: int = 0  # how much of need_bytes is on disk by now, as far as the download reports it
    files_done: int = 0  # whole files a download has put in place
    unfinished: list[str] = field(default_factory=list)  # the files a bucket download writes now (see hub.part_suffix)
    volume: str = ''  # the drive it goes to (space.Room.volume)
    stoppable: bool = False  # fn stops when it is asked to while it runs (cancel_fn, or stop_if_cancelled)
    cancelling: bool = False  # the user pressed Cancel and fn has not ended yet
    cancel_fn: Callable[[], None] | None = None  # tells the running fn to stop; called on the event loop, must not wait
    dropped: Callable[[], Any] | None = None  # see JobManager.submit
    # Names what this job leaves half done on the disk, so that it can be cleared without touching another job's files.
    # It also names the job in transfers.json.
    mark: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    # For Retry (see unfinished.py):
    redo: dict | None = field(default=None, repr=False)  # what to do again; None: no Retry
    no_retry: str = ''  # why there is none, a key of unfinished.NO_RETRY; '': not worth a word
    account: str | None = None  # the user name it ran as; '': without a token, None: not known
    token_mark: str | None = field(default=None, repr=False)  # tells its token from another one; in memory only
    pinned: bool = False  # a Retry: it was allowed for ``account`` and may run as nobody else
    parts: dict[str, list[str]] = field(default_factory=dict, repr=False)  # unfinished files (see hub.by_folder)
    tried: bool = False  # it is a Retry, and a job before it had started
    earlier: bool = False  # from an earlier run of the app
    alive: float | None = None  # that run was cut off while this ran: when it is last known to have worked
    writes: tuple[str, str] | None = None  # (kind, id) of what a job of an earlier run wrote to
    settled: bool = False  # it ended, and it is certain that the Hub does nothing for it any more
    mentioned: bool = False  # a page has said that it was interrupted
    seen: bool = False  # it ended badly, has no Retry, and the Activity list was opened since
    save: Callable[..., None] = field(default=lambda **fields: None, repr=False)  # changes its item in the file
    warning: str = ''  # set by fn when it succeeded but something is missing: the Windows alert says so
    # Of a bulk action: what became of each repo (bulk.Report). Of a deletion of old files: of each file (purge.Result).
    report: Any = field(default=None, repr=False)
    took: float | None = None  # a follow: how long the transfer itself ran; it can be older than this job
    removed: Callable[[], None] | None = field(default=None, repr=False)  # the user took this job out of the list
    unsure: bool = False  # interrupted, but the work went on elsewhere and may well have ended (see JobInterrupted)
    ended: Callable[[], None] | None = field(default=None, repr=False)  # it has run and ended, however it did
    repo: tuple[str, str] | None = None  # (kind, id) of the repo it changes, or that was open where it was started

    def set(self, progress: float | None = None, message: str | None = None, detail: str | None = None) -> None:
        if progress is not None:
            self.progress = progress
        if message is not None:
            self.message = message
        if detail is not None:
            self.detail = detail
        manager.bump()

    def writing(self, paths: list[str]) -> None:
        """Called before a download writes into ``paths``: whoever has to cut it off removes them."""
        self.unfinished = paths

    def will_write(self, parts: dict[str, list[str]]) -> None:
        """Called once by a download, with every unfinished file it is going to write: should the app be killed, the
        next run removes them."""
        self.parts = parts
        self.save(parts=parts)

    def runs_as(self, token: str | None, first: bool = False) -> None:
        """The job works with ``token`` from now on. Finds out whose it is, in a thread of its own: the Hub may take its
        time. A Retry can have waited for hours since its account was checked: one that would run as somebody else now
        ends here, before anything is sent. ``first``: only when no token was named before."""
        if self.redo is None:
            return
        mark = token_mark(token)
        if self.pinned and mark != self.token_mark:  # a new token, which a browser login gets every few hours
            self._still_the_same(hub.account(token))
        with _account_lock:
            if first and self.token_mark is not None:
                return
            if mark != self.token_mark:
                self.token_mark = mark
                if not self.pinned and self.account is not None:  # that was the name of the token before
                    self.account = None
                    self.save(user=None)
            if self.account is not None:
                return

        def ask() -> None:
            name = hub.account(token)
            with _account_lock:
                if self.token_mark == mark:  # not another one by now
                    self.account = name
                    self.save(user=name)
        threading.Thread(target=ask, name=f'job-{self.id}-account', daemon=True).start()

    def _still_the_same(self, now: str | None) -> None:
        if now is not None and now == self.account:
            return
        if now is None:
            why = 'Could not check which Hugging Face account you use now.'
        elif self.account is None:
            why = 'The Hugging Face token was changed while this waited.'
        else:
            why = (f'This was to run {"as " + self.account if self.account else "without a token"}, and '
                   f'{"you are signed in as " + now if now else "there is no token"} now.')
        raise hub.FriendlyError(f'Not started, and nothing was sent. {why}')

    @property
    def can_retry(self) -> bool:
        return self.redo is not None and self.status in ('error', 'cancelled', 'interrupted')

    @property
    def was_tried(self) -> bool:
        """This job, or one before it that it is the Retry of, has started: the Hub may hold something of it."""
        return self.tried or self.started is not None

    @property
    def elapsed(self) -> float:
        if self.took is not None:
            return self.took
        if not self.started:
            return 0.0
        return (self.finished or time.time()) - self.started

    @property
    def active(self) -> bool:
        return self.status in {'queued', 'running'}

    @property
    def works_here(self) -> bool:
        """Ending the app cuts it off. (A follow only watches a transfer that goes on at a vast.ai instance.)"""
        return self.active and (self.limited or self.report is not None)

    @property
    def can_cancel(self) -> bool:
        """A job that waits can be dropped (a follow never waits), one that runs only when it knows how to stop."""
        if self.status == 'queued':
            return self.limited
        return self.status == 'running' and self.stoppable and not self.cancelling

    def stop_if_cancelled(self) -> None:
        """For a job that runs in this process: call it between two items (and submit the job with ``stoppable``)."""
        if self.cancelling:
            raise JobCancelled


_account_lock = threading.Lock()  # around a job's token_mark and account, and what the file says of them


def token_mark(token: str | None) -> str:
    return hashlib.sha256(token.encode('utf-8', 'surrogatepass')).hexdigest() if token else ''


async def own_thread(fn: Callable[[], Any], name: str) -> Any:
    """Run ``fn()`` in a thread of its own. An unlimited job (a follow that lasts as long as a transfer, hours) must
    not sit in NiceGUI's shared io_bound pool: a few of them would leave no worker for the rest of the app."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def settle(result: Any, error: BaseException | None) -> None:
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(result)

    def target() -> None:
        result, error = None, None
        try:
            result = fn()
        except BaseException as e:  # noqa: BLE001  (handed to the awaiting coroutine)
            error = e
        with contextlib.suppress(RuntimeError):  # the loop is closed: the app ended already
            loop.call_soon_threadsafe(settle, result, error)

    threading.Thread(target=target, name=name, daemon=True).start()
    return await future


class JobManager:
    def __init__(self, max_concurrent: int = 3, store: unfinished.Store | None = None) -> None:
        self.jobs: list[Job] = []
        self.store = store
        self.on_restored: Callable[[], Any] | None = None  # called on the event loop when the file has been read
        self.news = 0  # how many interrupted jobs were found that no page has mentioned yet
        self.version = 0
        self._next_id = 1
        self._sem: asyncio.Semaphore | None = None
        self._max = max_concurrent
        self._closing = False
        self._clearing: list[threading.Thread] = []  # clearing up after jobs that never started

    def bump(self) -> None:
        self.version += 1

    @property
    def active_count(self) -> int:
        return sum(1 for j in self.jobs if j.active)

    def clear_finished(self) -> None:
        ended = [j for j in self.jobs if not j.active]
        self.jobs = [j for j in self.jobs if j.active]
        if self.store:
            self.store.keep_only({j.mark for j in self.jobs})
        for j in ended:
            if j.removed is not None:
                j.removed()
        self.bump()

    def dismiss(self, job: Job) -> None:
        """Take one job that has ended out of the list, for good."""
        if job.active:
            return
        self.jobs = [j for j in self.jobs if j is not job]
        if self.store:
            self.store.drop(job.mark)
        if job.removed is not None:
            job.removed()
        self.bump()

    def mention(self) -> int:
        """How many interrupted jobs no page has told the user about, in any run of the app. The caller does."""
        n, self.news = self.news, 0
        for j in self.jobs:
            if j.status == 'interrupted' and not j.mentioned:
                j.mentioned = True
                j.save(mentioned=True)
        return n

    def saw(self) -> None:
        """The Activity list is open: what ended badly and has no Retry needs no further word outside it."""
        new = [j for j in self.jobs if (j.status in ('error', 'interrupted') or j.report is not None and not j.active)
               and not j.can_retry and not j.seen]
        for j in new:
            j.seen = True
            j.save(seen=True)
        if new:
            self.bump()

    # ---------------------------------------------------------------- the list that outlives the app (unfinished.py)

    async def restore(self) -> None:
        """A startup hook: show what earlier runs of the app did not finish. Nothing of it starts by itself."""
        loop = asyncio.get_running_loop()

        def found(items: list[dict]) -> None:
            with contextlib.suppress(RuntimeError):  # the loop is closed: the app ended already
                loop.call_soon_threadsafe(self._add_earlier, items)
        if self.store:
            self.store.start(found)

    def _add_earlier(self, items: list[dict]) -> None:
        below = min((j.id for j in self.jobs), default=1)  # under everything of this run
        jobs = []
        for n, i in enumerate(items, 1):
            job = Job(below - n, i['title'], i['icon'], i['status'], created=i['created'], started=i['started'],
                      finished=i['finished'], mark=i['mark'], redo=i['redo'], no_retry=i['no_retry'],
                      account=i['user'], parts=i['parts'], tried=i['tried'], mentioned=i['mentioned'], seen=i['seen'],
                      earlier=True, alive=i['alive'], writes=i['writes'], settled=i['settled'])
            if job.status == 'error':
                job.error = i['text']
            elif job.status == 'interrupted':
                job.message = INTERRUPTED if job.started else INTERRUPTED_EARLY
            else:
                job.message = i['text']
            job.save = self._saver(job)
            jobs.append(job)
        from . import purge  # not at the top: it uses modules that the app's jobs do without
        purge.take_over(jobs)
        self.jobs += jobs
        self.news += sum(j.status == 'interrupted' and not j.mentioned for j in jobs)
        self.bump()
        # Off the loop, and not in the store's thread: a download folder on a network drive may be asleep.
        threading.Thread(target=lambda: [transfers.clear_after_crash(j) for j in jobs], name='leftovers',
                         daemon=True).start()
        if self.on_restored is not None:
            self.on_restored()

    def _saver(self, job: Job) -> Callable[..., None]:
        return lambda **fields: self.store.change(job.mark, **fields) if self.store else None

    def _keep(self, job: Job) -> None:
        """The job was submitted, started or ended: the file follows. Not for one that Retry is not for, unless its kind
        is worth a word after a restart."""
        if self.store and (job.redo is not None or job.no_retry in unfinished.KEPT):
            if job.status == 'done':
                self.store.drop(job.mark)
            else:
                # Cut off by the end of the app, not by the user: "Interrupted" at the next start.
                cut_off = job.status == 'cancelled' and self.closing and not job.cancelling
                with _account_lock:  # or a name that comes in just now would be written over
                    self.store.put(unfinished.item(job, 'interrupted' if cut_off else job.status))
        if job.status == 'done':
            job.redo = None  # it can hold thousands of paths

    def submit(self, title: str, fn: Callable[[Job], Any], *, icon: str = 'sync',
               on_success: Callable[[Job], Any] | None = None,
               on_error: Callable[[Job], Any] | None = None, on_cancel: Callable[[Job], Any] | None = None,
               limited: bool = True, stoppable: bool = False, dropped: Callable[[], Any] | None = None,
               redo: dict | None = None, no_retry: str = '', instead_of: Job | None = None,
               pinned: tuple[str | None, str] | None = None) -> Job:
        """Run ``fn(job)`` in a worker thread. Callbacks run on the event loop afterwards; ``on_cancel`` only when the
        cancelled job may have changed something. ``stoppable``: fn can be cancelled while it runs. ``dropped`` runs (in
        a thread) when the job ends before it started: it clears what fn would have cleared. While the app closes no
        job starts: the one returned has ended already. ``redo``, ``no_retry``: see ``Job``. ``instead_of``: the job
        this one is the Retry of, which goes. ``pinned``: (account, token mark) that Retry was allowed for."""
        job = Job(id=self._next_id, title=title, icon=icon, limited=limited, stoppable=stoppable,
                  dropped=dropped, redo=redo, no_retry=no_retry)
        if instead_of is not None:
            job.tried = instead_of.was_tried
            self.dismiss(instead_of)
        if pinned is not None:
            job.pinned, (job.account, job.token_mark) = True, pinned
        job.save = self._saver(job)
        self._next_id += 1
        self.jobs.insert(0, job)
        # Only finished jobs are trimmed (oldest first): a running or queued one must stay in the drawer.
        excess = len(self.jobs) - 200
        if excess > 0:
            drop: set[int] = set()
            for old in reversed(self.jobs):
                if excess <= len(drop):
                    break
                if not old.active:
                    drop.add(id(old))
            self.jobs = [j for j in self.jobs if id(j) not in drop]
        self.bump()
        self._keep(job)
        if redo is not None:  # also for one that never gets to run; ``transfers`` says so again when it does
            threading.Thread(target=self._note_account, args=(job,), name=f'job-{job.id}-token', daemon=True).start()
        if self.closing:
            self._drop(job, NOT_STARTED)
        else:
            background_tasks.create(self._run(job, fn, on_success, on_error, on_cancel, limited),
                                    name=f'job-{job.id}')
        return job

    @staticmethod
    def _note_account(job: Job) -> None:
        if job.token_mark is None:
            job.runs_as(hub.current_token(), first=True)  # (that may ask the Hub for a new one, which takes a while)

    @property
    def closing(self) -> bool:
        return self._closing or _quit_was_given()

    async def close(self) -> None:
        """The app's shutdown hook (without a parameter: NiceGUI would put the app in it). First, here on the event
        loop, every waiting job is dropped, of any kind: a transfer that is stopped frees its slot, and a waiting delete
        then ran after the user had quit. A job that runs in this process is left to end with it."""
        self._closing = True
        for job in self.jobs:
            if job.status == 'queued':
                self._drop(job, NOT_STARTED)

        until = time.monotonic() + CLOSE_LIMIT

        def end() -> None:
            transfers.stop_all(CLOSE_LIMIT)
            for thread in list(self._clearing):
                thread.join(max(0.0, until - time.monotonic()))
        await asyncio.to_thread(end)  # off the loop, where the transfers' jobs end meanwhile
        if self.store:
            # Their processes are gone; how they ended is known a moment later. (What is not said in time reads as
            # interrupted at the next start.)
            soon = min(until, time.monotonic() + 1)
            while any(j.status == 'running' and j.stoppable for j in self.jobs) and time.monotonic() < soon:
                await asyncio.sleep(0.02)
            await asyncio.to_thread(self.store.close, max(1.0, until - time.monotonic()))

    def cancel(self, job: Job) -> bool:
        """On the event loop, as ``_run``: so a waiting job cannot start in between. A running one ends a moment later
        (or comes through after all). False when it cannot be cancelled."""
        if not job.can_cancel:
            return False
        if job.status == 'queued':
            self._drop(job, 'Cancelled.')
        else:
            job.cancelling = True  # before the look at cancel_fn: fn sets that first and then looks here
            if not job.stoppable:  # nor any more: fn says so first and then looks here too (see ui/purge.py)
                job.cancelling = False
                return False
            if job.cancel_fn is not None:
                job.cancel_fn()
        self.bump()
        return True

    def _drop(self, job: Job, text: str) -> None:
        """End a job that has not started. On the event loop."""
        self._cancelled(job, text)
        job.finished = time.time()
        self._keep(job)
        if job.dropped is not None:  # now, not when its turn comes: that can take hours, and these can be GBs
            # Not in a shared worker: they can all be busy, and what waits for one is thrown away when the app closes.
            thread = threading.Thread(target=job.dropped, name=f'job-{job.id}-dropped', daemon=True)
            job.dropped = None
            self._clearing = [t for t in self._clearing if t.is_alive()] + [thread]
            thread.start()
        self.bump()

    @staticmethod
    def _cancelled(job: Job, text: str) -> None:
        job.status, job.message, job.detail = 'cancelled', text, ''

    async def _run(self, job: Job, fn, on_success, on_error, on_cancel=None, limited: bool = True) -> None:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self._max)
        # limited=False: long-lived jobs (a follow that watches the instance) must not hold one of the slots
        def work(j: Job) -> Any:
            dropped, j.dropped = j.dropped, None
            if self.closing:  # it had its slot, but no worker was free until now
                if dropped is not None:
                    dropped()
                raise JobCancelled(NOT_STARTED, changed=False)
            result = fn(j)
            # In the worker thread: is_dir() reads the disk, which the event loop must not do.
            try:
                j.result_is_dir = isinstance(result, Path) and result.is_dir()
            except OSError:
                j.result_is_dir = False
            return result

        failure: BaseException | None = None
        async with self._sem if limited else contextlib.nullcontext():
            if job.status == 'cancelled':  # while it waited
                return
            if self.closing:  # looked at again here: Quit may have been given while it waited
                self._drop(job, NOT_STARTED)
                return
            job.status = 'running'
            job.started = time.time()
            self._keep(job)
            self.bump()
            try:
                job.result = await (run.io_bound(work, job) if limited
                                    else own_thread(lambda: work(job), f'job-{job.id}'))
                job.status = 'done'
                job.progress = 1.0
                callback = on_success
                if job.cancelling:
                    job.message = 'Finished before it could be cancelled.'
            except JobCancelled as e:
                self._cancelled(job, str(e))
                job.settled = repo_guard.clear_no(e)
                callback = on_cancel if e.changed else None
            except JobInterrupted as e:
                job.status, job.message, job.detail = 'interrupted', str(e), e.detail
                job.unsure = True
                callback = on_error
            except Exception as e:  # noqa: BLE001
                log.warning('Job "%s" failed:\n%s', job.title, traceback.format_exc())
                failure = e
                job.status = 'error'
                job.settled = repo_guard.clear_no(e)
                job.error = friendly_error(e)
                callback = on_error
            finally:
                job.cancel_fn = None
                job.finished = time.time()
                self._keep(job)
                self.bump()
        alerts.job_finished(job, failure)  # here, not in a page's callback: every tab may be closed
        if job.ended is not None:
            job.ended()
        if callback:
            try:
                result = callback(job)
                if inspect.isawaitable(result):
                    await result
            except Exception:  # the page may be gone; never let callbacks crash the job runner
                log.debug('Job callback failed', exc_info=True)


manager = JobManager(store=unfinished.Store())
