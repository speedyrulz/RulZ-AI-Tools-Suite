"""Background jobs (uploads, downloads, moves...) with progress shown in the Activity drawer."""

from __future__ import annotations

import asyncio
import contextlib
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

from . import alerts, transfers
from .hub import friendly_error

log = logging.getLogger('rulz_hf_manager')


NOT_STARTED = 'Not started: the app was closing.'
CLOSE_LIMIT = 6.0  # seconds the end of the app may wait here: the tray gives all of it 10


class JobCancelled(Exception):
    """The user cancelled the job. Not a failure: its text (what is true now) is shown in grey. ``changed``: it may have
    done part of its work on the Hub or the disk, so what a page shows of that may be old."""

    def __init__(self, text: str = 'Cancelled.', changed: bool = True) -> None:
        super().__init__(text)
        self.changed = changed


def _quit_was_given() -> bool:
    """The server was told to stop (Quit, Ctrl+C). It first waits for its open requests, and a big file on its way to
    the browser can take minutes; only then do the shutdown hooks run, and with them ``JobManager.close``."""
    return bool(getattr(getattr(Server, 'instance', None), 'should_exit', False))


@dataclass
class Job:
    id: int
    title: str
    icon: str = 'sync'
    status: str = 'queued'  # queued | running | done | error | cancelled
    progress: float | None = None
    message: str = ''
    detail: str = ''
    error: str = ''
    created: float = field(default_factory=time.time)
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
    mark: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    warning: str = ''  # set by fn when it succeeded but something is missing: the Windows alert says so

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

    @property
    def elapsed(self) -> float:
        if not self.started:
            return 0.0
        return (self.finished or time.time()) - self.started

    @property
    def active(self) -> bool:
        return self.status in {'queued', 'running'}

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


async def _own_thread(fn: Callable[[Job], Any], job: Job) -> Any:
    """Run ``fn(job)`` in a thread of its own. An unlimited job (a follow that lasts as long as a transfer, hours) must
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
        try:
            result = fn(job)
        except BaseException as e:  # noqa: BLE001  (handed to the awaiting coroutine)
            loop.call_soon_threadsafe(settle, None, e)
        else:
            loop.call_soon_threadsafe(settle, result, None)

    threading.Thread(target=target, name=f'job-{job.id}', daemon=True).start()
    return await future


class JobManager:
    def __init__(self, max_concurrent: int = 3) -> None:
        self.jobs: list[Job] = []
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
        self.jobs = [j for j in self.jobs if j.active]
        self.bump()

    def submit(self, title: str, fn: Callable[[Job], Any], *, icon: str = 'sync',
               on_success: Callable[[Job], Any] | None = None,
               on_error: Callable[[Job], Any] | None = None, on_cancel: Callable[[Job], Any] | None = None,
               limited: bool = True, stoppable: bool = False, dropped: Callable[[], Any] | None = None) -> Job:
        """Run ``fn(job)`` in a worker thread. Callbacks run on the event loop afterwards; ``on_cancel`` only when the
        cancelled job may have changed something. ``stoppable``: fn can be cancelled while it runs. ``dropped`` runs (in
        a thread) when the job ends before it started: it clears what fn would have cleared. While the app closes no
        job starts: the one returned has ended already."""
        job = Job(id=self._next_id, title=title, icon=icon, limited=limited, stoppable=stoppable,
                  dropped=dropped)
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
        if self.closing:
            self._drop(job, NOT_STARTED)
        else:
            background_tasks.create(self._run(job, fn, on_success, on_error, on_cancel, limited),
                                    name=f'job-{job.id}')
        return job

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

        def end() -> None:
            until = time.monotonic() + CLOSE_LIMIT
            transfers.stop_all(CLOSE_LIMIT)
            for thread in list(self._clearing):
                thread.join(max(0.0, until - time.monotonic()))
        await asyncio.to_thread(end)  # off the loop, where the transfers' jobs end meanwhile

    def cancel(self, job: Job) -> bool:
        """On the event loop, as ``_run``: so a waiting job cannot start in between. A running one ends a moment later
        (or comes through after all). False when it cannot be cancelled."""
        if not job.can_cancel:
            return False
        if job.status == 'queued':
            self._drop(job, 'Cancelled.')
        else:
            job.cancelling = True  # before the look at cancel_fn: fn sets that first and then looks here
            if job.cancel_fn is not None:
                job.cancel_fn()
        self.bump()
        return True

    def _drop(self, job: Job, text: str) -> None:
        """End a job that has not started. On the event loop."""
        self._cancelled(job, text)
        job.finished = time.time()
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
            self.bump()
            try:
                job.result = await (run.io_bound(work, job) if limited else _own_thread(work, job))
                job.status = 'done'
                job.progress = 1.0
                callback = on_success
                if job.cancelling:
                    job.message = 'Finished before it could be cancelled.'
            except JobCancelled as e:
                self._cancelled(job, str(e))
                callback = on_cancel if e.changed else None
            except Exception as e:  # noqa: BLE001
                log.warning('Job "%s" failed:\n%s', job.title, traceback.format_exc())
                failure = e
                job.status = 'error'
                job.error = friendly_error(e)
                callback = on_error
            finally:
                job.cancel_fn = None
                job.finished = time.time()
                self.bump()
        alerts.job_finished(job, failure)  # here, not in a page's callback: every tab may be closed
        if callback:
            try:
                result = callback(job)
                if inspect.isawaitable(result):
                    await result
            except Exception:  # the page may be gone; never let callbacks crash the job runner
                log.debug('Job callback failed', exc_info=True)


manager = JobManager()
