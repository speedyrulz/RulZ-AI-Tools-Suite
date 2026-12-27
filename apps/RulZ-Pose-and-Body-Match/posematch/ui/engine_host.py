"""The window's engine thread: everything slow runs here, replies come back on the UI thread.

Threads (plain Python threads, no QThread; results travel through one queued Qt signal):

* the engine thread owns the runner. It analyses search inputs, runs library indexing and batch
  matching, and serves the queued runner calls. A runner is made lazily on first use by the runner
  factory.
* the scoring thread loads reference sets and ranks them (read-only, no runner), also a batch row
  whose person was changed.
* the UI thread calls the public methods, gets every signal, and runs the 1-second status timer.

Rules:

* Every request carries a token. The host keeps the current token per kind (``input``,
  ``index``, ``refs``, ``rank``) and an engine generation. A reply whose token is no longer
  current, or that was started under an older engine generation, is dropped at delivery on the
  UI thread, so it is never emitted.
* ``search`` is latest-only: the pending search sits in one slot, a newer one replaces it.
  ``score`` is latest-only in the same way.
* A search that arrives during an index run is served from inside the run: index_library
  calls ``should_stop`` before each image and while it lists the folders, and that callback first
  serves the pending search (same thread, same runner), then answers the stop flag. A failing
  search never ends the run.
* ``unload_now`` and ``set_engine`` act at once for a runner that can be stopped from another
  thread (``is_thread_safe_runner``: the EngineWorker); other runners (InProcessRunner) get
  the call queued for the engine thread, which runs it between images. Ending the
  EngineWorker's process can take seconds, so both do it on a thread of its own. The engine thread
  waits for that thread before it makes a runner or starts a search: two models must not need the
  card's memory at once, and an unload must not end work that was asked for after it.
* ``shutdown`` stops everything and joins both threads.
* A batch (``start_batch``, ``posematch.batch``) and an index run never run at the same time:
  starting one while the other runs returns False and changes nothing. A search is served between
  the batch's images, as in an index run. The batch also ranks on the engine thread, one input at a
  time, so the scoring thread stays free for the window's sliders. A batch that was started always
  ends in ``batch_finished`` or ``batch_failed``, also after ``set_engine`` and at ``shutdown``.

Dialogs are never opened with ``exec()`` anywhere in this package.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot

from posematch.batch import BatchRow, BatchSettings, BatchSummary, analyse_row, match_row
from posematch.engine.errors import EngineLoadError, NotEnoughVramError, WorkerStopped
from posematch.engine.prominence import sort_by_prominence
from posematch.engine.registry import create_engine
from posematch.engine.worker_client import EngineWorker
from posematch.library import (
    IndexSummary, InputAnalysis, LibraryError, index_library, load_reference_set, rank_references,
)
from posematch.library.index import MAX_CONSECUTIVE_ENGINE_ERRORS
from posematch.library.rank import LastComparison

from .errors import HostError

RunnerFactory = Callable[[str, str, "float | None"], Any]

STATUSES = ("starting", "loading", "loaded", "not loaded", "analysing")
NOTHING_SCORED = "Nothing in this library could be scored yet. Analyse the library first."
NO_IMAGES = "This library has no images. Add a folder or files to it and analyse it first."


def default_runner_factory(engine_name: str, device: str, idle_unload_s: float | None):
    """The real runner: the engine in its own worker process (nothing starts until first use)."""
    return EngineWorker(engine_name, device, idle_unload_s=idle_unload_s)


def is_thread_safe_runner(runner: Any) -> bool:
    """Can ``unload()`` and ``close()`` be called from another thread while a call runs on the
    runner? A runner says so with a ``safe_to_stop_from_any_thread`` attribute; without one,
    only the EngineWorker is. The InProcessRunner is not."""
    flag = getattr(runner, "safe_to_stop_from_any_thread", None)
    if flag is not None:
        return bool(flag)
    return isinstance(runner, EngineWorker)


class _Run:
    """One index run: its token, library and stop flag."""

    def __init__(self, token: Any, library: str, generation: int) -> None:
        self.token = token
        self.library = library
        self.generation = generation
        self.stop = threading.Event()
        self.ended = False  # its end has been sent: nothing more is analysed or saved


class _BatchRun:
    """One batch: what was asked for, its stop flag and, once loaded, its reference set."""

    def __init__(
        self, token: Any, library: str, paths: tuple[str, ...], settings: BatchSettings,
        generation: int, engine_id: str, has_joint_conf: bool,
    ) -> None:
        self.token = token
        self.library = library
        self.paths = paths
        self.settings = settings
        self.generation = generation
        self.engine_id = engine_id
        self.has_joint_conf = has_joint_conf
        self.stop = threading.Event()
        self.refset: Any = None  # set once by the engine thread, before the first row
        self.started = time.perf_counter()
        self.seen: Counter = Counter()  # the statuses of the rows given out (UI thread only)


class _NotWaitedFor(Exception):
    """Ends the reading of a library whose answer would be dropped."""


class _Observed:
    """The runner as index_library sees it: the same, but load events reach the status line."""

    def __init__(self, runner: Any, on_event: Callable[[str], None]) -> None:
        self._runner = runner
        self._on_event = on_event

    def __getattr__(self, name: str) -> Any:
        return getattr(self._runner, name)

    def analyse_file(self, path, **kwargs):
        kwargs.setdefault("on_event", self._on_event)
        return self._runner.analyse_file(path, **kwargs)


class EngineHost(QObject):
    """See the module docstring. Public methods are called from the UI thread only."""

    engine_status = Signal(str)  # "starting" | "loading" | "loaded" | "not loaded" | "analysing"
    input_ready = Signal(object, object)  # token, InputAnalysis
    input_failed = Signal(object, object)  # token, HostError
    index_progress = Signal(object, int, int, str, object)  # token, done, total, path, ProgressStatus
    index_finished = Signal(object, object)  # token, IndexSummary (summary.stopped is True if cut short)
    index_failed = Signal(object, object)  # token, HostError
    old_run_ended = Signal()  # a run that set_engine replaced writes nothing any more
    references_ready = Signal(object, object)  # token, ReferenceSet
    references_failed = Signal(object, object)  # token, HostError
    ranked = Signal(object, object)  # token, RankResult
    rank_failed = Signal(object, object)  # token, HostError
    batch_progress = Signal(object, int, int)  # token, done, total
    batch_row = Signal(object, int, object)  # token, index, BatchRow
    batch_finished = Signal(object, object)  # token, BatchSummary (stopped is True if cut short)
    batch_failed = Signal(object, object)  # token, HostError (the rows given out stay)
    batch_ranked = Signal(object, int, object)  # token, index, the BatchRow of the person asked for
    batch_rank_failed = Signal(object, int, object)  # token, index, HostError

    _inbox = Signal(object)  # every thread posts here; delivered on the UI thread

    def __init__(
        self,
        data_dir: str | Path,
        engine_name: str,
        device: str,
        idle_minutes: float = 5,
        *,
        factory: RunnerFactory | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._data_dir = Path(data_dir)
        self._factory = factory
        engine = create_engine(engine_name)  # loads nothing
        self._engine_name, self._device, self._idle_minutes = engine_name, device, idle_minutes
        self.engine_id: str = engine.engine_id
        self.has_joint_conf: bool = engine.has_joint_conf

        # state shared with the engine thread, guarded by _cond
        self._cond = threading.Condition()
        self._generation = 0
        self._runner: Any = None
        self._search_slot: tuple[Any, str, int] | None = None
        self._index_req: _Run | None = None
        self._active_run: _Run | None = None
        self._batch_req: _BatchRun | None = None
        self._commands: list[tuple[str, Any]] = []
        self._closing: list[threading.Thread] = []  # each unloads a runner, or closes an earlier engine's
        self._shutdown = False
        # state shared with the scoring thread, guarded by _score_cond
        self._score_cond = threading.Condition()
        self._load_slot: tuple[Any, str, int, str, bool] | None = None
        self._score_slot: tuple[Any, ...] | None = None
        self._picks: dict[int, tuple] = {}  # batch row index -> the person asked for, latest only
        self._last_comparison = LastComparison()  # used by the scoring thread only
        # UI-thread state
        self._current: dict[str, Any] = {}
        self._status = "not loaded"
        self._closed = False
        self._batch: _BatchRun | None = None  # running: until its end has been emitted
        self._batch_kept: _BatchRun | None = None  # whose rows can be matched again
        self._pick_latest: dict[int, int] = {}  # batch row index -> the number of its latest request
        self._pick_numbers = itertools.count(1)

        self._inbox.connect(self._on_inbox, Qt.ConnectionType.QueuedConnection)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.poll_status)
        self._timer.start()

        self._engine_thread = threading.Thread(target=self._engine_loop, name="posematch-engine", daemon=True)
        self._score_thread = threading.Thread(target=self._score_loop, name="posematch-scoring", daemon=True)
        self._engine_thread.start()
        self._score_thread.start()

    # -- public: state ---------------------------------------------------------------------
    @property
    def status(self) -> str:
        return self._status

    @property
    def engine_name(self) -> str:
        return self._engine_name

    @property
    def device(self) -> str:
        return self._device

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def batch_running(self) -> bool:
        """True from ``start_batch`` until the batch's end has been emitted."""
        return self._batch is not None

    @property
    def index_running(self) -> bool:
        """True while an index run is asked for or going."""
        with self._cond:
            return self._active_run is not None and not self._active_run.ended

    def poll_status(self) -> None:
        """The 1-second timer: read ``runner.is_loaded`` so an idle unload shows as "not loaded".
        Only changes a resting status; a busy one is left to the engine thread."""
        if self._closed or self._status not in ("loaded", "not loaded"):
            return
        runner = self._runner
        self._set_status(self._resting_status(runner))

    # -- public: engine thread requests -----------------------------------------------------
    def search(self, token: Any, input_path: str | Path) -> None:
        """Analyse the input image. Latest only. Emits input_ready or input_failed."""
        if self._closed:
            return
        self._current["input"] = token
        with self._cond:
            self._search_slot = (token, str(input_path), self._generation)
            self._cond.notify_all()

    def start_index(self, token: Any, library: str) -> bool:
        """Analyse the library's new and changed files (a run that was stopped resumes). False,
        with nothing changed, while a batch runs."""
        if self._closed or self._batch is not None:
            return False
        self._current["index"] = token
        with self._cond:
            if self._active_run is not None:
                self._active_run.stop.set()  # a run still going ends after its current image
            run = _Run(token, library, self._generation)
            self._index_req = run
            self._active_run = run
            self._cond.notify_all()
        return True

    def stop_index(self) -> None:
        """End the index run after the current image (the summary says ``stopped``)."""
        with self._cond:
            run = self._active_run
            if run is not None:
                run.stop.set()
            self._cond.notify_all()

    def start_batch(
        self, token: Any, library: str, paths: Iterable[str | Path], settings: BatchSettings,
    ) -> bool:
        """Match each image of ``paths`` against ``library`` with ``settings``. Emits batch_row and
        batch_progress for each, then batch_finished or batch_failed. False, with nothing changed,
        while another batch or an index run is running. The earlier batch's reference set is
        dropped."""
        if self._closed or self._batch is not None or self.index_running:
            return False
        self.forget_batch()
        with self._cond:
            run = _BatchRun(
                token, library, tuple(str(p) for p in paths), settings, self._generation,
                self.engine_id, self.has_joint_conf,
            )
            self._batch = self._batch_kept = self._batch_req = run
            self._cond.notify_all()
        return True

    def stop_batch(self) -> None:
        """End the batch after the current image (the summary says ``stopped``)."""
        if self._batch is not None:
            self._batch.stop.set()

    def forget_batch(self) -> None:
        """Drop the last batch's reference set and the waiting ``rank_batch_row`` requests, to free
        their memory. Its rows can then not be matched again. A running batch goes on."""
        self._batch_kept = None
        self._pick_latest.clear()
        with self._score_cond:
            self._picks.clear()

    def unload_now(self) -> None:
        """Unload the engine at once, even during an index run (which then ends as stopped). A
        search that is waiting is answered as stopped too: nothing may start the engine again
        (and take the memory back) until new work is asked for."""
        with self._cond:
            waiting, self._search_slot = self._search_slot, None
        if waiting is not None:
            token, _path, generation = waiting
            stopped = HostError.from_exception(WorkerStopped("the engine was unloaded before the search started"))
            self._post("input", token, generation, "input_failed", stopped)
        with self._cond:
            runner = self._runner
            run = self._active_run
            if run is not None:
                run.stop.set()  # so the run does not quietly restart the engine for the next image
            self.stop_batch()  # the same for a batch
            if runner is None:
                return
            if not is_thread_safe_runner(runner):
                # The engine thread runs it between images (it is not safe from here).
                self._commands.append(("unload", runner))
                self._cond.notify_all()
                return
            self._end_in_background(runner.unload)  # a call in flight raises WorkerStopped
        self._set_status("not loaded")

    def set_engine(self, engine_name: str, device: str, idle_minutes: float = 5) -> None:
        """Switch engine or card: bump the generation, stop any run, close the old runner. The
        new runner is made on next use. Replies from before this call are dropped."""
        engine = create_engine(engine_name)  # raises before anything changes if the name is wrong
        with self._cond:
            self._generation += 1
            self._engine_name, self._device, self._idle_minutes = engine_name, device, idle_minutes
            self._search_slot = None
            self._index_req = None
            if self._active_run is not None:
                self._active_run.stop.set()
            self._active_run = None
            self.stop_batch()  # it stays in its slot, so the engine thread still sends its end
            old, self._runner = self._runner, None
            if old is not None:
                if is_thread_safe_runner(old):
                    self._end_in_background(old.close)
                else:
                    self._commands.append(("close", old))
            self._cond.notify_all()
        with self._score_cond:
            self._load_slot = None
            self._score_slot = None
        self.engine_id = engine.engine_id
        self.has_joint_conf = engine.has_joint_conf
        self._set_status("not loaded")

    def set_idle_minutes(self, idle_minutes: float) -> None:
        """Change only the idle time: the runner, its loaded model and any work go on."""
        with self._cond:
            self._idle_minutes = idle_minutes
            change = getattr(self._runner, "set_idle_unload", None)  # the InProcessRunner has no timer
            if change is not None:
                change(idle_minutes * 60.0)

    # -- public: scoring thread requests ----------------------------------------------------
    def load_references(self, token: Any, library: str) -> None:
        """Load a library's saved analyses for the current engine. Emits references_ready."""
        if self._closed:
            return
        self._current["refs"] = token
        with self._score_cond:
            self._load_slot = (token, library, self._generation, self.engine_id, self.has_joint_conf)
            self._score_cond.notify_all()

    def score(self, token: Any, refset: Any, query: Any, weights: Any, allow_mirror: bool = True,
              everyone: bool = False) -> None:
        """Rank ``refset`` against ``query``, with ``everyone`` by the best person of each file.
        Latest only. Emits ranked."""
        if self._closed:
            return
        self._current["rank"] = token
        with self._score_cond:
            self._score_slot = (token, refset, query, weights, allow_mirror, everyone, self._generation)
            self._score_cond.notify_all()

    def rank_batch_row(self, token: Any, row: BatchRow, person: int) -> bool:
        """Match person ``person`` of a row of batch ``token`` with that batch's reference set and
        settings; the engine is not used. Latest only for each row; several rows may wait, behind
        the window's own scoring. Emits batch_ranked or batch_rank_failed. False when the batch's
        reference set is gone (another batch, ``forget_batch``) or the row has no such person."""
        run = self._batch_kept
        if (self._closed or run is None or run.token != token or run.refset is None
                or not 0 <= person < len(row.people)):
            return False
        number = next(self._pick_numbers)
        self._pick_latest[row.index] = number
        with self._score_cond:
            self._picks[row.index] = (run, number, row, person)
            self._score_cond.notify_all()
        return True

    # -- public: shutdown ---------------------------------------------------------------------
    def shutdown(self, timeout_s: float = 10.0) -> None:
        """Stop everything and join both threads. No worker process is left afterwards."""
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        direct: Any = None
        with self._cond:
            self._shutdown = True
            if self._active_run is not None:
                self._active_run.stop.set()
            self.stop_batch()
            runner = self._runner
            if runner is not None and is_thread_safe_runner(runner):
                direct = runner
            self._cond.notify_all()
        with self._score_cond:
            self._score_cond.notify_all()
        if direct is not None:
            self._close_quietly(direct)
        self._engine_thread.join(timeout_s)
        self._score_thread.join(timeout_s)
        for closing in list(self._closing):
            closing.join(timeout_s)
        batch, self._batch = self._batch, None
        self.forget_batch()
        if batch is not None:  # nothing is delivered from the threads any more: say here that it ended
            self.batch_finished.emit(batch.token, self._batch_summary(batch, stopped=True))

    # -- UI-thread delivery -----------------------------------------------------------------
    def _post(self, kind: str, token: Any, generation: int, signal: str | None, *args: Any) -> None:
        self._inbox.emit((kind, token, generation, signal, args))

    def _post_status(self, generation: int, status: str) -> None:
        self._post("status", None, generation, None, status)

    @Slot(object)
    def _on_inbox(self, event: tuple) -> None:
        kind, token, generation, signal, args = event
        if kind == "old_run_ended" and not self._closed:
            self.old_run_ended.emit()
            return
        if kind == "batch" and not self._closed:
            self._deliver_batch(token, generation, signal, args)
            return
        if kind == "batch_pick" and not self._closed:
            self._deliver_pick(*token, signal, args[0])
            return
        if self._closed or generation != self._generation:
            return  # a reply from before set_engine, or after shutdown
        if kind == "status":
            self._set_status(args[0])
            return
        if self._current.get(kind) != token:
            return  # a newer request replaced this one
        getattr(self, signal).emit(token, *args)

    def _batch_summary(self, run: _BatchRun, *, stopped: bool) -> BatchSummary:
        done = sum(run.seen.values())
        return BatchSummary(len(run.paths), done, dict(run.seen), stopped, time.perf_counter() - run.started)

    def _deliver_batch(self, run: _BatchRun, generation: int, signal: str, args: tuple) -> None:
        """A batch's row, progress or end. After ``set_engine`` rows and progress are dropped, but
        the end still arrives, as finished and stopped."""
        if run is not self._batch:
            return
        replaced = generation != self._generation
        if signal == "end":
            stopped, error = args
            self._batch = None
            if error is not None and not replaced:
                self.batch_failed.emit(run.token, error)
                return
            cut = replaced and (error is not None or sum(run.seen.values()) < len(run.paths))
            self.batch_finished.emit(run.token, self._batch_summary(run, stopped=stopped or cut))
        elif not replaced:
            if signal == "batch_row":
                run.seen[args[0].status] += 1
                args = (args[0].index, args[0])
            getattr(self, signal).emit(run.token, *args)

    def _deliver_pick(self, run: _BatchRun, index: int, number: int, signal: str, value: Any) -> None:
        """A row matched again: not tied to the engine, only to its batch and its latest request."""
        if run is not self._batch_kept or self._pick_latest.get(index) != number:
            return
        del self._pick_latest[index]
        getattr(self, signal).emit(run.token, index, value)

    def _post_event(self, generation: int, name: str) -> None:
        """A runner's load event as the status. The work goes on after "loaded"."""
        self._post_status(generation, "analysing" if name == "loaded" else name)

    def _set_status(self, status: str) -> None:
        if status != self._status:
            self._status = status
            self.engine_status.emit(status)

    # -- the engine thread --------------------------------------------------------------------
    @staticmethod
    def _close_quietly(runner: Any) -> None:
        try:
            runner.close()
        except Exception:  # noqa: BLE001 - closing must never stop the caller
            pass

    def _end_in_background(self, end: Callable[[], None]) -> None:
        """Run a runner's ``unload`` or ``close`` on a thread. Called with ``_cond`` held, so the
        engine thread cannot start anything in between."""
        def work() -> None:
            try:
                end()
            except Exception:  # noqa: BLE001 - ending a runner must never raise
                pass

        thread = threading.Thread(target=work, name="posematch-closing", daemon=True)
        try:
            thread.start()
        except RuntimeError:  # no more threads: end it here
            work()
            return
        self._closing.append(thread)

    def _wait_for_closing(self) -> None:
        """On the engine thread: until every unload and close asked for so far is done."""
        with self._cond:
            closing = list(self._closing)
        for thread in closing:
            thread.join()
        with self._cond:
            self._closing = [t for t in self._closing if t not in closing]

    def _runner_for(self, generation: int) -> Any:
        """The current runner, made on first use, after the runner of an earlier engine is closed.
        None if the engine changed since the request, or at shutdown."""
        self._wait_for_closing()
        with self._cond:
            if generation != self._generation or self._shutdown:
                return None
            if self._runner is None:
                factory = self._factory or default_runner_factory
                self._runner = factory(self._engine_name, self._device, self._idle_minutes * 60.0)
            return self._runner

    def _engine_loop(self) -> None:
        try:
            while True:
                with self._cond:
                    while not (self._shutdown or self._commands or self._search_slot or self._index_req
                               or self._batch_req):
                        self._cond.wait()
                    if self._shutdown:
                        break
                    commands, self._commands = self._commands, []
                for name, runner in commands:
                    try:
                        if name == "unload":
                            runner.unload()
                        else:
                            runner.close()
                    except Exception:  # noqa: BLE001
                        pass
                self._serve_search(None)
                with self._cond:
                    run, self._index_req = self._index_req, None
                if run is not None:
                    self._do_index(run)
                self._serve_batch()
        finally:
            with self._cond:
                runner, self._runner = self._runner, None
                commands, self._commands = self._commands, []
            for _name, queued in commands:
                self._close_quietly(queued)
            if runner is not None:
                self._close_quietly(runner)

    def _resting_status(self, runner: Any) -> str:
        if any(t.is_alive() for t in list(self._closing)):
            return "not loaded"  # it is being unloaded: its process may still answer for a moment
        try:
            return "loaded" if runner is not None and runner.is_loaded else "not loaded"
        except Exception:  # noqa: BLE001
            return "not loaded"

    def _drop_runner_after_load_failure(self, runner: Any, exc: BaseException) -> None:
        """A runner that failed to load its model keeps raising that failure on every later call
        (the EngineWorker and the InProcessRunner both remember it), so it is closed and dropped:
        the next request makes a fresh runner with the same engine and device and tries again."""
        if runner is None or not isinstance(exc, (EngineLoadError, NotEnoughVramError)):
            return
        with self._cond:
            if self._runner is runner:
                self._runner = None
        self._close_quietly(runner)

    def _serve_search(self, runner: Any, runner_generation: int | None = None) -> None:
        """Analyse the pending search, if any. Every exception goes to the search's failure
        signal, so a bad input never ends whatever called this (an index run included).

        With a ``runner`` (an index run's), the search is served only when it was asked under the
        same engine generation as that runner; a search asked after ``set_engine`` stays in the
        slot for the engine loop, which serves it with the new runner."""
        in_run = runner is not None  # served inside an index run, on that run's runner
        waiting = self._search_slot
        if in_run and waiting is not None and waiting[2] != runner_generation:
            return  # asked after set_engine: the engine loop serves it when this old run has ended
        if waiting is not None and self._closing:
            # An unload asked for before this search must not end it. The search stays in its slot
            # meanwhile, so another Unload now can still take it back.
            self._post_status(waiting[2], "starting")
            self._wait_for_closing()
            if self._search_slot is None:
                self._post_status(waiting[2], "analysing" if in_run else self._resting_status(self._runner))
        with self._cond:
            slot = self._search_slot
            if slot is None or self._shutdown:
                return
            if runner is not None and slot[2] != runner_generation:
                return
            self._search_slot = None
        token, path, generation = slot
        try:
            if runner is None:
                runner = self._runner_for(generation)
            if runner is None:
                return  # the engine changed after the request
            self._post_status(generation, "analysing" if runner.is_loaded else "starting")
            found = runner.analyse_file(path, on_event=lambda name: self._post_event(generation, name))
            result = InputAnalysis(
                sort_by_prominence(found.people, found.width, found.height), found.width, found.height
            )
            self._post("input", token, generation, "input_ready", result)
        except Exception as exc:  # noqa: BLE001
            if not in_run:
                # Inside an index run the runner is the run's: it meets the same (sticky) load
                # failure on its next image and ends with it, and drops the runner then.
                self._drop_runner_after_load_failure(runner, exc)
            self._post("input", token, generation, "input_failed", HostError.from_exception(exc))
        finally:
            # Inside an index run the run goes on (or posts its own resting status when it ends):
            # the badge keeps saying "analysing", not "loaded".
            self._post_status(generation, "analysing" if in_run else self._resting_status(self._runner))

    def _do_index(self, run: _Run) -> None:
        generation, token = run.generation, run.token
        runner = None
        seen: Counter = Counter()
        total = 0
        started = time.perf_counter()

        def on_progress(done: int, total_: int, path: str, status: str) -> None:
            nonlocal total
            total = total_
            seen[str(status)] += 1
            self._post("index", token, generation, "index_progress", done, total_, path, status)

        def should_stop() -> bool:
            self._serve_search(runner, generation)  # a search during the run is answered between images
            return run.stop.is_set() or self._shutdown or generation != self._generation

        try:
            if self._closing:
                self._post_status(generation, "starting")
            runner = self._runner_for(generation)
            if runner is None:
                return
            self._post_status(generation, "analysing")
            observed = _Observed(runner, lambda name: self._post_event(generation, name))
            summary = index_library(
                self._data_dir, run.library, runner=observed, should_stop=should_stop, on_progress=on_progress
            )
            run.ended = True
            self._post("index", token, generation, "index_finished", summary)
        except WorkerStopped:
            # Unload now, an engine change or shutdown ended the run mid-image: stopped, not failed.
            partial = IndexSummary(stopped=True, to_do=total, seconds=time.perf_counter() - started)
            for status, count in seen.items():
                if status in partial.analysed:
                    partial.analysed[status] = count
            run.ended = True
            self._post("index", token, generation, "index_finished", partial)
        except Exception as exc:  # noqa: BLE001
            self._drop_runner_after_load_failure(runner, exc)
            run.ended = True
            self._post("index", token, generation, "index_failed", HostError.from_exception(exc))
        finally:
            with self._cond:
                if self._active_run is run:
                    self._active_run = None
                replaced = generation != self._generation
            if replaced:
                self._post("old_run_ended", None, generation, None)
            # Whatever was asked while the run ended; but not on a runner that was just closed (its
            # load failed): the engine loop then serves the search with a new one.
            if not self._shutdown and runner is not None and self._runner is runner:
                self._serve_search(runner, generation)
            self._post_status(generation, self._resting_status(self._runner))

    def _serve_batch(self) -> None:
        """Run the batch that waits, if any. A call of its own, so the engine thread keeps no
        reference set in its variables."""
        with self._cond:
            run, self._batch_req = self._batch_req, None
        if run is not None:
            self._do_batch(run)

    def _do_batch(self, run: _BatchRun) -> None:
        generation = run.generation
        runner = None
        stopped, error = False, None

        def replaced() -> bool:
            return self._shutdown or generation != self._generation

        def over() -> bool:
            return run.stop.is_set() or replaced()

        def should_stop() -> bool:
            self._serve_search(runner, generation)  # a search during the batch, between images
            return over()

        try:
            if over():
                stopped = True
                return
            refset = self._load_for_batch(run, over)
            if refset is None:
                stopped = True
                return
            if not refset.scored:
                raise LibraryError(NOTHING_SCORED if refset.members else NO_IMAGES)
            run.refset = refset
            if over():
                stopped = True
                return
            if self._closing:
                self._post_status(generation, "starting")
            runner = self._runner_for(generation)
            if runner is None:
                stopped = True
                return
            self._post_status(generation, "analysing")
            stopped = self._batch_images(runner, run, refset, should_stop)
        except WorkerStopped:
            stopped = True  # Unload now, an engine change or shutdown ended it mid-image
        except Exception as exc:  # noqa: BLE001
            if replaced():
                stopped = True  # the earlier engine's runner was closed under it
            else:
                self._drop_runner_after_load_failure(runner, exc)
                error = HostError.from_exception(exc)
        finally:
            self._post("batch", run, generation, "end", stopped, error)
            self._post_status(generation, self._resting_status(self._runner))

    def _load_for_batch(self, run: _BatchRun, over: Callable[[], bool]) -> Any:
        """The batch's reference set, None when the batch is over first. Every file of the library is
        looked at, which takes long on a slow drive. So it is loaded on a thread of its own, and
        a stop and a search are answered meanwhile. A load that is not waited for any more only reads."""
        ended = threading.Event()
        found: list[Any] = [None, None]  # the set, the exception

        def load() -> None:
            try:
                found[0] = load_reference_set(self._data_dir, run.library, run.engine_id, run.has_joint_conf)
            except Exception as exc:  # noqa: BLE001 - raised again on the engine thread
                found[1] = exc
            ended.set()

        threading.Thread(target=load, name="posematch-batch-load", daemon=True).start()
        while not ended.wait(0.05):
            if over():
                return None
            self._serve_search(None)
        refset, error = found
        if error is not None:
            raise error
        return refset

    def _batch_images(
        self, runner: Any, run: _BatchRun, refset: Any, should_stop: Callable[[], bool],
    ) -> bool:
        """Analyse and match the batch's images one by one. True when stopped before the last one.
        Errors that are not one image's fault are raised, and so is the last of too many engine
        errors in a row, as in an index run."""
        generation, total, failures = run.generation, len(run.paths), 0
        for index, path in enumerate(run.paths):
            if should_stop():
                return True
            row, cause = analyse_row(
                runner, index, path, run.paths[index + 1] if index + 1 < total else None,
                should_stop=should_stop, on_event=lambda name: self._post_event(generation, name),
                describe=lambda exc: HostError.from_exception(exc).message,
            )
            if row.people:
                row = match_row(refset, row, 0, run.settings)
            self._post("batch", run, generation, "batch_row", row)
            self._post("batch", run, generation, "batch_progress", index + 1, total)
            if cause is not None:
                failures += 1
                if failures >= MAX_CONSECUTIVE_ENGINE_ERRORS:
                    try:
                        raise cause
                    finally:
                        cause = None  # its traceback holds this frame, and so the reference set
            elif row.status not in ("unreadable", "engine_error"):
                failures = 0  # a file that could not be read says nothing about the engine
        return False

    # -- the scoring thread -------------------------------------------------------------------
    def _score_loop(self) -> None:
        while self._score_once():
            pass

    def _score_once(self) -> bool:
        """Wait for one request and answer it. False at shutdown. A call per request, so the
        waiting thread keeps no reference set or result of the last one in its variables."""
        with self._score_cond:
            while not (self._shutdown or self._load_slot or self._score_slot or self._picks):
                self._score_cond.wait()
            if self._shutdown:
                return False
            load, self._load_slot = self._load_slot, None
            score = None if load is not None else self._score_slot
            if score is not None:
                self._score_slot = None
            pick = None  # a batch row waits until the window's own requests are done; one at a time
            if load is None and score is None:
                pick = self._picks.pop(next(iter(self._picks)))
        if load is not None:
            token, library, generation, engine_id, has_conf = load

            def tick() -> None:
                # Every file is looked at, which takes long on a slow drive: another library, another
                # engine or closing the app does not wait for that.
                if self._shutdown or generation != self._generation or self._current.get("refs") != token:
                    raise _NotWaitedFor

            try:
                refset = load_reference_set(self._data_dir, library, engine_id, has_conf, tick)
                self._post("refs", token, generation, "references_ready", refset)
            except _NotWaitedFor:
                pass
            except Exception as exc:  # noqa: BLE001
                self._post("refs", token, generation, "references_failed", HostError.from_exception(exc))
        elif score is not None:
            token, refset, query, weights, allow_mirror, everyone, generation = score
            try:
                result = rank_references(
                    refset, query, weights=weights, allow_mirror=allow_mirror, last=self._last_comparison,
                    everyone=everyone)
                self._post("rank", token, generation, "ranked", result)
            except Exception as exc:  # noqa: BLE001
                self._post("rank", token, generation, "rank_failed", HostError.from_exception(exc))
        elif pick is not None:
            run, number, row, person = pick
            key = (run, row.index, number)
            try:
                found = match_row(run.refset, row, person, run.settings)
                self._post("batch_pick", key, 0, "batch_ranked", found)
            except Exception as exc:  # noqa: BLE001
                self._post("batch_pick", key, 0, "batch_rank_failed", HostError.from_exception(exc))
        return True
