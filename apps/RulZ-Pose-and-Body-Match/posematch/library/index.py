"""Analysing a library once and remembering it: scan, then analyse what is new or changed."""

from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from posematch.contract import PoseEngine
from posematch.engine.errors import EngineAnalyseError, WorkerCrashed
from posematch.engine.prominence import sort_by_prominence
from posematch.engine.runner import InProcessRunner
from posematch.imageio import ImageReadError

from .lock import DataLock
from .scan import ScanResult, scan_library
from .store import STATUSES, connect, get_library_id, library_members, save_analysis, storable_mtime
from .thumbs import write_thumbnail_bytes

MAX_CONSECUTIVE_ENGINE_ERRORS = 5


class ProgressStatus(str):
    """The status string passed to on_progress ("ok", "no_person", "unreadable" or
    "engine_error"), with the number of people found and the error text as attributes."""

    people: int
    error: str | None

    def __new__(cls, status: str, people: int = 0, error: str | None = None) -> "ProgressStatus":
        obj = super().__new__(cls, status)
        obj.people = people
        obj.error = error
        return obj


@dataclass
class IndexSummary:
    members: int = 0  # files in the library after the scan
    already_valid: int = 0  # members that already had a valid analysis and were left alone
    analysed: dict[str, int] = field(default_factory=lambda: {s: 0 for s in STATUSES})
    not_listed: int = 0  # members without a valid analysis whose source was not listed this run
    missing_sources: list[str] = field(default_factory=list)
    incomplete_sources: list[tuple[str, str]] = field(default_factory=list)
    unusable_names: list[str] = field(default_factory=list)  # files skipped: the name cannot be saved
    to_do: int = 0  # images this run set out to analyse
    stopped: bool = False  # ended early on should_stop(); run index again to resume
    seconds: float = 0.0
    model_load_s: float | None = None

    @property
    def analysed_now(self) -> int:
        return sum(self.analysed.values())


def is_valid(analysis: sqlite3.Row | None, size: int | None, mtime_ns: int | None) -> bool:
    """An analysis is valid when its size and mtime_ns equal the file's and it is not an
    engine_error."""
    return (
        analysis is not None
        and analysis["status"] != "engine_error"
        and analysis["size"] == size
        and analysis["mtime_ns"] == mtime_ns
    )


def index_library(
    data_dir: str | Path,
    library_name: str,
    engine: PoseEngine | None = None,
    device: str = "cpu",
    *,
    runner=None,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[int, int, str, str], None] | None = None,
) -> IndexSummary:
    """Scan the library's sources, then analyse every member without a valid analysis for the
    runner's `engine_id`, in key order, saving each image in its own transaction.

    Give exactly one of `engine` and `runner`. With `engine`, the engine runs inside this
    process (an InProcessRunner on `device`) and is closed at the end. With `runner` (an
    EngineWorker or an InProcessRunner) that runner is used and never closed: the caller owns
    it, so a window or a script can keep one worker across many runs.

    Holds the data folder lock for the whole run (LockHeldError if another run has it).
    `should_stop()` is checked before each image; True ends the run cleanly after the image in
    progress. `on_progress(done, total, path, status)` is called after each image; `status` is a
    ProgressStatus (a str). A model load error, and NotEnoughVramError in either phase, stop the
    run at once and are not recorded for the image (the cause is the card, not the image).
    """
    if (engine is None) == (runner is None):
        raise ValueError("give exactly one of engine and runner")
    owned = runner is None
    if runner is None:
        runner = InProcessRunner(engine, device)
    t_start = time.perf_counter()
    summary = IndexSummary()
    try:
        with DataLock(data_dir):
            conn = connect(data_dir)
            try:
                library_id = get_library_id(conn, library_name)
                scan = scan_library(conn, library_id)
                summary.missing_sources = scan.missing
                summary.incomplete_sources = scan.incomplete
                summary.unusable_names = scan.unusable_names
                todo = _plan(conn, library_id, runner.engine_id, scan, summary)
                summary.to_do = len(todo)
                _run(conn, Path(data_dir), runner, todo, summary, should_stop, on_progress)
            finally:
                conn.close()
                summary.model_load_s = runner.load_s
                summary.seconds = time.perf_counter() - t_start
    finally:
        if owned:
            runner.close()
    return summary


def _plan(
    conn: sqlite3.Connection, library_id: int, engine_id: str, scan: ScanResult,
    summary: IndexSummary,
) -> list[sqlite3.Row]:
    members = library_members(conn, library_id)
    summary.members = len(members)
    analyses = {
        r["file_id"]: r
        for r in conn.execute(
            "SELECT file_id, size, mtime_ns, status FROM analyses WHERE engine_id = ? AND file_id IN ("
            "SELECT sf.file_id FROM source_files sf JOIN sources s ON s.id = sf.source_id "
            "WHERE s.library_id = ?)", (engine_id, library_id),
        )
    }
    todo = []
    for m in members:
        if is_valid(analyses.get(m["id"]), m["size"], m["mtime_ns"]):
            summary.already_valid += 1
        elif m["id"] in scan.fresh_file_ids:
            todo.append(m)
        else:
            # Only known through a source that could not be listed this run: it may be
            # unreachable, so do not record anything about it.
            summary.not_listed += 1
    return todo


def _run(
    conn: sqlite3.Connection, data_dir: Path, runner,
    todo: list[sqlite3.Row], summary: IndexSummary, should_stop, on_progress,
) -> None:
    failures = 0
    total = len(todo)
    for done, m in enumerate(todo, start=1):
        if should_stop is not None and should_stop():
            summary.stopped = True
            return
        status, n_people, error, failures, exc = _analyse_one(
            conn, data_dir, runner, m, failures, todo[done]["path"] if done < total else None,
            should_stop,
        )
        summary.analysed[status] += 1
        if on_progress is not None:
            on_progress(done, total, m["path"], ProgressStatus(status, n_people, error))
        if status == "engine_error" and failures >= MAX_CONSECUTIVE_ENGINE_ERRORS:
            assert exc is not None
            exc.engine_error_streak = failures  # type: ignore[attr-defined]
            raise exc


def _analyse_one(
    conn: sqlite3.Connection, data_dir: Path, runner, m: sqlite3.Row, failures: int,
    next_path: str | None = None, should_stop: Callable[[], bool] | None = None,
) -> tuple[str, int, str | None, int, BaseException | None]:
    """Analyse and save one file. Returns (status, people found, error text, new consecutive
    failure count, the exception if the status is engine_error).

    The runner reads the image, makes the thumbnail and runs the engine. Load errors and
    NotEnoughVramError propagate: nothing is recorded for the image. `next_path` is the file that
    comes after this one, for the runner to read ahead. When that may be what broke this image (the
    worker ended, or memory ran out), it is tried once more on its own, unless the run is to stop."""
    t0 = time.perf_counter()
    file_id, key, path = m["id"], m["key"], m["path"]

    def save(status, error, size, mtime_ns, width, height, analyse_s, people):
        save_analysis(
            conn, file_id, runner.engine_id, runner.has_joint_conf,
            size=size, mtime_ns=mtime_ns, status=status, error=error, width=width,
            height=height, analyse_s=analyse_s, people=people,
        )
        return status, len(people), error

    try:
        st = os.stat(path)
    except OSError as exc:
        return (*save("unreadable", f"cannot stat file: {exc}", None, None, None, None,
                      time.perf_counter() - t0, []), failures, None)
    size, mtime_ns = st.st_size, storable_mtime(st.st_mtime_ns)
    try:
        result = None
        try:
            result = runner.analyse_file(path, thumbnail=True, next_path=next_path)
        except EngineAnalyseError as exc:
            if (
                next_path is None
                # (a thumbnail is made before the next image is read, so that is not the cause)
                or not (isinstance(exc, WorkerCrashed)
                        or (exc.type_name == "MemoryError" and exc.stage == "engine"))
                or (should_stop is not None and should_stop())
            ):
                raise
        if result is None:  # outside the except block, which would keep the failed try's image
            result = runner.analyse_file(path, thumbnail=True)
    except ImageReadError as exc:
        return (*save("unreadable", str(exc), size, mtime_ns, None, None,
                      time.perf_counter() - t0, []), failures, None)
    except EngineAnalyseError as exc:
        error = f"{exc.type_name}: {exc.message}"
        if exc.thumbnail_jpeg is not None:
            write_thumbnail_bytes(data_dir, key, size, mtime_ns, exc.thumbnail_jpeg)
        out = save("engine_error", error, size, mtime_ns, exc.width, exc.height,
                   time.perf_counter() - t0, [])
        # The in-process runner's original exception is the more useful one to raise.
        return (*out, failures + 1, exc.__cause__ or exc)
    people = sort_by_prominence(result.people, result.width, result.height)
    if result.thumbnail_jpeg is not None:
        write_thumbnail_bytes(data_dir, key, size, mtime_ns, result.thumbnail_jpeg)
    out = save("ok" if people else "no_person", None, size, mtime_ns, result.width,
               result.height, result.analyse_s, people)
    return (*out, 0, None)
