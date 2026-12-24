"""The new-files check: how many images of a library `index` would analyse now, without doing it.
Read-only: no lock, no model, nothing is written (docs/library.md section 12)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .files import map_files
from .scan import _keeps_saved_stat, _own_folders, _source_dropped, _stat, list_source
from .store import connect_readonly, file_key, get_library_id, library_sources, storable_text

_TICK_ROWS = 2048  # database rows read between two calls of `cancelled`
_ASK_EVERY = 32  # files the calling thread stats between two calls of `cancelled`


@dataclass(frozen=True)
class CheckResult:
    new: int  # listed files with no analysis for the engine
    changed: int  # listed files whose analysis is not valid any more, or is an engine_error
    unchecked: tuple[str, ...]  # source paths that are missing or could not be read completely
    cancelled: bool = False

    @property
    def todo(self) -> int:
        return self.new + self.changed


class _Cancelled(Exception):
    """`cancelled()` said to stop."""


def check_library(
    data_dir: str | Path, name: str, engine_id: str, cancelled: Callable[[], bool] | None = None
) -> CheckResult:
    """Count the images that the next `index_library` run would analyse for `engine_id`.

    The database is only read, and is closed while the folders are listed. LibraryError when there
    is no such library, also when it was removed during the check. `cancelled()` is called on this
    thread, between sources and every few hundred files or rows; True gives a result with `cancelled`.
    """

    def tick() -> None:
        if cancelled is not None and cancelled():
            raise _Cancelled

    conn = connect_readonly(data_dir)
    try:
        sources = library_sources(conn, get_library_id(conn, name))
    finally:
        conn.close()
    try:
        found, unchecked = _look(sources, _own_folders(data_dir), tick)
        tick()
    except _Cancelled:
        return CheckResult(0, 0, (), cancelled=True)
    try:
        new, changed = _compare(data_dir, name, engine_id, found, tick)
    except _Cancelled:
        return CheckResult(0, 0, (), cancelled=True)
    return CheckResult(new, changed, unchecked)


def _look(sources, skip: frozenset[str], tick: Callable[[], None]):
    """({file key: (size, mtime_ns)} of the files the sources list now, the unchecked sources).
    A file that cannot be stat-ed through any source has (None, None)."""
    caller, asked = threading.get_ident(), 0

    def stat(path: str) -> tuple[int | None, int | None]:
        nonlocal asked
        if threading.get_ident() == caller:  # `tick` is never called from a helper thread
            if asked % _ASK_EVERY == 0:
                tick()
            asked += 1
        return _stat(path)

    found: dict[str, tuple[int | None, int | None]] = {}
    unchecked: list[str] = []
    for source in sources:
        tick()
        listing = list_source(source, skip, tick)
        if not listing.complete:
            unchecked.append(source.path)
        if listing.missing:
            continue
        usable = [path for path in listing.found if storable_text(path)]
        stats = map_files(stat, usable)
        if _source_dropped(source, (size for size, _mtime in stats)):
            if listing.complete:
                unchecked.append(source.path)
            continue
        for path, st in zip(usable, stats, strict=True):
            if st[0] is None:
                found.setdefault(file_key(path), st)
            else:
                found[file_key(path)] = st
    return found, tuple(unchecked)


def _compare(
    data_dir: str | Path, name: str, engine_id: str, found: dict[str, tuple[int | None, int | None]],
    tick: Callable[[], None],
) -> tuple[int, int]:
    """(new, changed) among the files in `found`, which is used up. The saved rows of every library
    count: a file is analysed once. They are read one by one, never held together."""
    new = changed = 0
    conn = connect_readonly(data_dir)
    try:
        get_library_id(conn, name)  # removed meanwhile: LibraryNotFound
        for number, (key, saved_size, status, size, mtime_ns) in enumerate(conn.execute(
            "SELECT f.key, f.size, a.status, a.size, a.mtime_ns FROM files f "
            "LEFT JOIN analyses a ON a.file_id = f.id AND a.engine_id = ?", (engine_id,),
        )):
            if number % _TICK_ROWS == 0:
                tick()
            now = found.pop(key, None)
            if now is None or _keeps_saved_stat(now[0], saved_size):
                continue
            if status is None:
                new += 1
            elif status == "engine_error" or (size, mtime_ns) != now:
                changed += 1
    finally:
        conn.close()
    return new + len(found), changed  # what is left has no row yet
