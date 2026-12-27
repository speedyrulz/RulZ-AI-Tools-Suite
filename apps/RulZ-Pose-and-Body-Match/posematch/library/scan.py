"""Listing the sources of a library. Reads folders and file metadata only; writes only to the
database, and only library membership and file stats (never analyses, people or thumbnails)."""

from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .datadir import HANDOVER_NAME, INPUTS_NAME, THUMBS_NAME
from .files import map_files, with_tick
from .store import SourceInfo, file_key, is_supported, library_sources, storable_mtime, storable_text, transaction


@dataclass
class Listing:
    """What listing one source found. `complete` is False when the source is missing or any
    error happened while listing it; `found` is then not to be trusted as the full list."""

    found: list[str] = field(default_factory=list)
    complete: bool = True
    missing: bool = False
    problems: list[str] = field(default_factory=list)


def _own_folders(data_dir: str | Path) -> frozenset[str]:
    """The folders of the data folder that hold pictures the app made itself, as _walk compares
    them. Not the whole data folder: it may be the user's picture folder."""
    return frozenset(
        os.path.normcase(os.path.realpath(Path(data_dir) / name))
        for name in (THUMBS_NAME, HANDOVER_NAME, INPUTS_NAME)
    )


def list_source(
    source: SourceInfo, skip: frozenset[str] = frozenset(), tick: Callable[[], None] | None = None
) -> Listing:
    """Supported image files of one source, as absolute paths in disk spelling. Folders in `skip`
    (normcased real paths) are left out. `tick` is called now and then while a folder source is
    walked; an exception of it (not an OSError) ends the listing."""
    if source.kind == "file":
        if not os.path.lexists(source.path):
            return Listing(complete=False, missing=True, problems=["missing"])
        if not os.path.isfile(source.path):
            return Listing(complete=False, problems=["not a file any more"])
        return Listing(found=[source.path] if is_supported(source.path) else [])
    if not os.path.isdir(source.path):
        return Listing(complete=False, missing=True, problems=["missing"])
    problems: list[str] = []
    found = _walk(source.path, source.recursive, problems, skip, tick)
    return Listing(found=sorted(found), complete=not problems, problems=problems)


_REPARSE_POINT = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT (junctions, mount points)
_TICK = 256  # entries of one folder between two calls of `tick`
_ASK_S = 0.5  # seconds of a scan between two calls of `should_stop`: a short scan is always done to its end


def _is_reparse_dir(entry: os.DirEntry) -> bool:
    """True for a folder entry whose real path may differ from parent/name (a junction or
    another reparse point). On Windows the attributes come with the listing, so this costs no
    extra disk call; elsewhere symlinks are already not entered, so no folder qualifies."""
    if entry.is_junction():
        return True
    if os.name != "nt":
        return False
    try:
        attrs = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
    except OSError:
        return True  # unknown: resolve it later, where any error is reported as before
    return bool(attrs & _REPARSE_POINT)


def _walk(
    root: str, recursive: bool, problems: list[str], skip: frozenset[str] = frozenset(),
    tick: Callable[[], None] | None = None,
) -> list[str]:
    """Walk with os.scandir so that every listing error is seen. Symlinked folders are not
    entered, and a folder reached twice (a junction loop) is listed once.

    The real path is asked of the disk only for the root and for junctions or other reparse
    points; a plain subfolder's real path is its parent's real path plus its name. Asking for
    every folder cost one slow round trip per folder on network drives."""
    found: list[str] = []
    stack: list[tuple[str, str | None]] = [(root, None)]  # (path, real path if already known)
    seen: set[str] = set()
    while stack:
        folder, real = stack.pop()
        if real is None:
            try:
                real = os.path.realpath(folder)
            except OSError as exc:
                problems.append(f"{folder}: {exc}")
                continue
        key = os.path.normcase(real)
        if key in seen or key in skip:
            continue
        try:
            with os.scandir(folder) as entries:
                # Only now: Windows denies listing the junction "My Documents", but not the real
                # folder it leads to, which must still be listed.
                seen.add(key)
                for number, entry in enumerate(entries):
                    if tick is not None and number % _TICK == 0:
                        tick()
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if recursive:
                                child_real = None if _is_reparse_dir(entry) else os.path.join(real, entry.name)
                                stack.append((entry.path, child_real))
                        elif is_supported(entry.name) and entry.is_file():
                            found.append(entry.path)
                    except OSError as exc:
                        problems.append(f"{entry.path}: {exc}")
        except OSError as exc:
            problems.append(f"{folder}: {exc}")
    return found


@dataclass
class ScanResult:
    missing: list[str] = field(default_factory=list)  # source paths that do not exist
    incomplete: list[tuple[str, str]] = field(default_factory=list)  # (source path, first problem)
    fresh_file_ids: set[int] = field(default_factory=set)  # files found this run
    unusable_names: list[str] = field(default_factory=list)  # files whose name cannot be saved
    stopped: bool = False  # `should_stop()` ended it before the last source


class _Stopped(Exception):
    """`should_stop()` said to end the scan."""


def _stat(path: str) -> tuple[int | None, int | None]:
    try:
        st = os.stat(path)
    except OSError:
        return None, None
    return st.st_size, storable_mtime(st.st_mtime_ns)


def _source_dropped(source: SourceInfo, sizes: Iterable[int | None]) -> bool:
    """True when a file could not be stat-ed and the source itself is gone by now (a drive that
    dropped): the source then counts as missing."""
    return any(size is None for size in sizes) and not os.path.lexists(source.path)


def _keeps_saved_stat(size: int | None, saved_size: int | None) -> bool:
    """True for a known file that cannot be stat-ed now: its saved size and time stay, and it is
    not one of the files found this run."""
    return size is None and saved_size is not None


def scan_library(
    conn: sqlite3.Connection, library_id: int, data_dir: str | Path | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> ScanResult:
    """Update library membership from the folders.

    A source listed completely gets its source_files replaced by what was found. A source that
    hit any listing error is reported; the files that were found are added, and none is removed.
    A missing source keeps its source_files as they were and is reported. The app's own pictures
    in `data_dir` are not listed.
    Files found are stat-ed and their `files` rows added or updated. A known file that was listed
    but cannot be stat-ed keeps its row and is not fresh, so its saved analysis stays; when the
    source itself is gone by then (a drive that dropped), the source counts as missing. A file
    whose name cannot be saved is skipped and reported. Nothing is deleted from files, analyses,
    people or the thumbnails folder.

    Listing the files of a slow drive can take minutes: `should_stop()` is asked meanwhile, on this
    thread. True ends the scan with `stopped`; the source being listed then keeps its membership.
    """
    result = ScanResult()
    try:
        _scan_sources(conn, library_id, data_dir, _ticker(should_stop), result)
    except _Stopped:
        result.stopped = True
    return result


def _ticker(should_stop: Callable[[], bool] | None) -> Callable[[], None]:
    """What a scan calls again and again while it lists: it asks `should_stop` every _ASK_S."""
    asked = time.monotonic()

    def tick() -> None:
        nonlocal asked
        if should_stop is None or time.monotonic() - asked < _ASK_S:
            return
        if should_stop():
            raise _Stopped
        asked = time.monotonic()  # after the call: a search may have been answered in it

    return tick


def _scan_sources(
    conn: sqlite3.Connection, library_id: int, data_dir: str | Path | None, tick: Callable[[], None],
    result: ScanResult,
) -> None:
    """`scan_library`, into `result`. An exception of `tick` comes before the source's transaction."""
    skip = frozenset() if data_dir is None else _own_folders(data_dir)
    for source in library_sources(conn, library_id):
        listing = list_source(source, skip, tick)
        if listing.missing:
            result.missing.append(source.path)
            continue
        usable = []
        for path in listing.found:
            (usable if storable_text(path) else result.unusable_names).append(path)
        stats = map_files(with_tick(_stat, tick), usable)
        found = [(path, *stat) for path, stat in zip(usable, stats, strict=True)]
        if _source_dropped(source, (size for _path, size, _mtime in found)):
            result.missing.append(source.path)
            continue
        if not listing.complete:
            result.incomplete.append((source.path, listing.problems[0]))
        ids: set[int] = set()
        kept: set[int] = set()  # known files that could not be stat-ed now
        with transaction(conn):
            for path, size, mtime_ns in found:
                key = file_key(path)
                row = conn.execute(
                    "SELECT id, path, size, mtime_ns FROM files WHERE key = ?", (key,)
                ).fetchone()
                if row is None:
                    cur = conn.execute(
                        "INSERT INTO files(key, path, size, mtime_ns) VALUES (?, ?, ?, ?)",
                        (key, path, size, mtime_ns),
                    )
                    ids.add(int(cur.lastrowid))  # type: ignore[arg-type]
                    continue
                file_id = int(row["id"])
                ids.add(file_id)
                if _keeps_saved_stat(size, row["size"]):
                    kept.add(file_id)
                elif (row["path"], row["size"], row["mtime_ns"]) != (path, size, mtime_ns):
                    conn.execute(
                        "UPDATE files SET path = ?, size = ?, mtime_ns = ? WHERE id = ?",
                        (path, size, mtime_ns, file_id),
                    )
            # Only the difference is written: a scan that finds nothing new changes no row.
            before = {
                int(r["file_id"])
                for r in conn.execute("SELECT file_id FROM source_files WHERE source_id = ?", (source.id,))
            }
            if listing.complete:
                conn.executemany(
                    "DELETE FROM source_files WHERE source_id = ? AND file_id = ?",
                    [(source.id, i) for i in sorted(before - ids)],
                )
            conn.executemany(
                "INSERT INTO source_files(source_id, file_id) VALUES (?, ?)",
                [(source.id, i) for i in sorted(ids - before)],
            )
        result.fresh_file_ids.update(ids - kept)
