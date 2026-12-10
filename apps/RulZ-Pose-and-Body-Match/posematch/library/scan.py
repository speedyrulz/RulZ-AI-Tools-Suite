"""Listing the sources of a library. Reads folders and file metadata only; writes only to the
database, and only library membership and file stats (never analyses, people or thumbnails)."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field

from .store import SourceInfo, file_key, is_supported, library_sources, transaction


@dataclass
class Listing:
    """What listing one source found. `complete` is False when the source is missing or any
    error happened while listing it; `found` is then not to be trusted as the full list."""

    found: list[str] = field(default_factory=list)
    complete: bool = True
    missing: bool = False
    problems: list[str] = field(default_factory=list)


def list_source(source: SourceInfo) -> Listing:
    """Supported image files of one source, as absolute paths in disk spelling."""
    if source.kind == "file":
        if not os.path.lexists(source.path):
            return Listing(complete=False, missing=True, problems=["missing"])
        if not os.path.isfile(source.path):
            return Listing(complete=False, problems=["not a file any more"])
        return Listing(found=[source.path] if is_supported(source.path) else [])
    if not os.path.isdir(source.path):
        return Listing(complete=False, missing=True, problems=["missing"])
    problems: list[str] = []
    found = _walk(source.path, source.recursive, problems)
    return Listing(found=sorted(found), complete=not problems, problems=problems)


def _walk(root: str, recursive: bool, problems: list[str]) -> list[str]:
    """Walk with os.scandir so that every listing error is seen. Symlinked folders are not
    entered, and a folder reached twice (a junction loop) is listed once."""
    found: list[str] = []
    stack = [root]
    seen: set[str] = set()
    while stack:
        folder = stack.pop()
        try:
            real = os.path.normcase(os.path.realpath(folder))
        except OSError as exc:
            problems.append(f"{folder}: {exc}")
            continue
        if real in seen:
            continue
        seen.add(real)
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if recursive:
                                stack.append(entry.path)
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
    fresh_file_ids: set[int] = field(default_factory=set)  # files found by a complete listing


def _stat(path: str) -> tuple[int | None, int | None]:
    try:
        st = os.stat(path)
    except OSError:
        return None, None
    return st.st_size, st.st_mtime_ns


def scan_library(conn: sqlite3.Connection, library_id: int) -> ScanResult:
    """Update library membership from the folders.

    A source listed completely gets its source_files replaced by what was found. A source that
    is missing or hit any listing error keeps its source_files as they were and is reported.
    Files found are stat-ed and their `files` rows added or updated. Nothing is deleted from
    files, analyses, people or the thumbnails folder.
    """
    result = ScanResult()
    for source in library_sources(conn, library_id):
        listing = list_source(source)
        if not listing.complete:
            if listing.missing:
                result.missing.append(source.path)
            else:
                result.incomplete.append((source.path, listing.problems[0]))
            continue
        ids: list[int] = []
        with transaction(conn):
            for path in listing.found:
                size, mtime_ns = _stat(path)
                conn.execute(
                    "INSERT INTO files(key, path, size, mtime_ns) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET path = excluded.path, "
                    "size = excluded.size, mtime_ns = excluded.mtime_ns",
                    (file_key(path), path, size, mtime_ns),
                )
                row = conn.execute("SELECT id FROM files WHERE key = ?", (file_key(path),)).fetchone()
                ids.append(int(row["id"]))
            conn.execute("DELETE FROM source_files WHERE source_id = ?", (source.id,))
            conn.executemany(
                "INSERT OR IGNORE INTO source_files(source_id, file_id) VALUES (?, ?)",
                [(source.id, i) for i in ids],
            )
        result.fresh_file_ids.update(ids)
    return result
