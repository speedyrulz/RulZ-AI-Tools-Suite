"""Listing the sources of a library. Reads folders and file metadata only; writes only to the
database, and only library membership and file stats (never analyses, people or thumbnails)."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field

from .files import map_files
from .store import SourceInfo, file_key, is_supported, library_sources, storable_mtime, storable_text, transaction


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


_REPARSE_POINT = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT (junctions, mount points)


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


def _walk(root: str, recursive: bool, problems: list[str]) -> list[str]:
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
        if key in seen:
            continue
        seen.add(key)
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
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
    fresh_file_ids: set[int] = field(default_factory=set)  # files found by a complete listing
    unusable_names: list[str] = field(default_factory=list)  # files whose name cannot be saved


def _stat(path: str) -> tuple[int | None, int | None]:
    try:
        st = os.stat(path)
    except OSError:
        return None, None
    return st.st_size, storable_mtime(st.st_mtime_ns)


def scan_library(conn: sqlite3.Connection, library_id: int) -> ScanResult:
    """Update library membership from the folders.

    A source listed completely gets its source_files replaced by what was found. A source that
    is missing or hit any listing error keeps its source_files as they were and is reported.
    Files found are stat-ed and their `files` rows added or updated. A known file that was listed
    but cannot be stat-ed keeps its row and is not fresh, so its saved analysis stays; when the
    source itself is gone by then (a drive that dropped), the source counts as missing. A file
    whose name cannot be saved is skipped and reported. Nothing is deleted from files, analyses,
    people or the thumbnails folder.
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
        usable = []
        for path in listing.found:
            (usable if storable_text(path) else result.unusable_names).append(path)
        found = [(path, *stat) for path, stat in zip(usable, map_files(_stat, usable), strict=True)]
        if any(size is None for _path, size, _mtime in found) and not os.path.lexists(source.path):
            result.missing.append(source.path)
            continue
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
                if size is None and row["size"] is not None:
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
            conn.executemany(
                "DELETE FROM source_files WHERE source_id = ? AND file_id = ?",
                [(source.id, i) for i in sorted(before - ids)],
            )
            conn.executemany(
                "INSERT INTO source_files(source_id, file_id) VALUES (?, ?)",
                [(source.id, i) for i in sorted(ids - before)],
            )
        result.fresh_file_ids.update(ids - kept)
    return result
