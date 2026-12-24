"""The only code that deletes saved data: remove_source, remove_library, prune and clear_analyses."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .datadir import DB_NAME
from .lock import DataLock
from .store import SourceError, connect, count_members, file_key, get_library_id, transaction
from .thumbs import OWN_NAME, thumb_name, thumbs_dir


@dataclass
class PruneResult:
    files: int = 0  # files rows no source references any more
    analyses: int = 0
    people: int = 0
    thumbnails: int = 0  # thumbnail files (or leftover temporary files) deleted
    thumbnails_failed: int = 0  # ones that could not be deleted (e.g. open in another program)


@dataclass
class RemoveResult:
    name: str
    sources: int
    pruned: PruneResult


@dataclass
class RemoveSourceResult:
    library: str
    path: str  # the source as stored
    kind: str  # "folder" or "file"
    members_left: int  # files the library has after the removal


@dataclass
class ClearResult:
    analyses: int = 0
    people: int = 0
    thumbnails: int = 0
    compacted: bool = False  # the database file was shrunk, so the deleted poses are gone from it
    thumbnails_failed: int = 0  # thumbnail files that could not be deleted (the analyses are gone anyway)


def clear_analyses(data_dir: str | Path) -> ClearResult:
    """Delete every saved analysis (with the people of every engine) and every thumbnail
    (only files with a name the app makes).

    Libraries, sources, `files` and `source_files` rows and `engines` stay, so Analyse can build the
    results again; no image file is touched. Takes the data folder lock for the whole run (a held
    lock raises LockHeldError and nothing is deleted). With no database yet, returns zero counts and
    creates nothing. Afterwards the database file is truncated and vacuumed so the deleted poses do
    not stay readable in it; if another connection prevents that, the deletion still stands and
    `compacted` is False.
    """
    data = Path(data_dir)
    if not (data / DB_NAME).is_file():
        return ClearResult()
    result = ClearResult()
    with DataLock(data):
        conn = connect(data)
        try:
            with transaction(conn):
                result.analyses = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
                result.people = conn.execute("SELECT COUNT(*) FROM people").fetchone()[0]
                conn.execute("DELETE FROM analyses")  # people go by the foreign-key cascade
            # From here on nothing raises: the analyses are gone, so the caller must be told so.
            folder = thumbs_dir(data)
            if (
                folder.is_dir()
                and not os.path.islink(folder)
                and not os.path.isjunction(folder)
            ):
                try:
                    with os.scandir(folder) as entries:
                        doomed = [
                            e.path for e in entries
                            if OWN_NAME.fullmatch(e.name) and e.is_file(follow_symlinks=False)
                        ]
                except OSError:
                    doomed = []
                    result.thumbnails_failed += 1
                for path in doomed:
                    try:
                        os.unlink(path)
                        result.thumbnails += 1
                    except FileNotFoundError:
                        pass  # already gone
                    except OSError:
                        result.thumbnails_failed += 1  # e.g. open in another program on Windows
            try:
                # A reader that is still open makes a checkpoint report busy (a row, not an error):
                # the old pages may then stay in the -wal file, so that does not count as compacted.
                conn.execute("PRAGMA busy_timeout = 2000")  # do not make the user wait 30 s for this
                first = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                conn.execute("VACUUM")
                last = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                result.compacted = first[0] == 0 and last[0] == 0
            except sqlite3.Error:
                result.compacted = False
        finally:
            conn.close()
    return result


def _prune(conn: sqlite3.Connection, data_dir: Path) -> PruneResult:
    result = PruneResult()
    unreferenced = "SELECT id FROM files WHERE id NOT IN (SELECT file_id FROM source_files)"
    with transaction(conn):
        result.files = conn.execute(f"SELECT COUNT(*) FROM ({unreferenced})").fetchone()[0]
        result.analyses = conn.execute(
            f"SELECT COUNT(*) FROM analyses WHERE file_id IN ({unreferenced})"
        ).fetchone()[0]
        result.people = conn.execute(
            f"SELECT COUNT(*) FROM people WHERE file_id IN ({unreferenced})"
        ).fetchone()[0]
        conn.execute(f"DELETE FROM files WHERE id IN ({unreferenced})")  # analyses, people cascade
        keep = {
            thumb_name(r["key"], r["size"], r["mtime_ns"])
            for r in conn.execute(
                "SELECT f.key AS key, a.size AS size, a.mtime_ns AS mtime_ns FROM analyses a "
                "JOIN files f ON f.id = a.file_id"
            )
        }
    folder = thumbs_dir(data_dir)
    if os.path.islink(folder) or os.path.isjunction(folder):
        return result  # not the app's own folder: nothing behind a link is deleted
    try:
        with os.scandir(folder) as entries:
            doomed = [
                e.path for e in entries
                if OWN_NAME.fullmatch(e.name) and e.name not in keep
                and e.is_file(follow_symlinks=False)
            ]
    except (FileNotFoundError, NotADirectoryError):
        doomed = []  # no thumbnails folder: nothing to delete
    except OSError:
        # The database delete above is committed: report the folder, do not raise.
        doomed = []
        result.thumbnails_failed += 1
    if doomed:
        for path in doomed:
            try:
                os.unlink(path)
                result.thumbnails += 1
            except FileNotFoundError:
                pass
            except OSError:
                result.thumbnails_failed += 1  # e.g. open in another program on Windows
    return result


def prune(data_dir: str | Path) -> PruneResult:
    """Delete files that no source references any more (with their analyses and people) and
    every thumbnail that does not belong to a current analysis. Takes the data folder lock. With no
    database yet, returns zero counts and creates nothing."""
    if not (Path(data_dir) / DB_NAME).is_file():
        return PruneResult()
    with DataLock(data_dir):
        conn = connect(data_dir)
        try:
            return _prune(conn, Path(data_dir))
        finally:
            conn.close()


def remove_source(
    data_dir: str | Path, library_name: str, source_path: str | Path
) -> RemoveSourceResult:
    """Remove one source (a folder or a file) from a library. Takes the data folder lock.

    The path is matched as `add_sources` matches it (normalised with `file_key`). The source and
    its membership rows go; no image file is touched, and `files` rows and saved analyses stay
    (another source or library may use them; `prune` clears the unused ones). A file that another
    source of the library also reaches stays a member.
    Raises LibraryNotFound for an unknown library and SourceError, listing the library's sources,
    for a path it does not have.
    """
    key = file_key(source_path)
    with DataLock(data_dir):
        conn = connect(data_dir)
        try:
            library_id = get_library_id(conn, library_name)
            with transaction(conn):
                lib = conn.execute(
                    "SELECT name FROM libraries WHERE id = ?", (library_id,)
                ).fetchone()
                row = conn.execute(
                    "SELECT id, path, kind FROM sources WHERE library_id = ? AND key = ?",
                    (library_id, key),
                ).fetchone()
                if row is None:
                    have = [r["path"] for r in conn.execute(
                        "SELECT path FROM sources WHERE library_id = ? ORDER BY id", (library_id,)
                    )]
                    listing = "; ".join(have) if have else "none"
                    raise SourceError(
                        f"library {lib['name']!r} has no source {str(source_path)!r}; "
                        f"its sources: {listing}"
                    )
                conn.execute("DELETE FROM source_files WHERE source_id = ?", (row["id"],))
                conn.execute("DELETE FROM sources WHERE id = ?", (row["id"],))
                left = count_members(conn, library_id)
            return RemoveSourceResult(lib["name"], row["path"], row["kind"], left)
        finally:
            conn.close()


def remove_library(data_dir: str | Path, name: str) -> RemoveResult:
    """Delete a library and its sources, then prune. Takes the data folder lock. No image file
    is touched."""
    with DataLock(data_dir):
        conn = connect(data_dir)
        try:
            library_id = get_library_id(conn, name)
            real_name = conn.execute(
                "SELECT name FROM libraries WHERE id = ?", (library_id,)
            ).fetchone()["name"]
            with transaction(conn):
                n_sources = conn.execute(
                    "SELECT COUNT(*) FROM sources WHERE library_id = ?", (library_id,)
                ).fetchone()[0]
                conn.execute("DELETE FROM libraries WHERE id = ?", (library_id,))
            return RemoveResult(real_name, n_sources, _prune(conn, Path(data_dir)))
        finally:
            conn.close()
