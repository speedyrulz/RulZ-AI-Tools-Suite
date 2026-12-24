"""The SQLite store: schema, version guard, libraries, sources, analyses and people."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from posematch.contract import FORMAT_VERSION, NUM_JOINTS, Person
from posematch.imageio import SUPPORTED_EXTENSIONS

from .datadir import DB_NAME
from .thumbs import thumb_path

SCHEMA_VERSION = 1

STATUSES = ("ok", "no_person", "unreadable", "engine_error")

_SCHEMA = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)",
    """CREATE TABLE libraries (
        id INTEGER PRIMARY KEY,
        name TEXT UNIQUE NOT NULL COLLATE NOCASE,
        created_utc TEXT NOT NULL)""",
    """CREATE TABLE sources (
        id INTEGER PRIMARY KEY,
        library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
        path TEXT NOT NULL,
        key TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('folder', 'file')),
        recursive INTEGER NOT NULL,
        UNIQUE (library_id, key))""",
    """CREATE TABLE files (
        id INTEGER PRIMARY KEY,
        key TEXT UNIQUE NOT NULL,
        path TEXT NOT NULL,
        size INTEGER,
        mtime_ns INTEGER)""",
    """CREATE TABLE source_files (
        source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
        file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
        PRIMARY KEY (source_id, file_id))""",
    "CREATE INDEX source_files_file ON source_files(file_id)",
    """CREATE TABLE engines (
        engine_id TEXT PRIMARY KEY,
        has_joint_conf INTEGER NOT NULL)""",
    """CREATE TABLE analyses (
        file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
        engine_id TEXT NOT NULL REFERENCES engines(engine_id),
        size INTEGER,
        mtime_ns INTEGER,
        status TEXT NOT NULL CHECK (status IN ('ok', 'no_person', 'unreadable', 'engine_error')),
        error TEXT,
        width INTEGER,
        height INTEGER,
        analyse_s REAL,
        analysed_utc TEXT,
        PRIMARY KEY (file_id, engine_id))""",
    "CREATE INDEX analyses_engine ON analyses(engine_id)",
    """CREATE TABLE people (
        file_id INTEGER NOT NULL,
        engine_id TEXT NOT NULL,
        idx INTEGER NOT NULL,
        joints3d BLOB NOT NULL,
        conf BLOB NOT NULL,
        joints2d BLOB NOT NULL,
        x0 REAL NOT NULL,
        y0 REAL NOT NULL,
        x1 REAL NOT NULL,
        y1 REAL NOT NULL,
        det_score REAL NOT NULL,
        PRIMARY KEY (file_id, engine_id, idx),
        FOREIGN KEY (file_id, engine_id) REFERENCES analyses(file_id, engine_id)
            ON DELETE CASCADE)""",
    "CREATE INDEX people_engine ON people(engine_id)",
)


class LibraryError(Exception):
    """A problem the user must fix (bad library name, a database of another version, ...)."""


class LibraryVersionError(LibraryError):
    """The database was written with another schema or format version. Nothing was changed."""


class NoLibraryData(LibraryError):
    """The data folder has no database yet."""


class LibraryNotFound(LibraryError):
    """No library with that name."""


class SourceError(LibraryError):
    """A path given as a source cannot be used."""


def _damaged(db: Path, exc: sqlite3.DatabaseError) -> LibraryError:
    return LibraryError(
        f"{db} cannot be read as a library database ({exc}). It may be damaged. Close the app, rename "
        f"{db.name} together with {db.name}-wal and {db.name}-shm if they are there, then add the "
        f"libraries again"
    )


def readonly_uri(db: Path) -> str:
    """The SQLite URI that opens `db` for reading only. as_uri() percent-encodes spaces and the
    like; a network path gives file://server/..., which SQLite refuses (it takes no host name),
    so it is written as file:////server/... ."""
    uri = db.as_uri()
    if not uri.startswith("file:///"):
        uri = "file:////" + uri[len("file://"):]
    return uri + "?mode=ro"


def storable_mtime(mtime_ns: int) -> int:
    """A file's modified time as SQLite can store it (a signed 64-bit integer). Damaged dates
    (before 1678 or after 2262) are held at the end of that range."""
    return min(max(mtime_ns, -(2**63)), 2**63 - 1)


def storable_text(text: str) -> bool:
    """False for a name with half a UTF-16 pair (Windows allows it): SQLite cannot store it."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def file_key(path: str | Path) -> str:
    """The identity of a file: normalised absolute path, so C:\\A\\b.jpg and c:\\a\\B.JPG match."""
    return os.path.normcase(os.path.abspath(path))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(data_dir: str | Path) -> sqlite3.Connection:
    """Open (and on first use create) the database in `data_dir`.

    Autocommit mode: use `transaction(conn)` to group writes. Foreign keys on, WAL mode.
    A database of another schema_version or format_version raises LibraryVersionError, and its
    content is not changed (SQLite may still fold a WAL file left by a crash into it, which keeps
    the content the same). A damaged file raises LibraryError; it is never renamed or deleted here.
    """
    folder = Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    db = folder / DB_NAME
    conn = sqlite3.connect(db, timeout=30.0, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        _init_or_check(conn, db)
        # Only after the version check passed: a refused database must not be changed at all.
        conn.execute("PRAGMA journal_mode = WAL")
    except BaseException as exc:
        conn.close()
        # An OperationalError (locked, disk full, cannot open) is not damage: it stays as it is.
        if isinstance(exc, sqlite3.DatabaseError) and not isinstance(exc, sqlite3.OperationalError):
            raise _damaged(db, exc) from exc
        raise
    return conn


def connect_readonly(data_dir: str | Path) -> sqlite3.Connection:
    """Open the existing database for reading only. Creates no database and no folder; SQLite
    itself may create the WAL helper files (-wal, -shm) next to an existing database and leave
    them, which changes no data.

    No `BEGIN IMMEDIATE`, no `PRAGMA journal_mode`: only SELECTs are run, so this works while
    another connection is writing (WAL), and on a database whose -wal and -shm files are gone.
    A missing database raises NoLibraryData (a LibraryError); another schema_version or format_version raises
    LibraryVersionError, as `connect` does.
    """
    db = Path(data_dir) / DB_NAME
    if not db.is_file():
        raise NoLibraryData(
            f"no library data in {Path(data_dir)} yet; run library add and index first"
        )
    conn = sqlite3.connect(readonly_uri(db.absolute()), uri=True, timeout=30.0, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        try:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name NOT LIKE 'sqlite_%'"
                )
            }
            if "meta" not in tables:
                raise LibraryError(f"{db} is not a library database (it has no meta table)")
            meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta")}
        except sqlite3.DatabaseError as exc:
            if not isinstance(exc, sqlite3.OperationalError):
                raise _damaged(db, exc) from exc
            if "locked" in str(exc):
                raise
            raise LibraryError(f"{db} cannot be read as a library database ({exc})") from exc
        _check_version(meta, db)
    except BaseException:
        conn.close()
        raise
    return conn


def _init_or_check(conn: sqlite3.Connection, db: Path) -> None:
    conn.execute("BEGIN IMMEDIATE")
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        if not tables:
            for statement in _SCHEMA:
                conn.execute(statement)
            conn.executemany(
                "INSERT INTO meta(key, value) VALUES (?, ?)",
                [("schema_version", str(SCHEMA_VERSION)), ("format_version", str(FORMAT_VERSION))],
            )
        elif "meta" not in tables:
            raise LibraryError(f"{db} is not a library database (it has no meta table)")
        meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta")}
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    _check_version(meta, db)


def _check_version(meta: dict[str, str], db: Path) -> None:
    """Refuse a database of another schema or format version."""
    found_schema, found_format = meta.get("schema_version"), meta.get("format_version")
    if found_schema != str(SCHEMA_VERSION) or found_format != str(FORMAT_VERSION):
        raise LibraryVersionError(
            f"{db} was written with schema_version={found_schema} and format_version="
            f"{found_format}, but this program uses schema_version={SCHEMA_VERSION} and "
            f"format_version={FORMAT_VERSION}. Nothing was changed or migrated."
        )


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """One write transaction: commit on success, roll back on any exception (also Ctrl+C)."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:  # on a full disk SQLite has already rolled back by itself
            conn.execute("ROLLBACK")
        raise


# --------------------------------------------------------------------------------------------
# Libraries and sources
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceInfo:
    id: int
    path: str
    kind: str
    recursive: bool


@dataclass
class AddResult:
    created: bool
    added: list[SourceInfo] = field(default_factory=list)
    existing: list[SourceInfo] = field(default_factory=list)


@dataclass
class LibraryInfo:
    id: int
    name: str
    created_utc: str
    sources: list[SourceInfo]
    members: int  # files in source_files as of the last scan (no folder walk, no stat)
    valid_by_engine: dict[str, int]  # engine_id -> members with a valid analysis


def is_supported(path: str | Path) -> bool:
    return os.path.splitext(str(path))[1].lower() in SUPPORTED_EXTENSIONS


def classify_source(path: str | Path) -> tuple[str, str]:
    """(kind, absolute path) of a path given as a source. Raises SourceError."""
    absolute = os.path.abspath(path)
    if not storable_text(absolute):
        raise SourceError(f"{absolute!r}: the name has a character that cannot be saved; rename it")
    if os.path.isdir(absolute):
        return "folder", absolute
    if os.path.isfile(absolute):
        if not is_supported(absolute):
            raise SourceError(
                f"{path}: not a supported image type ({', '.join(SUPPORTED_EXTENSIONS)})"
            )
        return "file", absolute
    raise SourceError(f"{path}: no such file or folder")


def _source_from_row(r: sqlite3.Row) -> SourceInfo:
    return SourceInfo(r["id"], r["path"], r["kind"], bool(r["recursive"]))


def get_library_id(conn: sqlite3.Connection, name: str) -> int:
    name = name.strip()  # as add_sources stores it
    row = conn.execute("SELECT id FROM libraries WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise LibraryNotFound(f"no library named {name!r}")
    return int(row["id"])


def add_sources(
    data_dir: str | Path, name: str, paths: Sequence[str | Path], recursive: bool = True
) -> AddResult:
    """Create the library if needed and add `paths` as sources. Does not scan or analyse.

    Every path is checked first: if any one is unusable, nothing is added (SourceError). A path
    the library already has (same normalised path) is left as it is and listed in `existing`.
    """
    name = name.strip()
    if not name:
        raise LibraryError("the library name is empty")
    if not paths:
        raise SourceError("no path given")
    checked = []
    for p in paths:
        kind, absolute = classify_source(p)
        checked.append((kind, absolute, file_key(absolute)))
    conn = connect(data_dir)
    try:
        with transaction(conn):
            row = conn.execute("SELECT id FROM libraries WHERE name = ?", (name,)).fetchone()
            created = row is None
            if row is None:
                cur = conn.execute(
                    "INSERT INTO libraries(name, created_utc) VALUES (?, ?)", (name, utc_now())
                )
                library_id = int(cur.lastrowid)  # type: ignore[arg-type]
            else:
                library_id = int(row["id"])
            result = AddResult(created=created)
            for kind, absolute, key in checked:
                old = conn.execute(
                    "SELECT * FROM sources WHERE library_id = ? AND key = ?", (library_id, key)
                ).fetchone()
                if old is not None:
                    info = _source_from_row(old)
                    if info not in result.existing and info not in result.added:
                        result.existing.append(info)
                    continue
                rec = 1 if (kind == "folder" and recursive) else 0
                cur = conn.execute(
                    "INSERT INTO sources(library_id, path, key, kind, recursive) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (library_id, absolute, key, kind, rec),
                )
                result.added.append(SourceInfo(int(cur.lastrowid), absolute, kind, bool(rec)))  # type: ignore[arg-type]
        return result
    finally:
        conn.close()


def library_sources(conn: sqlite3.Connection, library_id: int) -> list[SourceInfo]:
    rows = conn.execute("SELECT * FROM sources WHERE library_id = ? ORDER BY id", (library_id,))
    return [_source_from_row(r) for r in rows]


MEMBERS_SQL = (
    "SELECT DISTINCT f.id, f.key, f.path, f.size, f.mtime_ns FROM files f "
    "JOIN source_files sf ON sf.file_id = f.id JOIN sources s ON s.id = sf.source_id "
    "WHERE s.library_id = ? ORDER BY f.key"
)


def library_members(conn: sqlite3.Connection, library_id: int) -> list[sqlite3.Row]:
    """The library's files (union over its sources, each once), sorted by key."""
    return conn.execute(MEMBERS_SQL, (library_id,)).fetchall()


def count_members(conn: sqlite3.Connection, library_id: int) -> int:
    """How many files `library_members` would give, without reading them."""
    return int(conn.execute(
        "SELECT COUNT(DISTINCT sf.file_id) FROM source_files sf "
        "JOIN sources s ON s.id = sf.source_id WHERE s.library_id = ?", (library_id,),
    ).fetchone()[0])


def list_libraries(data_dir: str | Path) -> list[LibraryInfo]:
    """Every library with its sources and, from the stored data only, the member count and the
    number of members with a valid analysis per engine_id."""
    conn = connect(data_dir)
    try:
        out = []
        for lib in conn.execute("SELECT * FROM libraries ORDER BY name").fetchall():
            lid = int(lib["id"])
            members = count_members(conn, lid)
            valid = {
                r["engine_id"]: int(r["n"])
                for r in conn.execute(
                    "SELECT a.engine_id AS engine_id, COUNT(*) AS n FROM analyses a WHERE "
                    "a.status != 'engine_error' AND a.file_id IN ("
                    "  SELECT sf.file_id FROM source_files sf JOIN sources s ON s.id = sf.source_id "
                    "  WHERE s.library_id = ?) "
                    "AND EXISTS (SELECT 1 FROM files f WHERE f.id = a.file_id "
                    "  AND f.size IS a.size AND f.mtime_ns IS a.mtime_ns) "
                    "GROUP BY a.engine_id ORDER BY a.engine_id",
                    (lid,),
                )
            }
            out.append(
                LibraryInfo(lid, lib["name"], lib["created_utc"], library_sources(conn, lid),
                            members, valid)
            )
        return out
    finally:
        conn.close()


# --------------------------------------------------------------------------------------------
# Analyses and people
# --------------------------------------------------------------------------------------------


def _blob(array: np.ndarray, shape: tuple[int, ...]) -> bytes:
    arr = np.asarray(array)
    if arr.shape != shape:
        raise ValueError(f"expected shape {shape}, got {arr.shape}")
    return arr.astype("<f4").tobytes()


def save_analysis(
    conn: sqlite3.Connection,
    file_id: int,
    engine_id: str,
    has_joint_conf: bool,
    *,
    size: int | None,
    mtime_ns: int | None,
    status: str,
    error: str | None,
    width: int | None,
    height: int | None,
    analyse_s: float | None,
    people: Sequence[Person],
) -> None:
    """Save one image's analysis in ONE transaction: the engines row if new, the analyses row
    (replacing an old one for the same file and engine) and its people rows (idx 0 first)."""
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    with transaction(conn):
        conn.execute(
            "INSERT INTO engines(engine_id, has_joint_conf) VALUES (?, ?) "
            "ON CONFLICT(engine_id) DO UPDATE SET has_joint_conf = excluded.has_joint_conf",
            (engine_id, int(bool(has_joint_conf))),
        )
        conn.execute(
            "DELETE FROM analyses WHERE file_id = ? AND engine_id = ?", (file_id, engine_id)
        )  # people go with it (cascade)
        conn.execute(
            "INSERT INTO analyses(file_id, engine_id, size, mtime_ns, status, error, width, "
            "height, analyse_s, analysed_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (file_id, engine_id, size, mtime_ns, status, error, width, height, analyse_s,
             utc_now()),
        )
        conn.executemany(
            "INSERT INTO people(file_id, engine_id, idx, joints3d, conf, joints2d, x0, y0, x1, "
            "y1, det_score) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    file_id, engine_id, i,
                    _blob(p.joints3d, (NUM_JOINTS, 3)), _blob(p.conf, (NUM_JOINTS,)),
                    _blob(p.joints2d, (NUM_JOINTS, 2)),
                    float(p.bbox[0]), float(p.bbox[1]), float(p.bbox[2]), float(p.bbox[3]),
                    float(p.det_score),
                )
                for i, p in enumerate(people)
            ],
        )
        if size is not None and mtime_ns is not None:
            conn.execute(
                "UPDATE files SET size = ?, mtime_ns = ? WHERE id = ?", (size, mtime_ns, file_id)
            )


def person_from_row(r: sqlite3.Row) -> Person:
    return Person(
        joints3d=np.frombuffer(r["joints3d"], dtype="<f4").reshape(NUM_JOINTS, 3).astype(np.float32),
        conf=np.frombuffer(r["conf"], dtype="<f4").reshape(NUM_JOINTS).astype(np.float32),
        joints2d=np.frombuffer(r["joints2d"], dtype="<f4").reshape(NUM_JOINTS, 2).astype(np.float32),
        bbox=(float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"])),
        det_score=float(r["det_score"]),
    )


def load_people(conn: sqlite3.Connection, file_id: int, engine_id: str) -> list[Person]:
    """The saved people of one file for one engine, most prominent first (idx order)."""
    rows = conn.execute(
        "SELECT * FROM people WHERE file_id = ? AND engine_id = ? ORDER BY idx",
        (file_id, engine_id),
    )
    return [person_from_row(r) for r in rows]


def thumbnail_for_file(data_dir: str | Path, conn: sqlite3.Connection, file_id: int) -> Path | None:
    """The thumbnail of a file made at its last analysis (any engine), or None."""
    rows = conn.execute(
        "SELECT f.key AS key, a.size AS size, a.mtime_ns AS mtime_ns FROM analyses a "
        "JOIN files f ON f.id = a.file_id WHERE a.file_id = ? ORDER BY a.analysed_utc DESC",
        (file_id,),
    ).fetchall()
    for r in rows:
        p = thumb_path(data_dir, r["key"], r["size"], r["mtime_ns"])
        if p is not None:
            return p
    return None
