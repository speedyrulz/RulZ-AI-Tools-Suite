"""SQLite result cache keyed on (image_hash, rubric_hash, model_id), plus the rubric-expansion cache."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


log = logging.getLogger("image_detection.cache")

LOCKED_REST_S = 60.0  # after "database is locked" (a wait of 5 s) the cache is left alone this long


def rubric_hash(rubric: str) -> str:
    return hashlib.sha256(rubric.encode("utf-8")).hexdigest()


def _is_corruption(e: sqlite3.DatabaseError) -> bool:
    msg = str(e).lower()
    return "not a database" in msg or "malformed" in msg


@dataclass(frozen=True)
class TagResult:
    match: bool  # raw model answer, before thresholding
    confidence: float
    evidence: str


class ResultCache:
    def __init__(self, path: Path | str, max_rows: int = 0):
        """`max_rows`: rows kept per table; when a table has more, the oldest are deleted as the cache
        opens. 0 = no limit."""
        path = Path(path)
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._rest_until = {"read": 0.0, "write": 0.0}
        self._path = path
        self._checked = False  # _repair looks at a damaged file once per start
        self._warned: set[tuple[str, str]] = set()  # each problem is logged once, not for every picture
        try:
            self._db = self._open(path)
        except sqlite3.DatabaseError as e:
            if str(path) == ":memory:" or not _is_corruption(e):  # "database is locked" etc.: not damage
                raise
            self._set_aside(path, e)
            self._db = self._open(path)
        self._db.commit()
        if max_rows > 0:
            self._prune(max_rows)

    @staticmethod
    def _set_aside(path: Path, err: Exception) -> None:
        """A damaged cache is only a cache: keep the file under another name and start a fresh one."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        moved = path.with_name(f"{path.name}.corrupt-{stamp}")
        n = 1
        while moved.exists():
            n += 1
            moved = path.with_name(f"{path.name}.corrupt-{stamp}-{n}")
        path.replace(moved)
        for suffix in ("-wal", "-shm"):  # a stale WAL could replay into the fresh file
            side = path.with_name(path.name + suffix)
            try:
                side.unlink()
            except FileNotFoundError:
                pass
            except OSError as e:
                log.warning("cache: could not remove %s: %s", side, e)
        log.warning("cache: %s is damaged (%s); moved to %s and starting a new cache", path, err, moved)

    @staticmethod
    def _open(path: Path) -> sqlite3.Connection:
        db = sqlite3.connect(str(path), check_same_thread=False)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            ResultCache._create_tables(db)
        except BaseException:
            db.close()  # Windows refuses to rename an open file
            raise
        return db

    @staticmethod
    def _create_tables(db: sqlite3.Connection) -> None:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS results (
                image_hash  TEXT NOT NULL,
                rubric_hash TEXT NOT NULL,
                model_id    TEXT NOT NULL,
                match       INTEGER NOT NULL,
                confidence  REAL NOT NULL,
                evidence    TEXT NOT NULL,
                created_at  REAL NOT NULL,
                PRIMARY KEY (image_hash, rubric_hash, model_id)
            );
            CREATE TABLE IF NOT EXISTS expansions (
                tag_text   TEXT NOT NULL,
                model_id   TEXT NOT NULL,
                tag_id     TEXT NOT NULL,
                rubric     TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (tag_text, model_id)
            );
            -- original bytes -> the hash of what prepare_image made of them, so a cached image
            -- doesn't have to be decoded and resized again just to find its results
            CREATE TABLE IF NOT EXISTS prepared (
                raw_hash      TEXT NOT NULL,
                prep_key      TEXT NOT NULL,
                prepared_hash TEXT NOT NULL,
                created_at    REAL NOT NULL,
                PRIMARY KEY (raw_hash, prep_key)
            );
            CREATE INDEX IF NOT EXISTS results_created ON results (created_at);
            CREATE INDEX IF NOT EXISTS prepared_created ON prepared (created_at);
            """
        )

    def _prune(self, max_rows: int) -> None:
        """Drop the oldest rows of each table beyond `max_rows`. Never raises: a cache that cannot be
        trimmed still works. No VACUUM (slow); freed pages are reused by new rows."""
        for table in ("results", "prepared", "expansions"):
            try:
                with self._lock:
                    (count,) = self._db.execute(f"SELECT count(*) FROM {table}").fetchone()
                    if count > max_rows:
                        self._db.execute(
                            f"DELETE FROM {table} WHERE rowid IN "
                            f"(SELECT rowid FROM {table} ORDER BY created_at ASC LIMIT ?)",
                            (count - max_rows,),
                        )
                        self._db.commit()
                        log.info("cache: pruned %d old rows from %s", count - max_rows, table)
            except Exception as e:  # noqa: BLE001
                log.warning("cache: could not prune %s: %s: %s", table, type(e).__name__, e)
                if isinstance(e, sqlite3.DatabaseError) and _is_corruption(e):
                    with self._lock:
                        self._repair(e)

    def _try(self, kind: str, work: Callable[[], Any]) -> Any:
        """work()'s result, or None when the cache cannot be read or written (a full disk, a lock, damage): a cache
        that fails is a miss and never costs the model's answer."""
        with self._lock:
            if time.monotonic() < self._rest_until[kind]:
                return None
            try:
                return work()
            except sqlite3.Error as e:
                try:
                    self._db.rollback()  # a failed commit leaves the transaction open
                except sqlite3.Error:
                    pass
                if "locked" in str(e).lower():
                    self._rest_until[kind] = time.monotonic() + LOCKED_REST_S
                if (kind, str(e)) not in self._warned:
                    self._warned.add((kind, str(e)))
                    log.warning("cache: %s of %s failed, going on without it: %s: %s", kind, self._path,
                                type(e).__name__, e)
                if isinstance(e, sqlite3.DatabaseError) and _is_corruption(e):
                    self._repair(e)
                return None

    def _repair(self, err: sqlite3.DatabaseError) -> None:
        """Damage inside the file, which opening it does not notice, would otherwise stay for good. Once per start,
        with the lock held, never raises. The file is opened and checked again first: another process (the job command)
        may have put a new one in its place already, which must not be moved aside too."""
        if self._checked or str(self._path) == ":memory:":
            return
        self._checked = True
        try:
            self._db.close()  # Windows refuses to rename an open file
            try:
                self._db = self._open(self._path)
                if self._db.execute("PRAGMA quick_check(1)").fetchone() == ("ok",):
                    return
            except sqlite3.DatabaseError as e:
                if not _is_corruption(e):  # locked, a full disk: nothing is known about damage
                    raise
            self._db.close()
            try:
                self._set_aside(self._path, err)
            finally:  # not moved (another program has it open): the old one still holds what can be read
                self._db = self._open(self._path)
        except (OSError, sqlite3.Error) as e:
            log.warning("cache: %s is damaged and could not be replaced (%s); delete it while the app is closed",
                        self._path, e)

    def _write(self, sql: str, rows: list[tuple]) -> None:
        def work() -> None:
            self._db.executemany(sql, rows)
            self._db.commit()

        self._try("write", work)

    def get_many(self, image_hash: str, rubric_hashes: Iterable[str], model_id: str) -> dict[str, TagResult]:
        hashes = list(dict.fromkeys(rubric_hashes))
        if not hashes:
            return {}
        placeholders = ",".join("?" * len(hashes))
        rows = self._try("read", lambda: self._db.execute(
            f"SELECT rubric_hash, match, confidence, evidence FROM results "
            f"WHERE image_hash=? AND model_id=? AND rubric_hash IN ({placeholders})",
            [image_hash, model_id, *hashes],
        ).fetchall())
        return {r[0]: TagResult(bool(r[1]), float(r[2]), r[3]) for r in rows or ()}

    def put_many(self, image_hash: str, model_id: str, items: dict[str, TagResult]) -> None:
        if not items:
            return
        now = time.time()
        self._write(
            "INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?)",
            [(image_hash, rh, model_id, int(r.match), r.confidence, r.evidence, now) for rh, r in items.items()],
        )

    def get_prepared(self, raw_hash: str, prep_key: str) -> str | None:
        row = self._try("read", lambda: self._db.execute(
            "SELECT prepared_hash FROM prepared WHERE raw_hash=? AND prep_key=?", (raw_hash, prep_key)
        ).fetchone())
        return row[0] if row else None

    def put_prepared(self, raw_hash: str, prep_key: str, prepared_hash: str) -> None:
        self._write("INSERT OR REPLACE INTO prepared VALUES (?,?,?,?)", [(raw_hash, prep_key, prepared_hash, time.time())])

    def get_expansion(self, tag_text: str, model_id: str) -> tuple[str, str] | None:
        row = self._try("read", lambda: self._db.execute(
            "SELECT tag_id, rubric FROM expansions WHERE tag_text=? AND model_id=?", (tag_text, model_id)
        ).fetchone())
        return (row[0], row[1]) if row else None

    def put_expansion(self, tag_text: str, model_id: str, tag_id: str, rubric: str) -> None:
        self._write(
            "INSERT OR REPLACE INTO expansions VALUES (?,?,?,?,?)", [(tag_text, model_id, tag_id, rubric, time.time())]
        )

    def close(self) -> None:
        with self._lock:
            self._db.close()
