"""SQLite storage for folders, photos, faces and people.

Every thread opens its own ``Database``; the file is in WAL mode so the UI can
read while the background scanner writes.
"""
from __future__ import annotations

import calendar
import os
import re
import sqlite3
import time
from array import array
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from . import attributes, config, dates
from .undo import UndoMixin, _chunks

if TYPE_CHECKING:
    from .faces import DetectedFace, FaceAttrs

SCHEMA = """
CREATE TABLE IF NOT EXISTS folders(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    added_at REAL
);
-- AUTOINCREMENT on photos, people, faces and albums (1.10.0): a deleted row's id is never handed to a new row,
-- so an undo can't mistake a new row for the one it logged. Older libraries are rebuilt once (upgrade_ids).
CREATE TABLE IF NOT EXISTS photos(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT UNIQUE NOT NULL,
    size INTEGER,
    mtime REAL,
    fp TEXT,
    width INTEGER,
    height INTEGER,
    taken_at REAL,
    faces_done INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    favorite INTEGER NOT NULL DEFAULT 0,     -- 1: the user marked it as a favourite
    phash INTEGER, dhash INTEGER,            -- what the picture looks like (imaging.look_hashes); NULL: too plain
    lat REAL, lon REAL,                      -- where it was taken, from its EXIF
    meta_done INTEGER NOT NULL DEFAULT 0,    -- 0: the four above weren't read from this file yet
    kind INTEGER NOT NULL DEFAULT 0,         -- 1: a video (video.py). Its meta_done: picture, date and length are read
    duration_ms INTEGER,                     -- how long a video is; NULL: a picture, or not known
    -- The date the user gave, local, as text whose length says how much is known (dates.py): '1987', '1987-06',
    -- '1987-06-14', '1987-06-14T15:30:00'. taken_at is always worked out: from date_user, else date_file, else mtime.
    date_user TEXT,
    -- The date in the file itself, unix seconds; NULL: none in it. date_fp: the fp it was read from ('' for a photo
    -- without one). While that isn't the photo's fp, date_file isn't known: it may be an older file's.
    date_file REAL, date_fp TEXT,
    -- Only with a date_user: what taken_at would be without it, for when it is taken back. The file alone can't always
    -- say so: one without a date in it keeps its first mtime as taken_at when it is copied or touched later.
    date_before REAL
);
CREATE TABLE IF NOT EXISTS people(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    cover_face_id INTEGER,
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at REAL,
    merged INTEGER NOT NULL DEFAULT 0,       -- 1: the user merged someone into it, so a regroup leaves it together
    born TEXT                                -- '1990', '1990-05' or '1990-05-14'; only someone with a name has one
);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x REAL, y REAL, w REAL, h REAL,          -- normalized to the oriented image
    score REAL,
    embedding BLOB,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    assigned_by TEXT,                        -- NULL (never grouped), 'auto' or 'user'
    ignored INTEGER NOT NULL DEFAULT 0,      -- user said "not a face"
    manual INTEGER NOT NULL DEFAULT 0,       -- box drawn by the user
    expression TEXT, expr_conf REAL,         -- see attributes.py
    yaw REAL, pitch REAL, roll REAL,
    attrs_done INTEGER NOT NULL DEFAULT 1,   -- 0: added before attributes existed, needs analysis
    pose TEXT, arms_up INTEGER,              -- see body.py
    body_done INTEGER NOT NULL DEFAULT 1,    -- 0: added before body poses existed, needs analysis
    -- A face in a video is one appearance: the frame the box is on, and from when to when the person is seen.
    -- NULL for a face in a photo.
    frame_ms INTEGER, from_ms INTEGER, to_ms INTEGER
);
CREATE TABLE IF NOT EXISTS rejections(
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    PRIMARY KEY(face_id, person_id)
);
-- Deleting a person deletes its rejections: without this index each delete scanned every rejection.
CREATE INDEX IF NOT EXISTS ix_rejections_person ON rejections(person_id);
-- "These two are not the same person": pairs of faces (a < b), some of each of the two. Of faces, because regrouping
-- makes the unnamed people anew: two people aren't the same when any pair has one end in each.
CREATE TABLE IF NOT EXISTS not_same(
    a INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    b INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    PRIMARY KEY(a, b),
    CHECK(a < b)
);
CREATE INDEX IF NOT EXISTS ix_not_same_b ON not_same(b);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS ix_photos_folder ON photos(folder_id);
CREATE INDEX IF NOT EXISTS ix_photos_taken ON photos(taken_at);
CREATE INDEX IF NOT EXISTS ix_photos_pending ON photos(faces_done);
CREATE INDEX IF NOT EXISTS ix_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS ix_faces_person ON faces(person_id);
-- Covering index: a person's photo list and counts never touch the (large) face rows.
CREATE INDEX IF NOT EXISTS ix_faces_person_ignored_photo ON faces(person_id, ignored, photo_id);
-- AI (vision model) results. Each row keeps the photo's fingerprint from when it was made: once the file
-- changes, the row no longer counts (see ai_* below) and the photo is tagged or checked again.
CREATE TABLE IF NOT EXISTS ai_tags(
    photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    fp TEXT,
    tags TEXT NOT NULL,                      -- ' tag one | tag two ': padded so a LIKE '% word %' matches words
    model TEXT,
    at REAL
);
CREATE TABLE IF NOT EXISTS ai_searches(      -- things the user asked the AI to look for ("red sweater")
    id INTEGER PRIMARY KEY,
    text TEXT UNIQUE NOT NULL,               -- normalized: lowercase, single spaces
    created_at REAL
);
CREATE TABLE IF NOT EXISTS ai_answers(
    search_id INTEGER NOT NULL REFERENCES ai_searches(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    found INTEGER NOT NULL,
    fp TEXT,
    model TEXT,
    at REAL,
    PRIMARY KEY(search_id, photo_id)
);
-- Deleting a photo deletes its answers: without this index each delete scanned every answer.
CREATE INDEX IF NOT EXISTS ix_ai_answers_photo ON ai_answers(photo_id);
-- "People together": the other faces in a photo, read from the index alone (no face rows).
CREATE INDEX IF NOT EXISTS ix_faces_photo_ignored_person ON faces(photo_id, ignored, person_id);
-- Albums. Deleting an album, or a photo, only removes the link: never a photo file.
CREATE TABLE IF NOT EXISTS albums(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    cover_photo_id INTEGER REFERENCES photos(id) ON DELETE SET NULL,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS album_photos(
    album_id INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    added_at REAL,
    PRIMARY KEY(album_id, photo_id)
);
CREATE INDEX IF NOT EXISTS ix_album_photos_photo ON album_photos(photo_id);
-- XMP sidecars (see xmp.py): the SHA-256 of the exact bytes RulZ last wrote at each sidecar path. A sidecar is only
-- ever replaced while it still hashes to this; no foreign key: the photo can go, the file stays.
CREATE TABLE IF NOT EXISTS xmp_written(
    path TEXT PRIMARY KEY COLLATE NOCASE,
    sha256 TEXT NOT NULL,
    written_at REAL
);
-- Photos on their way to the Recycle Bin (see recycle.py): the second name each one has until it is safely there.
-- No foreign keys: the row must outlive the photo's.
CREATE TABLE IF NOT EXISTS recycle_guards(
    id INTEGER PRIMARY KEY,
    guard_path TEXT NOT NULL,
    original_path TEXT NOT NULL,
    photo_id INTEGER,
    keeper_id INTEGER,
    state INTEGER NOT NULL DEFAULT 0,        -- 1: in the bin and the library is updated, only the guard is left
    at REAL
);
-- "Not duplicates": pairs of photos (a < b) that are never shown together again (see duplicates.py).
CREATE TABLE IF NOT EXISTS dup_dismissed(
    a INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    b INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    PRIMARY KEY(a, b),
    CHECK(a < b)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_dup_dismissed_b ON dup_dismissed(b);
-- The short clips iPhones keep beside a Live Photo: not shown as videos, and remembered so that they aren't opened
-- again on each scan (see scanner._live_clips).
CREATE TABLE IF NOT EXISTS live_clips(
    path TEXT PRIMARY KEY,
    size INTEGER,
    mtime REAL
);
-- A video whose faces are being read: how far it got, what was found so far, and the crash guard (see scanner.py).
-- A row whose fp isn't the photo's is about an older file and counts for nothing.
CREATE TABLE IF NOT EXISTS video_state(
    photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    fp TEXT,
    pos_ms INTEGER,                          -- the last frame that was looked at; NULL: none yet
    data TEXT,                               -- JSON, see video.Tracker
    tries INTEGER NOT NULL DEFAULT 0,        -- how often RulZ died in a row without getting any further
    tried_pos INTEGER                        -- where the attempt that runs now began (-1: the start); NULL: none runs
);
-- Undo history (see undo.py): the user's last 50 steps. Values are untyped, so BLOBs and REALs stay exact.
CREATE TABLE IF NOT EXISTS undo_steps(
    id INTEGER PRIMARY KEY AUTOINCREMENT,    -- never reused: a step's set-aside crop files are named by it
    label TEXT,
    at REAL,
    app_version TEXT
);
CREATE TABLE IF NOT EXISTS undo_changes(
    id INTEGER PRIMARY KEY AUTOINCREMENT,    -- the order the changes were made in
    step_id INTEGER NOT NULL,
    tbl TEXT NOT NULL,
    op TEXT NOT NULL,                        -- 'I' insert, 'U' update, 'D' delete
    k1, k2,                                  -- the row's key: id, or the two columns of a link table
    fp,                                      -- a face added or removed: its photo's fingerprint then
    pdone                                    -- ... and its photo's faces_done then (0: being read again)
);
CREATE INDEX IF NOT EXISTS ix_undo_changes_step ON undo_changes(step_id);
CREATE TABLE IF NOT EXISTS undo_values(
    change_id INTEGER NOT NULL,
    col TEXT NOT NULL,
    old, new,                                -- insert: new only; delete: old only (the whole row)
    PRIMARY KEY(change_id, col)
) WITHOUT ROWID;
"""

# Columns added after the first release: (table, column, definition). They are added to a library made by an
# older version when it is opened. Existing faces get attrs_done=0 and body_done=0, so they are analyzed once.
# A new release adds its own columns here, and (if they need an index) their CREATE INDEX to AFTER_MIGRATIONS.
COLUMN_MIGRATIONS = [
    ("people", "merged", "INTEGER NOT NULL DEFAULT 0"),
    ("faces", "expression", "TEXT"), ("faces", "expr_conf", "REAL"), ("faces", "yaw", "REAL"),
    ("faces", "pitch", "REAL"), ("faces", "roll", "REAL"),
    ("faces", "attrs_done", "INTEGER NOT NULL DEFAULT 0"),
    ("faces", "pose", "TEXT"), ("faces", "arms_up", "INTEGER"),
    ("faces", "body_done", "INTEGER NOT NULL DEFAULT 0"),
    ("photos", "favorite", "INTEGER NOT NULL DEFAULT 0"),
    ("photos", "phash", "INTEGER"), ("photos", "dhash", "INTEGER"), ("photos", "lat", "REAL"),
    ("photos", "lon", "REAL"),
    ("photos", "meta_done", "INTEGER NOT NULL DEFAULT 0"),  # 0 for existing photos: read once by backfill_meta
    ("photos", "kind", "INTEGER NOT NULL DEFAULT 0"), ("photos", "duration_ms", "INTEGER"),
    ("faces", "frame_ms", "INTEGER"), ("faces", "from_ms", "INTEGER"), ("faces", "to_ms", "INTEGER"),
    ("photos", "date_user", "TEXT"), ("photos", "date_file", "REAL"), ("photos", "date_fp", "TEXT"),
    ("photos", "date_before", "REAL"),
    ("people", "born", "TEXT"),
    ("undo_changes", "fp", ""),  # 1.10.0 test builds made the undo log without these
    ("undo_changes", "pdone", ""),
]

# Run after the columns above exist (SCHEMA runs before them, so it can't name a migrated column).
AFTER_MIGRATIONS = """
CREATE INDEX IF NOT EXISTS ix_photos_favorite ON photos(favorite) WHERE favorite=1;
-- The dates the user gave, for date searches and the check when a library is opened (_repair_dates).
CREATE INDEX IF NOT EXISTS ix_photos_date_user ON photos(date_user, taken_at) WHERE date_user IS NOT NULL;
-- Both only hold what is about videos: a library without any pays nothing for them.
CREATE INDEX IF NOT EXISTS ix_photos_video ON photos(faces_done) WHERE kind=1;
CREATE INDEX IF NOT EXISTS ix_faces_video ON faces(photo_id, person_id, ignored, from_ms, to_ms)
    WHERE from_ms IS NOT NULL;
"""


@dataclass
class Photo:
    id: int
    path: str
    taken_at: float
    width: int
    height: int
    size: int
    favorite: bool = False
    kind: int = 0                    # 1: a video
    duration_ms: int | None = None   # of a video; None: not known
    date_user: str | None = None     # the date the user gave (dates.py): ``taken_at`` only says where it sorts then
    dated: bool = False              # the user gave a date, or the file has one; False: only the file's date on disk

    @property
    def is_video(self) -> bool:
        return self.kind == 1


@dataclass
class Face:
    id: int
    photo_id: int
    x: float
    y: float
    w: float
    h: float
    score: float
    person_id: int | None
    person_name: str | None
    assigned_by: str | None
    manual: int
    expression: str | None = None
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    pose: str | None = None
    arms_up: bool = False
    # A face in a video: the frame its box is on, and from when to when the person is seen. None in a photo.
    frame_ms: int | None = None
    from_ms: int | None = None
    to_ms: int | None = None

    def tags(self) -> list[str]:
        return attributes.describe(self.expression, self.yaw, self.pitch, self.roll, self.pose, self.arms_up)


@dataclass
class Person:
    id: int
    name: str | None
    cover_face_id: int | None
    hidden: bool
    photo_count: int
    face_count: int
    born: str | None = None   # "1990", "1990-05" or "1990-05-14" (dates.py)

    @property
    def display_name(self) -> str:
        return self.name or "Unnamed"


class NamedPerson(NamedTuple):
    id: int
    name: str


class Shifted(NamedTuple):
    """What ``Database.shift_dates`` did: how many photos got another date, and how many couldn't."""
    done: int
    skipped: int


class BirthdaysDiffer(Exception):
    """The people to merge have different birthdays, so nothing was merged. ``choices``: the birthdays, the one of the
    person who is kept first. ``Database.merge_people`` with ``born=`` one of them, or None, does it."""

    def __init__(self, choices: list[str]):
        super().__init__(choices)
        self.choices = choices


ASK = object()  # merge_people's ``born`` when the caller has no answer


class RebuildRefused(Exception):
    """The id tables could not be rebuilt safely (upgrade_ids); nothing was changed."""


class Gone(Exception):
    """Something an edit refers to was changed or removed since the screen was drawn."""


class PersonGone(Gone):
    """The person an edit refers to was merged, ungrouped or regrouped away since the screen was drawn."""


class AlbumGone(Gone):
    """The album an edit refers to was deleted since the screen was drawn."""


class AlbumNameTaken(Exception):
    """Another album already has this name (names are unique, ignoring upper and lower case)."""


@dataclass
class Album:
    id: int
    name: str
    cover_photo_id: int | None   # the cover shown: the chosen photo, else the newest photo in the album
    cover_path: str | None       # that photo's file, for when its thumbnail doesn't exist yet
    photo_count: int


@dataclass
class Companion:
    """Someone who often appears in photos with another person."""
    person_id: int
    name: str
    cover_face_id: int | None
    shared: int                  # photos with both of them

def on_this_day_days(today: date) -> tuple[int, ...]:
    """The days of today's month that "on this day" looks at: today's, and on Feb 28 of a year without a Feb 29
    also the 29th, so a Feb 29 photo shows up in the years that skip it."""
    if today.month == 2 and today.day == 28 and not calendar.isleap(today.year):
        return 28, 29
    return (today.day,)


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


# library -> what _repair_dates found to be right: how many dates there are, the sum of their taken_at, the time zone
_dates_right: dict[str, tuple] = {}


class Database(UndoMixin):
    def __init__(self, path: Path | str | None = None, timeout: float = 30):
        # The UI passes a short timeout: a click should fail with a message, not freeze the window.
        self.path = str(path or config.db_path())
        self.conn = sqlite3.connect(self.path, timeout=timeout, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self._tx_hooks: list = []  # (on commit, on rollback) of the open transaction, see after_commit()
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.executescript(SCHEMA)
            self._migrate()
        except BaseException:  # e.g. a new table is needed and another program keeps the library locked
            self.conn.close()
            raise

    def _migrate(self) -> None:
        """Add the columns a library made by an older version lacks (COLUMN_MIGRATIONS), then the indexes on them."""
        have: dict[str, set[str]] = {}
        for table, name, definition in COLUMN_MIGRATIONS:
            if table not in have:
                have[table] = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            if name in have[table]:
                continue
            try:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
            except sqlite3.OperationalError as e:
                # The UI and the scanner open the library at the same moment on startup: the other
                # one may have just added it.
                if "duplicate column" not in str(e).lower():
                    raise
        self.conn.executescript(AFTER_MIGRATIONS)
        self._forget_old_sidecar_state()
        self._repair_dates()

    def _forget_old_sidecar_state(self) -> None:
        """1.11.0 test builds kept an ``xmp_state`` table and an on/off setting for automatic sidecars: neither is
        used any more. Removed when present, best effort: a busy library keeps them until a later start."""
        try:
            if self.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='xmp_state'").fetchone():
                self.conn.execute("DROP TABLE IF EXISTS xmp_state")
            if self.conn.execute("SELECT 1 FROM settings WHERE key='xmp_sidecars'").fetchone():
                self.conn.execute("DELETE FROM settings WHERE key='xmp_sidecars'")
        except sqlite3.Error:
            pass

    def _repair_dates(self) -> None:
        """Work out taken_at again for the photos the user gave a date, where it differs: RulZ 2.9.0 or older, which
        doesn't know those dates, writes the file's when it analyzes a photo, and the PC's time zone can have changed.
        It also keeps the birthday of someone whose name it removes. Best effort: a busy library waits for the next
        time. Every query of the window's background thread opens the library, so what was found to be right is only
        checked again when something about it changed."""
        sums = "SELECT COUNT(*), TOTAL(taken_at) FROM photos WHERE date_user IS NOT NULL"
        try:
            now = (*self.one(sums), time.timezone, time.altzone, time.tzname)
            if now[0] and _dates_right.get(self.path) != now:
                wrong = []
                for date_user, taken_at in self.q("SELECT DISTINCT date_user, taken_at FROM photos "
                                                  "WHERE date_user IS NOT NULL"):
                    try:
                        right = dates.sort_time(date_user)
                    except ValueError:  # not a date this version knows
                        continue
                    if right != taken_at:
                        wrong.append((right, date_user, right))
                if wrong:
                    with self.transaction():
                        self.conn.executemany("UPDATE photos SET taken_at=? WHERE date_user=? AND taken_at IS NOT ?",
                                              wrong)
                else:
                    _dates_right[self.path] = now
            if self.one("SELECT 1 FROM people WHERE born IS NOT NULL AND name IS NULL"):
                self.x("UPDATE people SET born=NULL WHERE name IS NULL")
        except sqlite3.Error:
            pass

    # ---- 1.10.0: ids are never handed out again ---------------------------------------------------------------
    def upgrade_ids(self, backup: Path | str | bool = True) -> str:
        """Rebuild photos, people, faces and albums as AUTOINCREMENT tables, once, for a library made before
        1.10.0: without it SQLite hands the id of the highest deleted row to the next new row, and an undo could
        match a logged change against that unrelated new row. Run by the app before its window opens; never by
        the scanner or the jobs. ``backup``: True saves copies of the library first (backup_before_rebuild:
        library-before-1.10.0.db, never overwritten, and a fresh library-before-1.10.0-2.db when that one is
        from an earlier try); a path saves one there; False: the caller already saved them (the app does, before
        the library is opened at all). On success the undo history is cleared (its steps were logged under ids
        that could be handed out again). Returns "current" (nothing to do), "done", "busy" (another program kept
        the library locked), "refused: why" (it can't be rebuilt safely, a lasting reason, kept for the Undo
        button: REFUSED_KEY) or "failed: why" (an error that a later start may not meet). A rebuild that doesn't
        finish changes nothing, and undo stays off."""
        if self.ids_never_reused():
            return "current"
        try:
            # Off before BEGIN (inside a transaction it does nothing): dropping the old tables must not cascade.
            self.conn.execute("PRAGMA foreign_keys=OFF")
            try:
                self.conn.execute("BEGIN IMMEDIATE")
                try:
                    if not self.ids_never_reused():  # not done by another window while this one waited
                        self._check_id_columns()
                        if backup is True:
                            backup_before_rebuild(self.path)
                        elif backup:
                            backup_library(self.path, Path(backup))
                        self._rebuild_id_tables()
                        # Steps logged before (by a test build) name ids that could have been handed out again.
                        self.x("DELETE FROM undo_values")
                        self.x("DELETE FROM undo_changes")
                        self.x("DELETE FROM undo_steps")
                        self.x("DELETE FROM settings WHERE key=?", (REFUSED_KEY,))
                    self.conn.execute("COMMIT")
                except BaseException:
                    if self.conn.in_transaction:
                        self.conn.execute("ROLLBACK")
                    raise
            finally:
                self.conn.execute("PRAGMA foreign_keys=ON")
        except RebuildRefused as e:
            try:  # for the Undo button of this and later starts: no restart will help
                self.set_setting(REFUSED_KEY, str(e))
            except sqlite3.Error:
                pass
            return f"refused: {e}"
        except LibraryBusy:
            return "busy"
        except sqlite3.OperationalError as e:
            if "locked" in str(e) or "busy" in str(e):
                return "busy"
            return f"failed: {e}"
        except (sqlite3.Error, OSError) as e:
            return f"failed: {e}"
        import shutil

        shutil.rmtree(config.data_dir() / "undo", ignore_errors=True)  # the cleared steps' set-aside crops
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # the rebuild doubled the write-ahead log
        except sqlite3.Error:
            pass
        return "done"

    @staticmethod
    def _schema_table(table: str) -> str:
        m = re.search(rf"CREATE TABLE IF NOT EXISTS {table}\((.*?)\n\);", SCHEMA, re.S)
        if m is None:
            raise RebuildRefused(f"no definition for {table}")
        return m.group(1)

    def _check_id_columns(self) -> None:
        """Before anything is copied: each id table has exactly the columns this version's SCHEMA gives it, with
        the same declared types, and no generated or hidden ones."""
        mem = sqlite3.connect(":memory:")
        try:
            for table in ("photos", "people", "faces", "albums"):
                mem.execute(f'CREATE TABLE "{table}"({self._schema_table(table)}\n)')
                want = sorted(_column_kind(r) for r in mem.execute(f'PRAGMA table_xinfo("{table}")'))
                have = sorted(_column_kind(r) for r in self.q(f'PRAGMA main.table_xinfo("{table}")'))
                if want != have:
                    raise RebuildRefused(f"the {table} table has other columns than this version knows")
        finally:
            mem.close()

    def _rebuild_id_tables(self) -> None:
        """SQLite's 12-step table rebuild for each id table, inside the caller's transaction (foreign keys off):
        new table from SCHEMA, rows copied by column name (older libraries have migrated columns in another
        order), old table dropped, new one renamed, its indexes and triggers made again. Checked before the
        commit: same row counts, no new foreign key problems. Raises RebuildRefused."""
        problems_before = {tuple(r) for r in self.q("PRAGMA foreign_key_check")}
        # A table that is AUTOINCREMENT already (an earlier, partial upgrade) loses its sqlite_sequence row when
        # it is dropped: its next id must still come after every id it ever handed out.
        old_seq = dict(self.q("SELECT name, seq FROM sqlite_sequence")) if self.one(
            "SELECT 1 FROM main.sqlite_master WHERE name='sqlite_sequence'") else {}
        for table in ("photos", "people", "faces", "albums"):
            new = f"_rulz_new_{table}"
            extras = [r[0] for r in self.q("SELECT sql FROM main.sqlite_master WHERE tbl_name=? AND "
                                           "type IN ('index', 'trigger') AND sql IS NOT NULL", (table,))]
            self.x(f'DROP TABLE IF EXISTS "{new}"')
            self.x(f'CREATE TABLE "{new}"({self._schema_table(table)}\n)')
            old_cols = [r[1] for r in self.q(f'PRAGMA main.table_xinfo("{table}")')]
            new_cols = [r[1] for r in self.q(f'PRAGMA main.table_xinfo("{new}")')]
            if sorted(old_cols) != sorted(new_cols):
                raise RebuildRefused(f"the {table} table has other columns than this version knows")
            cols = ", ".join(f'"{c}"' for c in new_cols)
            n = self.x(f'INSERT INTO "{new}"({cols}) SELECT {cols} FROM "{table}" ORDER BY id').rowcount
            if n != self.one(f'SELECT COUNT(*) FROM "{table}"')[0]:
                raise RebuildRefused(f"not every row of {table} was copied")
            self.x(f'DROP TABLE "{table}"')
            self.x(f'ALTER TABLE "{new}" RENAME TO "{table}"')
            for sql in extras:
                self.x(sql)
            if self.one(f'SELECT COUNT(*) FROM "{table}"')[0] != n:
                raise RebuildRefused(f"the rows of {table} changed while it was rebuilt")
        # The next id: above every row, above every id something still refers to (a dangling reference must
        # never come to mean a new row), and above every crop or thumbnail file a deleted row left behind (a new
        # row must not show an old row's picture).
        for table, folder in (("photos", "thumbs"), ("faces", "faces"), ("people", None), ("albums", None)):
            top = max(self.one(f'SELECT COALESCE(MAX(id), 0) FROM "{table}"')[0], _highest_file_id(folder),
                      old_seq.get(table) or 0)
            for ref_tbl, ref_col in _ID_REFERENCES[table]:
                try:
                    top = max(top, self.one(f'SELECT COALESCE(MAX("{ref_col}"), 0) FROM "{ref_tbl}"')[0] or 0)
                except sqlite3.OperationalError:
                    pass  # a table this library doesn't have

            row = self.one("SELECT seq FROM sqlite_sequence WHERE name=?", (table,))
            if row is None:
                self.x("INSERT INTO sqlite_sequence(name, seq) VALUES(?, ?)", (table, top))
            elif row[0] < top:
                self.x("UPDATE sqlite_sequence SET seq=? WHERE name=?", (top, table))
        if not {tuple(r) for r in self.q("PRAGMA foreign_key_check")} <= problems_before:
            raise RebuildRefused("the rebuilt tables don't fit together")
        if not self.ids_never_reused():
            raise RebuildRefused("the rebuilt tables still reuse ids")

    def close(self):
        self.conn.close()

    # ---- helpers -------------------------------------------------------------
    def q(self, sql: str, params=()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, params).fetchall()

    def one(self, sql: str, params=()):
        return self.conn.execute(sql, params).fetchone()

    def x(self, sql: str, params=()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)

    def state(self) -> tuple[int, int] | None:
        """The same as before: nothing in the library changed since, by this connection (total_changes) or by another
        one (data_version). To be read before the rows it stands for. None inside a transaction, which may still be
        rolled back."""
        if self.conn.in_transaction:
            return None
        return self.one("PRAGMA data_version")[0], self.conn.total_changes

    def transaction(self):
        return _Tx(self.conn, self)

    def after_commit(self, on_commit, on_rollback=None) -> None:
        """Run ``on_commit`` once the open transaction (``transaction()``) is saved, or ``on_rollback`` if it
        is rolled back. Outside a transaction ``on_commit`` runs now."""
        if not self.conn.in_transaction:
            on_commit()
            return
        self._tx_hooks.append((on_commit, on_rollback))

    # ---- settings ------------------------------------------------------------
    def get_setting(self, key: str, default=None):
        row = self.one("SELECT value FROM settings WHERE key=?", (key,))
        return row["value"] if row else default

    def set_setting(self, key: str, value) -> None:
        self.x("INSERT INTO settings(key,value) VALUES(?,?) "
               "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))

    def match_threshold(self) -> float:
        try:
            return float(self.get_setting("match_threshold", config.DEFAULT_MATCH_THRESHOLD))
        except ValueError:
            return config.DEFAULT_MATCH_THRESHOLD

    def video_faces_on(self) -> bool:
        """"Find people in videos": off, videos are still listed with a picture, their date and length."""
        return self.get_setting("videos_faces", "1") != "0"

    def set_video_faces(self, on: bool) -> None:
        self.set_setting("videos_faces", "1" if on else "0")

    # ---- folders -------------------------------------------------------------
    def folders(self) -> list[sqlite3.Row]:
        return self.q("SELECT f.id, f.path, (SELECT COUNT(*) FROM photos p WHERE p.folder_id=f.id) AS n "
                      "FROM folders f ORDER BY f.path COLLATE NOCASE")

    def add_folder(self, path: str) -> str | None:
        """Add a folder. Returns an error message, or None on success."""
        norm = os.path.normcase(os.path.abspath(path))
        existing = self.q("SELECT id, path FROM folders")
        for row in existing:
            other = os.path.normcase(os.path.abspath(row["path"]))
            if norm == other or norm.startswith(other.rstrip("\\/") + os.sep):
                return f"This folder is already in your library (inside {row['path']})."
        with self.transaction():
            cur = self.x("INSERT INTO folders(path, added_at) VALUES(?,?)",
                         (os.path.abspath(path), time.time()))
            new_id = cur.lastrowid
            # Absorb sub-folders that were added earlier.
            for row in existing:
                other = os.path.normcase(os.path.abspath(row["path"]))
                if other.startswith(norm.rstrip("\\/") + os.sep):
                    self.x("UPDATE photos SET folder_id=? WHERE folder_id=?", (new_id, row["id"]))
                    self.x("DELETE FROM folders WHERE id=?", (row["id"],))
        return None

    def remove_folder(self, folder_id: int) -> tuple[list[int], list[int]]:
        """Remove a library folder and its photos; returns the deleted (photo ids, face ids)."""
        photo_ids = [r[0] for r in self.q("SELECT id FROM photos WHERE folder_id=?", (folder_id,))]
        deleted = self.delete_photos(photo_ids)
        self.x("DELETE FROM folders WHERE id=?", (folder_id,))
        self.cleanup_people()
        return deleted

    # ---- photos --------------------------------------------------------------
    def delete_photos(self, photo_ids: list[int]) -> tuple[list[int], list[int]]:
        """Delete photos with their faces, thumbnails and crops; returns the deleted (photo ids, face ids). The files
        go once the delete is saved: inside a caller's transaction, after that one's commit (a rollback leaves every
        photo with its files)."""
        if not photo_ids:
            return [], []
        face_ids: list[int] = []
        with self.transaction():
            for chunk in _chunks(photo_ids, 500):
                marks = ",".join("?" * len(chunk))
                face_ids += [r[0] for r in self.q(f"SELECT id FROM faces WHERE photo_id IN ({marks})", chunk)]
                self.x(f"DELETE FROM photos WHERE id IN ({marks})", chunk)
            self._repair_covers(self._people_with_cover(face_ids))
        # The files go after the commit, in short locked chunks, so thousands of deletes never hold the write
        # lock for long. SQLite hands the highest deleted ids to the next new rows: a chunk skips ids the other
        # connection has reused (a face tagged in the viewer keeps its new crop), and the lock keeps a new row
        # from taking one between that check and the delete.
        def remove_files():
            for table, ids, path_of in (("photos", photo_ids, config.thumb_path),
                                        ("faces", face_ids, config.face_crop_path)):
                for chunk in _chunks(ids, 200):
                    with self.transaction():
                        reused = self._existing(table, chunk)
                        for i in chunk:
                            if i not in reused:
                                _unlink(path_of(i))

        self.after_commit(remove_files)  # outside a transaction: now
        return photo_ids, face_ids

    def _people_with_cover(self, face_ids: list[int]) -> set[int]:
        """Whose profile photo is one of these faces. Theirs is picked again in the transaction that deletes the face: a
        stale one would be repaired inside the user's next edit, whose undo then finds the old face gone and is
        refused."""
        return {r[0] for chunk in _chunks(face_ids, 500) for r in self.q(
            f"SELECT id FROM people WHERE cover_face_id IN ({','.join('?' * len(chunk))})", chunk)}

    def _existing(self, table: str, ids: list[int]) -> set[int]:
        return {r[0] for r in self.q(f"SELECT id FROM {table} WHERE id IN ({','.join('?' * len(ids))})", ids)}

    def photos(self, person_ids: list[int] | None = None,
               known: dict[int, tuple[tuple, Photo]] | None = None) -> list[Photo]:
        """All photos newest first; optionally only photos containing *all* given people.

        ``known`` (photo id -> its row and the Photo made of it) is kept by the caller, empty at first: a photo whose
        row is still the same is the same object as the last time, and only the others are made anew."""
        sql = f"SELECT {PHOTO_COLS} FROM photos"
        params: list = []
        if person_ids:
            # IN-subqueries walk only that person's faces (ix_faces_person_photo). A correlated EXISTS let
            # SQLite rescan all of a person's faces once per photo, which took minutes for big libraries.
            sql += " WHERE " + " AND ".join(
                "id IN (SELECT photo_id FROM faces WHERE person_id=? AND ignored=0)" for _ in person_ids)
            params += list(person_ids)
        sql += " ORDER BY taken_at DESC, id DESC"
        # The columns by their place: asking each row for them by name is slow for a whole library.
        cur = self.conn.cursor()
        cur.row_factory = None
        rows = cur.execute(sql, params).fetchall()
        known = {} if known is None else known
        before = known.copy()
        known.clear()
        photos = []
        for row in rows:
            had = before.get(row[0])
            if had is None or had[0] != row:
                i, path, taken, w, h, size, fav, kind, ms, user, dated = row
                had = row, Photo(i, path, taken or 0, w or 0, h or 0, size or 0, bool(fav), kind, ms, user, bool(dated))
            known[row[0]] = had
            photos.append(had[1])
        return photos

    def photo(self, photo_id: int) -> Photo | None:
        r = self.one(f"SELECT {PHOTO_COLS} FROM photos WHERE id=?", (photo_id,))
        return _photo(r) if r else None

    def can_send_out(self, photo_ids: list[int]) -> list[int]:
        """The ones of these that are pictures, in the order given: what the AI and other apps can be given. Videos
        are left out, and so is what is no longer in the library."""
        ids = list(dict.fromkeys(photo_ids))
        pictures: set[int] = set()
        for chunk in _chunks(ids, 500):
            pictures |= {r[0] for r in self.q(
                f"SELECT id FROM photos WHERE kind=0 AND id IN ({','.join('?' * len(chunk))})", chunk)}
        return [i for i in ids if i in pictures]

    def photo_ids(self) -> set[int]:
        return {r[0] for r in self.q("SELECT id FROM photos")}

    def photos_without_people(self) -> set[int]:
        """Photos and videos that were looked through and have no face, named or not ("not a face" marks don't count).
        One still waiting for its scan, or that couldn't be read, is not known to be without people."""
        return {r[0] for r in self.q("SELECT id FROM photos p WHERE faces_done=1 AND error IS NULL AND NOT EXISTS "
                                     "(SELECT 1 FROM faces f WHERE f.photo_id=p.id AND f.ignored=0)")}

    def video_ids(self) -> set[int]:
        return {r[0] for r in self.q("SELECT id FROM photos WHERE kind=1")}

    def stats(self) -> dict:
        """Counts for the pages. ``photos`` is everything in the library, ``videos`` how many of those are videos.
        ``pending``: waiting for a scan to look for faces, without the videos while that is switched off;
        ``videos_pending``: the videos nobody was looked for in yet, whatever the switch says. ``people`` and ``named``
        leave out a named person without faces, as ``people()`` does."""
        has_face = "EXISTS(SELECT 1 FROM faces f WHERE f.person_id=people.id AND f.ignored=0)"
        r = self.one(f"""SELECT
            (SELECT COUNT(*) FROM photos) AS photos,
            (SELECT COUNT(*) FROM photos WHERE faces_done=0) AS pending,
            (SELECT COUNT(*) FROM photos WHERE kind=1) AS videos,
            (SELECT COUNT(*) FROM photos WHERE kind=1 AND faces_done=0) AS videos_pending,
            (SELECT COUNT(*) FROM faces WHERE ignored=0) AS faces,
            (SELECT COUNT(*) FROM people WHERE {has_face}) AS people,
            (SELECT COUNT(*) FROM people WHERE name IS NOT NULL AND {has_face}) AS named""")
        out = dict(r)
        if out["videos_pending"] and not self.video_faces_on():
            out["pending"] -= out["videos_pending"]
        return out

    # ---- faces ---------------------------------------------------------------
    _FACE_COLS = ("f.id, f.photo_id, f.x, f.y, f.w, f.h, f.score, f.person_id, p.name AS person_name, "
                  "f.assigned_by, f.manual, f.expression, f.yaw, f.pitch, f.roll, f.pose, f.arms_up, f.frame_ms, "
                  "f.from_ms, f.to_ms")
    _FACE_SQL = f"SELECT {_FACE_COLS} FROM faces f LEFT JOIN people p ON p.id=f.person_id "

    @staticmethod
    def _face(r) -> Face:
        return Face(r["id"], r["photo_id"], r["x"], r["y"], r["w"], r["h"], r["score"] or 0,
                    r["person_id"], r["person_name"], r["assigned_by"], r["manual"],
                    r["expression"], r["yaw"], r["pitch"], r["roll"], r["pose"], bool(r["arms_up"]),
                    r["frame_ms"], r["from_ms"], r["to_ms"])

    def faces_in_photo(self, photo_id: int) -> list[Face]:
        """The faces in a photo from left to right, or those in a video in the order they come into it."""
        return [self._face(r) for r in self.q(self._FACE_SQL + "WHERE f.photo_id=? AND f.ignored=0 "
                                              "ORDER BY f.from_ms, f.x", (photo_id,))]

    def faces_of_person(self, person_id: int) -> list[tuple[Face, float]]:
        rows = self.q(f"SELECT {self._FACE_COLS}, ph.taken_at FROM faces f JOIN photos ph ON ph.id=f.photo_id "
                      "LEFT JOIN people p ON p.id=f.person_id WHERE f.person_id=? AND f.ignored=0 "
                      "ORDER BY ph.taken_at DESC, f.id DESC", (person_id,))
        return [(self._face(r), r["taken_at"] or 0) for r in rows]

    def face(self, face_id: int) -> Face | None:
        r = self.one(self._FACE_SQL + "WHERE f.id=?", (face_id,))
        return self._face(r) if r else None

    def insert_face(self, photo_id: int, face: "DetectedFace", manual: bool = False,
                    when: tuple[int, int, int] | None = None) -> int:
        """``when``: (frame_ms, from_ms, to_ms) of a face in a video."""
        a = face.attrs
        cur = self.x("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, manual, expression, expr_conf, "
                     "yaw, pitch, roll, attrs_done, pose, arms_up, body_done, frame_ms, from_ms, to_ms) "
                     "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?,1,?,?,?)",
                     (photo_id, *map(float, face.box), float(face.score), to_blob(face.embedding), int(manual),
                      a.expression, a.expr_conf, a.yaw, a.pitch, a.roll, a.pose, int(a.arms_up),
                      *(when or (None, None, None))))
        return cur.lastrowid

    def delete_faces(self, face_ids: list[int], keep_for_undo: bool = True) -> None:
        """Delete faces and their crop files. The crops are unlinked only once the delete is saved (a rollback
        leaves every face with its crop). Inside an undo step each crop is first copied aside for an undo
        (CropKeepFailed, and nothing deleted, if a copy fails); ``keep_for_undo=False``: not (a face made in the
        same step and taken back at once). A library that still hands out the ids of deleted faces (not updated
        for 1.10.0) unlinks them at once, while the write lock is held: after the commit a new face could already
        have taken the id, and its crop would be deleted."""
        with self.transaction():
            for chunk in _chunks(face_ids, 500):
                self.x(f"DELETE FROM faces WHERE id IN ({','.join('?' * len(chunk))})", chunk)
            self._repair_covers(self._people_with_cover(face_ids))
            reused = not self.ids_never_reused()
            for fid in face_ids:
                if keep_for_undo and self.keep_crop_for_undo(fid):
                    continue
                if reused:
                    _unlink(config.face_crop_path(fid))
                else:
                    self.after_commit(lambda p=config.face_crop_path(fid): _unlink(p))

    def set_face_attrs(self, face_id: int, attrs: "FaceAttrs | None") -> None:
        if attrs is None:
            self.x("UPDATE faces SET attrs_done=1 WHERE id=?", (face_id,))
        else:
            self.x("UPDATE faces SET expression=?, expr_conf=?, yaw=?, pitch=?, roll=?, attrs_done=1 WHERE id=?",
                   (attrs.expression, attrs.expr_conf, attrs.yaw, attrs.pitch, attrs.roll, face_id))

    def set_face_pose(self, face_id: int, pose: str | None, arms_up: bool) -> None:
        self.x("UPDATE faces SET pose=?, arms_up=?, body_done=1 WHERE id=?", (pose, int(arms_up), face_id))

    def search_faces(self, person_ids: list[int] | None, conditions: list[str]) -> set[int]:
        """Photo ids having one face that is any of ``person_ids`` (None = anyone) and meets every condition.

        ``conditions`` are trusted SQL fragments from attributes.SEARCH_TERMS.
        """
        # DISTINCT only pays with people (their index gives the photos in order). Without them it made SQLite look up
        # every face row through an index; the set below removes the repeats anyway.
        sql = f"SELECT {'DISTINCT ' if person_ids is not None else ''}photo_id FROM faces WHERE ignored=0"
        params: list = []
        if person_ids is not None:
            sql += f" AND person_id IN ({','.join('?' * len(person_ids))})"
            params += person_ids
        for c in conditions:
            sql += f" AND ({c})"
        return {r[0] for r in self.q(sql, params)}

    def embeddings(self, where: str, params=()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (face_ids, person_ids (-1 for none), embeddings[N,128]) for faces matching ``where``."""
        # One buffer instead of one array per face: grouping reads every face's embedding on each pass. Filled while the
        # rows are read, so they are never all in memory next to it.
        ids, pids, buf = array("q"), array("q"), bytearray()
        rows = self.conn.execute("SELECT id, person_id, embedding FROM faces WHERE embedding IS NOT NULL AND ignored=0 "
                                 f"AND {where}", params)
        while part := rows.fetchmany(1000):
            ids.extend([r[0] for r in part])
            pids.extend([r[1] if r[1] is not None else -1 for r in part])
            for r in part:
                buf += r[2]
        if not ids:
            return np.empty(0, np.int64), np.empty(0, np.int64), np.empty((0, 128), np.float32)
        return (np.frombuffer(ids, np.int64), np.frombuffer(pids, np.int64),
                np.frombuffer(memoryview(buf).toreadonly(), np.float32).reshape(len(ids), -1))

    # ---- people --------------------------------------------------------------
    def named_people(self) -> list[NamedPerson]:
        """Everyone with a name and a face, hidden people too: what a search needs, without people()'s counts."""
        return [NamedPerson(*r) for r in self.q(
            "SELECT id, name FROM people WHERE name<>'' AND EXISTS("
            "SELECT 1 FROM faces f WHERE f.person_id=people.id AND f.ignored=0)")]

    def people(self, include_hidden: bool = False) -> list[Person]:
        rows = self.q("""
            SELECT p.id, p.name, p.cover_face_id, p.hidden, p.born,
                   COUNT(DISTINCT f.photo_id) AS photos, COUNT(f.id) AS faces
            FROM people p CROSS JOIN faces f ON f.person_id=p.id AND f.ignored=0
            """ + ("" if include_hidden else "WHERE p.hidden=0 ") + """
            GROUP BY p.id
            ORDER BY (p.name IS NULL), photos DESC, p.name COLLATE NOCASE""")
        return [self._person(r) for r in rows]

    @staticmethod
    def _person(r) -> Person:
        return Person(r["id"], r["name"], r["cover_face_id"], bool(r["hidden"]), r["photos"], r["faces"], r["born"])

    def person(self, person_id: int) -> Person | None:
        r = self.one("""SELECT p.id, p.name, p.cover_face_id, p.hidden, p.born, c.photos, c.faces
                   FROM people p, (SELECT COUNT(DISTINCT photo_id) AS photos, COUNT(*) AS faces
                                   FROM faces WHERE person_id=? AND ignored=0) c
                   WHERE p.id=?""", (person_id, person_id))
        return self._person(r) if r else None

    def person_by_name(self, name: str) -> Person | None:
        """The person with this name, ignoring upper and lower case (any language, not just ASCII). Of several, the one
        spelled exactly like this, else the oldest. (Not casefold: "Weiss" and "Weiß" are two names.)"""
        name = name.strip()
        want = name.lower()
        if not want:
            return None
        same = [r for r in self.q("SELECT id, name FROM people WHERE name IS NOT NULL ORDER BY id")
                if r["name"].lower() == want]
        r = next((r for r in same if r["name"] == name), same[0] if same else None)
        return self.person(r["id"]) if r else None

    def create_person(self, name: str | None = None) -> int:
        name = name.strip() if name else None
        return self.x("INSERT INTO people(name, created_at) VALUES(?,?)", (name or None, time.time())).lastrowid

    # PersonGone when a scan or regroup removed the person since the screen was drawn: the user hears it wasn't saved.
    def rename_person(self, person_id: int, name: str | None) -> None:
        """Name someone, or with None take the name away, and their birthday with it."""
        name = (name.strip() if name else None) or None
        if not self.x("UPDATE people SET name=?1, born=CASE WHEN ?1 IS NULL THEN NULL ELSE born END WHERE id=?2",
                      (name, person_id)).rowcount:
            raise PersonGone(person_id)

    def set_born(self, person_id: int, born: str | None) -> None:
        """Set someone's birthday ("1990", "1990-05" or "1990-05-14", from 1800 up to today), or remove it (None).
        ValueError, and nothing changed, for another date or someone without a name. PersonGone if they are gone."""
        if born is not None:
            dates.check_born(born)
        with self.transaction():
            row = self.one("SELECT name FROM people WHERE id=?", (person_id,))
            if row is None:
                raise PersonGone(person_id)
            if born is not None and not row["name"]:
                raise ValueError("Only someone with a name can have a birthday.")
            self.x("UPDATE people SET born=? WHERE id=? AND born IS NOT ?", (born, person_id, born))

    def birthdays(self) -> dict[int, str]:
        """Everyone's birthday, by person id."""
        return dict(self.q("SELECT id, born FROM people WHERE born IS NOT NULL AND name IS NOT NULL"))

    def set_hidden(self, person_id: int, hidden: bool) -> None:
        if not self.x("UPDATE people SET hidden=? WHERE id=?", (int(hidden), person_id)).rowcount:
            raise PersonGone(person_id)

    def set_cover(self, person_id: int, face_id: int) -> None:
        """Use one of the person's faces as their profile photo. Gone if the person, or this face of theirs, is."""
        if not self.x("UPDATE people SET cover_face_id=? WHERE id=? AND EXISTS("
                      "SELECT 1 FROM faces f WHERE f.id=? AND f.person_id=people.id)",
                      (face_id, person_id, face_id)).rowcount:
            raise Gone(person_id, face_id)

    def merge_people(self, source_ids: list[int], target_id: int, born: str | None | object = ASK) -> None:
        """Make these people one: ``target_id``, who keeps their name and gets the faces of all.

        Birthdays that fit together ("1990" and "1990-05-14") become the one that says most, also when only a source has
        one. Different ones raise BirthdaysDiffer (its ``choices``), and nothing is changed; the caller then asks the
        user and passes the answer as ``born`` (None: no birthday). A target without a name has no birthday
        afterwards. ValueError if ``born`` is no birthday, PersonGone if anyone is gone; nothing is changed then
        either."""
        if born is not ASK and born is not None:
            dates.check_born(born)
        with self.transaction():
            had: dict[int, sqlite3.Row] = {}
            for pid in (target_id, *source_ids):
                had[pid] = self.one("SELECT name, born FROM people WHERE id=?", (pid,))
                if had[pid] is None:
                    raise PersonGone(pid)
            if len(had) > 1:
                if not had[target_id]["name"]:
                    born = None
                elif born is ASK:
                    choices = dates.birthdays(r["born"] for r in had.values())
                    if len(choices) > 1:
                        raise BirthdaysDiffer(choices)
                    born = choices[0] if choices else None
                self.x("UPDATE people SET born=? WHERE id=? AND born IS NOT ?", (born, target_id, born))
            for sid in source_ids:
                if sid == target_id:
                    continue
                self.x("UPDATE faces SET person_id=? WHERE person_id=?", (target_id, sid))
                self.x("INSERT OR IGNORE INTO rejections(face_id, person_id) "
                       "SELECT face_id, ? FROM rejections WHERE person_id=?", (target_id, sid))
                self.x("DELETE FROM people WHERE id=?", (sid,))
            if any(sid != target_id for sid in source_ids):
                # A face rejected from a source but now in the target would contradict itself.
                self.x("DELETE FROM rejections WHERE person_id=? AND face_id IN "
                       "(SELECT id FROM faces WHERE person_id=?)", (target_id, target_id))
                self.x("UPDATE people SET merged=1 WHERE id=?", (target_id,))
                self._drop_pairs_within(target_id)
            self._repair_covers({target_id})  # a named person who had no faces left has no profile photo yet

    def ungroup_person(self, person_id: int) -> None:
        """Dissolve a group: its faces become unassigned and will not be auto-regrouped together."""
        with self.transaction():
            if self.one("SELECT 1 FROM people WHERE id=?", (person_id,)) is None:
                raise PersonGone(person_id)
            self.drop_pairs([r[0] for r in self.q("SELECT id FROM faces WHERE person_id=?", (person_id,))])
            self.x("UPDATE faces SET person_id=NULL, assigned_by='user' WHERE person_id=?", (person_id,))
            self.x("DELETE FROM people WHERE id=?", (person_id,))

    # The correction methods below run as one transaction each (cleanup included), so a click that hits a
    # busy library saves all of it or none of it. Faces deleted by a rescan since the screen was drawn are
    # skipped rather than failing the whole batch.
    # A face taken away from its person loses its "not the same person" pairs: they spoke for that person.
    def assign_faces(self, face_ids: list[int], person_id: int) -> None:
        """User correction: these faces belong to ``person_id``."""
        with self.transaction():
            if self.one("SELECT 1 FROM people WHERE id=?", (person_id,)) is None:
                raise PersonGone(person_id)
            taken = []
            for fid in face_ids:
                row = self.one("SELECT person_id FROM faces WHERE id=?", (fid,))
                if row is None:
                    continue
                old = row[0]
                if old is not None and old != person_id:
                    taken.append(fid)
                    self.x("INSERT OR IGNORE INTO rejections(face_id, person_id) VALUES(?,?)", (fid, old))
                self.x("DELETE FROM rejections WHERE face_id=? AND person_id=?", (fid, person_id))
                self.x("UPDATE faces SET person_id=?, assigned_by='user', ignored=0 WHERE id=?", (person_id, fid))
            self.drop_pairs(taken)
            self._drop_pairs_within(person_id)
            self.cleanup_people()

    def unassign_faces(self, face_ids: list[int]) -> None:
        """User correction: these faces are *not* the person they are currently assigned to."""
        with self.transaction():
            taken = []
            for fid in face_ids:
                row = self.one("SELECT person_id FROM faces WHERE id=?", (fid,))
                if row is None:
                    continue
                if row[0] is not None:
                    taken.append(fid)
                    self.x("INSERT OR IGNORE INTO rejections(face_id, person_id) VALUES(?,?)", (fid, row[0]))
                self.x("UPDATE faces SET person_id=NULL, assigned_by='user' WHERE id=?", (fid,))
            self.drop_pairs(taken)
            self.cleanup_people()

    def reject_faces(self, face_ids: list[int], person_id: int) -> None:
        """User said 'no' to a suggestion: never auto-assign these faces to ``person_id``."""
        with self.transaction():
            for fid in face_ids:
                self.x("INSERT OR IGNORE INTO rejections(face_id, person_id) SELECT ?, ? "
                       "WHERE EXISTS(SELECT 1 FROM faces WHERE id=?) AND EXISTS(SELECT 1 FROM people WHERE id=?)",
                       (fid, person_id, fid, person_id))

    def ignore_faces(self, face_ids: list[int]) -> None:
        """User said 'not a face' (or doesn't want it tracked)."""
        with self.transaction():
            for fid in face_ids:
                self.x("UPDATE faces SET ignored=1, person_id=NULL, assigned_by='user' WHERE id=?", (fid,))
            self.drop_pairs(face_ids)
            self.cleanup_people()

    def unignore_faces(self, face_ids: list[int]) -> None:
        """User said that these are faces after all ("not a face" was a mistake). They have no person: who it was
        before isn't known any more, and grouping may place them again."""
        with self.transaction():
            self.conn.executemany("UPDATE faces SET ignored=0, person_id=NULL, assigned_by=NULL "
                                  "WHERE id=? AND ignored=1", [(fid,) for fid in face_ids])

    def cleanup_people(self) -> None:
        """Delete unnamed people with no faces and fix stale cover faces."""
        self.x("DELETE FROM people WHERE name IS NULL AND NOT EXISTS("
               "SELECT 1 FROM faces f WHERE f.person_id=people.id AND f.ignored=0)")
        self._repair_covers(None)

    def rejected_pairs(self) -> set[tuple[int, int]]:
        return {(r[0], r[1]) for r in self.q("SELECT face_id, person_id FROM rejections")}

    def split_person(self, person_id: int, face_ids: list[int], target_id: int | None = None,
                     name: str | None = None) -> int:
        """User said that these faces of ``person_id`` are someone else: ``target_id``, or a new person (called
        ``name``, or unnamed). Returns who has them now. They are moved as by ``assign_faces``, and the two are
        remembered as not the same person. Who stays is kept together from now on (merged=1): a regroup would
        otherwise dissolve an unnamed one, and its faces would go to the new person, who looks a lot like them.

        Faces that aren't theirs any more are left out. ValueError, and nothing changed, when that leaves none, when
        it would take all their faces (that is a rename or a merge), or when both are the same person. PersonGone if
        either one is gone."""
        with self.transaction():
            for pid in (person_id, target_id):
                if pid is not None and self.one("SELECT 1 FROM people WHERE id=?", (pid,)) is None:
                    raise PersonGone(pid)
            if target_id == person_id:
                raise ValueError("These faces are already this person's.")
            theirs = {r[0] for r in self.q("SELECT id FROM faces WHERE person_id=? AND ignored=0", (person_id,))}
            moving = [f for f in dict.fromkeys(face_ids) if f in theirs]
            if not moving:
                raise ValueError("None of these faces are this person's any more.")
            if len(moving) == len(theirs):
                raise ValueError("Some faces must stay with this person.")
            target = target_id if target_id is not None else self.create_person(name)
            self.assign_faces(moving, target)
            self.x("UPDATE people SET merged=1 WHERE id=?", (person_id,))
            self.say_not_same(person_id, target)
        return target

    # ---- "not the same person" -----------------------------------------------
    SPOKESFACES = 8  # how many faces of each of the two an answer is about

    def say_not_same(self, person_a: int, person_b: int) -> None:
        """User said that these two are not the same person: neither grouping nor a merge suggestion brings them
        together again. Kept as pairs of up to 8 faces of each (see ``not_same`` in SCHEMA), so it also holds after a
        regroup. PersonGone if one of them is gone; saying it again is harmless."""
        if person_a == person_b:
            raise ValueError("That is one person.")
        with self.transaction():
            for pid in (person_a, person_b):
                if self.one("SELECT 1 FROM people WHERE id=?", (pid,)) is None:
                    raise PersonGone(pid)
            a, b = self._spokesfaces(person_a), self._spokesfaces(person_b)
            self._add_pairs((x, y) for x in a for y in b)

    def _spokesfaces(self, person_id: int) -> list[int]:
        """The faces that say best who this is: the ones the user put there, photos before videos, no odd ones out
        (they may be someone else's), the clearest, and from different photos where there are any."""
        rows = self.q("SELECT id, photo_id, assigned_by, from_ms, score * w * h AS quality, embedding FROM faces "
                      "WHERE person_id=? AND ignored=0 ORDER BY id", (person_id,))
        known = [r for r in rows if r["embedding"] is not None]
        odd: dict[int, float] = {}  # 0 for the half that looks most like them, among which the clearest are taken
        if known:
            vecs = np.stack([from_blob(r["embedding"]) for r in known])
            sure = np.array([r["assigned_by"] == "user" for r in known])
            sims = vecs @ (vecs[sure] if sure.any() else vecs).sum(0)
            odd = {r["id"]: max(0.0, float(m)) for r, m in zip(known, np.median(sims) - sims)}
        rows.sort(key=lambda r: (r["embedding"] is None, r["assigned_by"] != "user", r["from_ms"] is not None,
                                 odd.get(r["id"], 0.0), -(r["quality"] or 0), r["id"]))
        seen: set[int] = set()
        first, more = [], []
        for r in rows:
            (more if r["photo_id"] in seen else first).append(r["id"])
            seen.add(r["photo_id"])
        return (first + more)[:self.SPOKESFACES]

    def not_same_pairs(self) -> list[tuple[int, int]]:
        """Every pair of faces (the lower id first) that are of two people the user told apart."""
        return [(r[0], r[1]) for r in self.q("SELECT a, b FROM not_same ORDER BY a, b")]

    def not_same_people(self) -> set[tuple[int, int]]:
        """The people (the lower id first) who were told apart, as they are now."""
        return {(r[0], r[1]) for r in self.q(
            "SELECT DISTINCT MIN(x.person_id, y.person_id), MAX(x.person_id, y.person_id) FROM not_same n "
            "CROSS JOIN faces x ON x.id=n.a CROSS JOIN faces y ON y.id=n.b WHERE x.person_id<>y.person_id")}

    def _add_pairs(self, pairs) -> None:
        self.conn.executemany("INSERT OR IGNORE INTO not_same(a, b) VALUES(?,?)",
                              [(min(p), max(p)) for p in pairs if p[0] != p[1]])

    def paired_faces(self, photo_id: int) -> set[int]:
        """The faces of a photo that speak for a person in a "not the same person" answer."""
        return {r[0] for col in ("a", "b") for r in self.q(
            f"SELECT f.id FROM faces f JOIN not_same n ON n.{col}=f.id WHERE f.photo_id=?", (photo_id,))}

    def drop_pairs(self, face_ids: list[int]) -> None:
        """Forget the pairs of faces the user took away from their person."""
        self.conn.executemany("DELETE FROM not_same WHERE a=?", [(f,) for f in face_ids])
        self.conn.executemany("DELETE FROM not_same WHERE b=?", [(f,) for f in face_ids])

    def _drop_pairs_within(self, person_id: int) -> None:
        """The user put both ends of these in one person: that is the newer answer."""
        self.x("DELETE FROM not_same WHERE rowid IN (SELECT n.rowid FROM not_same n CROSS JOIN faces x ON x.id=n.a "
               "CROSS JOIN faces y ON y.id=n.b WHERE x.person_id=?1 AND y.person_id=?1)", (person_id,))

    def hand_on_pairs(self, goes_to: dict[int, int], doubt_guesses: bool = False) -> None:
        """Faces are about to be replaced (old id -> the face that takes over): their "not the same person" pairs go
        to the new ones. Runs inside the caller's transaction, once the new faces have their person.

        Both ends can be replaced, and two faces can become one: that one has no pair with itself. A pair whose ends
        would be in one person now isn't kept, for what is said about a face itself counts more. With
        ``doubt_guesses`` a new face that RulZ put there by itself leaves that person instead, and the pair stays."""
        pairs = {(r[0], r[1]) for chunk in _chunks(list(goes_to), 400) for col in ("a", "b") for r in self.q(
            f"SELECT a, b FROM not_same WHERE {col} IN ({','.join('?' * len(chunk))})", chunk)}
        self._add_pairs((goes_to.get(a, a), goes_to.get(b, b)) for a, b in sorted(pairs))
        # Also when there was nothing to hand on: a face that takes over may have pairs of its own, and a person now.
        for f in sorted(set(goes_to.values())):
            inside = ("(SELECT n.rowid FROM not_same n JOIN faces x ON x.id=n.a JOIN faces y ON y.id=n.b "
                      "WHERE (n.a=?1 OR n.b=?1) AND x.person_id=y.person_id)")
            if doubt_guesses:
                self.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE id=?1 AND assigned_by='auto' "
                       f"AND EXISTS {inside}", (f,))
            self.x(f"DELETE FROM not_same WHERE rowid IN {inside}", (f,))

    # ---- unsorted faces ------------------------------------------------------
    @staticmethod
    def unsorted_where(videos: bool = False, small: bool = False) -> str:
        """Which faces ``f`` (of photos ``p``) count as unsorted: nobody's, and not marked "not a face". ``videos``:
        also the ones in videos. ``small``: also those of fewer pixels than config.SMALL_FACE_PX."""
        sql = "f.person_id IS NULL AND f.ignored=0"
        if not videos:
            sql += " AND f.from_ms IS NULL"
        if not small:  # one on a photo whose size isn't known counts as large enough
            px = config.SMALL_FACE_PX
            sql += f" AND COALESCE(MIN(f.w * NULLIF(p.width, 0), f.h * NULLIF(p.height, 0)), {px}) >= {px}"
        return sql

    def unsorted_count(self, videos: bool = False, small: bool = False) -> int:
        """How many faces ``clustering.unsorted_faces`` would show."""
        return self.one("SELECT COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id WHERE "
                        + self.unsorted_where(videos, small))[0]

    def ignored_faces(self) -> list[Face]:
        """The faces marked "not a face", those on the newest photos first."""
        return [self._face(r) for r in self.q(
            f"SELECT {self._FACE_COLS} FROM faces f JOIN photos ph ON ph.id=f.photo_id "
            "LEFT JOIN people p ON p.id=f.person_id WHERE f.ignored=1 ORDER BY ph.taken_at DESC, f.id DESC")]

    # ---- AI tags and look-for searches ---------------------------------------
    # A result counts only while the photo's fingerprint is the one it was made from ("x.fp IS p.fp").
    @staticmethod
    def norm_search(text: str) -> str:
        """How a look-for text is stored and matched: lowercase, single spaces, no quotes around it."""
        text = " ".join(text.replace("|", " ").lower().split())
        return text.strip("\"'“”‘’ ")[:200]

    def ai_search_id(self, text: str, create: bool = False) -> int | None:
        text = self.norm_search(text)
        if not text:
            return None
        row = self.one("SELECT id FROM ai_searches WHERE text=?", (text,))
        if row is not None:
            return row[0]
        if not create:
            return None
        self.x("INSERT OR IGNORE INTO ai_searches(text, created_at) VALUES(?,?)", (text, time.time()))
        return self.one("SELECT id FROM ai_searches WHERE text=?", (text,))[0]

    def ai_searches(self) -> list[dict]:
        """Saved look-for searches, newest first, with how many photos were checked and found (still current)."""
        # An answer whose photo changed since finds no p row, so it counts in neither number.
        return [dict(r) for r in self.q("""
            SELECT s.id, s.text, s.created_at, COUNT(p.id) AS checked,
                   COALESCE(SUM(CASE WHEN p.id IS NOT NULL THEN a.found END), 0) AS found
            FROM ai_searches s
            LEFT JOIN ai_answers a ON a.search_id=s.id
            LEFT JOIN photos p ON p.id=a.photo_id AND a.fp IS p.fp
            GROUP BY s.id ORDER BY s.created_at DESC, s.id DESC""")]

    def ai_forget_search(self, search_id: int) -> None:
        self.x("DELETE FROM ai_searches WHERE id=?", (search_id,))

    def _ai_todo(self, join: str, params: list, photo_ids: list[int] | None, force: bool) -> list[tuple[int, str, str]]:
        # Pictures only: the AI is never given a video.
        sql = f"SELECT p.id, p.path, p.fp FROM photos p {join} WHERE p.error IS NULL AND p.kind=0"
        if not force:
            sql += " AND (x.photo_id IS NULL OR x.fp IS NOT p.fp)"
        if photo_ids is None:
            return [(r[0], r[1], r[2]) for r in self.q(sql + " ORDER BY p.taken_at DESC, p.id DESC", params)]
        rows: dict[int, tuple[int, str, str]] = {}
        for chunk in _chunks(list(dict.fromkeys(photo_ids)), 500):
            for r in self.q(sql + f" AND p.id IN ({','.join('?' * len(chunk))})", params + chunk):
                rows[r[0]] = (r[0], r[1], r[2])
        return [rows[i] for i in dict.fromkeys(photo_ids) if i in rows]  # in the order asked for

    def ai_todo_tags(self, photo_ids: list[int] | None, force: bool = False) -> list[tuple[int, str, str]]:
        """(id, path, fp) of the photos (None = all) that have no current AI tags, or all of them with force."""
        return self._ai_todo("LEFT JOIN ai_tags x ON x.photo_id=p.id", [], photo_ids, force)

    def ai_todo_search(self, search_id: int, photo_ids: list[int] | None,
                       force: bool = False) -> list[tuple[int, str, str]]:
        """(id, path, fp) of the photos (None = all) not yet checked for this search, or all with force."""
        return self._ai_todo("LEFT JOIN ai_answers x ON x.photo_id=p.id AND x.search_id=?", [search_id],
                             photo_ids, force)

    def _ai_todo_count(self, join: str, params: list, photo_ids: list[int] | None, force: bool) -> int:
        """How many photos _ai_todo would list, counted by SQLite without loading the rows."""
        sql = f"SELECT COUNT(*) FROM photos p {join} WHERE p.error IS NULL AND p.kind=0"
        if not force:
            sql += " AND (x.photo_id IS NULL OR x.fp IS NOT p.fp)"
        if photo_ids is None:
            return self.q(sql, params)[0][0]
        total = 0
        for chunk in _chunks(list(dict.fromkeys(photo_ids)), 500):
            total += self.q(sql + f" AND p.id IN ({','.join('?' * len(chunk))})", params + chunk)[0][0]
        return total

    def ai_todo_tags_count(self, photo_ids: list[int] | None, force: bool = False) -> int:
        """len(ai_todo_tags(...)) without loading the rows."""
        return self._ai_todo_count("LEFT JOIN ai_tags x ON x.photo_id=p.id", [], photo_ids, force)

    def ai_todo_search_count(self, search_id: int, photo_ids: list[int] | None, force: bool = False) -> int:
        """len(ai_todo_search(...)) without loading the rows."""
        return self._ai_todo_count("LEFT JOIN ai_answers x ON x.photo_id=p.id AND x.search_id=?", [search_id],
                                   photo_ids, force)

    def ai_save_tags(self, results: list[tuple[int, str, list[str], str]]) -> None:
        """Save (photo id, fingerprint it was tagged from, tags, model). Photos deleted meanwhile are skipped."""
        now = time.time()
        with self.transaction():
            for photo_id, fp, tags, model in results:
                self.x("INSERT INTO ai_tags(photo_id, fp, tags, model, at) SELECT ?,?,?,?,? "
                       "WHERE EXISTS(SELECT 1 FROM photos WHERE id=?) ON CONFLICT(photo_id) DO UPDATE SET "
                       "fp=excluded.fp, tags=excluded.tags, model=excluded.model, at=excluded.at",
                       (photo_id, fp, " " + " | ".join(tags) + " ", model, now, photo_id))

    def ai_save_answers(self, search_id: int, results: list[tuple[int, str, bool, str]]) -> None:
        """Save (photo id, fingerprint, found, model) for a search. Skips photos deleted and searches forgotten
        while the AI was working."""
        now = time.time()
        with self.transaction():
            for photo_id, fp, found, model in results:
                self.x("INSERT INTO ai_answers(search_id, photo_id, found, fp, model, at) SELECT ?,?,?,?,?,? "
                       "WHERE EXISTS(SELECT 1 FROM photos WHERE id=?) AND EXISTS(SELECT 1 FROM ai_searches WHERE id=?) "
                       "ON CONFLICT(search_id, photo_id) DO UPDATE SET found=excluded.found, fp=excluded.fp, "
                       "model=excluded.model, at=excluded.at",
                       (search_id, photo_id, int(bool(found)), fp, model, now, photo_id, search_id))

    def ai_found(self, search_id: int) -> set[int]:
        """Photos the AI said show this search's thing (answers made from the current file only)."""
        return {r[0] for r in self.q("SELECT a.photo_id FROM ai_answers a JOIN photos p ON p.id=a.photo_id "
                                     "WHERE a.search_id=? AND a.found=1 AND a.fp IS p.fp", (search_id,))}

    def ai_answered(self, search_id: int) -> tuple[set[int], set[int]]:
        """(photos answered YES, photos answered at all) for a search, current answers only."""
        rows = self.q("SELECT a.photo_id, a.found FROM ai_answers a JOIN photos p ON p.id=a.photo_id "
                      "WHERE a.search_id=? AND a.fp IS p.fp", (search_id,))
        return {r[0] for r in rows if r[1]}, {r[0] for r in rows}

    def ai_tag_matches(self, phrase: str) -> set[int]:
        """Photos with a current AI tag containing these whole words ("sweater" finds "red sweater"; a
        trailing s is optional, so "dogs" finds "dog" and the other way round)."""
        phrase = " ".join(phrase.replace("|", " ").lower().split())
        if not phrase:
            return set()
        variants = {phrase, phrase[:-1] if phrase.endswith("s") and len(phrase) > 3 else phrase + "s"}
        esc = [v.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") for v in variants]
        cond = " OR ".join("t.tags LIKE ? ESCAPE '\\'" for _ in esc)
        start = min(esc, key=len)  # both variants begin with it: most tags are ruled out by one look, not two
        return {r[0] for r in self.q(f"SELECT t.photo_id FROM ai_tags t JOIN photos p ON p.id=t.photo_id "
                                     f"WHERE t.fp IS p.fp AND t.tags LIKE ? ESCAPE '\\' AND ({cond})",
                                     [f"% {start}%", *(f"% {e} %" for e in esc)])}

    def ai_photo(self, photo_id: int) -> dict:
        """What the AI said about one photo: tags (None = never tagged), whether the file changed since
        (stale), the model and time, and the look-for answers that are still current."""
        out = {"tags": None, "stale": False, "model": None, "at": None, "answers": []}
        r = self.one("SELECT t.tags, t.model, t.at, (t.fp IS p.fp) AS current FROM ai_tags t "
                     "JOIN photos p ON p.id=t.photo_id WHERE t.photo_id=?", (photo_id,))
        if r is not None:
            out.update(tags=[t.strip() for t in r["tags"].split("|") if t.strip()], stale=not r["current"],
                       model=r["model"], at=r["at"])
        out["answers"] = [(a["text"], bool(a["found"])) for a in self.q(
            "SELECT s.text, a.found FROM ai_answers a JOIN ai_searches s ON s.id=a.search_id "
            "JOIN photos p ON p.id=a.photo_id WHERE a.photo_id=? AND a.fp IS p.fp ORDER BY a.found DESC, s.text",
            (photo_id,))]
        return out

    def ai_stats(self) -> dict:
        r = self.one("""SELECT
            (SELECT COUNT(*) FROM ai_tags t JOIN photos p ON p.id=t.photo_id WHERE t.fp IS p.fp) AS tagged,
            (SELECT COUNT(*) FROM ai_searches) AS searches,
            (SELECT COUNT(*) FROM ai_tags) + (SELECT COUNT(*) FROM ai_answers) AS rows""")
        return dict(r)

    def ai_clear(self) -> None:
        """Forget every AI tag, look-for search and answer."""
        with self.transaction():
            self.x("DELETE FROM ai_tags")
            self.x("DELETE FROM ai_answers")
            self.x("DELETE FROM ai_searches")

    # ---- dates ---------------------------------------------------------------
    # A photo's taken_at is unix seconds; every date search reads it as local time. Photos without a date
    # (taken_at 0 or NULL) match no date. Of a photo the user gave a date only that text counts: taken_at is a made-up
    # moment when a part of the date isn't known.
    @staticmethod
    def _taken(fmt: str) -> str:
        return f"CAST(strftime('{fmt}', taken_at, 'unixepoch', 'localtime') AS INTEGER)"

    def photos_taken(self, years: tuple[int, int] | None = None, month: int | None = None,
                     days: tuple[int, ...] | None = None, before_year: int | None = None) -> set[int]:
        """Ids of the photos taken in ``years`` (first, last, inclusive), in ``month`` (1-12), on one of ``days``
        of the month, and in a year before ``before_year``. Every given condition must hold."""
        def where(part) -> tuple[str, list]:
            sql, params = "", []
            if years is not None:
                sql += f" AND {part('%Y')} BETWEEN ? AND ?"
                params += [min(years), max(years)]
            if month is not None:
                sql += f" AND {part('%m')}=?"
                params.append(month)
            if days:
                sql += f" AND {part('%d')} IN ({','.join('?' * len(days))})"
                params += list(days)
            if before_year is not None:
                sql += f" AND {part('%Y')} < ?"
                params.append(before_year)
            return sql, params

        sql, params = where(self._taken)
        found = {r[0] for r in self.q(
            "SELECT id FROM photos WHERE taken_at IS NOT NULL AND taken_at != 0" + sql, params)}
        given = self._with_given_date()
        if given:
            sql, params = where(self._given)
            found = (found - given) | {r[0] for r in self.q(
                "SELECT id FROM photos WHERE date_user IS NOT NULL" + sql, params)}
        return found

    def _with_given_date(self) -> set[int]:
        """The photos the user gave a date. Taken out afterwards: asking for it in the query itself makes a search of
        the others read every photo's row, or take a fifth longer."""
        return {r[0] for r in self.q("SELECT id FROM photos WHERE date_user IS NOT NULL")}

    @staticmethod
    def _given(fmt: str) -> str:
        """The same part of ``date_user``; 0 when it isn't known."""
        return f"CAST(substr(date_user, {dict(zip(('%Y', '%m', '%d'), ('1, 4', '6, 2', '9, 2')))[fmt]}) AS INTEGER)"

    def on_this_day(self, today: date) -> list[tuple[int, list[tuple[int, str]]]]:
        """Photos taken on today's month and day in an earlier year: [(year, [(photo id, path)])], the latest year
        first and each year's photos newest first. A Feb 29 photo counts for Feb 28 in a year without a Feb 29. A photo
        of which only the year or month is known is never one of them."""
        days = on_this_day_days(today)

        def rows(which: str, part) -> list:
            return self.q(f"SELECT id, path, taken_at, {part('%Y')} AS y FROM photos WHERE {which} AND "
                          f"{part('%m')}=? AND {part('%d')} IN ({','.join('?' * len(days))}) AND {part('%Y')} < ?",
                          [today.month, *days, today.year])

        found, given = rows("taken_at IS NOT NULL AND taken_at != 0", self._taken), self._with_given_date()
        if given:
            found = [r for r in found if r["id"] not in given] + rows("date_user IS NOT NULL", self._given)
        found.sort(key=lambda r: (r["taken_at"], r["id"]), reverse=True)
        out: dict[int, list[tuple[int, str]]] = {}
        for r in found:
            out.setdefault(r["y"], []).append((r["id"], r["path"]))
        return sorted(out.items(), reverse=True)

    def set_dates(self, photo_ids: list[int], date_user: str | None, keep_time: bool = False) -> int:
        """Give photos (and videos) a date: "1987", "1987-06", "1987-06-14" or "1987-06-14T15:30:00", from 1800 up to
        tomorrow. None takes it back, and the file's date counts again. The files are not changed. Returns how many
        photos have another date now. ValueError, with the reason for the user, and nothing changed, for anything else.

        ``keep_time``, with a day without a time: each photo that has a real time of day keeps it (the one in the date
        the user gave it before, or without such a date the one in its file, see OWN_TAKEN); the others get the day
        only."""
        ids = list(dict.fromkeys(photo_ids))
        if date_user is None:
            with self.transaction():
                return self.conn.executemany(
                    f"UPDATE photos SET date_user=NULL, taken_at={TAKEN_BACK}, date_before=NULL WHERE id=? AND "
                    "date_user IS NOT NULL", [(i,) for i in ids]).rowcount if ids else 0
        dates.check(date_user)
        with self.transaction():
            if not keep_time or len(date_user) != 10:
                return self.write_dates([(i, date_user) for i in ids])
            new = []
            for r in self._rows_of(ids, f"id, date_user, {OWN_TAKEN} AS own"):
                own = dates.date_of(r["date_user"], r["own"]) or ""
                new.append((r["id"], date_user + own[10:]))
            return self.write_dates(new)

    def shift_dates(self, photo_ids: list[int], seconds: int) -> Shifted:
        """Move each photo's own date by this many seconds on the clock (negative: earlier) and give it that as the
        user's date: the one the user gave, else the local time of ``taken_at``. Of a photo with only a day, whole days
        move the day. Skipped are photos with only a month or year, or only a day when it isn't whole days, those
        without any date, and those whose date would be before 1800 or after tomorrow. Nothing changes for 0."""
        seconds, skipped = int(seconds), 0
        if not seconds:
            return Shifted(0, 0)
        new = []
        with self.transaction():
            for r in self._rows_of(list(dict.fromkeys(photo_ids)), "id, date_user, taken_at"):
                own = dates.date_of(r["date_user"], r["taken_at"])
                moved = dates.shifted(own, seconds) if own else None
                if moved is None:
                    skipped += 1
                else:
                    new.append((r["id"], moved))
            return Shifted(self.write_dates(new), skipped)

    def write_dates(self, given: list[tuple[int, str]]) -> int:
        """Save (photo id, the user's date) pairs that were checked; returns how many are new. Runs in the caller's
        transaction, if there is one."""
        if not given:
            return 0
        at = {d: dates.sort_time(d) for d in {d for _, d in given}}
        with self.transaction():
            return self.conn.executemany(
                "UPDATE photos SET date_before=CASE WHEN date_user IS NULL THEN COALESCE(taken_at, mtime, 0) "
                "ELSE date_before END, date_user=?1, taken_at=?2 WHERE id=?3 AND date_user IS NOT ?1",
                [(d, at[d], i) for i, d in given]).rowcount

    def _rows_of(self, photo_ids: list[int], cols: str) -> list[sqlite3.Row]:
        return [r for chunk in _chunks(photo_ids, 500) for r in self.q(
            f"SELECT {cols} FROM photos WHERE id IN ({','.join('?' * len(chunk))})", chunk)]

    # ---- ages ----------------------------------------------------------------
    def photos_at_age(self, person_ids: list[int], low: int, high: int,
                      conditions: list[str] | None = None) -> set[int]:
        """Photos with a face (not ignored) of one of these people on which that person can be ``low`` to ``high``
        years old, each by their own birthday; someone without one is on none. Only photos that are ``dated``: the
        file's date on disk says nothing. ``conditions``: what that same face must be like too (``search_faces``)."""
        born = self.birthdays()
        out: set[int] = set()
        for chunk in _chunks([p for p in dict.fromkeys(person_ids) if p in born], 500):
            spans: list = []
            for p in chunk:
                a, b = dates.age_window(born[p], max(0, min(low, high)), max(low, high))
                spans += [p, dates.day_start(a), dates.day_start(b), a.isoformat(), b.isoformat()]
            out |= {r[0] for r in self.q(
                f"WITH span(person, a, b, day_a, day_b) AS (VALUES {','.join(['(?,?,?,?,?)'] * len(chunk))}) "
                "SELECT f.photo_id FROM span CROSS JOIN faces f ON f.person_id=span.person AND f.ignored=0 "
                f"CROSS JOIN photos p ON p.id=f.photo_id WHERE CASE WHEN date_user IS NOT NULL "
                f"THEN {_LAST_DAY} >= day_a AND {_FIRST_DAY} < day_b "
                f"ELSE {FILE_DATED} AND p.taken_at >= a AND p.taken_at < b END"
                + "".join(f" AND ({c})" for c in conditions or ()), spans)}
        return out

    def before_born(self, person_id: int) -> list[int]:
        """The photos of someone that are ``dated`` before the first day they can have been born on, newest first: one
        of the two dates is wrong, or it is someone else. None without a birthday."""
        born = self.birthdays().get(person_id)
        if born is None:
            return []
        day = dates.first_day(born)
        return [r[0] for r in self.q(
            "SELECT p.id FROM photos p WHERE p.id IN (SELECT photo_id FROM faces WHERE person_id=? AND ignored=0) AND "
            f"CASE WHEN date_user IS NOT NULL THEN {_LAST_DAY} < ? ELSE {FILE_DATED} AND taken_at < ? END "
            "ORDER BY p.taken_at DESC, p.id DESC", (person_id, day.isoformat(), dates.day_start(day)))]

    # ---- people together -----------------------------------------------------
    def companions(self, person_id: int, limit: int = 12) -> list[Companion]:
        """The named, not hidden people who share the most photos with this person (highest first). One query:
        the person's photos from ix_faces_person_ignored_photo, the other faces in them from
        ix_faces_photo_ignored_person. Ignored faces count for no one. Two people in one video are only together when
        they are seen at the same time (read from ix_faces_video)."""
        rows = self.q("""
            SELECT p.id, p.name, p.cover_face_id, COUNT(DISTINCT t.photo_id) AS shared
            FROM (SELECT f2.person_id, f1.photo_id
                  FROM faces f1
                  JOIN faces f2 ON f2.photo_id=f1.photo_id AND f2.ignored=0 AND f2.person_id IS NOT NULL
                                AND f2.person_id<>f1.person_id
                  WHERE f1.person_id=?1 AND f1.ignored=0 AND f1.photo_id NOT IN (SELECT id FROM photos WHERE kind=1)
                  UNION ALL
                  SELECT f2.person_id, f1.photo_id
                  FROM faces f1
                  JOIN faces f2 ON f2.photo_id=f1.photo_id AND f2.ignored=0 AND f2.person_id IS NOT NULL
                                AND f2.person_id<>f1.person_id AND f2.from_ms IS NOT NULL
                                AND f2.from_ms<=f1.to_ms AND f1.from_ms<=f2.to_ms
                  WHERE f1.person_id=?1 AND f1.ignored=0 AND f1.from_ms IS NOT NULL
                        AND f1.photo_id IN (SELECT id FROM photos WHERE kind=1)) t
            JOIN people p ON p.id=t.person_id
            WHERE p.name IS NOT NULL AND p.hidden=0
            GROUP BY p.id
            ORDER BY shared DESC, p.name COLLATE NOCASE, p.id
            LIMIT ?2""", (person_id, limit))
        return [Companion(r["id"], r["name"], r["cover_face_id"], r["shared"]) for r in rows]

    # ---- favourites ----------------------------------------------------------
    def set_favorite(self, photo_ids: list[int], on: bool = True) -> int:
        """Mark photos as favourites (or not). All of them or none, if the library is busy. Returns how many
        changed."""
        n = 0
        with self.transaction():
            for chunk in _chunks(list(dict.fromkeys(photo_ids)), 500):
                n += self.x(f"UPDATE photos SET favorite=? WHERE id IN ({','.join('?' * len(chunk))}) "
                            "AND favorite IS NOT ?", [int(on), *chunk, int(on)]).rowcount
        return n

    def toggle_favorites(self, photo_ids: list[int]) -> bool:
        """Favourite these photos, or, when every one already is a favourite, un-favourite them. Returns True when
        they are favourites afterwards."""
        return self.toggle_favorites_counted(photo_ids)[0]

    def toggle_favorites_counted(self, photo_ids: list[int]) -> tuple[bool, int]:
        """toggle_favorites(), and how many photos changed."""
        ids = list(dict.fromkeys(photo_ids))
        with self.transaction():
            total = have = 0
            for chunk in _chunks(ids, 500):
                r = self.one("SELECT COUNT(*), COALESCE(SUM(favorite), 0) FROM photos WHERE id IN "
                             f"({','.join('?' * len(chunk))})", chunk)
                total += r[0]
                have += r[1]
            on = have < total or total == 0
            n = self.set_favorite(ids, on)
        return on, n

    def favorite_ids(self) -> set[int]:
        return {r[0] for r in self.q("SELECT id FROM photos WHERE favorite=1")}

    # ---- albums --------------------------------------------------------------
    _ALBUM_SQL = """
        SELECT t.id, t.name, t.cover, t.n, cp.path AS cover_path FROM (
            SELECT a.id, a.name, a.created_at,
                   COALESCE(CASE WHEN EXISTS(SELECT 1 FROM album_photos x WHERE x.album_id=a.id
                                             AND x.photo_id=a.cover_photo_id) THEN a.cover_photo_id END,
                            (SELECT ap.photo_id FROM album_photos ap JOIN photos p ON p.id=ap.photo_id
                             WHERE ap.album_id=a.id ORDER BY p.taken_at DESC, p.id DESC LIMIT 1)) AS cover,
                   (SELECT COUNT(*) FROM album_photos ap WHERE ap.album_id=a.id) AS n
            FROM albums a) t
        LEFT JOIN photos cp ON cp.id=t.cover """

    @staticmethod
    def _album(r) -> Album:
        return Album(r["id"], r["name"], r["cover"], r["cover_path"], r["n"])

    @staticmethod
    def album_name(name: str) -> str:
        """How an album name is kept: spaces trimmed and collapsed."""
        return " ".join((name or "").split())

    def albums(self) -> list[Album]:
        return [self._album(r) for r in self.q(self._ALBUM_SQL + "ORDER BY t.name COLLATE NOCASE, t.id")]

    def album(self, album_id: int) -> Album | None:
        r = self.one(self._ALBUM_SQL + "WHERE t.id=?", (album_id,))
        return self._album(r) if r else None

    def album_by_name(self, name: str) -> Album | None:
        """The album with this name, ignoring upper and lower case (any language, not just ASCII)."""
        want = self.album_name(name).casefold()
        if not want:
            return None
        r = next((r for r in self._album_names() if r["name"].casefold() == want), None)
        return self.album(r["id"]) if r else None

    def _album_names(self) -> list[sqlite3.Row]:
        return self.q("SELECT id, name FROM albums ORDER BY name COLLATE NOCASE, id")

    def search_words(self) -> tuple[set[str], set[str], list[str]]:
        """What the search box offers: the names of people, earlier AI searches and albums (no counts or covers)."""
        return ({p.name for p in self.named_people()}, {r[0] for r in self.q("SELECT text FROM ai_searches")},
                [r["name"] for r in self._album_names()])

    def create_album(self, name: str) -> int:
        name = self.album_name(name)
        if not name:
            raise ValueError("An album needs a name.")
        try:
            return self.x("INSERT INTO albums(name, created_at) VALUES(?,?)", (name, time.time())).lastrowid
        except sqlite3.IntegrityError as e:
            if "UNIQUE" in str(e):
                raise AlbumNameTaken(name) from e
            raise

    def rename_album(self, album_id: int, name: str) -> None:
        name = self.album_name(name)
        if not name:
            raise ValueError("An album needs a name.")
        with self.transaction():
            if self.one("SELECT 1 FROM albums WHERE id=?", (album_id,)) is None:
                raise AlbumGone(album_id)
            try:
                self.x("UPDATE albums SET name=? WHERE id=?", (name, album_id))
            except sqlite3.IntegrityError as e:
                if "UNIQUE" in str(e):
                    raise AlbumNameTaken(name) from e
                raise

    def delete_album(self, album_id: int) -> None:
        """Delete an album. Its photos stay in the library and on disk: only the links go."""
        self.x("DELETE FROM albums WHERE id=?", (album_id,))

    def album_photos(self, album_id: int) -> list[Photo]:
        """The photos in an album, newest first."""
        return [_photo(r) for r in self.q(
            f"SELECT {PHOTO_COLS} FROM album_photos ap "
            "JOIN photos ON photos.id=ap.photo_id WHERE ap.album_id=? ORDER BY taken_at DESC, photos.id DESC",
            (album_id,))]

    def album_photo_ids(self, album_id: int) -> set[int]:
        return {r[0] for r in self.q("SELECT photo_id FROM album_photos WHERE album_id=?", (album_id,))}

    def add_to_album(self, album_id: int, photo_ids: list[int]) -> int:
        """Put photos in an album; one that is already in it stays as it is. Returns how many were added."""
        added = 0
        with self.transaction():
            if self.one("SELECT 1 FROM albums WHERE id=?", (album_id,)) is None:
                raise AlbumGone(album_id)
            now = time.time()
            for chunk in _chunks(list(dict.fromkeys(photo_ids)), 500):
                added += self.x("INSERT OR IGNORE INTO album_photos(album_id, photo_id, added_at) "
                                f"SELECT ?, id, ? FROM photos WHERE id IN ({','.join('?' * len(chunk))})",
                                [album_id, now, *chunk]).rowcount
        return added

    def remove_from_album(self, album_id: int, photo_ids: list[int]) -> None:
        """Take photos out of an album (they stay in the library). A removed cover photo stops being the cover."""
        with self.transaction():
            for chunk in _chunks(list(dict.fromkeys(photo_ids)), 500):
                marks = ",".join("?" * len(chunk))
                self.x(f"DELETE FROM album_photos WHERE album_id=? AND photo_id IN ({marks})", [album_id, *chunk])
                self.x(f"UPDATE albums SET cover_photo_id=NULL WHERE id=? AND cover_photo_id IN ({marks})",
                       [album_id, *chunk])

    def set_album_cover(self, album_id: int, photo_id: int) -> None:
        """Use a photo of the album as its cover (a photo that is not in the album is ignored)."""
        self.x("UPDATE albums SET cover_photo_id=? WHERE id=? AND EXISTS("
               "SELECT 1 FROM album_photos WHERE album_id=? AND photo_id=?)",
               (photo_id, album_id, album_id, photo_id))


# The date in the file is known, and there is one.
FILE_DATED = "(date_file IS NOT NULL AND date_fp IS COALESCE(fp, ''))"
# taken_at of a photo with a date_user when the user takes that date back.
TAKEN_BACK = f"COALESCE(CASE WHEN {FILE_DATED} THEN date_file END, date_before, mtime)"
# The moment a photo without a date_user has from its file, NULL: none that is known. Until the file's date is read
# (after an update, or on a drive that is away) that is taken_at, when it isn't just the file's date on disk. Not of a
# file that changed and wasn't read again: that is still the old one's.
OWN_TAKEN = (f"CASE WHEN {FILE_DATED} THEN date_file WHEN date_fp IS NOT COALESCE(fp, '') AND taken_at IS NOT mtime "
             "AND (faces_done=1 OR meta_done=1) THEN taken_at END")
# What a Photo is made of; no other table these queries join has columns of these names, except "id".
PHOTO_COLS = ("photos.id, path, taken_at, width, height, size, favorite, kind, duration_ms, date_user, "
               f"(date_user IS NOT NULL OR {FILE_DATED}) AS dated")
# The first and last day a date_user can be. June 31 will do: it is only compared with real days.
_FIRST_DAY = "substr(date_user || '-01-01', 1, 10)"
_LAST_DAY = "substr(date_user || CASE length(date_user) WHEN 4 THEN '-12-31' ELSE '-31' END, 1, 10)"


def _photo(r) -> Photo:
    return Photo(r["id"], r["path"], r["taken_at"] or 0, r["width"] or 0, r["height"] or 0, r["size"] or 0,
                 bool(r["favorite"]), r["kind"], r["duration_ms"], r["date_user"], bool(r["dated"]))


class _Tx:
    def __init__(self, conn: sqlite3.Connection, db: "Database | None" = None):
        self.conn = conn
        self.db = db
        self.nested = False

    def __enter__(self):
        if self.conn.in_transaction:
            self.nested = True
        else:
            self.conn.execute("BEGIN IMMEDIATE")
            if self.db is not None:
                self.db._tx_hooks = []
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.nested:
            return False
        hooks = self.db._tx_hooks if self.db is not None else []
        if self.db is not None:
            self.db._tx_hooks = []
        if exc_type is None:
            try:
                self.conn.execute("COMMIT")
            except sqlite3.Error:
                # Never leave the transaction open: every later write would join it and never be saved.
                if self.conn.in_transaction:
                    self.conn.execute("ROLLBACK")
                _run_hooks(hooks, 1)
                raise
            _run_hooks(hooks, 0)
        else:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            _run_hooks(hooks, 1)
        return False


def _run_hooks(hooks: list, which: int) -> None:
    for pair in hooks:
        fn = pair[which]
        if fn is not None:
            try:
                fn()
            except Exception:  # noqa: BLE001 - file tidying must never turn a saved edit into an error
                pass


# What refers to the rows of each id table (upgrade_ids seeds the next id above all of them).
_ID_REFERENCES = {
    "photos": (("faces", "photo_id"), ("album_photos", "photo_id"), ("albums", "cover_photo_id"),
               ("ai_tags", "photo_id"), ("ai_answers", "photo_id"), ("dup_dismissed", "a"), ("dup_dismissed", "b"),
               ("recycle_guards", "photo_id"), ("recycle_guards", "keeper_id"), ("video_state", "photo_id")),
    "people": (("faces", "person_id"), ("rejections", "person_id")),
    "faces": (("rejections", "face_id"), ("people", "cover_face_id"), ("not_same", "a"), ("not_same", "b")),
    "albums": (("album_photos", "album_id"),),
}


REFUSED_KEY = "undo_upgrade_refused"  # settings: why the id rebuild was refused for good (for the Undo button)


def backup_path(library: Path | str) -> Path:
    return Path(library).with_name("library-before-1.10.0.db")


def fresh_backup_path(library: Path | str) -> Path:
    return Path(library).with_name("library-before-1.10.0-2.db")


def backup_before_rebuild(library: Path | str) -> None:
    """The copies kept before the id rebuild runs: library-before-1.10.0.db, the oldest, never overwritten;
    when it is from an earlier try that didn't finish, also a fresh library-before-1.10.0-2.db (overwritten by
    a later try: the first copy stays the oldest). Read through its own connection: in WAL mode it sees the
    library as it is before the rebuild, even while the caller holds the write lock."""
    if not backup_library(library, backup_path(library)):
        backup_library(library, fresh_backup_path(library), overwrite=True)


class LibraryBusy(Exception):
    """Another program kept the library locked for longer than RulZ waits at startup."""


BUSY_WAIT = 30.0  # seconds the startup check and copy wait for a library another program has locked


def library_needs_id_upgrade(library: Path | str) -> bool:
    """Read with a plain connection (nothing is created or migrated): a library made before 1.10.0, whose id
    tables still hand out the ids of deleted rows. False for a new or missing library. LibraryBusy if another
    program keeps it locked for longer than BUSY_WAIT."""
    if not Path(library).exists():
        return False
    try:
        return _needs_id_upgrade(library)
    except sqlite3.OperationalError as e:
        if "locked" in str(e) or "busy" in str(e):
            raise LibraryBusy(str(e)) from e
        raise


def _needs_id_upgrade(library) -> bool:
    c = sqlite3.connect(str(library), timeout=BUSY_WAIT)
    try:
        rows = dict(c.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name IN "
                              "('photos', 'people', 'faces', 'albums')"))
    finally:
        c.close()
    return any(not re.search(r"\bAUTOINCREMENT\b", sql or "", re.I) for sql in rows.values())


def backup_library(library: Path | str, dest: Path | str, overwrite: bool = False) -> bool:
    """A consistent copy of the library with SQLite's backup API (a file copy could miss what is still in the
    write-ahead log), through a plain connection. Written to a temporary file first; temporary files a crashed
    earlier try left behind are removed. A copy that is already there is not overwritten (returns False)
    unless ``overwrite``. LibraryBusy if another program keeps the library locked for longer than BUSY_WAIT."""
    dest = Path(dest)
    for pattern in (f"{dest.name}.*.part", f"{dest.name}.*.part-journal"):
        for stale in dest.parent.glob(pattern):
            _unlink(stale)
    if dest.exists() and not overwrite:
        return False
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        src = sqlite3.connect(str(library), timeout=BUSY_WAIT)
        try:
            out = sqlite3.connect(str(tmp))
            try:
                src.backup(out)
            except sqlite3.OperationalError as e:
                if "locked" in str(e) or "busy" in str(e):
                    raise LibraryBusy(str(e)) from e
                raise
            finally:
                out.close()
        finally:
            src.close()
        os.replace(tmp, dest)
    finally:
        _unlink(tmp)
        _unlink(tmp.with_name(tmp.name + "-journal"))
    return True


def _column_kind(row) -> tuple:
    """(name, declared type, hidden) of a PRAGMA table_xinfo row."""
    return row[1], (row[2] or "").upper(), row[6]


def _highest_file_id(folder: str | None) -> int:
    """The highest id among the crop or thumbnail files (``faces``, ``thumbs``) in the library's folder."""
    if folder is None:
        return 0
    top = 0
    root = config.data_dir() / folder
    try:
        subs = list(os.scandir(root))
    except OSError:
        return 0
    for sub in subs:
        if not sub.is_dir():
            continue
        try:
            for f in os.scandir(sub.path):
                stem = f.name.split(".", 1)[0]
                if stem.isdigit():
                    top = max(top, int(stem))
        except OSError:
            pass
    return top


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass
