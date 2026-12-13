"""SQLite storage for folders, photos, faces and people.

Every thread opens its own ``Database``; the file is in WAL mode so the UI can
read while the background scanner writes.
"""
from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import attributes, config

if TYPE_CHECKING:
    from .faces import DetectedFace, FaceAttrs

SCHEMA = """
CREATE TABLE IF NOT EXISTS folders(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    added_at REAL
);
CREATE TABLE IF NOT EXISTS photos(
    id INTEGER PRIMARY KEY,
    folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT UNIQUE NOT NULL,
    size INTEGER,
    mtime REAL,
    fp TEXT,
    width INTEGER,
    height INTEGER,
    taken_at REAL,
    faces_done INTEGER NOT NULL DEFAULT 0,
    error TEXT
);
CREATE TABLE IF NOT EXISTS people(
    id INTEGER PRIMARY KEY,
    name TEXT,
    cover_face_id INTEGER,
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY,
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
    body_done INTEGER NOT NULL DEFAULT 1     -- 0: added before body poses existed, needs analysis
);
CREATE TABLE IF NOT EXISTS rejections(
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    PRIMARY KEY(face_id, person_id)
);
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
"""

# Columns added after the first release: (name, definition). Existing faces get attrs_done=0.
MIGRATIONS = [
    ("expression", "TEXT"), ("expr_conf", "REAL"), ("yaw", "REAL"), ("pitch", "REAL"), ("roll", "REAL"),
    ("attrs_done", "INTEGER NOT NULL DEFAULT 0"),
    ("pose", "TEXT"), ("arms_up", "INTEGER"), ("body_done", "INTEGER NOT NULL DEFAULT 0"),
]


@dataclass
class Photo:
    id: int
    path: str
    taken_at: float
    width: int
    height: int
    size: int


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

    @property
    def display_name(self) -> str:
        return self.name or "Unnamed"


class PersonGone(Exception):
    """The person an edit refers to was merged, ungrouped or regrouped away since the screen was drawn."""


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


class Database:
    def __init__(self, path: Path | str | None = None, timeout: float = 30):
        # The UI passes a short timeout: a click should fail with a message, not freeze the window.
        self.path = str(path or config.db_path())
        self.conn = sqlite3.connect(self.path, timeout=timeout, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        have = {r[1] for r in self.conn.execute("PRAGMA table_info(faces)")}
        for name, definition in MIGRATIONS:
            if name not in have:
                try:
                    self.conn.execute(f"ALTER TABLE faces ADD COLUMN {name} {definition}")
                except sqlite3.OperationalError as e:
                    # The UI and the scanner open the library at the same moment on startup: the other
                    # one may have just added it.
                    if "duplicate column" not in str(e).lower():
                        raise

    def close(self):
        self.conn.close()

    # ---- helpers -------------------------------------------------------------
    def q(self, sql: str, params=()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, params).fetchall()

    def one(self, sql: str, params=()):
        return self.conn.execute(sql, params).fetchone()

    def x(self, sql: str, params=()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)

    def transaction(self):
        return _Tx(self.conn)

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
        """Delete photos with their faces, thumbnails and crops; returns the deleted (photo ids, face ids)."""
        if not photo_ids:
            return [], []
        face_ids: list[int] = []
        with self.transaction():
            for chunk in _chunks(photo_ids, 500):
                marks = ",".join("?" * len(chunk))
                face_ids += [r[0] for r in self.q(f"SELECT id FROM faces WHERE photo_id IN ({marks})", chunk)]
                self.x(f"DELETE FROM photos WHERE id IN ({marks})", chunk)
        # The files go after the commit, in short locked chunks, so thousands of deletes never hold the write
        # lock for long. SQLite hands the highest deleted ids to the next new rows: a chunk skips ids the other
        # connection has reused (a face tagged in the viewer keeps its new crop), and the lock keeps a new row
        # from taking one between that check and the delete.
        for table, ids, path_of in (("photos", photo_ids, config.thumb_path), ("faces", face_ids, config.face_crop_path)):
            for chunk in _chunks(ids, 200):
                with self.transaction():
                    reused = self._existing(table, chunk)
                    for i in chunk:
                        if i not in reused:
                            _unlink(path_of(i))
        return photo_ids, face_ids

    def _existing(self, table: str, ids: list[int]) -> set[int]:
        return {r[0] for r in self.q(f"SELECT id FROM {table} WHERE id IN ({','.join('?' * len(ids))})", ids)}

    def photos(self, person_ids: list[int] | None = None) -> list[Photo]:
        """All photos newest first; optionally only photos containing *all* given people."""
        sql = "SELECT id, path, taken_at, width, height, size FROM photos"
        params: list = []
        if person_ids:
            # IN-subqueries walk only that person's faces (ix_faces_person_photo). A correlated EXISTS let
            # SQLite rescan all of a person's faces once per photo, which took minutes for big libraries.
            sql += " WHERE " + " AND ".join(
                "id IN (SELECT photo_id FROM faces WHERE person_id=? AND ignored=0)" for _ in person_ids)
            params += list(person_ids)
        sql += " ORDER BY taken_at DESC, id DESC"
        return [Photo(r["id"], r["path"], r["taken_at"] or 0, r["width"] or 0, r["height"] or 0, r["size"] or 0)
                for r in self.q(sql, params)]

    def photo(self, photo_id: int) -> Photo | None:
        r = self.one("SELECT id, path, taken_at, width, height, size FROM photos WHERE id=?", (photo_id,))
        return Photo(r["id"], r["path"], r["taken_at"] or 0, r["width"] or 0, r["height"] or 0, r["size"] or 0) if r else None

    def stats(self) -> dict:
        r = self.one("""SELECT
            (SELECT COUNT(*) FROM photos) AS photos,
            (SELECT COUNT(*) FROM photos WHERE faces_done=0) AS pending,
            (SELECT COUNT(*) FROM faces WHERE ignored=0) AS faces,
            (SELECT COUNT(*) FROM people) AS people,
            (SELECT COUNT(*) FROM people WHERE name IS NOT NULL) AS named""")
        return dict(r)

    # ---- faces ---------------------------------------------------------------
    _FACE_COLS = ("f.id, f.photo_id, f.x, f.y, f.w, f.h, f.score, f.person_id, p.name AS person_name, "
                  "f.assigned_by, f.manual, f.expression, f.yaw, f.pitch, f.roll, f.pose, f.arms_up")
    _FACE_SQL = f"SELECT {_FACE_COLS} FROM faces f LEFT JOIN people p ON p.id=f.person_id "

    @staticmethod
    def _face(r) -> Face:
        return Face(r["id"], r["photo_id"], r["x"], r["y"], r["w"], r["h"], r["score"] or 0,
                    r["person_id"], r["person_name"], r["assigned_by"], r["manual"],
                    r["expression"], r["yaw"], r["pitch"], r["roll"], r["pose"], bool(r["arms_up"]))

    def faces_in_photo(self, photo_id: int) -> list[Face]:
        return [self._face(r) for r in self.q(self._FACE_SQL + "WHERE f.photo_id=? AND f.ignored=0 ORDER BY f.x",
                                               (photo_id,))]

    def faces_of_person(self, person_id: int) -> list[tuple[Face, float]]:
        rows = self.q(f"SELECT {self._FACE_COLS}, ph.taken_at FROM faces f JOIN photos ph ON ph.id=f.photo_id "
                      "LEFT JOIN people p ON p.id=f.person_id WHERE f.person_id=? AND f.ignored=0 "
                      "ORDER BY ph.taken_at DESC, f.id DESC", (person_id,))
        return [(self._face(r), r["taken_at"] or 0) for r in rows]

    def face(self, face_id: int) -> Face | None:
        r = self.one(self._FACE_SQL + "WHERE f.id=?", (face_id,))
        return self._face(r) if r else None

    def insert_face(self, photo_id: int, face: "DetectedFace", manual: bool = False) -> int:
        a = face.attrs
        cur = self.x("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, manual, expression, expr_conf, "
                     "yaw, pitch, roll, attrs_done, pose, arms_up, body_done) "
                     "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?,1)",
                     (photo_id, *map(float, face.box), float(face.score), to_blob(face.embedding), int(manual),
                      a.expression, a.expr_conf, a.yaw, a.pitch, a.roll, a.pose, int(a.arms_up)))
        return cur.lastrowid

    def delete_faces(self, face_ids: list[int]) -> None:
        """Delete faces and their crop files."""
        with self.transaction():
            for chunk in _chunks(face_ids, 500):
                self.x(f"DELETE FROM faces WHERE id IN ({','.join('?' * len(chunk))})", chunk)
            # Unlinked while the write lock is held, so no new face can reuse an id (and its file) meanwhile.
            for fid in face_ids:
                _unlink(config.face_crop_path(fid))

    def clear_photo_faces(self, photo_id: int) -> None:
        """Delete every face of a photo, crop files included."""
        with self.transaction():
            self.delete_faces([r[0] for r in self.q("SELECT id FROM faces WHERE photo_id=?", (photo_id,))])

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
        sql = "SELECT DISTINCT photo_id FROM faces WHERE ignored=0"
        params: list = []
        if person_ids is not None:
            sql += f" AND person_id IN ({','.join('?' * len(person_ids))})"
            params += person_ids
        for c in conditions:
            sql += f" AND ({c})"
        return {r[0] for r in self.q(sql, params)}

    def embeddings(self, where: str, params=()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (face_ids, person_ids (-1 for none), embeddings[N,128]) for faces matching ``where``."""
        rows = self.q(f"SELECT id, person_id, embedding FROM faces WHERE embedding IS NOT NULL AND ignored=0 AND {where}",
                      params)
        if not rows:
            return np.empty(0, np.int64), np.empty(0, np.int64), np.empty((0, 128), np.float32)
        ids = np.fromiter((r[0] for r in rows), np.int64, len(rows))
        pids = np.fromiter((r[1] if r[1] is not None else -1 for r in rows), np.int64, len(rows))
        # One buffer instead of one array per face: grouping reads every face's embedding on each pass.
        embs = np.frombuffer(b"".join(r[2] for r in rows), np.float32).reshape(len(rows), -1)
        return ids, pids, embs

    # ---- people --------------------------------------------------------------
    def people(self, include_hidden: bool = False) -> list[Person]:
        rows = self.q("""
            SELECT p.id, p.name, p.cover_face_id, p.hidden,
                   COUNT(DISTINCT f.photo_id) AS photos, COUNT(f.id) AS faces
            FROM people p JOIN faces f ON f.person_id=p.id AND f.ignored=0
            """ + ("" if include_hidden else "WHERE p.hidden=0 ") + """
            GROUP BY p.id
            ORDER BY (p.name IS NULL), photos DESC, p.name COLLATE NOCASE""")
        return [Person(r["id"], r["name"], r["cover_face_id"], bool(r["hidden"]), r["photos"], r["faces"])
                for r in rows]

    def person(self, person_id: int) -> Person | None:
        r = self.one("""SELECT p.id, p.name, p.cover_face_id, p.hidden, c.photos, c.faces
                   FROM people p, (SELECT COUNT(DISTINCT photo_id) AS photos, COUNT(*) AS faces
                                   FROM faces WHERE person_id=? AND ignored=0) c
                   WHERE p.id=?""", (person_id, person_id))
        return Person(r["id"], r["name"], r["cover_face_id"], bool(r["hidden"]), r["photos"], r["faces"]) if r else None

    def person_by_name(self, name: str) -> Person | None:
        r = self.one("SELECT id FROM people WHERE name=? COLLATE NOCASE", (name.strip(),))
        return self.person(r[0]) if r else None

    def create_person(self, name: str | None = None) -> int:
        name = name.strip() if name else None
        return self.x("INSERT INTO people(name, created_at) VALUES(?,?)", (name or None, time.time())).lastrowid

    def rename_person(self, person_id: int, name: str | None) -> None:
        name = name.strip() if name else None
        self.x("UPDATE people SET name=? WHERE id=?", (name or None, person_id))

    def set_hidden(self, person_id: int, hidden: bool) -> None:
        self.x("UPDATE people SET hidden=? WHERE id=?", (int(hidden), person_id))

    def set_cover(self, person_id: int, face_id: int) -> None:
        self.x("UPDATE people SET cover_face_id=? WHERE id=?", (face_id, person_id))

    def merge_people(self, source_ids: list[int], target_id: int) -> None:
        with self.transaction():
            for sid in source_ids:
                if sid == target_id:
                    continue
                self.x("UPDATE faces SET person_id=? WHERE person_id=?", (target_id, sid))
                self.x("INSERT OR IGNORE INTO rejections(face_id, person_id) "
                       "SELECT face_id, ? FROM rejections WHERE person_id=?", (target_id, sid))
                # A face rejected from the source but now in the target would contradict itself.
                self.x("DELETE FROM rejections WHERE person_id=? AND face_id IN "
                       "(SELECT id FROM faces WHERE person_id=?)", (target_id, target_id))
                self.x("DELETE FROM people WHERE id=?", (sid,))

    def ungroup_person(self, person_id: int) -> None:
        """Dissolve a group: its faces become unassigned and will not be auto-regrouped together."""
        with self.transaction():
            self.x("UPDATE faces SET person_id=NULL, assigned_by='user' WHERE person_id=?", (person_id,))
            self.x("DELETE FROM people WHERE id=?", (person_id,))

    # The correction methods below run as one transaction each (cleanup included), so a click that hits a
    # busy library saves all of it or none of it. Faces deleted by a rescan since the screen was drawn are
    # skipped rather than failing the whole batch.
    def assign_faces(self, face_ids: list[int], person_id: int) -> None:
        """User correction: these faces belong to ``person_id``."""
        with self.transaction():
            if self.one("SELECT 1 FROM people WHERE id=?", (person_id,)) is None:
                raise PersonGone(person_id)
            for fid in face_ids:
                row = self.one("SELECT person_id FROM faces WHERE id=?", (fid,))
                if row is None:
                    continue
                old = row[0]
                if old is not None and old != person_id:
                    self.x("INSERT OR IGNORE INTO rejections(face_id, person_id) VALUES(?,?)", (fid, old))
                self.x("DELETE FROM rejections WHERE face_id=? AND person_id=?", (fid, person_id))
                self.x("UPDATE faces SET person_id=?, assigned_by='user', ignored=0 WHERE id=?", (person_id, fid))
            self.cleanup_people()

    def unassign_faces(self, face_ids: list[int]) -> None:
        """User correction: these faces are *not* the person they are currently assigned to."""
        with self.transaction():
            for fid in face_ids:
                row = self.one("SELECT person_id FROM faces WHERE id=?", (fid,))
                if row is None:
                    continue
                if row[0] is not None:
                    self.x("INSERT OR IGNORE INTO rejections(face_id, person_id) VALUES(?,?)", (fid, row[0]))
                self.x("UPDATE faces SET person_id=NULL, assigned_by='user' WHERE id=?", (fid,))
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
            self.cleanup_people()

    def cleanup_people(self) -> None:
        """Delete unnamed people with no faces and fix stale cover faces."""
        self.x("DELETE FROM people WHERE name IS NULL AND NOT EXISTS("
               "SELECT 1 FROM faces f WHERE f.person_id=people.id AND f.ignored=0)")
        self.x("UPDATE people SET cover_face_id=NULL WHERE cover_face_id IS NOT NULL AND NOT EXISTS("
               "SELECT 1 FROM faces f WHERE f.id=people.cover_face_id AND f.person_id=people.id AND f.ignored=0)")
        self.x("""UPDATE people SET cover_face_id=(
                    SELECT f.id FROM faces f WHERE f.person_id=people.id AND f.ignored=0
                    ORDER BY (f.assigned_by='user') DESC, f.score * f.w * f.h DESC LIMIT 1)
                  WHERE cover_face_id IS NULL""")

    def rejected_pairs(self) -> set[tuple[int, int]]:
        return {(r[0], r[1]) for r in self.q("SELECT face_id, person_id FROM rejections")}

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
        sql = f"SELECT p.id, p.path, p.fp FROM photos p {join} WHERE p.error IS NULL"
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
        sql = f"SELECT COUNT(*) FROM photos p {join} WHERE p.error IS NULL"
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
        return {r[0] for r in self.q(f"SELECT t.photo_id FROM ai_tags t JOIN photos p ON p.id=t.photo_id "
                                     f"WHERE t.fp IS p.fp AND ({cond})", [f"% {e} %" for e in esc])}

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


class _Tx:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.nested = False

    def __enter__(self):
        if self.conn.in_transaction:
            self.nested = True
        else:
            self.conn.execute("BEGIN IMMEDIATE")
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.nested:
            return False
        if exc_type is None:
            try:
                self.conn.execute("COMMIT")
            except sqlite3.Error:
                # Never leave the transaction open: every later write would join it and never be saved.
                if self.conn.in_transaction:
                    self.conn.execute("ROLLBACK")
                raise
        elif self.conn.in_transaction:
            self.conn.execute("ROLLBACK")
        return False


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass
