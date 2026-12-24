"""Undo for the user's own edits of people, faces, favourites, dates and albums.

How it records: ``enable_undo()`` puts TEMP triggers on the UI's connection only (a TEMP trigger exists only on
the connection that made it), so the scanner and the background jobs, which open their own connections, are never
recorded. The triggers fire only while a step is open (``undoable()``), and log each changed row into
``undo_changes`` (table, insert / update / delete, key) with one ``undo_values`` row per column (old, new). The
value columns have no type, so a face embedding (BLOB), a REAL or a NULL is kept exactly as it was.

How it undoes: in one BEGIN IMMEDIATE transaction, the step's changes are walked newest first. Each is checked
against the row as it is now (an update: the changed columns still hold the step's values; an insert: the row is
still there as inserted and nothing else points at it; a delete: the key is still free) and reversed right away,
so the next one is checked against the state the step left it in. One failed check rolls everything back: the
step and every older one are cleared (they can't be undone in order any more), and nothing is partly undone.
Runs of like changes (same table, kind and columns, no row twice) are checked and reversed as one SQL statement;
if a run doesn't match exactly, the whole undo is walked again change by change for the exact reason.

Undo is only turned on for a library whose photos, people, faces and albums are AUTOINCREMENT tables (see
Database.upgrade_ids): there a deleted row's id is never given to a new row, so a logged key always means the
same row.

Of a photo only the favourite mark and the date the user gave (``date_user``) are logged. ``taken_at`` is worked out
from the date, so it is worked out again after an undo and not put back: the file can have been read anew since.
"""
from __future__ import annotations

import os
import re
import shutil
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from . import config, dates

UNDO_LIMIT = 50

# Recorded tables and the columns that identify a row.
UNDO_KEYS = {
    "people": ("id",),
    "faces": ("id",),
    "rejections": ("face_id", "person_id"),
    "not_same": ("a", "b"),
    "albums": ("id",),
    "album_photos": ("album_id", "photo_id"),
    "photos": ("id",),          # only changes of PHOTO_COLUMNS are recorded
}
PHOTO_COLUMNS = ["favorite", "date_user"]

# Rows that point at a row of these tables. Deleting a row another edit points at would lose that edit.
_REFERENCES = {
    "people": (("faces", "person_id"), ("rejections", "person_id")),
    "faces": (("rejections", "face_id"), ("people", "cover_face_id"), ("not_same", "a"), ("not_same", "b")),
    "albums": (("album_photos", "album_id"),),
}

# Why an undo was refused, in plain words (shown after "the library changed since then").
REASON_CHANGED = "something in these photos, people, faces or albums was changed since"
REASON_GONE = "some of these photos or faces were changed or removed since"
REASON_ADDED = "faces or photos were added to it since"
REASON_TAKEN = "a new face, person or album has taken its place"
REASON_PARENT = "a photo, person or face it refers to was removed since"
REASON_VERSION = "RulZ was updated since"


class _NoStep(Exception):
    """The step was cleared (by a regroup or folder removal on the scan thread) before the undo got the lock."""


class _Changed(Exception):
    """The step to undo is no longer the newest (the history changed since the user chose it)."""


class _Refused(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class UndoResult:
    status: str                      # "done", "refused", "busy", "changed" or "empty"
    label: str = ""
    reason: str = ""
    cleared: int = 0                 # older steps cleared with a refused one
    faces: list[int] = field(default_factory=list)   # face ids whose crop file was restored or removed


def step_label(label: str | None) -> str:
    return label or "Edit"


class Step:
    """The open step: its label can be set once it is known (e.g. after a dialog)."""

    def __init__(self, db):
        self._db = db
        self.dropped = False

    @property
    def label(self) -> str | None:
        return self._db._undo_label

    @label.setter
    def label(self, text: str | None) -> None:
        self._db._set_undo_label(text)

    def drop(self) -> None:
        """Forget this step at its close: for an edit taken back by the user (a tagged face whose name dialog was
        cancelled is deleted again), which would otherwise leave a step that does nothing."""
        self.dropped = True


class _JoinedStep:
    """What an inner ``undoable`` gets: it joined another edit's step, which holds more than this edit, so it
    can neither name that step nor drop it."""

    def __init__(self, outer: Step | None):
        self._outer = outer

    @property
    def label(self) -> str | None:
        return self._outer.label if self._outer is not None else None

    @label.setter
    def label(self, text: str | None) -> None:
        pass

    def drop(self) -> None:
        pass


class CropKeepFailed(Exception):
    """A deleted face's picture couldn't be kept for an undo, so the delete was not made."""


class _Slow(Exception):
    """A batch of changes didn't reverse exactly: the undo is walked again change by change, for the reason."""


# Tables whose ids must never be handed out again for the undo to be safe (see Database.upgrade_ids).
ID_TABLES = ("photos", "people", "faces", "albums")


class UndoMixin:
    """Mixed into Database. ``conn`` is its sqlite3 connection."""

    _undo_enabled = False
    _undo_depth = 0
    _undo_label: str | None = None
    _undo_step_obj: Step | None = None
    undo_unavailable: str | None = None   # why undo is off for this library (shown on the Undo button)
    on_step_recorded = None           # callable(step_id, label) after a step was recorded (the UI's toast)

    # ---- setup ----------------------------------------------------------------
    def enable_undo(self) -> bool:
        """Record this connection's edits made inside ``undoable()``. Called by the UI for its own connection only.
        False (and ``undo_unavailable`` says why) when the library still hands out the ids of deleted rows
        again: a logged change could then be matched against an unrelated new row, so undo stays off."""
        if not self.ids_never_reused():
            try:
                refused = self.get_setting("undo_upgrade_refused")  # db.REFUSED_KEY: a lasting reason
            except sqlite3.Error:
                refused = None
            self.undo_unavailable = (
                f"Undo isn't available for this library: it couldn't be updated for it safely ({refused})."
                if refused else "Undo is off: your library couldn't be updated for it. Restart RulZ to try again.")
            return False
        self.undo_unavailable = None
        c = self.conn
        c.execute("DROP TABLE IF EXISTS temp.undo_state")
        c.execute("CREATE TEMP TABLE undo_state(active INTEGER NOT NULL, step INTEGER, label TEXT, at REAL, "
                  "ver TEXT, chg INTEGER)")
        c.execute("INSERT INTO temp.undo_state(active) VALUES(0)")
        for table in UNDO_KEYS:
            cols = [r[1] for r in c.execute(f"PRAGMA main.table_info({table})")]
            for sql in _trigger_sql(table, cols):
                c.execute(sql)
        self._undo_enabled = True
        try:
            self._undo_maintenance()
        except sqlite3.OperationalError:  # a busy library at startup: tidy up next time
            pass
        return True

    def ids_never_reused(self) -> bool:
        """True when people, faces, photos and albums are AUTOINCREMENT tables (a deleted row's id is never
        handed to a new row)."""
        rows = dict(self.q("SELECT name, sql FROM main.sqlite_master WHERE type='table' AND name IN "
                           f"({','.join('?' * len(ID_TABLES))})", ID_TABLES))
        return all(_autoincrement(rows.get(t)) for t in ID_TABLES)

    def _undo_maintenance(self) -> None:
        """At startup: clear a history made by another version (a restored row would lack the columns a later
        release added), drop log rows of steps that are gone, keep the newest 50, and finish or tidy the crop
        files of steps that are gone. Cheap: the log is read through its step index, never scanned whole."""
        if self.one("SELECT 1 FROM undo_steps WHERE app_version IS NOT ? LIMIT 1", (config.APP_VERSION,)):
            self.clear_undo_history()
        live = {r[0] for r in self.q("SELECT id FROM undo_steps")}
        orphans: list[int] = []
        sid = None
        for _ in range(10_000):  # the distinct step ids of the log, one index lookup each
            r = self.one("SELECT MIN(step_id) FROM undo_changes" + ("" if sid is None else " WHERE step_id>?"),
                         () if sid is None else (sid,))
            sid = r[0] if r else None
            if sid is None:
                break
            if sid not in live:
                orphans.append(sid)
        for o in orphans:  # log rows left by a step cleared while it was still being recorded
            self._clear_steps("id=?", (o,), orphan=o)
        self._prune_undo()
        root = _aside_root()
        if root.is_dir():
            for d in root.iterdir():
                if not d.name.isdigit() or int(d.name) not in live:
                    self._recover_aside(d)

    def _recover_aside(self, folder) -> None:
        """A set-aside folder whose step is gone. If an undo put faces back and RulZ stopped before their crop
        files were moved back, move them now; everything else in it is no longer needed."""
        try:
            files = [f for f in folder.iterdir() if f.suffix == ".jpg" and f.stem.isdigit()]
        except OSError:
            return
        if files:
            ids = [int(f.stem) for f in files]
            exist = set()
            for chunk in _chunks(ids, 500):
                exist |= {r[0] for r in self.q(f"SELECT id FROM faces WHERE id IN ({','.join('?' * len(chunk))})",
                                               chunk)}
            for f in files:
                dst = config.face_crop_path(int(f.stem))
                if int(f.stem) in exist and not dst.exists():
                    try:
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(f, dst)
                    except OSError:
                        return  # tried again at the next start
        shutil.rmtree(folder, ignore_errors=True)

    # ---- steps ----------------------------------------------------------------
    @contextmanager
    def undoable(self, label: str | None = None):
        """One undo step. Re-entrant: an inner ``undoable`` joins the outer step, so a compound action (a rename
        that turns into a merge, a new person then an assignment) is one step; the outer edit alone names it and
        may drop it. A step may span several transactions and a dialog; it must not be opened inside a
        transaction. A step that changed nothing is not kept."""
        if self._undo_depth:
            self._undo_depth += 1
            try:
                yield _JoinedStep(self._undo_step_obj)
            finally:
                self._undo_depth -= 1
            return
        step = Step(self)
        if not self._undo_enabled:
            self._undo_depth = 1
            self._undo_label = label
            self._undo_step_obj = step
            try:
                yield step
            finally:
                self._undo_depth = 0
                self._undo_step_obj = None
            return
        if self.conn.in_transaction:
            raise RuntimeError("undoable() must not be opened inside a transaction")
        self.x("UPDATE temp.undo_state SET active=1, step=NULL, label=?, at=?, ver=?, chg=NULL",
               (label, time.time(), config.APP_VERSION))
        self._undo_depth = 1
        self._undo_label = label
        self._undo_step_obj = step
        try:
            yield step
        finally:
            self._undo_depth = 0
            self._undo_step_obj = None
            self._close_step(step)

    def _set_undo_label(self, text: str | None) -> None:
        self._undo_label = text
        if self._undo_enabled and self._undo_depth:
            self.x("UPDATE temp.undo_state SET label=?", (text,))

    def open_step_id(self) -> int | None:
        """The id of the open step once it recorded something, else None."""
        if not (self._undo_enabled and self._undo_depth):
            return None
        r = self.one("SELECT step FROM temp.undo_state")
        return r[0] if r else None

    def _close_step(self, step: Step) -> None:
        label = self._undo_label
        try:
            if self.conn.in_transaction:  # never left open by the methods; be safe
                self.conn.execute("ROLLBACK")
            r = self.one("SELECT step FROM temp.undo_state")
            step_id = r[0] if r else None
            self.x("UPDATE temp.undo_state SET active=0, step=NULL, label=NULL, chg=NULL")
        except sqlite3.Error:
            return
        if step_id is None:
            return  # nothing was changed
        recorded = False
        try:
            row = self.one("SELECT label FROM undo_steps WHERE id=?", (step_id,))
            if step.dropped or row is None:
                # Taken back by the user, or the history was cleared under the open step (a regroup or a folder
                # removal finished): its rows must not stay behind as a partial step.
                self._clear_steps("id=?", (step_id,), orphan=step_id)
            else:
                recorded = True  # even if the label below can't be saved now
                if row[0] != label:
                    self.x("UPDATE undo_steps SET label=? WHERE id=?", (label, step_id))
                self._prune_undo()
        except sqlite3.Error:
            pass  # a busy library: the label or the pruning waits for the next step
        if recorded and self.on_step_recorded is not None:
            self.on_step_recorded(step_id, step_label(label))

    # ---- history --------------------------------------------------------------
    def undo_steps(self, limit: int = UNDO_LIMIT) -> list[tuple[int, str]]:
        """(step id, label) newest first."""
        return [(r[0], step_label(r[1])) for r in
                self.q("SELECT id, label FROM undo_steps ORDER BY id DESC LIMIT ?", (limit,))]

    def clear_undo_history(self) -> None:
        """Forget every step (around a regroup or a folder removal: they may no longer be undone safely)."""
        self._clear_steps("1", ())

    def _prune_undo(self) -> None:
        if self.one("SELECT COUNT(*) FROM undo_steps")[0] <= UNDO_LIMIT:
            return  # no write (and no wait for the write lock) after every edit
        self._clear_steps("id NOT IN (SELECT id FROM undo_steps ORDER BY id DESC LIMIT ?)", (UNDO_LIMIT,))

    def _clear_steps(self, where: str, params, orphan: int | None = None) -> int:
        """Delete the steps matching ``where`` with their log rows and set-aside crop files. ``orphan``: also a
        step id whose step row is already gone."""
        ids = [r[0] for r in self.q(f"SELECT id FROM undo_steps WHERE {where}", params)]
        if orphan is not None and orphan not in ids:
            ids.append(orphan)
        if not ids:
            return 0
        with self.transaction():
            for chunk in _chunks(ids, 500):
                marks = ",".join("?" * len(chunk))
                self.x(f"DELETE FROM undo_values WHERE change_id IN (SELECT id FROM undo_changes "
                       f"WHERE step_id IN ({marks}))", chunk)
                self.x(f"DELETE FROM undo_changes WHERE step_id IN ({marks})", chunk)
                self.x(f"DELETE FROM undo_steps WHERE id IN ({marks})", chunk)
        for i in ids:
            shutil.rmtree(_aside_dir(i), ignore_errors=True)
        return len(ids) - (1 if orphan is not None else 0)

    # ---- crop files -----------------------------------------------------------
    def keep_crop_for_undo(self, face_id: int) -> bool:
        """While a step is open, copy a face's crop file aside for an undo of its delete. Called inside the
        delete's transaction: the original is unlinked only once that transaction commits (a rollback leaves the
        face with its crop). False: no step is open. Raises CropKeepFailed if the copy can't be made."""
        step_id = self.open_step_id()
        if step_id is None:
            return False
        src = config.face_crop_path(face_id)
        if not src.exists():
            return True
        dst = _aside_dir(step_id) / f"{face_id}.jpg"
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        except OSError as e:
            try:
                dst.unlink()
            except OSError:
                pass
            raise CropKeepFailed(str(e)) from e
        self.after_commit(lambda: _unlink_quietly(src), lambda: _unlink_quietly(dst))
        return True

    # ---- undo -----------------------------------------------------------------
    def _not_nested(self) -> None:
        # An undo is its own transaction: inside another one, a run reversed before a refusal would stay in the
        # outer transaction (and be saved with it).
        if self.conn.in_transaction:
            raise RuntimeError("an undo must not be run inside a transaction")

    def undo_last(self) -> UndoResult:
        """Undo the newest step. Never while a step is open (a dialog of an edit is still up)."""
        self._not_nested()
        if self._undo_depth:
            return UndoResult("busy")
        top = self.one("SELECT id, label FROM undo_steps ORDER BY id DESC LIMIT 1")
        if top is None:
            return UndoResult("empty")
        return self._undo(top[0], step_label(top[1]))

    def undo_to(self, step_id: int, expected: list[int] | None = None) -> list[UndoResult]:
        """Undo this step and every newer one, newest first, stopping at the first that can't be undone.
        ``expected``: the step ids (newest first, down to ``step_id``) the user saw, e.g. in the Undo menu or as
        the toast's one step; if the history is no longer exactly that, nothing is undone ("changed")."""
        self._not_nested()
        if self._undo_depth:
            return [UndoResult("busy")]
        rows = self.q("SELECT id, label FROM undo_steps WHERE id>=? ORDER BY id DESC", (step_id,))
        ids = [r[0] for r in rows]
        if step_id not in ids or (expected is not None and ids != list(expected)):
            return [UndoResult("changed")]
        done: list[UndoResult] = []
        for sid, label in rows:
            r = self._undo(sid, step_label(label))  # each checks, under the lock, that it is still the newest
            done.append(r)
            if r.status != "done":
                break
        return done

    def _undo(self, step_id: int, label: str, batched: bool = True) -> UndoResult:
        self._not_nested()
        faces: list[int] = []
        try:
            with self.transaction():
                self.x("PRAGMA defer_foreign_keys=ON")
                # Read again now that the lock is held: the scan thread may have cleared the history meanwhile,
                # and only the newest step can be undone.
                step = self.one("SELECT app_version FROM undo_steps WHERE id=?", (step_id,))
                if step is None:
                    raise _NoStep()
                if self.one("SELECT MAX(id) FROM undo_steps")[0] != step_id:
                    raise _Changed()
                if step[0] != config.APP_VERSION:
                    raise _Refused(REASON_VERSION)
                if not self.ids_never_reused():
                    raise _Refused(REASON_VERSION)
                # A face put back or taken away belongs to the picture it was found in: if the photo's file
                # changed since (a scan keeps its id and reads it again), its box and embedding no longer fit. A
                # picture that was waiting to be read again when the face was changed, or is now, counts as
                # changed: until the scan reads it, its old faces stay while its fingerprint is already new.
                if self.one("SELECT 1 FROM undo_changes c LEFT JOIN photos p ON p.id=(SELECT CASE c.op WHEN 'D' "
                            "THEN v.old ELSE v.new END FROM undo_values v WHERE v.change_id=c.id AND "
                            "v.col='photo_id') WHERE c.step_id=? AND c.tbl='faces' AND c.op IN ('I', 'D') AND "
                            "(p.id IS NULL OR p.fp IS NOT c.fp OR c.pdone IS NOT 1 OR p.faces_done IS NOT 1) "
                            "LIMIT 1", (step_id,)):
                    raise _Refused(REASON_GONE)
                columns: dict[str, tuple] = {}
                for tbl in UNDO_KEYS:
                    columns[tbl] = tuple(r[1] for r in self.q(f"PRAGMA main.table_info({tbl})"))
                if batched:
                    # Runs of like changes are checked and reversed in SQL, without reading their values here. An
                    # insert or delete logged every column (checked per run in _reverse_set); an update only the
                    # ones it changed.
                    changes = [(r[1], r[2], (r[3], r[4])[:len(UNDO_KEYS.get(r[1], (0,)))],
                                (tuple(r[5].split(",")) if r[5] else ()) if r[2] == "U" else columns.get(r[1], ()),
                                r[0])
                               for r in self.q("SELECT c.id, c.tbl, c.op, c.k1, c.k2, CASE WHEN c.op='U' THEN "
                                               "(SELECT group_concat(v.col, ',') FROM undo_values v WHERE "
                                               "v.change_id=c.id) END FROM undo_changes c WHERE c.step_id=? "
                                               "ORDER BY c.id DESC", (step_id,))]
                else:
                    rows = self.q("SELECT c.id, c.tbl, c.op, c.k1, c.k2, v.col, v.old, v.new FROM undo_changes c "
                                  "LEFT JOIN undo_values v ON v.change_id=c.id WHERE c.step_id=? "
                                  "ORDER BY c.id DESC", (step_id,))
                    changes = [(t, o, k, tuple(v), cid, v) for t, o, k, v, cid in _group_changes(rows)]
                restored: list[int] = []
                removed: list[int] = []
                covers: set[int] = set()    # people whose profile photo was put back
                known = {t: set(c) for t, c in columns.items()}
                for ch in changes:
                    tbl, op, key, cols = ch[0], ch[1], ch[2], ch[3]
                    if tbl not in UNDO_KEYS or op not in ("I", "U", "D") or not cols:
                        raise _Refused(REASON_CHANGED)  # not a change this version logs, or its values are gone
                    if not set(cols) <= known[tbl] or (op != "U" and len(set(cols)) != len(known[tbl])) or \
                            None in key:
                        raise _Refused(REASON_CHANGED)  # columns that no longer exist, or values that are gone
                    if tbl == "faces" and op == "D":
                        restored.append(key[0])
                    elif tbl == "faces" and op == "I":
                        removed.append(key[0])
                    elif tbl == "people" and op != "I" and "cover_face_id" in cols:
                        covers.add(key[0])
                # Everyone whose faces the step moved: their profile photos are checked after the walk.
                touched = {p for r in self.q("SELECT DISTINCT v.old, v.new FROM undo_changes c JOIN undo_values v "
                                             "ON v.change_id=c.id WHERE c.step_id=? AND c.tbl='faces' AND "
                                             "v.col='person_id'", (step_id,)) for p in r if p is not None}
                i = 0
                while i < len(changes):
                    if batched:
                        j = _run_end(changes, i)
                        run = changes[i:j]
                        self._reverse_set(run[0][0], run[0][1], run[0][3], step_id, run[-1][4], run[0][4], len(run))
                    else:
                        j = i + 1
                        tbl, op, key, _cols, _cid, vals = changes[i]
                        self._reverse(tbl, op, key, vals)
                    i = j
                self._work_out_dates(step_id)
                self._drop_dangling_pairs(step_id)
                touched |= self._part_again(step_id)
                # A profile photo put back must be one of that person's faces once the whole step is reversed
                # (the cover may come back before its face, which is restored later in the walk).
                for pid in covers:
                    r = self.one("SELECT p.cover_face_id, f.id FROM people p LEFT JOIN faces f ON "
                                 "f.id=p.cover_face_id AND f.person_id=p.id AND f.ignored=0 WHERE p.id=?", (pid,))
                    if r is not None and r[0] is not None and r[1] is None:
                        raise _Refused(REASON_GONE)
                # Someone else whose faces moved back may have been given one of them as profile photo since
                # (a scan's cleanup): that one is picked again, as cleanup_people() does.
                self._repair_covers(touched - covers)
                # Likewise an album whose photos the step changed: a cover that is no longer in it is reset.
                self.x("UPDATE albums SET cover_photo_id=NULL WHERE cover_photo_id IS NOT NULL AND id IN (SELECT "
                       "c.k1 FROM undo_changes c WHERE c.step_id=? AND c.tbl='album_photos') AND NOT EXISTS("
                       "SELECT 1 FROM album_photos ap WHERE ap.album_id=albums.id AND "
                       "ap.photo_id=albums.cover_photo_id)", (step_id,))
                self._delete_step_rows(step_id)
                # The crop files follow once the undo is saved (a crash before then leaves them as they were; a
                # crash after it is finished by the next start, see _undo_maintenance).
                self.after_commit(lambda: _finish_files(step_id, removed, restored))
                faces = removed + restored
        except _Slow:
            return self._undo(step_id, label, batched=False)  # change by change, for the exact reason
        except (_Refused, sqlite3.IntegrityError) as e:
            reason = e.reason if isinstance(e, _Refused) else (
                REASON_PARENT if "FOREIGN KEY" in str(e) else REASON_TAKEN)
            cleared = 0
            try:
                cleared = self._clear_steps("id<=?", (step_id,)) - 1
            except sqlite3.Error:
                pass
            return UndoResult("refused", label, reason, max(cleared, 0))
        except _NoStep:
            return UndoResult("empty", label)
        except _Changed:
            return UndoResult("changed", label)
        except sqlite3.OperationalError as e:
            if "locked" in str(e) or "busy" in str(e):
                return UndoResult("busy", label)
            raise
        return UndoResult("done", label, faces=faces)

    def _work_out_dates(self, step_id: int) -> None:
        """taken_at of the photos whose date an undo put back, from what they are now (their files can have changed)."""
        from .db import TAKEN_BACK  # db.py imports this module

        rows = self.q("SELECT id, date_user FROM photos WHERE id IN (SELECT c.k1 FROM undo_changes c CROSS JOIN "
                      "undo_values v ON v.change_id=c.id AND v.col='date_user' WHERE c.step_id=? AND "
                      "c.tbl='photos')", (step_id,))
        at = {d: dates.sort_time(d) for d in {r[1] for r in rows} if d is not None}
        # date_before isn't logged: it is there exactly while a photo has a date from the user (see db.SCHEMA).
        self.conn.executemany("UPDATE photos SET date_before=COALESCE(date_before, taken_at, mtime, 0), taken_at=? "
                              "WHERE id=?", [(at[d], i) for i, d in rows if d is not None])
        self.conn.executemany(f"UPDATE photos SET taken_at={TAKEN_BACK}, date_before=NULL WHERE id=? AND "
                              "date_before IS NOT NULL", [(i,) for i, d in rows if d is None])

    def _drop_dangling_pairs(self, step_id: int) -> None:
        """Of the "not the same person" pairs an undo put back, take out those with a face that is gone since (its photo
        was read again, or left the library). It is often a face the step didn't touch: no reason to refuse the undo."""
        self.x("DELETE FROM not_same WHERE rowid IN (SELECT n.rowid FROM undo_changes c JOIN not_same n ON n.a=c.k1 "
               "AND n.b=c.k2 WHERE c.step_id=? AND c.tbl='not_same' AND (NOT EXISTS(SELECT 1 FROM faces WHERE id=n.a) "
               "OR NOT EXISTS(SELECT 1 FROM faces WHERE id=n.b)))", (step_id,))

    def _part_again(self, step_id: int) -> set[int]:
        """Two faces that are "not the same person" and in one person after an undo: grouping put the one there since,
        when the other wasn't. RulZ's guess gives way. Only pairs the undo put back and those of faces it changed: it
        must not fail over, or change, what it has nothing to do with. Returns whose faces that were."""
        people = set()
        mine = "FROM undo_changes c CROSS JOIN not_same n ON {} WHERE c.step_id=?1 AND c.tbl='{}'"
        for a, b, pid in self.q(
                "SELECT m.a, m.b, x.person_id FROM ("
                f"SELECT n.a, n.b {mine.format('n.a=c.k1', 'faces')} UNION "
                f"SELECT n.a, n.b {mine.format('n.b=c.k1', 'faces')} UNION "
                f"SELECT n.a, n.b {mine.format('n.a=c.k1 AND n.b=c.k2', 'not_same')}) m "
                "CROSS JOIN faces x ON x.id=m.a CROSS JOIN faces y ON y.id=m.b "
                "WHERE x.person_id=y.person_id ORDER BY m.a, m.b", (step_id,)):
            for f in (a, b):
                if self.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE id=? AND assigned_by='auto' AND "
                          "id NOT IN (SELECT k1 FROM undo_changes WHERE step_id=? AND tbl='faces')",
                          (f, step_id)).rowcount:
                    people.add(pid)
                    break
            else:
                if self.one("SELECT 1 FROM faces x JOIN faces y ON y.person_id=x.person_id WHERE x.id=? AND y.id=?",
                            (a, b)):
                    raise _Refused(REASON_CHANGED)
        return people

    def _repair_covers(self, people: set[int] | None) -> None:
        """Pick the profile photo of these people (None: everyone) again where it is missing or no longer one of
        their faces."""
        for chunk in [None] if people is None else _chunks(sorted(people), 500):
            who = "" if chunk is None else f" AND id IN ({','.join('?' * len(chunk))})"
            self.x("UPDATE people SET cover_face_id=NULL WHERE cover_face_id IS NOT NULL AND NOT EXISTS("
                   "SELECT 1 FROM faces f WHERE f.id=people.cover_face_id AND f.person_id=people.id AND f.ignored=0)"
                   + who, chunk or ())
            self.x("""UPDATE people SET cover_face_id=(
                        SELECT f.id FROM faces f WHERE f.person_id=people.id AND f.ignored=0
                        ORDER BY (f.assigned_by='user') DESC, (f.from_ms IS NULL) DESC, f.score * f.w * f.h DESC
                        LIMIT 1)
                      WHERE cover_face_id IS NULL""" + who, chunk or ())

    def _delete_step_rows(self, step_id: int) -> None:
        lo, hi, n = self.one("SELECT MIN(id), MAX(id), COUNT(*) FROM undo_changes WHERE step_id=?", (step_id,))
        if n and hi - lo + 1 == n:  # the usual case: the step's changes are one range of ids (a quick delete)
            self.x("DELETE FROM undo_values WHERE change_id BETWEEN ? AND ?", (lo, hi))
        else:
            self.x("DELETE FROM undo_values WHERE change_id IN (SELECT id FROM undo_changes WHERE step_id=?)",
                   (step_id,))
        self.x("DELETE FROM undo_changes WHERE step_id=?", (step_id,))
        self.x("DELETE FROM undo_steps WHERE id=?", (step_id,))

    def _reverse(self, tbl: str, op: str, key: tuple, vals: dict[str, tuple]) -> None:
        """Check one logged change against the row as it is now, then reverse it. Raises _Refused with the
        exact reason."""
        keys = UNDO_KEYS[tbl]
        where = " AND ".join(f'"{k}" IS ? COLLATE BINARY' for k in keys)
        cols = list(vals)
        same = " AND ".join(f'"{c}" IS ? COLLATE BINARY' for c in cols)
        if op == "U":
            sets = ", ".join(f'"{c}"=?' for c in cols)
            n = self.x(f'UPDATE "{tbl}" SET {sets} WHERE {where} AND {same}',
                       [*(vals[c][0] for c in cols), *key, *(vals[c][1] for c in cols)]).rowcount
            if n != 1:
                exists = self.one(f'SELECT 1 FROM "{tbl}" WHERE {where}', key)
                raise _Refused(REASON_CHANGED if exists else REASON_GONE)
        elif op == "I":
            for ref_tbl, ref_col in _REFERENCES.get(tbl, ()):
                if self.one(f'SELECT 1 FROM "{ref_tbl}" WHERE "{ref_col}"=? LIMIT 1', (key[0],)):
                    raise _Refused(REASON_ADDED)
            n = self.x(f'DELETE FROM "{tbl}" WHERE {where} AND {same}', [*key, *(vals[c][1] for c in cols)]).rowcount
            if n != 1:
                exists = self.one(f'SELECT 1 FROM "{tbl}" WHERE {where}', key)
                raise _Refused(REASON_CHANGED if exists else REASON_GONE)
        else:  # "D": put the deleted row back, with its id and every column
            if self.one(f'SELECT 1 FROM "{tbl}" WHERE {where}', key):
                raise _Refused(REASON_TAKEN)
            self.x(f'INSERT INTO "{tbl}"({", ".join(chr(34) + c + chr(34) for c in cols)}) '
                   f'VALUES({",".join("?" * len(cols))})', [vals[c][0] for c in cols])

    def _reverse_set(self, tbl: str, op: str, cols: tuple, step_id: int, lo: int, hi: int, n: int) -> None:
        """Check and reverse a run of ``n`` like changes (same table, kind and columns, no row twice: their order
        doesn't matter) in SQL: the step's changes with ids ``lo``..``hi``. Raises _Refused, or _Slow when the
        rows don't all match (the change-by-change walk then finds the exact reason)."""
        keys = UNDO_KEYS[tbl]
        run = "undo_changes c WHERE c.step_id=? AND c.id BETWEEN ? AND ?"
        args = (step_id, lo, hi)
        if op != "U":  # every column's value must be there (an update's columns were read per change)
            marks = ",".join("?" * len(cols))
            joined = run.replace(" WHERE ", " JOIN undo_values v ON v.change_id=c.id WHERE ", 1)
            have = self.one(f"SELECT COUNT(*) FROM {joined} AND v.col IN ({marks})", (*args, *cols))[0]
            if have != n * len(cols):
                raise _Slow()

        def val(c: str, which: str) -> str:
            return f"(SELECT v.{which} FROM undo_values v WHERE v.change_id=c.id AND v.col='{c}')"
        on = " AND ".join(f't."{k}"=c.k{n_ + 1}' for n_, k in enumerate(keys))
        if op == "D":
            if self.one(f'SELECT 1 FROM {run.replace(" WHERE ", f" JOIN {tbl} t ON {on} WHERE ", 1)} LIMIT 1',
                        args):
                raise _Refused(REASON_TAKEN)
            got = self.x(f'INSERT INTO "{tbl}"({", ".join(chr(34) + c + chr(34) for c in cols)}) '
                         f'SELECT {", ".join(val(c, "old") for c in cols)} FROM {run} ORDER BY c.id DESC',
                         args).rowcount
            if got != n:
                raise _Slow()
            return
        same = " AND ".join(f't."{c}" IS {val(c, "new")} COLLATE BINARY' for c in cols)
        matched = f'SELECT t.rowid FROM {run.replace(" WHERE ", f" JOIN {tbl} t ON {on} WHERE ", 1)} AND {same}'
        if op == "I":
            for ref_tbl, ref_col in _REFERENCES.get(tbl, ()):
                if self.one(f'SELECT 1 FROM "{ref_tbl}" WHERE "{ref_col}" IN (SELECT c.k1 FROM {run}) LIMIT 1',
                            args):
                    raise _Refused(REASON_ADDED)
            got = self.x(f'DELETE FROM "{tbl}" WHERE rowid IN ({matched})', args).rowcount
        else:  # "U": rows that still hold the step's values get the old ones back
            pick = ", ".join(f'{val(c, "old")} AS "o_{c}", {val(c, "new")} AS "n_{c}"' for c in cols)
            sets = ", ".join(f'"{c}"=u."o_{c}"' for c in cols)
            on_u = " AND ".join(f'"{tbl}"."{k}"=u.k{n_ + 1}' for n_, k in enumerate(keys))
            same_u = " AND ".join(f'"{tbl}"."{c}" IS u."n_{c}" COLLATE BINARY' for c in cols)
            got = self.x(f'UPDATE "{tbl}" SET {sets} FROM (SELECT c.k1 AS k1, c.k2 AS k2, {pick} FROM {run}) AS u '
                         f"WHERE {on_u} AND {same_u}", args).rowcount
        if got != n:
            raise _Slow()


def _group_changes(rows) -> list[tuple]:
    """The joined change/value rows (newest change first) as (table, op, key, {column: (old, new)}, change id)."""
    out = []
    i = 0
    while i < len(rows):
        cid = rows[i][0]
        tbl, op, k1, k2 = rows[i][1], rows[i][2], rows[i][3], rows[i][4]
        vals: dict[str, tuple] = {}
        ok = True
        while i < len(rows) and rows[i][0] == cid:
            if rows[i][5] is None:
                ok = False  # a change row without its values
            else:
                vals[rows[i][5]] = (rows[i][6], rows[i][7])
            i += 1
        out.append((tbl, op, (k1, k2)[:len(UNDO_KEYS.get(tbl, (0,)))], vals if ok else {}, cid))
    return out


def _run_end(changes: list, i: int) -> int:
    """The end of the run of changes starting at ``i`` that can be reversed as one set: same table, kind and
    columns, and no row twice (so their order doesn't matter). ``changes``: (table, op, key, columns, id)."""
    tbl, op, key, cols = changes[i][:4]
    seen = {key}
    j = i + 1
    while j < len(changes):
        t, o, k, c = changes[j][:4]
        if t != tbl or o != op or c != cols or k in seen:
            break
        seen.add(k)
        j += 1
    return j


def _autoincrement(sql: str | None) -> bool:
    return bool(sql) and re.search(r"\bAUTOINCREMENT\b", sql, re.IGNORECASE) is not None


def _unlink_quietly(path) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _trigger_sql(table: str, cols: list[str]) -> list[str]:
    """The TEMP triggers that log one table's changes while a step is open."""
    keys = UNDO_KEYS[table]
    if table == "photos":
        cols = PHOTO_COLUMNS

    def head(op: str, ref: str) -> str:
        k = [f'{ref}."{c}"' for c in keys] + ["NULL"] * (2 - len(keys))
        # A face added or removed is logged with its photo's fingerprint (the picture its box and embedding fit)
        # and whether that picture was read (faces_done 0: a changed file waiting to be read again).
        face = table == "faces" and op != "U"
        fp = f"(SELECT p.fp FROM photos p WHERE p.id={ref}.photo_id)" if face else "NULL"
        pdone = f"(SELECT p.faces_done FROM photos p WHERE p.id={ref}.photo_id)" if face else "NULL"
        # The step row is made with the step's first change, in the same transaction: a step that changed
        # nothing never exists. Once made, a step whose row was deleted (history cleared) is never made again.
        return ("INSERT INTO undo_steps(label, at, app_version) SELECT label, at, ver FROM undo_state "
                "WHERE step IS NULL; "
                "UPDATE undo_state SET step=last_insert_rowid() WHERE step IS NULL; "
                f"INSERT INTO undo_changes(step_id, tbl, op, k1, k2, fp, pdone) SELECT step, '{table}', '{op}', "
                f"{k[0]}, {k[1]}, {fp}, {pdone} FROM undo_state; "
                "UPDATE undo_state SET chg=last_insert_rowid(); ")

    def values(old: str, new: str, changed_only: bool) -> str:
        parts = " UNION ALL ".join(f"SELECT '{c}' AS c, {old.format(c)} AS o, {new.format(c)} AS n" for c in cols)
        return ("INSERT INTO undo_values(change_id, col, old, new) SELECT (SELECT chg FROM undo_state), c, o, n "
                f"FROM ({parts})" + (" WHERE o IS NOT n COLLATE BINARY" if changed_only else "") + "; ")

    on = "(SELECT active FROM undo_state)"
    q_old, q_new = 'OLD."{}"', 'NEW."{}"'
    out = []
    if table != "photos":
        out.append(f"CREATE TEMP TRIGGER undo_{table}_i AFTER INSERT ON main.{table} WHEN {on} BEGIN "
                   + head("I", "NEW") + values("NULL", q_new, False) + "END")
        out.append(f"CREATE TEMP TRIGGER undo_{table}_d AFTER DELETE ON main.{table} WHEN {on} BEGIN "
                   + head("D", "OLD") + values(q_old, "NULL", False) + "END")
    # BINARY: albums.name is NOCASE, and a rename from "foo" to "Foo" is a change too.
    changed = " OR ".join(f'OLD."{c}" IS NOT NEW."{c}" COLLATE BINARY' for c in cols)
    of = f" OF {', '.join(cols)}" if table == "photos" else ""
    out.append(f"CREATE TEMP TRIGGER undo_{table}_u AFTER UPDATE{of} ON main.{table} WHEN {on} AND ({changed}) "
               "BEGIN " + head("U", "NEW") + values(q_old, q_new, True) + "END")
    return out


def _aside_root():
    return config.data_dir() / "undo"


def _aside_dir(step_id: int):
    return _aside_root() / str(int(step_id))


def _finish_files(step_id: int, removed: list[int], restored: list[int]) -> None:
    """After an undo was saved: remove the crops of faces it took away, move back those of faces it put back.
    A crop that can't be moved now stays set aside, and the next start moves it (_recover_aside)."""
    for fid in removed:
        _unlink_quietly(config.face_crop_path(fid))  # a left-over crop is harmless: its id is never used again
    ok = True
    for fid in restored:
        src = _aside_dir(step_id) / f"{fid}.jpg"
        if src.exists():
            dst = config.face_crop_path(fid)
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
            except OSError:
                ok = False
    if ok:
        shutil.rmtree(_aside_dir(step_id), ignore_errors=True)


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]
