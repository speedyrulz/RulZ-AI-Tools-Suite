"""Undo for the user's own edits of people, faces, favourites and albums.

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
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from . import config

UNDO_LIMIT = 50

# Recorded tables and the columns that identify a row.
UNDO_KEYS = {
    "people": ("id",),
    "faces": ("id",),
    "rejections": ("face_id", "person_id"),
    "albums": ("id",),
    "album_photos": ("album_id", "photo_id"),
    "photos": ("id",),          # only favourite changes are recorded
}

# Rows that point at a row of these tables. Deleting a row another edit points at would lose that edit.
_REFERENCES = {
    "people": (("faces", "person_id"), ("rejections", "person_id")),
    "faces": (("rejections", "face_id"), ("people", "cover_face_id")),
    "albums": (("album_photos", "album_id"),),
}

# Why an undo was refused, in plain words (shown after "the library changed since then").
REASON_CHANGED = "something in these people, faces or albums was changed since"
REASON_GONE = "a scan re-analyzed some of these photos"
REASON_ADDED = "faces or photos were added to it since"
REASON_TAKEN = "a new face, person or album has taken its place"
REASON_PARENT = "a photo, person or face it refers to was removed since"
REASON_VERSION = "RulZ was updated since"


class _NoStep(Exception):
    """The step was cleared (by a regroup or folder removal on the scan thread) before the undo got the lock."""


class _Refused(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class UndoResult:
    status: str                      # "done", "refused", "busy" or "empty"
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
        if self._db._undo_depth > 1 and self._db._undo_label:
            return  # joined another edit's step: that edit names it
        self._db._set_undo_label(text)

    def drop(self) -> None:
        """Forget this step at its close: for an edit taken back by the user (a tagged face whose name dialog was
        cancelled is deleted again), which would otherwise leave a step that does nothing. Inside another edit's
        step it does nothing: that step holds more than this edit."""
        if self._db._undo_depth == 1:
            self.dropped = True



class UndoMixin:
    """Mixed into Database. ``conn`` is its sqlite3 connection."""

    _undo_enabled = False
    _undo_depth = 0
    _undo_label: str | None = None
    _undo_step_obj: Step | None = None
    on_step_recorded = None           # callable(step_id, label) after a step was recorded (the UI's toast)

    # ---- setup ----------------------------------------------------------------
    def enable_undo(self) -> None:
        """Record this connection's edits made inside ``undoable()``. Called by the UI for its own connection only."""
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

    def _undo_maintenance(self) -> None:
        """At startup: clear a history made by another version (a restored row would lack the columns a later
        release added), drop log rows of steps that are gone, keep the newest 50, and delete crop files no step
        holds any more."""
        if self.one("SELECT 1 FROM undo_steps WHERE app_version IS NOT ? LIMIT 1", (config.APP_VERSION,)):
            self.clear_undo_history()
        with self.transaction():
            self.x("DELETE FROM undo_changes WHERE NOT EXISTS(SELECT 1 FROM undo_steps s WHERE s.id=step_id)")
            self.x("DELETE FROM undo_values WHERE NOT EXISTS(SELECT 1 FROM undo_changes c WHERE c.id=change_id)")
        self._prune_undo()
        root = _aside_root()
        if root.is_dir():
            live = {str(r[0]) for r in self.q("SELECT id FROM undo_steps")}
            for d in root.iterdir():
                if d.name not in live:
                    shutil.rmtree(d, ignore_errors=True)

    # ---- steps ----------------------------------------------------------------
    @contextmanager
    def undoable(self, label: str | None = None):
        """One undo step. Re-entrant: an inner ``undoable`` joins the outer step, so a compound action (a rename
        that turns into a merge, a new person then an assignment) is one step. A step may span several
        transactions and a dialog; it must not be opened inside a transaction. A step that changed nothing is not
        kept."""
        if self._undo_depth:
            if label and not self._undo_label:
                self._set_undo_label(label)
            self._undo_depth += 1
            try:
                yield self._undo_step_obj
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
        """Forget every step (after a regroup or a folder removal: they may no longer be undone safely)."""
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
    def set_crop_aside(self, face_id: int) -> bool:
        """While a step is open, keep a deleted face's crop file for an undo. False: no step, unlink it."""
        step_id = self.open_step_id()
        if step_id is None:
            return False
        src = config.face_crop_path(face_id)
        if src.exists():
            dst = _aside_dir(step_id) / f"{face_id}.jpg"
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
            except OSError:
                pass
        return True

    # ---- undo -----------------------------------------------------------------
    def undo_last(self) -> UndoResult:
        """Undo the newest step. Never while a step is open (a dialog of an edit is still up)."""
        if self._undo_depth:
            return UndoResult("busy")
        top = self.one("SELECT id, label FROM undo_steps ORDER BY id DESC LIMIT 1")
        if top is None:
            return UndoResult("empty")
        return self._undo(top[0], step_label(top[1]))

    def undo_to(self, step_id: int) -> list[UndoResult]:
        """Undo this step and every newer one, newest first, stopping at the first that can't be undone."""
        done: list[UndoResult] = []
        while True:
            top = self.one("SELECT id FROM undo_steps ORDER BY id DESC LIMIT 1")
            if top is None or top[0] < step_id:
                return done
            r = self.undo_last()
            done.append(r)
            if r.status != "done":
                return done

    def _undo(self, step_id: int, label: str) -> UndoResult:
        moved: list[tuple] = []     # (from, to) file moves, reverted if the transaction fails
        trash: list = []
        faces: list[int] = []
        try:
            with self.transaction():
                self.x("PRAGMA defer_foreign_keys=ON")
                # Read again now that the lock is held: the scan thread may have cleared the history meanwhile.
                step = self.one("SELECT app_version FROM undo_steps WHERE id=?", (step_id,))
                if step is None:
                    raise _NoStep()
                if step[0] != config.APP_VERSION:
                    raise _Refused(REASON_VERSION)
                rows = self.q("SELECT c.id, c.tbl, c.op, c.k1, c.k2, v.col, v.old, v.new FROM undo_changes c "
                              "JOIN undo_values v ON v.change_id=c.id WHERE c.step_id=? ORDER BY c.id DESC",
                              (step_id,))
                restored: list[int] = []
                removed: list[int] = []
                columns: dict[str, set[str]] = {}
                self._covers: list[int] = []
                i = 0
                while i < len(rows):
                    cid = rows[i][0]
                    j = i
                    vals: dict[str, tuple] = {}
                    while j < len(rows) and rows[j][0] == cid:
                        vals[rows[j][5]] = (rows[j][6], rows[j][7])
                        j += 1
                    tbl, op, k1, k2 = rows[i][1], rows[i][2], rows[i][3], rows[i][4]
                    if tbl not in UNDO_KEYS or op not in ("I", "U", "D"):
                        raise _Refused(REASON_CHANGED)
                    if tbl not in columns:
                        columns[tbl] = {r[1] for r in self.q(f"PRAGMA main.table_info({tbl})")}
                    if not set(vals) <= columns[tbl]:
                        raise _Refused(REASON_CHANGED)  # a column that no longer exists
                    self._reverse(tbl, op, (k1, k2)[:len(UNDO_KEYS[tbl])], vals)
                    if tbl == "faces" and op == "D":
                        restored.append(k1)
                    elif tbl == "faces" and op == "I":
                        removed.append(k1)
                    i = j
                # A profile photo put back must be a face that exists once the whole step is reversed (the
                # cover may be restored before its face, which comes back later in the walk).
                for fid in self._covers:
                    if self.one("SELECT 1 FROM faces WHERE id=?", (fid,)) is None:
                        raise _Refused(REASON_GONE)
                self._delete_step_rows(step_id)
                # Files last, while the write lock is held: no other connection can take these face ids now.
                for fid in removed:
                    src = config.face_crop_path(fid)
                    if src.exists():
                        dst = src.with_name(f"{fid}.undo-{step_id}.tmp")
                        os.replace(src, dst)
                        moved.append((src, dst))
                        trash.append(dst)
                for fid in restored:
                    src = _aside_dir(step_id) / f"{fid}.jpg"
                    if src.exists():
                        dst = config.face_crop_path(fid)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(src, dst)
                        moved.append((src, dst))
                faces = removed + restored
        except (_Refused, sqlite3.IntegrityError) as e:
            _revert(moved)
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
        except sqlite3.OperationalError as e:
            _revert(moved)
            if "locked" in str(e) or "busy" in str(e):
                return UndoResult("busy", label)
            raise
        except OSError:
            # A face picture couldn't be moved (another program has it open): nothing was undone, and the step
            # stays, so it can be tried again.
            _revert(moved)
            return UndoResult("files", label)
        except BaseException:
            _revert(moved)
            raise
        for p in trash:
            try:
                p.unlink()
            except OSError:
                pass
        shutil.rmtree(_aside_dir(step_id), ignore_errors=True)
        return UndoResult("done", label, faces=faces)

    def _delete_step_rows(self, step_id: int) -> None:
        self.x("DELETE FROM undo_values WHERE change_id IN (SELECT id FROM undo_changes WHERE step_id=?)", (step_id,))
        self.x("DELETE FROM undo_changes WHERE step_id=?", (step_id,))
        self.x("DELETE FROM undo_steps WHERE id=?", (step_id,))

    def _reverse(self, tbl: str, op: str, key: tuple, vals: dict[str, tuple]) -> None:
        """Check one logged change against the row as it is now, then reverse it. Raises _Refused."""
        keys = UNDO_KEYS[tbl]
        where = " AND ".join(f'"{k}" IS ?' for k in keys)
        if any(k is None for k in key):
            raise _Refused(REASON_CHANGED)
        if op == "U":
            cols = list(vals)
            sets = ", ".join(f'"{c}"=?' for c in cols)
            same = " AND ".join(f'"{c}" IS ?' for c in cols)
            old = [vals[c][0] for c in cols]
            if tbl == "people" and vals.get("cover_face_id", (None,))[0] is not None:
                self._covers.append(vals["cover_face_id"][0])  # checked at the end
            n = self.x(f'UPDATE "{tbl}" SET {sets} WHERE {where} AND {same}',
                       [*old, *key, *[vals[c][1] for c in cols]]).rowcount
            if n != 1:
                exists = self.one(f'SELECT 1 FROM "{tbl}" WHERE {where}', key)
                raise _Refused(REASON_CHANGED if exists else REASON_GONE)
        elif op == "I":
            for ref_tbl, ref_col in _REFERENCES.get(tbl, ()):
                if self.one(f'SELECT 1 FROM "{ref_tbl}" WHERE "{ref_col}"=? LIMIT 1', (key[0],)):
                    raise _Refused(REASON_ADDED)
            cols = list(vals)
            same = " AND ".join(f'"{c}" IS ?' for c in cols)
            n = self.x(f'DELETE FROM "{tbl}" WHERE {where} AND {same}',
                       [*key, *[vals[c][1] for c in cols]]).rowcount
            if n != 1:
                exists = self.one(f'SELECT 1 FROM "{tbl}" WHERE {where}', key)
                raise _Refused(REASON_CHANGED if exists else REASON_GONE)
        else:  # "D": put the deleted row back, with its id and every column
            if self.one(f'SELECT 1 FROM "{tbl}" WHERE {where}', key):
                raise _Refused(REASON_TAKEN)
            cols = list(vals)
            self.x(f'INSERT INTO "{tbl}"({", ".join(chr(34) + c + chr(34) for c in cols)}) '
                   f'VALUES({",".join("?" * len(cols))})', [vals[c][0] for c in cols])


def _trigger_sql(table: str, cols: list[str]) -> list[str]:
    """The TEMP triggers that log one table's changes while a step is open."""
    keys = UNDO_KEYS[table]
    if table == "photos":
        cols = ["favorite"]

    def head(op: str, ref: str) -> str:
        k = [f'{ref}."{c}"' for c in keys] + ["NULL"] * (2 - len(keys))
        # The step row is made with the step's first change, in the same transaction: a step that changed
        # nothing never exists. Once made, a step whose row was deleted (history cleared) is never made again.
        return ("INSERT INTO undo_steps(label, at, app_version) SELECT label, at, ver FROM undo_state "
                "WHERE step IS NULL; "
                "UPDATE undo_state SET step=last_insert_rowid() WHERE step IS NULL; "
                f"INSERT INTO undo_changes(step_id, tbl, op, k1, k2) SELECT step, '{table}', '{op}', {k[0]}, {k[1]} "
                "FROM undo_state; "
                "UPDATE undo_state SET chg=last_insert_rowid(); ")

    def values(old: str, new: str, changed_only: bool) -> str:
        parts = " UNION ALL ".join(f"SELECT '{c}' AS c, {old.format(c)} AS o, {new.format(c)} AS n" for c in cols)
        return ("INSERT INTO undo_values(change_id, col, old, new) SELECT (SELECT chg FROM undo_state), c, o, n "
                f"FROM ({parts})" + (" WHERE o IS NOT n" if changed_only else "") + "; ")

    on = "(SELECT active FROM undo_state)"
    q_old, q_new = 'OLD."{}"', 'NEW."{}"'
    out = []
    if table != "photos":
        out.append(f"CREATE TEMP TRIGGER undo_{table}_i AFTER INSERT ON main.{table} WHEN {on} BEGIN "
                   + head("I", "NEW") + values("NULL", q_new, False) + "END")
        out.append(f"CREATE TEMP TRIGGER undo_{table}_d AFTER DELETE ON main.{table} WHEN {on} BEGIN "
                   + head("D", "OLD") + values(q_old, "NULL", False) + "END")
    changed = " OR ".join(f'OLD."{c}" IS NOT NEW."{c}"' for c in cols)
    of = " OF favorite" if table == "photos" else ""
    out.append(f"CREATE TEMP TRIGGER undo_{table}_u AFTER UPDATE{of} ON main.{table} WHEN {on} AND ({changed}) "
               "BEGIN " + head("U", "NEW") + values(q_old, q_new, True) + "END")
    return out


def _aside_root():
    return config.data_dir() / "undo"


def _aside_dir(step_id: int):
    return _aside_root() / str(int(step_id))


def _revert(moved: list[tuple]) -> None:
    for src, dst in reversed(moved):
        try:
            os.replace(dst, src)
        except OSError:
            pass


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]
