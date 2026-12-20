"""1.10.0: a library made by an older version is rebuilt once so photos, people, faces and albums never hand a
deleted row's id to a new row (undo must never match a logged change against an unrelated new row). Every row,
every value and its type, every index survive; a copy of the library is kept; a failed rebuild changes nothing
and leaves undo off."""
import sqlite3
import threading

import numpy as np
import pytest

from rulz import config
from rulz.db import Database
from old_schemas import ORIGINAL, V1_8_0, V1_9_0, V1_10_0

ID_TABLES = ("photos", "people", "faces", "albums")


def full_dump(path):
    """Every row of every table (by rowid), each value with its type, keyed by column name; and the indexes."""
    c = sqlite3.connect(str(path))
    out = {}
    for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                          "ORDER BY name"):
        cols = [r[1] for r in c.execute(f'PRAGMA table_info("{t}")')]
        sel = ", ".join(f'"{x}", typeof("{x}")' for x in cols)
        rows = c.execute(f'SELECT {sel} FROM "{t}"').fetchall()
        out[t] = sorted((tuple(sorted(zip(cols, zip(r[0::2], r[1::2])), key=lambda v: v[0])) for r in rows),
                        key=repr)
    out["indexes"] = sorted(r for r in c.execute(
        "SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL"))
    c.close()
    return out


def _autoinc(path):
    c = sqlite3.connect(str(path))
    rows = dict(c.execute("SELECT name, sql FROM sqlite_master WHERE type='table'"))
    c.close()
    return {t: "AUTOINCREMENT" in rows[t].upper() for t in ID_TABLES}


def make_old_library(schema: str, extra_sql: str = "") -> None:
    """A library as an older release made it: its SCHEMA, rows in every table it has, and the highest photo,
    face and person deleted (their ids are free for reuse in that library)."""
    path = config.db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(path), isolation_level=None)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    c.executescript(schema + extra_sql)
    have = {t: [r[1] for r in c.execute(f"PRAGMA table_info({t})")]
            for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    rng = np.random.default_rng(1)

    def ins(t, **vals):
        vals = {k: v for k, v in vals.items() if k in have[t]}
        c.execute(f"INSERT INTO {t}({', '.join(vals)}) VALUES({', '.join('?' * len(vals))})", list(vals.values()))

    ins("folders", id=1, path="C:\\pics", added_at=1.5)
    for i in range(1, 13):
        ins("photos", id=i, folder_id=1, path=f"C:\\pics\\{i}.jpg", size=1000 + i, mtime=1.7e9 + i / 3, fp=f"fp{i}",
            width=640, height=480, taken_at=None if i == 4 else 1.6e9 + i, faces_done=1, error=None,
            favorite=int(i % 5 == 0))
    for i, name in enumerate(["Mom", None, "Dad", None, "Kid"], 1):
        ins("people", id=i, name=name, cover_face_id=None, hidden=int(i == 4), created_at=1.0 + i)
    for i in range(1, 31):
        ins("faces", id=i, photo_id=1 + i % 12, x=0.1 + i / 1000, y=0.2, w=0.3, h=0.25, score=0.9,
            embedding=rng.normal(size=128).astype(np.float32).tobytes(), person_id=1 + i % 5 if i % 7 else None,
            assigned_by="user" if i % 3 == 0 else "auto", ignored=int(i == 13), manual=int(i == 14),
            expression="happy" if i % 2 else None, expr_conf=0.5, yaw=1.25 * i, pitch=-2.0, roll=0, attrs_done=1,
            pose="standing" if i % 4 == 0 else None, arms_up=0, body_done=1)
    c.execute("UPDATE people SET cover_face_id=(SELECT MIN(id) FROM faces f WHERE f.person_id=people.id)")
    ins("rejections", face_id=3, person_id=1)
    ins("rejections", face_id=4, person_id=3)
    ins("settings", key="match_threshold", value="0.42")
    if "albums" in have:
        ins("albums", id=1, name="Trip", cover_photo_id=2, created_at=3.0)
        ins("albums", id=2, name="Beach", cover_photo_id=None, created_at=4.0)
        for p in (1, 2, 3):
            ins("album_photos", album_id=1, photo_id=p, added_at=5.0 + p)
    if "ai_tags" in have:
        ins("ai_tags", photo_id=2, fp="fp2", tags=" dog | ball ", model="m", at=6.0)
        ins("ai_searches", id=1, text="red sweater", created_at=7.0)
        ins("ai_answers", search_id=1, photo_id=2, found=1, fp="fp2", model="m", at=8.0)
    # The highest rows deleted: an old library hands these ids out again.
    c.execute("DELETE FROM faces WHERE id=30")
    c.execute("DELETE FROM photos WHERE id=12")
    c.execute("DELETE FROM people WHERE id=5")
    c.close()


@pytest.mark.parametrize("schema", [ORIGINAL, V1_8_0, V1_9_0], ids=["original", "1.8.0", "1.9.0"])
def test_upgrade_keeps_every_row_and_index(data_dir, schema):
    make_old_library(schema)
    db = Database()  # adds the columns and tables the old release lacked, as opening it in 1.10.0 does
    assert not db.ids_never_reused()
    before = full_dump(config.db_path())
    assert db.upgrade_ids() == "done"
    assert db.ids_never_reused()
    assert db.one("PRAGMA foreign_keys")[0] == 1
    assert db.one("PRAGMA integrity_check")[0] == "ok"
    assert db.q("PRAGMA foreign_key_check") == []
    db.close()
    assert full_dump(config.db_path()) == before
    assert _autoinc(config.db_path()) == {t: True for t in ID_TABLES}
    backup = config.db_path().with_name("library-before-1.10.0.db")
    assert full_dump(backup) == before
    assert not _autoinc(backup)["faces"]
    db = Database()
    assert db.upgrade_ids() == "current"  # once only
    assert db.enable_undo() and db.undo_unavailable is None
    db.close()


def test_columns_in_another_order_are_copied_by_name(data_dir):
    # A library whose faces table has its columns in another order than SCHEMA.
    schema = V1_9_0.replace("""CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,""", """CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY,
    body_done INTEGER NOT NULL DEFAULT 1,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,""").replace(
        """    pose TEXT, arms_up INTEGER,              -- see body.py
    body_done INTEGER NOT NULL DEFAULT 1     -- 0: added before body poses existed, needs analysis""",
        """    pose TEXT, arms_up INTEGER               -- see body.py""")
    assert schema != V1_9_0
    make_old_library(schema)
    db = Database()
    before = full_dump(config.db_path())
    assert [r[1] for r in db.q("PRAGMA table_info(faces)")][1] == "body_done"
    assert db.upgrade_ids() == "done"
    db.close()
    assert full_dump(config.db_path()) == before


def test_new_ids_are_never_reused(data_dir):
    make_old_library(V1_9_0)
    db = Database()
    assert db.upgrade_ids() == "done"
    for table, sql in (("faces", "INSERT INTO faces(photo_id, x, y, w, h) VALUES(1, 0, 0, .1, .1)"),
                       ("photos", "INSERT INTO photos(folder_id, path) VALUES(1, 'C:\\pics\\new.jpg')"),
                       ("people", "INSERT INTO people(name) VALUES('New')"),
                       ("albums", "INSERT INTO albums(name) VALUES('New')")):
        top = db.one(f"SELECT MAX(id) FROM {table}")[0]
        db.x(f"DELETE FROM {table} WHERE id=?", (top,))
        new = db.x(sql).lastrowid
        assert new > top, table
    db.close()


def test_a_new_library_never_reuses_ids(db):
    db.x("INSERT INTO folders(id, path) VALUES(1, 'C:\\p')")
    a = db.x("INSERT INTO photos(folder_id, path) VALUES(1, 'a')").lastrowid
    b = db.x("INSERT INTO photos(folder_id, path) VALUES(1, 'b')").lastrowid
    db.x("DELETE FROM photos WHERE id=?", (b,))
    assert db.x("INSERT INTO photos(folder_id, path) VALUES(1, 'c')").lastrowid > b > a
    assert db.ids_never_reused() and db.upgrade_ids() == "current"


def test_next_id_is_above_a_left_over_crop_file(data_dir):
    make_old_library(V1_9_0)
    stray = config.face_crop_path(41)  # a crop of a deleted face that couldn't be removed
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_bytes(b"old")
    db = Database()
    assert db.upgrade_ids() == "done"
    assert db.x("INSERT INTO faces(photo_id, x, y, w, h) VALUES(1, 0, 0, .1, .1)").lastrowid == 42
    db.close()


def test_two_windows_racing_the_upgrade(data_dir):
    make_old_library(V1_9_0)
    Database().close()
    before = full_dump(config.db_path())
    results = []
    gate = threading.Barrier(2)

    def run():
        d = Database()
        try:
            gate.wait()
            results.append(d.upgrade_ids())
        finally:
            d.close()
    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert sorted(results) in (["current", "done"], ["done", "done"])
    assert full_dump(config.db_path()) == before
    assert _autoinc(config.db_path()) == {t: True for t in ID_TABLES}
    assert full_dump(config.db_path().with_name("library-before-1.10.0.db")) == before
    assert not list(config.db_path().parent.glob("*.part"))


def test_a_failed_upgrade_changes_nothing_and_leaves_undo_off(data_dir):
    # A column this version doesn't know (say, from a newer release): the rebuild refuses.
    make_old_library(V1_9_0, "ALTER TABLE faces ADD COLUMN later_thing TEXT;")
    db = Database()
    before = full_dump(config.db_path())
    r = db.upgrade_ids()
    assert r.startswith("refused") and "faces" in r
    assert db.one("PRAGMA foreign_keys")[0] == 1
    assert not db.conn.in_transaction
    reason = db.get_setting("undo_upgrade_refused")  # kept for the Undo button: the only change
    assert "faces" in reason
    db.x("DELETE FROM settings WHERE key='undo_upgrade_refused'")
    assert full_dump(config.db_path()) == before
    db.set_setting("undo_upgrade_refused", reason)
    assert _autoinc(config.db_path()) == {t: False for t in ID_TABLES}
    assert db.enable_undo() is False
    assert db.undo_unavailable.startswith("Undo isn't available for this library") and "faces" in \
        db.undo_unavailable and "Restart" not in db.undo_unavailable
    with db.undoable("Hide") as step:  # edits still work, unrecorded
        db.set_hidden(1, True)
        assert step is not None
    assert db.undo_steps() == []
    db.close()


def test_the_app_upgrades_before_its_window_opens(data_dir, qapp):
    from rulz import app as app_mod

    make_old_library(V1_9_0)
    app_mod._upgrade_library(qapp)
    assert _autoinc(config.db_path()) == {t: True for t in ID_TABLES}
    app_mod._upgrade_library(qapp)  # nothing to do the second time


def test_the_undo_button_says_why_undo_is_off(data_dir, qapp):
    from PySide6.QtCore import QTimer

    from rulz.ui.main_window import MainWindow

    make_old_library(V1_9_0, "ALTER TABLE faces ADD COLUMN later_thing TEXT;")
    w = MainWindow()
    try:
        assert not w.undo_btn.isEnabled()
        assert "Undo is off" in w.undo_btn.toolTip()
        w.undo()  # does nothing but say why
        assert "Undo is off" in w.toast.text.toolTip()
    finally:
        w.scanner.thread = None
        w.close()
        for t in w.findChildren(QTimer):
            t.stop()
        w.db.close()


@pytest.mark.parametrize("schema", [ORIGINAL, V1_8_0, V1_9_0], ids=["original", "1.8.0", "1.9.0"])
def test_a_rebuilt_library_has_the_indexes_of_a_new_one(data_dir, tmp_path, monkeypatch, schema):
    def schema_objects(path):
        c = sqlite3.connect(str(path))
        rows = sorted(c.execute("SELECT type, name, tbl_name, sql FROM sqlite_master WHERE type IN ('index', "
                                "'trigger') ORDER BY name"))
        c.close()
        return rows
    make_old_library(schema)
    db = Database()
    assert db.upgrade_ids() == "done"
    db.close()
    rebuilt = schema_objects(config.db_path())
    monkeypatch.setenv("RULZ_DATA_DIR", str(tmp_path / "fresh"))
    Database().close()
    assert rebuilt == schema_objects(config.db_path())
    assert any(r[1] == "ix_faces_person_ignored_photo" for r in rebuilt)
    assert any(r[1] == "ix_faces_photo_ignored_person" for r in rebuilt)


def test_a_slow_upgrade_shows_a_note_until_it_is_done(data_dir, qapp, monkeypatch):
    import time

    from PySide6 import QtWidgets

    from rulz import app as app_mod

    make_old_library(V1_9_0)
    real = Database.upgrade_ids
    events = []

    class Note(QtWidgets.QLabel):
        def show(self):
            events.append(("show", self.text()))
            super().show()

        def close(self):
            events.append(("close", self.isVisible()))
            return super().close()
    monkeypatch.setattr(QtWidgets, "QLabel", Note)
    monkeypatch.setattr(Database, "upgrade_ids", lambda self, *a, **k: time.sleep(1.3) or real(self, *a, **k))
    app_mod._upgrade_library(qapp)
    assert [e[0] for e in events] == ["show", "close"]
    assert "Updating your library" in events[0][1] and events[1][1] is True
    assert _autoinc(config.db_path()) == {t: True for t in ID_TABLES}


# ---- round 2 ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("schema", [ORIGINAL, V1_8_0, V1_9_0], ids=["original", "1.8.0", "1.9.0"])
def test_next_ids_are_above_dangling_references(data_dir, schema):
    # An old library can refer to rows that are gone (written with foreign keys off, or by a crash): a new row
    # must never take such an id and become what the reference meant.
    make_old_library(schema)
    c = sqlite3.connect(str(config.db_path()), isolation_level=None)
    tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    c.execute("PRAGMA foreign_keys=OFF")
    c.execute("UPDATE faces SET person_id=900 WHERE id=1")
    c.execute("INSERT INTO rejections(face_id, person_id) VALUES(950, 960)")
    c.execute("UPDATE people SET cover_face_id=980 WHERE id=1")
    c.execute("UPDATE faces SET photo_id=500 WHERE id=2")
    want = {"people": 960, "faces": 980, "photos": 500}
    if "albums" in tables:
        c.execute("INSERT INTO album_photos(album_id, photo_id, added_at) VALUES(70, 990, 0)")
        c.execute("UPDATE albums SET cover_photo_id=995 WHERE id=2")
        want.update(photos=995, albums=70)
    c.close()
    db = Database()
    assert db.upgrade_ids() == "done"
    seq = dict(db.q("SELECT name, seq FROM sqlite_sequence"))
    for t, top in want.items():
        assert seq[t] >= top, t
    assert db.create_person("New") > 960
    db.close()


def test_a_column_of_another_type_refuses_the_rebuild(data_dir):
    assert V1_9_0.count("    score REAL,\n") == 1  # faces.score: same name, another declared type
    make_old_library(V1_9_0.replace("    score REAL,\n", "    score TEXT,\n"))
    db = Database()
    before = full_dump(config.db_path())
    r = db.upgrade_ids()
    assert r.startswith("refused") and "faces" in r
    db.x("DELETE FROM settings WHERE key='undo_upgrade_refused'")
    assert full_dump(config.db_path()) == before
    assert db.enable_undo() is False
    db.close()


def test_the_columns_are_compared_with_their_types_and_hidden_ones():
    from rulz.db import _column_kind

    mem = sqlite3.connect(":memory:")
    mem.execute("CREATE TABLE a(id INTEGER PRIMARY KEY, w REAL, h REAL, area REAL)")
    mem.execute("CREATE TABLE b(id INTEGER PRIMARY KEY, w REAL, h REAL, area REAL AS (w * h))")
    mem.execute("CREATE TABLE c(id integer PRIMARY KEY, w real, h real, area real)")
    kinds = {t: sorted(_column_kind(r) for r in mem.execute(f"PRAGMA table_xinfo({t})")) for t in "abc"}
    assert kinds["a"] != kinds["b"]  # a generated column counts as different
    assert kinds["a"] == kinds["c"]  # the case of a type name doesn't
    mem.close()


def test_the_copy_is_made_before_this_version_opens_the_library(data_dir, qapp, monkeypatch):
    from rulz import app as app_mod

    make_old_library(V1_8_0)
    as_it_was = full_dump(config.db_path())
    backup = config.db_path().with_name("library-before-1.10.0.db")
    stale = backup.with_name(backup.name + ".4242.part")  # left by a try that crashed
    stale.write_bytes(b"half a copy")
    threads = []
    real_init = Database.__init__

    def init(self, *a, **k):
        threads.append(threading.current_thread() is threading.main_thread())
        real_init(self, *a, **k)
    monkeypatch.setattr(Database, "__init__", init)
    app_mod._upgrade_library(qapp)
    assert full_dump(backup) == as_it_was  # no table or column this version adds
    assert not stale.exists()
    assert threads == [False]  # opened (migrated and rebuilt) on the upgrade thread only
    assert _autoinc(config.db_path()) == {t: True for t in ID_TABLES}


def test_one_rulz_per_library(data_dir, qapp):
    from rulz import app as app_mod

    first, problem = app_mod.single_instance_lock()
    assert problem is None and first.isLocked()
    assert app_mod.single_instance_lock() == (None, app_mod.ALREADY_OPEN)  # a second launch on the same library
    first.unlock()
    again, problem = app_mod.single_instance_lock()
    assert again is not None and problem is None
    again.unlock()


def test_a_lock_left_by_a_crash_is_taken_over(data_dir, qapp):
    import os
    import subprocess
    import sys

    from rulz import app as app_mod

    code = ("import os, sys; from rulz.app import single_instance_lock; l, _ = single_instance_lock(); "
            "sys.exit(3) if l is None else os._exit(0)")  # holds the lock, then dies without releasing it
    r = subprocess.run([sys.executable, "-c", code], cwd=os.path.dirname(os.path.dirname(__file__)), timeout=60)
    assert r.returncode == 0
    assert (data_dir / "rulz.lock").exists()
    lock, problem = app_mod.single_instance_lock()
    assert lock is not None and problem is None
    lock.unlock()


# ---- round 3 ---------------------------------------------------------------------------------------------
def test_the_first_kept_copy_is_never_overwritten(data_dir, qapp):
    from rulz import app as app_mod

    # The rebuild keeps failing (a column this version doesn't know): every launch tries again.
    make_old_library(V1_9_0, "ALTER TABLE faces ADD COLUMN later_thing TEXT;")
    as_it_was = full_dump(config.db_path())
    backup = config.db_path().with_name("library-before-1.10.0.db")
    assert app_mod._upgrade_library(qapp).startswith("refused")
    first = backup.read_bytes()
    assert full_dump(backup) == as_it_was
    db = Database()
    db.rename_person(1, "Mother")  # used meanwhile, with undo off
    db.close()
    assert app_mod._upgrade_library(qapp).startswith("refused")
    assert backup.read_bytes() == first


def test_a_partly_upgraded_table_keeps_its_next_id(data_dir):
    # An earlier try left photos AUTOINCREMENT with ids handed out up to 500; dropping it in the rebuild loses
    # its sqlite_sequence row.
    make_old_library(V1_9_0.replace("CREATE TABLE IF NOT EXISTS photos(\n    id INTEGER PRIMARY KEY,",
                                    "CREATE TABLE IF NOT EXISTS photos(\n    id INTEGER PRIMARY KEY AUTOINCREMENT,"))
    c = sqlite3.connect(str(config.db_path()), isolation_level=None)
    c.execute("UPDATE sqlite_sequence SET seq=500 WHERE name='photos'")
    assert c.execute("SELECT seq FROM sqlite_sequence WHERE name='photos'").fetchone() == (500,)
    c.close()
    db = Database()
    assert db.upgrade_ids() == "done"
    assert db.one("SELECT seq FROM sqlite_sequence WHERE name='photos'")[0] >= 500
    db.close()


def test_a_library_locked_by_another_program_isnt_upgraded_and_the_user_is_told(data_dir, qapp, monkeypatch):
    import time

    from rulz import app as app_mod
    from rulz import db as db_mod

    make_old_library(V1_9_0)
    monkeypatch.setattr(db_mod, "BUSY_WAIT", 0.5)
    told = []
    monkeypatch.setattr(app_mod, "_tell", lambda title, text: told.append(text))
    threads = []
    real = db_mod.library_needs_id_upgrade
    monkeypatch.setattr(db_mod, "library_needs_id_upgrade",
                        lambda p: threads.append(threading.current_thread() is threading.main_thread()) or real(p))
    holder = sqlite3.connect(str(config.db_path()), isolation_level=None)
    holder.execute("PRAGMA locking_mode=EXCLUSIVE")
    holder.execute("BEGIN EXCLUSIVE")
    holder.execute("UPDATE settings SET value=value")
    try:
        t0 = time.monotonic()
        assert app_mod._upgrade_library(qapp) == "busy"
        assert time.monotonic() - t0 < 10
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert threads == [False]  # the check runs on the upgrade thread too
    assert told and "another program is using it" in told[0] and "restart RulZ" in told[0]
    assert not config.db_path().with_name("library-before-1.10.0.db").exists()
    assert _autoinc(config.db_path()) == {t: False for t in ID_TABLES}
    assert app_mod._upgrade_library(qapp) == "done"  # the next launch


def test_a_lock_that_cant_be_made_keeps_rulz_from_starting(data_dir, qapp, monkeypatch):
    from PySide6 import QtCore

    from rulz import app as app_mod

    real = QtCore.QLockFile

    class NoLock:
        LockError = real.LockError

        def __init__(self, path):
            pass

        def setStaleLockTime(self, t):
            pass

        def tryLock(self, t):
            return False

        def error(self):
            return real.LockError.PermissionError
    monkeypatch.setattr(QtCore, "QLockFile", NoLock)
    lock, problem = app_mod.single_instance_lock()
    assert lock is None and problem != app_mod.ALREADY_OPEN
    assert problem.startswith("RulZ Image Organizer couldn't lock its library folder (") and str(data_dir) in problem


def test_a_library_folder_that_cant_be_made_keeps_rulz_from_starting(tmp_path, qapp, monkeypatch):
    from rulz import app as app_mod

    blocker = tmp_path / "a file"
    blocker.write_text("not a folder")
    monkeypatch.setenv("RULZ_DATA_DIR", str(blocker / "data"))
    lock, problem = app_mod.single_instance_lock()
    assert lock is None and "couldn't lock its library folder" in problem


# ---- round 4 ---------------------------------------------------------------------------------------------
def test_a_rebuild_clears_the_undo_history(data_dir):
    make_old_library(V1_9_0)
    db = Database()
    db.x("INSERT INTO undo_steps(id, label, at, app_version) VALUES(1, 'Old', 0, ?)", (config.APP_VERSION,))
    db.x("INSERT INTO undo_changes(id, step_id, tbl, op, k1) VALUES(1, 1, 'people', 'U', 1)")
    db.x("INSERT INTO undo_values VALUES(1, 'name', 'Mom', 'Mother')")
    aside = config.data_dir() / "undo" / "1"
    aside.mkdir(parents=True)
    (aside / "3.jpg").write_bytes(b"crop")
    assert db.upgrade_ids() == "done"
    for t in ("undo_steps", "undo_changes", "undo_values"):
        assert db.one(f"SELECT COUNT(*) FROM {t}")[0] == 0, t
    assert not aside.exists()
    db.close()


def test_a_try_after_one_that_didnt_finish_keeps_a_fresh_copy_too(data_dir, monkeypatch):
    make_old_library(V1_9_0)
    first_copy = config.db_path().with_name("library-before-1.10.0.db")
    fresh = config.db_path().with_name("library-before-1.10.0-2.db")
    db = Database()
    real = Database._rebuild_id_tables

    def io_error(self):
        raise sqlite3.OperationalError("disk I/O error")
    with monkeypatch.context() as m:
        m.setattr(Database, "_rebuild_id_tables", io_error)
        assert db.upgrade_ids().startswith("failed")
    assert first_copy.exists() and not fresh.exists()
    first = first_copy.read_bytes()
    assert db.get_setting("undo_upgrade_refused") is None  # not a lasting reason
    assert db.enable_undo() is False and "Restart RulZ" in db.undo_unavailable
    db.rename_person(1, "Mother")  # used meanwhile, with undo off
    before = full_dump(config.db_path())
    assert Database._rebuild_id_tables is real
    assert db.upgrade_ids() == "done"
    db.close()
    assert first_copy.read_bytes() == first  # the oldest copy stays as it was
    assert full_dump(fresh) == before
    # A later try overwrites only the second copy.
    from rulz.db import backup_before_rebuild

    fresh.write_bytes(b"an older second copy")
    backup_before_rebuild(config.db_path())
    assert first_copy.read_bytes() == first and fresh.read_bytes() != b"an older second copy"


def test_a_library_locked_when_the_rebuild_starts_is_busy(data_dir):
    make_old_library(V1_9_0)
    db = Database()
    holder = sqlite3.connect(str(config.db_path()), isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        db.conn.execute("PRAGMA busy_timeout=100")
        assert db.upgrade_ids() == "busy"
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert not db.ids_never_reused()
    db.close()


def test_a_library_locked_when_it_is_opened_tells_the_user(data_dir, qapp, monkeypatch):
    from rulz import app as app_mod

    make_old_library(V1_9_0)
    told = []
    monkeypatch.setattr(app_mod, "_tell", lambda title, text: told.append(text))

    def locked(self, *a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(Database, "__init__", locked)
    assert app_mod._upgrade_library(qapp) == "busy"
    assert told and "another program is using it" in told[0]


@pytest.mark.parametrize("extra", ["", "CREATE TABLE xmp_state(photo_id INTEGER PRIMARY KEY, sig TEXT NOT NULL);"],
                         ids=["1.10", "1.11 test build"])
def test_the_first_start_on_a_locked_1_10_library_tells_the_user_and_ends(data_dir, qapp, monkeypatch, extra):
    """1.11.0 adds a table, so the window can't open a 1.10 library while another program is writing to it."""
    import sys

    from PySide6 import QtWidgets

    from rulz import app as app_mod
    from rulz.ui import main_window

    class App:  # main() makes the application: the tests already have one
        setHighDpiScaleFactorRoundingPolicy = staticmethod(lambda policy: None)

        def __new__(cls, argv):
            return qapp

    make_old_library(V1_10_0, extra)
    before = full_dump(config.db_path())
    told = []
    monkeypatch.setattr(app_mod, "_tell", lambda title, text: told.append(text))
    monkeypatch.setattr(QtWidgets, "QApplication", App)
    monkeypatch.setattr(main_window, "UI_DB_TIMEOUT", 0.2)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)  # main() replaces it: put back after the test
    monkeypatch.setenv("RULZ_THEME", "dark")
    holder = sqlite3.connect(str(config.db_path()), isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        assert app_mod.main() == 1
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert len(told) == 1 and "another program is using it" in told[0] and "start RulZ again" in told[0]
    assert full_dump(config.db_path()) == before
    db = Database()  # the next start, with the library free
    assert db.one("SELECT 1 FROM sqlite_master WHERE name='xmp_written'") is not None
    assert db.one("SELECT 1 FROM sqlite_master WHERE name='xmp_state'") is None
    db.close()


def test_the_undo_button_says_when_undo_isnt_available_for_this_library(data_dir, qapp):
    from PySide6.QtCore import QTimer

    from rulz import app as app_mod
    from rulz.ui.main_window import MainWindow

    make_old_library(V1_9_0, "ALTER TABLE faces ADD COLUMN later_thing TEXT;")
    assert app_mod._upgrade_library(qapp).startswith("refused")
    w = MainWindow()
    try:
        tip = w.undo_btn.toolTip()
        assert tip.startswith("Undo isn't available for this library") and "Restart" not in tip
    finally:
        w.scanner.thread = None
        w.close()
        for t in w.findChildren(QTimer):
            t.stop()
        w.db.close()


def test_a_backup_that_cant_make_its_file_closes_the_library_and_tidies_up(data_dir, monkeypatch):
    from rulz import db as db_mod

    make_old_library(V1_9_0)
    dest = config.db_path().with_name("library-before-1.10.0.db")
    stale = [dest.with_name(dest.name + ".77.part"), dest.with_name(dest.name + ".77.part-journal")]
    for f in stale:
        f.write_bytes(b"left by a crash")
    opened = []
    real = sqlite3.connect

    class Src:
        def __init__(self, c):
            self.c, self.closed = c, False
            opened.append(self)

        def backup(self, out):
            self.c.backup(out)

        def close(self):
            self.closed = True
            self.c.close()

    def connect(path, *a, **k):
        if str(path).endswith(".part"):
            raise sqlite3.OperationalError("unable to open database file")
        return Src(real(path, *a, **k))
    monkeypatch.setattr(db_mod.sqlite3, "connect", connect)
    with pytest.raises(sqlite3.OperationalError):
        db_mod.backup_library(config.db_path(), dest)
    monkeypatch.setattr(db_mod.sqlite3, "connect", real)
    assert opened and all(s.closed for s in opened)
    assert not any(f.exists() for f in stale) and not dest.exists()
