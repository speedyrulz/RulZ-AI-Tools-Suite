"""Restoring a backup: checked before anything is touched, and then the whole old or the whole new library, wherever
RulZ or the PC stops."""
import errno
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from rulz import app as app_mod, backup, config
from rulz.db import Database
from test_backup import dump, fill, manifest, rewrite

REAL_OPEN = app_mod._open_window  # the fixture ``started`` puts another one there
STAYS = {"rulz.lock": b"1", "settings.ini": b"[x]", "ai_settings.json": b"{}", "ai.log": b"log",
         "library-before-1.10.0.db": b"old copy"}


def tree(folder) -> dict[str, bytes]:
    """Every file under ``folder``; databases by what is in them."""
    out = {}
    for at, _, files in os.walk(folder):
        for name in files:
            path = os.path.join(at, name)
            key = os.path.relpath(path, folder).replace(os.sep, "/")
            with open(path, "rb") as f:
                out[key] = f.read()
            if name == "library.db" and out[key].startswith(b"SQLite format 3"):
                out[key] = repr(dump(path)).encode()
    return {k: v for k, v in out.items() if not k.endswith(("library.db-wal", "library.db-shm"))}


def without_marks(dumped):
    """The rows of a library, without the two settings a restore adds."""
    return {**dumped, "settings": [r for r in dumped["settings"]
                                   if backup.RESTORED_KEY not in r and backup.REBUILD_KEY not in r]}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A backup of one library, and another library that is in use now. ``start()`` gives a fresh copy of that one's
    data folder with the restore waiting."""
    dest = tmp_path / "backups"
    dest.mkdir()
    monkeypatch.setenv("RULZ_DATA_DIR", str(tmp_path / "first"))
    db = Database()
    fill(db, tmp_path / "pics", 4, "From the backup")
    db.close()
    saved = SimpleNamespace(zip=backup.create(dest).path, db=dump(config.db_path()),
                            faces=tree(config.data_dir() / "faces"))

    monkeypatch.setenv("RULZ_DATA_DIR", str(tmp_path / "now"))
    db = Database()
    fill(db, tmp_path / "pics", 7, "In use now")
    db.close()
    now = config.data_dir()
    (now / "undo" / "3").mkdir(parents=True)
    (now / "undo" / "3" / "5.jpg").write_bytes(b"set aside")
    for name, data in STAYS.items():
        (now / name).write_bytes(data)
    old = tree(now)
    backup.stage_restore(saved.zip)
    n = []

    def start():
        n.append(1)
        data = tmp_path / f"try{len(n)}"
        shutil.copytree(now, data)
        monkeypatch.setenv("RULZ_DATA_DIR", str(data))
        return config.data_dir()  # (makes sure that the folder is there: not a step of the restore)

    monkeypatch.setattr(backup, "MOVE_WAIT", 0)
    return SimpleNamespace(backup=saved, old=old, start=start, pics=tmp_path / "pics", dest=dest)


def assert_new(world, data, outcome):
    """The library is the restored one, whole, and the whole old one is beside it."""
    assert outcome.status == "done" and outcome.usable, outcome
    now = tree(data)
    kept = [n for n in os.listdir(data) if n.startswith("before-restore-")]
    assert len(kept) == 1 and outcome.old_library == str(data / kept[0]) and outcome.old_library in outcome.message
    want = {**{f"{kept[0]}/{k}": v for k, v in world.old.items() if k not in STAYS}, **STAYS,
            **{f"faces/{k}": v for k, v in world.backup.faces.items()}}
    assert {k: v for k, v in now.items() if k != "library.db" and backup.STRAY not in k} == want
    assert without_marks(dump(data / "library.db")) == without_marks(world.backup.db)


def assert_old(world, data, outcome):
    """The library is as it was before the restore, whole, and nothing of the restore is left."""
    assert outcome.status == "failed" and outcome.usable and outcome.old_library is None, outcome
    assert "as it was" in outcome.message
    assert tree(data) == world.old
    assert not [n for n in os.listdir(data) if n.startswith(("before-restore-", "restore"))]


# ---- a stop after every single step ----------------------------------------------------------------------------------
class Stop(BaseException):
    """The PC went off: nothing after it happens either."""


OPERATIONS = ("rename", "replace", "unlink", "rmdir", "mkdir", "fsync")


class Power:
    """Goes off right before (``late`` False) or right after the n-th file operation."""

    def __init__(self, monkeypatch, n=None, late=False, fails=lambda op, args: False):
        self.n, self.late, self.done, self.off = n, late, 0, False
        self.monkeypatch, self.fails = monkeypatch, fails

    def __enter__(self):
        self.m = pytest.MonkeyPatch()
        for name in OPERATIONS:
            self.m.setattr(os, name, self._wrap(name, getattr(os, name)))
        return self

    def __exit__(self, *exc):
        self.m.undo()

    def _wrap(self, name, real):
        def op(*args, **kw):
            if self.off:
                raise Stop
            self.done += 1
            if self.done == self.n and not self.late:
                self.off = True
                raise Stop
            try:
                if self.fails(name, args):
                    raise PermissionError(errno.EACCES, "The process cannot access the file")
                return real(*args, **kw)
            finally:
                if self.done == self.n:
                    self.off = True
                    raise Stop
        return op


def stopped_at(monkeypatch, n, late, **kw) -> bool:
    """finish_restore, stopped at operation ``n``. False: it has fewer than that."""
    with Power(monkeypatch, n, late, **kw) as power:
        try:
            backup.finish_restore()
        except Stop:
            pass
        whole_or_marked()
        return power.off


def whole_or_marked():
    """While both databases are there, nothing may have moved: finish_restore goes by that when it can't read its
    marker. And without the marker, nothing of the old library may be on its way."""
    data = config.data_dir()
    kept = [n for n in os.listdir(data) if n.startswith("before-restore-")]
    if (data / "library.db").exists() and (data / backup.STAGED / "library.db").exists():
        assert not kept or not os.listdir(data / kept[0]), os.listdir(data / kept[0])
    if not (data / backup.MARKER).exists():
        assert (data / "library.db").exists()


def test_all_at_once(world):
    data = world.start()
    assert_new(world, data, backup.finish_restore())
    assert backup.finish_restore() is None  # and only once
    db = Database()
    assert db.get_setting(backup.REBUILD_KEY) == "1"
    mark = json.loads(db.get_setting(backup.RESTORED_KEY))
    assert mark["file"] == os.path.basename(world.backup.zip)
    assert abs(mark["created"] - time.time()) < 60 and mark["at"] >= mark["created"]
    assert db.one("SELECT name FROM people")[0] == "From the backup"
    db.close()


@pytest.mark.parametrize("late", [False, True], ids=["before", "after"])
def test_a_stop_at_every_step_ends_with_the_new_library(world, monkeypatch, late):
    n = 0
    while True:
        n += 1
        data = world.start()
        if not stopped_at(monkeypatch, n, late):
            break
        outcome = backup.finish_restore()
        if outcome is None:  # it stopped at the tidying up, after the marker went: all is done
            assert without_marks(dump(data / "library.db")) == without_marks(world.backup.db)
            assert not (data / backup.STAGED).exists() and not (data / backup.MARKER).exists()
        else:
            assert_new(world, data, outcome)
    assert n > 12, n


def test_two_stops_in_a_row(world, monkeypatch):
    n = 0
    while n < 60:
        n += 3
        data = world.start()
        if not stopped_at(monkeypatch, n, True):
            break
        again = 1 + n % 5
        while stopped_at(monkeypatch, again, again % 2 == 0):
            again += 4
            assert again < 100
        outcome = backup.finish_restore()
        assert outcome is None or outcome.status == "done"
        assert without_marks(dump(data / "library.db")) == without_marks(world.backup.db)
        kept = next(d for d in data.iterdir() if d.name.startswith("before-restore-"))
        assert tree(kept) == {k: v for k, v in world.old.items() if k not in STAYS}


# ---- back to the old library -----------------------------------------------------------------------------------------
def names_moved(world):
    """(folder it is moved from, its name) of every move of a restore that works."""
    moved = []
    data = world.start()

    def look(op, args):
        if op == "rename":
            moved.append((os.path.relpath(os.path.dirname(args[0]), data), os.path.basename(args[0])))
        return False

    with Power(None, fails=look):
        assert backup.finish_restore().status == "done"
    return moved


def in_use(data, where, name):
    path = os.path.normpath(os.path.join(data, where, name))
    return lambda op, args: op == "rename" and os.path.normpath(args[0]) == path


def test_a_file_that_stays_in_use_gives_the_old_library_back(world):
    moves = names_moved(world)
    assert [n for _, n in moves] == ["library.db", "thumbs", "faces", "undo", "faces", "library.db"]
    for where, name in moves:
        data = world.start()
        with Power(None, fails=in_use(data, where, name)):
            assert_old(world, data, backup.finish_restore())
        assert backup.finish_restore() is None  # it doesn't try again by itself later
        assert tree(data) == world.old


@pytest.mark.parametrize("late", [False, True], ids=["before", "after"])
def test_a_stop_at_every_step_back_ends_with_the_old_library(world, monkeypatch, late):
    """The last move fails, so everything goes back, and that is stopped too."""
    n = steps = 0
    while True:
        n += 1
        data = world.start()
        locked = in_use(data, backup.STAGED, "library.db")
        if not stopped_at(monkeypatch, n, late, fails=locked):
            break
        with Power(monkeypatch, fails=locked):  # still in use at the next start
            outcome = backup.finish_restore()
        steps += 1
        if outcome is None:  # it stopped at the tidying up, after the marker went
            assert tree(data) == world.old
        else:
            assert_old(world, data, outcome)
    assert steps > 30, steps


def test_a_restored_file_that_disappears_in_between(world, monkeypatch):
    """A virus scanner takes an unpacked file away after the old library was moved out."""
    for gone in ("faces", "library.db"):
        n = 0
        while True:
            n += 1
            data = world.start()
            assert stopped_at(monkeypatch, n, True)
            if backup._read_marker(data)["phase"] == "placing":
                break
        path = data / backup.STAGED / gone
        shutil.rmtree(path) if path.is_dir() else path.unlink()
        assert_old(world, data, backup.finish_restore())


@pytest.mark.parametrize("damage", ["gone", "changed", "faces", "all"])
def test_a_damaged_unpacked_backup_is_noticed_before_anything_moves(world, damage):
    data = world.start()
    staged = data / backup.STAGED
    if damage == "gone":
        (staged / "library.db").unlink()
    elif damage == "changed":
        with open(staged / "library.db", "r+b") as f:
            f.seek(5000)
            f.write(b"\0\1\2\3")
    else:
        shutil.rmtree(staged / "faces" if damage == "faces" else staged)
    moved = []
    with Power(None, fails=lambda op, args: moved.append(1) if op == "rename" else False):
        assert_old(world, data, backup.finish_restore())
    assert not moved


def test_when_neither_way_works_nothing_may_open_the_library(world):
    data = world.start()

    def locked(op, args):  # after the database has left, nothing can be moved any more
        return op == "rename" and not (data / "library.db").exists()

    with Power(None, fails=locked):
        outcome = backup.finish_restore()
        assert outcome.status == "failed" and not outcome.usable
        assert "Nothing is lost" in outcome.message and "start RulZ again" in outcome.message
        assert not backup.cancel_staged()  # only finish_restore can end this
        with pytest.raises(backup.BackupError, match="isn't finished"):
            backup.stage_restore(world.backup.zip)
        assert not backup.finish_restore().usable
    assert_old(world, data, backup.finish_restore())


def test_a_marker_that_cant_be_read(world):
    data = world.start()
    (data / backup.MARKER).write_bytes(b'{"format": 1, "pha')
    assert_old(world, data, backup.finish_restore())  # nothing had moved

    data = world.start()
    (data / backup.MARKER).write_bytes(b"\0" * 100)
    os.rename(data / "library.db", data / "elsewhere.db")  # something had
    outcome = backup.finish_restore()
    assert outcome.status == "failed" and not outcome.usable and (data / "elsewhere.db").exists()
    assert (data / backup.MARKER).exists()


@pytest.mark.parametrize("values", [{"old_dir": "../../x", "phase": "moving"}, {"old": ["../settings.ini"]},
                                    {"new": ["library.db", "../x"]}, {"format": 2}, {"phase": "?"},
                                    {"phase": "moving"}])
def test_a_marker_never_leads_out_of_the_folder(world, values):
    data = world.start()
    marker = data / backup.MARKER
    marker.write_text(json.dumps({**json.loads(marker.read_text()), **values}))
    assert_old(world, data, backup.finish_restore())


def test_an_older_rulz_started_in_between(world, monkeypatch):
    """A RulZ that knows nothing of restores opens the data folder after the old library left: what it makes is kept,
    and the restore still ends as it should."""
    n = 0
    seen = set()
    while True:
        n += 1
        data = world.start()
        if not stopped_at(monkeypatch, n, True):
            break
        state = backup._read_marker(data)
        if state is None or (data / "library.db").exists():
            continue
        seen.add(state["phase"])
        db = Database()
        db.create_person("Made in between")
        db.close()
        (data / "thumbs" / "zz").mkdir(parents=True, exist_ok=True)
        outcome = backup.finish_restore()
        assert outcome.status == "done"
        assert without_marks(dump(data / "library.db")) == without_marks(world.backup.db)
        kept = next(d for d in data.iterdir() if d.name.startswith("before-restore-"))
        assert "Made in between" in repr(dump(kept / backup.STRAY / "library.db"))
        assert {k: v for k, v in tree(kept).items() if backup.STRAY not in k} == {
            k: v for k, v in world.old.items() if k not in STAYS}
    assert seen == {"moving", "placing"}


def test_an_empty_library_is_never_taken_for_the_restored_one(world, monkeypatch):
    """The unpacked database disappears after the old library left, and an older RulZ makes a new, empty one."""
    n = 0
    while True:
        n += 1
        data = world.start()
        assert stopped_at(monkeypatch, n, True)
        if backup._read_marker(data)["phase"] == "placing" and not (data / "library.db").exists():
            break
    (data / backup.STAGED / "library.db").unlink()
    Database().close()
    outcome = backup.finish_restore()
    assert outcome.status == "failed" and outcome.usable
    now = tree(data)
    assert {k: v for k, v in now.items() if backup.STRAY not in k} == world.old
    assert any(k.endswith(f"{backup.STRAY}/library.db") for k in now)


def test_a_library_used_before_the_marker_said_done_stays(world, monkeypatch):
    """Stopped after the last move, and an older RulZ then worked with the restored library: that work isn't lost."""
    n = 0
    while True:
        n += 1
        data = world.start()
        assert stopped_at(monkeypatch, n, True)
        if (data / "library.db").exists() and backup._read_marker(data)["phase"] == "placing":
            break
    db = Database()
    db.create_person("New work")
    db.close()
    assert backup.finish_restore().status == "done"
    assert "New work" in repr(dump(data / "library.db"))


def test_the_write_ahead_log_goes_with_the_old_library(world):
    data = world.start()
    writer = subprocess.run([sys.executable, "-c", """
import os, sqlite3, sys
c = sqlite3.connect(sys.argv[1], isolation_level=None)
c.execute("PRAGMA wal_autocheckpoint=0")
c.execute("INSERT INTO people(name) VALUES('Last edit')")
os._exit(0)  # RulZ died: the edit is only in the log
""", str(data / "library.db")], timeout=30)
    assert writer.returncode == 0 and (data / "library.db-wal").stat().st_size
    outcome = backup.finish_restore()
    kept = data / os.path.basename(outcome.old_library)
    assert "Last edit" in (kept / "library.db").read_bytes().decode("latin-1")  # in the file itself
    assert not list(data.glob("library.db-*")) and not list(kept.glob("library.db-*"))


@pytest.mark.parametrize("old", ["gone", "empty", "text", "cut"])
def test_a_library_that_is_missing_or_damaged_is_replaced(world, monkeypatch, old):
    data = world.start()
    backup.cancel_staged()
    path = data / "library.db"
    raw = path.read_bytes()
    if old == "gone":
        path.unlink()
    else:
        path.write_bytes({"empty": b"", "text": b"this is no database " * 500, "cut": raw[:4096 * 5 + 7]}[old])
        (data / "library.db-wal").write_bytes(b"a log nobody can read")
    backup.stage_restore(world.backup.zip)
    was = path.read_bytes() if old in ("text", "cut") else None
    outcome = backup.finish_restore()
    assert outcome.status == "done"
    assert without_marks(dump(path)) == without_marks(world.backup.db)
    if was:
        assert (data / outcome.old_library / "library.db").read_bytes() == was


def test_into_an_empty_folder_everything_is_the_same(world, tmp_path, monkeypatch):
    monkeypatch.setenv("RULZ_DATA_DIR", str(tmp_path / "new pc"))
    backup.stage_restore(world.backup.zip)
    outcome = backup.finish_restore()
    assert outcome.status == "done" and outcome.old_library is None
    data = config.data_dir()
    assert sorted(os.listdir(data)) == ["faces", "library.db"]
    assert without_marks(dump(data / "library.db")) == world.backup.db
    assert tree(data / "faces") == world.backup.faces
    db = Database()  # and ids go on where they were
    assert db.create_person("Next") == 2 and db.ids_never_reused()
    db.close()


# ---- the first half --------------------------------------------------------------------------------------------------
@pytest.fixture
def here(world):
    """The data folder in use, with nothing waiting."""
    data = world.start()
    assert backup.cancel_staged()
    assert tree(data) == world.old
    return data


def refused(world, data, words, path=None):
    with pytest.raises(backup.BackupError, match=words) as e:
        backup.stage_restore(path or world.backup.zip)
    assert not [n for n in os.listdir(data) if n.startswith("restore")]
    assert tree(data) == world.old and backup.finish_restore() is None
    return str(e.value)


def test_nothing_waits_nothing_happens(here):
    assert backup.finish_restore() is None and backup.cancel_staged()


def test_staging_changes_nothing_until_the_marker_is_there(world, here, monkeypatch):
    monkeypatch.setattr(backup, "_write_marker", lambda *a: (_ for _ in ()).throw(Stop()))
    with pytest.raises(Stop):
        backup.stage_restore(world.backup.zip)
    monkeypatch.undo()


def test_a_stop_while_it_is_unpacked_leaves_nothing_waiting(world, here):
    (here / backup.STAGED).mkdir()
    (here / backup.STAGED / "library.db").write_bytes(b"half")
    (here / (backup.MARKER + ".tmp")).write_bytes(b"{")
    assert backup.finish_restore() is None
    assert tree(here) == world.old


def test_a_cancel_at_any_time_leaves_nothing_waiting(world, here):
    for n in range(1, 200):
        asked = []

        def stop():
            asked.append(1)
            return len(asked) >= n

        try:
            backup.stage_restore(world.backup.zip, None, stop)
        except backup.Cancelled as e:
            assert "wasn't changed" in str(e)
            assert not [x for x in os.listdir(here) if x.startswith("restore")]
        else:
            break
    assert 8 < n < 199


def test_a_second_restore_takes_the_place_of_one_that_waits(world, here):
    backup.stage_restore(world.backup.zip)
    backup.stage_restore(world.backup.zip)
    assert_new(world, here, backup.finish_restore())


def test_progress(world, here):
    heard = []
    backup.stage_restore(world.backup.zip, lambda *a: heard.append(a))
    assert heard and all(0 <= done <= total for done, total, _ in heard)


def test_damaged_backups_are_refused(world, here, tmp_path):
    bad = tmp_path / "bad.zip"
    for change in (lambda f: f.update({"faces/01/1.jpg": f["faces/01/1.jpg"][:-1] + b"?"}),
                   lambda f: f.update({"library.db": f["library.db"][:5000] + b"?" + f["library.db"][5001:]}),
                   lambda f: f.update({"faces/01/1.jpg": f["faces/02/2.jpg"], "faces/02/2.jpg": f["faces/01/1.jpg"]})):
        refused(world, here, "damaged", rewrite(world.backup.zip, change, bad))
    raw = bytearray(open(world.backup.zip, "rb").read())
    raw[len(raw) // 2] ^= 0xFF
    bad.write_bytes(raw)
    refused(world, here, "damaged", bad)
    bad.write_bytes(raw[:len(raw) // 2])
    refused(world, here, "damaged", bad)
    refused(world, here, "newer version", rewrite(world.backup.zip, lambda f: manifest(f, app_version="77.1"), bad))


def with_library(change):
    """A change to the files of a backup: another library in it, with the right checksum."""
    import hashlib

    def go(files):
        path = config.data_dir().parent / "work.db"
        path.write_bytes(files["library.db"])
        c = sqlite3.connect(str(path), isolation_level=None)
        c.execute("PRAGMA foreign_keys=OFF")
        change(c)
        c.close()
        raw = files["library.db"] = path.read_bytes()
        path.unlink()
        parts = json.loads(files["manifest.json"])["parts"]
        parts["library.db"] = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        manifest(files, parts=parts)
    return go


def test_a_library_that_isnt_right_inside_is_refused(world, here, tmp_path):
    bad = tmp_path / "bad.zip"
    for sql in ("DROP TABLE albums", "ALTER TABLE photos RENAME COLUMN fp TO something", "DELETE FROM people",
                "INSERT INTO album_photos(album_id, photo_id) VALUES(77, 78)"):
        refused(world, here, "damaged", rewrite(world.backup.zip, with_library(lambda c: c.execute(sql)), bad))

    def break_index(c):
        c.execute("PRAGMA writable_schema=ON")
        c.execute("UPDATE sqlite_master SET sql=replace(sql, '(taken_at)', '(size)') WHERE name='ix_photos_taken'")

    refused(world, here, "damaged", rewrite(world.backup.zip, with_library(break_index), bad))


def test_names_that_lead_elsewhere_are_refused(world, here, tmp_path):
    for name in ("../evil.jpg", "faces/../../evil.jpg", "/evil.jpg", "C:\\evil.jpg", "faces\\01\\1.jpg", "faces/01/",
                 "faces/01/1.jpg:x", "settings.ini", "faces/01/\u0661.jpg"):
        def add(files, counted=False):
            files[name] = b"x"
            crops = backup._Crops()
            for k, v in files.items():
                if k not in ("library.db", "manifest.json"):
                    crops.add(k, v)
            parts = json.loads(files["manifest.json"])["parts"]
            manifest(files, parts={**parts, "faces": crops.part()} if counted else parts)

        refused(world, here, "damaged", rewrite(world.backup.zip, add, tmp_path / "bad.zip"))
        # also when somebody made its checksums fit
        refused(world, here, "damaged", rewrite(world.backup.zip, lambda f: add(f, True), tmp_path / "bad.zip"))
    assert not list(tmp_path.rglob("evil*"))


def test_old_loose_ends_in_a_library_dont_make_its_backup_useless(world, here, tmp_path):
    db = Database()
    db.x("PRAGMA foreign_keys=OFF")
    db.x("INSERT INTO rejections(face_id, person_id) VALUES(9999, 9998)")
    db.close()
    path = backup.create(world.dest).path
    backup.stage_restore(path)
    assert backup.finish_restore().status == "done"
    assert "9999" in repr(dump(here / "library.db")["rejections"])


def test_not_enough_room(world, here, monkeypatch):
    monkeypatch.setattr(backup.shutil, "disk_usage", lambda p: SimpleNamespace(free=1000))
    assert "wasn't changed" in refused(world, here, "isn't enough room")


def test_the_drive_fills_up_while_it_is_unpacked(world, here, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(backup, "_write_marker", lambda *a: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
        refused(world, here, "enough room")


def test_photos_on_their_way_to_the_recycle_bin_are_dealt_with_first(world, here, tmp_path):
    """The library is the only one that knows a photo's hidden second name."""
    folder = tmp_path / "pics"
    folder.mkdir()
    guard, name = folder / ".rulz-guard-1.jpg", folder / "a.jpg"
    guard.write_bytes(b"the photo")
    db = Database()
    db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id) VALUES(?,?,1)", (str(guard), str(name)))
    backup.stage_restore(world.backup.zip)
    assert name.read_bytes() == b"the photo" and not guard.exists()
    assert db.one("SELECT COUNT(*) FROM recycle_guards")[0] == 0
    backup.cancel_staged()

    away = tmp_path / "drive that is away"
    db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id) VALUES(?,?,1)",
         (str(away / ".rulz-guard-2.jpg"), str(away / "b.jpg")))
    with pytest.raises(backup.BackupError, match="1 photo is still on the way to the Recycle Bin"):
        backup.stage_restore(world.backup.zip)
    assert backup.finish_restore() is None
    assert db.one("SELECT COUNT(*) FROM recycle_guards")[0] == 1
    db.close()


def test_a_library_another_program_uses_isnt_taken_for_a_damaged_one(world, here, monkeypatch):
    class Locked(Database):
        def __init__(self, path=None, timeout=30):
            super().__init__(path, 0.2)

    monkeypatch.setattr(backup, "Database", Locked)
    holder = sqlite3.connect(str(here / "library.db"), isolation_level=None)
    holder.execute("PRAGMA locking_mode=EXCLUSIVE")
    holder.execute("BEGIN EXCLUSIVE")
    holder.execute("UPDATE settings SET value=value")
    try:
        with pytest.raises(backup.BackupError, match="another program is using it"):
            backup.stage_restore(world.backup.zip)
    finally:
        holder.close()
    assert backup.finish_restore() is None


def test_a_backup_without_face_pictures(world, here):
    path = backup.create(world.dest, faces=False).path
    backup.stage_restore(path)
    assert backup.finish_restore().status == "done"
    assert not (here / "faces").exists()  # the old ones belong to other faces now


# ---- the app ---------------------------------------------------------------------------------------------------------
@pytest.fixture
def started(qapp, monkeypatch):
    """main() without a window: ``run(*args)`` returns what it did, in order."""
    from PySide6 import QtWidgets

    from rulz import app as app_mod

    class App:  # main() makes the application: the tests already have one
        setHighDpiScaleFactorRoundingPolicy = staticmethod(lambda policy: None)

        def __new__(cls, argv):
            return SimpleNamespace(**{n: lambda *a: None for n in (
                "setApplicationName", "setOrganizationName", "setWindowIcon", "processEvents")},
                exec=lambda: did.append("exec") or 0)

    did: list = []
    win = SimpleNamespace(show=lambda: None, showMinimized=lambda: None, restart_requested=False)
    monkeypatch.setattr(QtWidgets, "QApplication", App)
    monkeypatch.setattr(app_mod, "_tell", lambda title, text: did.append(text))
    from rulz.ui import theme

    monkeypatch.setattr(theme, "apply", lambda app: None)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setenv("RULZ_THEME", "dark")

    def opened():
        db = Database()
        did.append("open: " + ", ".join(p.name for p in db.named_people()))
        db.close()
        return win

    monkeypatch.setattr(app_mod, "_open_window", opened)

    def again():
        lock, _ = app_mod.single_instance_lock()
        did.append("start again" if lock is not None else "start again, but the lock is still held")
        lock.unlock()

    monkeypatch.setattr(app_mod, "_start_again", again)

    def run(*args):
        did.clear()
        monkeypatch.setattr(sys, "argv", ["run.py", *args])
        return app_mod.main(), list(did)

    return SimpleNamespace(run=run, win=win, app=app_mod)


def test_a_waiting_restore_is_finished_before_the_library_is_opened(world, started):
    data = world.start()
    (data / "rulz.lock").unlink()
    code, did = started.run()
    assert (code, did) == (0, ["open: From the backup", "exec"])
    assert started.win.restore_outcome.status == "done"
    assert started.run() == (0, ["open: From the backup", "exec"]) and started.win.restore_outcome is None


def test_when_it_fails_the_user_is_told_and_the_old_library_opens(world, started):
    data = world.start()
    (data / "rulz.lock").unlink()
    (data / backup.STAGED / "library.db").unlink()
    code, did = started.run()
    assert code == 0 and "couldn't be restored" in did[0] and did[1:] == ["open: In use now", "exec"]


@pytest.mark.parametrize("how", ["unusable", "raises"])
def test_rulz_doesnt_open_a_library_that_is_neither(world, started, monkeypatch, how):
    data = world.start()
    (data / "rulz.lock").unlink()

    def finish():
        if how == "raises":
            raise RuntimeError("something")
        return backup.RestoreOutcome("failed", "Nothing is lost. Start RulZ again.", usable=False)

    monkeypatch.setattr(backup, "finish_restore", finish)
    code, did = started.run()
    assert code == 1 and len(did) == 1 and "Nothing is lost" in did[0]
    lock, _ = started.app.single_instance_lock()  # and lets go of its lock
    assert lock is not None
    lock.unlock()


def test_rulz_starts_again_once_the_lock_is_free(world, started):
    data = world.start()
    (data / "rulz.lock").unlink()
    started.win.restart_requested = True
    code, did = started.run()
    assert code == 0 and did[-2:] == ["exec", "start again"]


def test_after_a_restart_it_waits_for_the_other_rulz(world, started):
    data = world.start()
    (data / "rulz.lock").unlink()
    first, _ = started.app.single_instance_lock()
    assert started.run() == (0, [started.app.ALREADY_OPEN])  # an ordinary second start doesn't
    threading.Timer(0.5, first.unlock).start()
    code, did = started.run(started.app.AFTER_RESTART)
    assert code == 0 and did == ["open: From the backup", "exec"]


@pytest.mark.parametrize("frozen", [False, True])
def test_how_rulz_starts_itself_again(monkeypatch, tmp_path, frozen):
    from rulz import app as app_mod
    from rulz.ui import common

    calls, dlls = [], []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: calls.append((cmd, kw)))
    monkeypatch.setattr(common, "_set_dll_directory", dlls.append)
    if frozen:
        bundle = str(tmp_path / "_internal")
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(sys, "_MEIPASS", bundle, raising=False)
        monkeypatch.setenv("_PYI_ARCHIVE_FILE", "x")
    app_mod._start_again()
    (cmd, kw), = calls
    assert cmd[0] == sys.executable and cmd[-1] == "--after-restart"
    assert "_PYI_ARCHIVE_FILE" not in kw["env"] and kw["env"]["RULZ_DATA_DIR"] == os.environ["RULZ_DATA_DIR"]
    if frozen:
        assert len(cmd) == 2 and dlls == [None, bundle]
    else:
        assert os.path.isfile(cmd[1]) and os.path.basename(cmd[1]) == "run.py" and dlls == []


# ---- a backup somebody made up ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("guard, original, state", [
    ("diary.txt", "gone.txt", 1), ("diary.txt", "gone.txt", 0), ("sub/.rulz-guard-0123456789abcdef.txt", "gone.txt", 0),
    (".rulz-guard-0123456789abcdef.jpg", "gone.txt", 0), (".rulz-guard-my-diary.txt", "gone.txt", 1)])
def test_a_backup_that_names_other_files_as_safety_copies_is_refused(world, here, tmp_path, guard, original, state):
    """The next scan would delete or rename them."""
    def change(c):
        c.execute("INSERT INTO recycle_guards(guard_path, original_path, state) VALUES(?,?,?)",
                  (f"{tmp_path}/{guard}", f"{tmp_path}/{original}", state))

    refused(world, here, "damaged", rewrite(world.backup.zip, with_library(change), tmp_path / "bad.zip"))


def test_real_safety_records_in_a_backup_are_kept(world, here, tmp_path):
    row = (str(tmp_path / ".rulz-guard-0123456789abcdef.JPG"), str(tmp_path / "a.JPG"), 7, 0)
    path = rewrite(world.backup.zip, with_library(lambda c: c.execute(
        "INSERT INTO recycle_guards(guard_path, original_path, photo_id, state) VALUES(?,?,?,?)", row)),
        tmp_path / "good.zip")
    backup.stage_restore(path)
    assert backup.finish_restore().status == "done"
    db = Database()
    assert [tuple(r) for r in db.q("SELECT guard_path, original_path, photo_id, state FROM recycle_guards")] == [row]
    db.close()


@pytest.mark.parametrize("raw", [b"[" * 200_000, b'{"old_dir":' * 200_000, b"[" * (3 << 20)],
                         ids=["list", "dict", "too long"])
def test_a_marker_nested_without_end_is_only_a_damaged_one(world, raw):
    data = world.start()
    (data / backup.MARKER).write_bytes(raw)
    assert_old(world, data, backup.finish_restore())


@pytest.mark.parametrize("values", [{"created": 1e17}, {"created": -1}, {"created": 2 ** 61}, {"why": [[[[[["x"]]]]]]}],
                         ids=["float", "negative", "int", "nested"])
def test_a_marker_with_absurd_values_is_only_a_damaged_one(world, values):
    data = world.start()
    marker = data / backup.MARKER
    marker.write_text(json.dumps({**json.loads(marker.read_text()), **values}))
    assert_old(world, data, backup.finish_restore())


# ---- the library is damaged when RulZ starts -------------------------------------------------------------------------
CLOSE, RESTORE = "Close RulZ", "Restore from backup\u2026"


@pytest.fixture
def damaged(world, here, qapp, monkeypatch):
    """RulZ starting with a damaged library. ``answers``: the button to press in each window, in order, or (at a file
    picker) the file; ``shown`` hears every window's texts. ``open()`` is what main() does."""
    from PySide6.QtWidgets import QFileDialog, QLabel, QPushButton, QWidget

    from rulz.ui import dialogs, main_window

    (here / "rulz.lock").unlink()
    raw = (here / "library.db").read_bytes()
    (here / "library.db").write_bytes(b"this is not a library " * 900)
    box = SimpleNamespace(app=app_mod, data=here, answers=[], shown=[], told=[], built=[], good=raw,
                          bad=(here / "library.db").read_bytes(), primary=[])

    def run(dlg):
        box.shown.append("\n".join(x.text() for x in dlg.findChildren(QLabel)))
        found = {b.text(): b for b in dlg.findChildren(QPushButton)}
        box.primary.append([t for t, b in found.items() if b.isDefault()])
        found[box.answers.pop(0)].click()
        return dlg.result() == dlg.DialogCode.Accepted

    class Window(QWidget):
        """Opens the library as the real one does, and holds on to it when it can't be read."""

        def __init__(self):
            super().__init__()
            self.db = Database()
            self.restore_outcome = None
            box.built.append(self)
            self.names = [p.name for p in self.db.named_people()]

    monkeypatch.setattr(dialogs, "run", run)
    monkeypatch.setattr(main_window, "MainWindow", Window)
    monkeypatch.setattr(app_mod, "_tell", lambda title, text: box.told.append(text))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (box.answers.pop(0), ""))

    def go():
        lock, _ = app_mod.single_instance_lock()
        app_mod._starting = app_mod._Starting(qapp)
        try:
            return app_mod._open_window()
        finally:
            app_mod._starting = None
            lock.unlock()

    box.open = go
    yield box
    for w in box.built:
        w.db.close()


def test_a_damaged_library_is_restored_at_the_start(world, damaged):
    damaged.answers = [RESTORE, world.backup.zip, "Restore"]
    win = damaged.open()
    assert win.names == ["From the backup"] and not damaged.told and not damaged.answers
    assert win.restore_outcome is None  # main() sets it
    offer, sure = damaged.shown
    assert "damaged" in offer and str(config.db_path()) in offer and "photos are not affected" in offer
    assert backup.inspect(world.backup.zip).date_text in sure and "4 photos" in sure and "1 person" in sure
    assert "before-restore-" in sure and "restarts" not in sure
    assert damaged.primary == [[RESTORE], ["Restore"]]
    kept, = damaged.data.glob("before-restore-*")
    assert (kept / "library.db").read_bytes() == damaged.bad and (kept / "undo" / "3" / "5.jpg").exists()
    assert not (damaged.data / backup.MARKER).exists() and not (damaged.data / backup.STAGED).exists()


def test_the_window_hears_of_a_restore_at_the_start(world, damaged, started, monkeypatch):
    damaged.answers = [RESTORE, world.backup.zip, "Restore"]
    wins = []
    monkeypatch.setattr(damaged.app, "_open_window", lambda: wins.append(REAL_OPEN()) or wins[0])
    from PySide6 import QtWidgets

    monkeypatch.setattr(QtWidgets.QApplication, "topLevelWidgets", staticmethod(lambda: []), raising=False)
    code, did = started.run()
    assert (code, did) == (0, ["exec"]) and wins[0].names == ["From the backup"]
    assert wins[0].restore_outcome.status == "done" and "before-restore-" in wins[0].restore_outcome.message
    lock, _ = started.app.single_instance_lock()
    assert lock is not None
    lock.unlock()


def test_the_user_can_close_or_think_again(world, damaged):
    for answers in ([CLOSE], [RESTORE, "", CLOSE], [RESTORE, world.backup.zip, "Cancel", CLOSE]):
        damaged.answers = answers
        assert damaged.open() is None and not damaged.answers and not damaged.told
        assert (damaged.data / "library.db").read_bytes() == damaged.bad
        assert not list(damaged.data.glob("before-restore-*")) and backup.finish_restore() is None


def test_a_file_that_is_no_good_backup_is_said_and_another_can_be_chosen(world, damaged, tmp_path):
    other, cut = tmp_path / "holiday.zip", tmp_path / "cut.zip"
    other.write_bytes(b"no zip")
    rewrite(world.backup.zip, lambda f: f.update({"faces/01/1.jpg": f["faces/01/1.jpg"][:-1] + b"?"}), cut)
    damaged.answers = [RESTORE, str(other), RESTORE, str(cut), "Restore", RESTORE, world.backup.zip, "Restore"]
    assert damaged.open().names == ["From the backup"] and not damaged.answers
    assert len(damaged.told) == 2
    assert "isn't a RulZ" in damaged.told[0] and "backup is damaged" in damaged.told[1]


@pytest.mark.parametrize("where", ["inspect", "stage_restore", "_prepare_library"])
def test_whatever_goes_wrong_ends_in_a_plain_message(world, damaged, monkeypatch, where):
    def broken(*a, **k):
        raise RuntimeError("something nobody thought of")

    monkeypatch.setattr(backup, where, broken)
    damaged.answers = [RESTORE, world.backup.zip, *([] if where == "inspect" else ["Restore"]), CLOSE]
    assert damaged.open() is None and not damaged.answers
    told, = damaged.told
    assert "something nobody thought of" in told and "wasn't changed" in told and "Traceback" not in told
    assert (damaged.data / "library.db").read_bytes() == damaged.bad
    assert backup.finish_restore() is None


def test_files_that_stay_in_use_give_the_damaged_library_back(world, damaged):
    damaged.answers = [RESTORE, world.backup.zip, "Restore", CLOSE]
    with Power(None, fails=in_use(damaged.data, backup.STAGED, "library.db")):
        assert damaged.open() is None
    assert len(damaged.told) == 1 and "as it was before" in damaged.told[0]
    assert (damaged.data / "library.db").read_bytes() == damaged.bad
    assert (damaged.data / "undo" / "3" / "5.jpg").exists() and not list(damaged.data.glob("before-restore-*"))


def test_nothing_opens_while_the_library_is_neither(world, damaged):
    damaged.answers = [RESTORE, world.backup.zip, "Restore"]

    def locked(op, args):
        return op == "rename" and not (damaged.data / "library.db").exists()

    with Power(None, fails=locked):
        assert damaged.open() is None
    assert len(damaged.built) == 0 and "Nothing is lost" in damaged.told[0] and not damaged.answers
    assert backup.finish_restore().usable and (damaged.data / "library.db").read_bytes() == damaged.bad


@pytest.mark.parametrize("error, code", [
    ("database or disk is full", sqlite3.SQLITE_FULL),
    ("attempt to write a readonly database", sqlite3.SQLITE_READONLY),
    ("unable to open database file", sqlite3.SQLITE_CANTOPEN), ("database is locked", sqlite3.SQLITE_BUSY)])
def test_a_drive_that_is_full_or_read_only_is_no_damaged_library(damaged, monkeypatch, error, code):
    from rulz.ui import main_window

    def fail():
        e = sqlite3.OperationalError(error)
        e.sqlite_errorcode = code
        raise e

    monkeypatch.setattr(main_window, "MainWindow", fail)
    assert damaged.open() is None and len(damaged.told) == 1 and not damaged.shown


def test_in_the_background_it_is_only_said(damaged, monkeypatch):
    monkeypatch.setenv("RULZ_BACKGROUND", "1")
    assert damaged.open() is None and not damaged.shown
    assert len(damaged.told) == 1 and "photos are not affected" in damaged.told[0]


def test_without_the_lock_no_library_is_exchanged(damaged):
    assert damaged.app._open_window() is None and not damaged.shown and len(damaged.told) == 1


def test_a_library_damaged_further_in_can_be_replaced_too(world, damaged):
    """It opens, and only reading the people fails: the window that couldn't be made must let go of the file. And a
    photo on its way to the Recycle Bin can't be waited for: this library can't be scanned any more."""
    path = damaged.data / "library.db"
    path.write_bytes(damaged.good)
    c = sqlite3.connect(str(path), isolation_level=None)
    away = damaged.data.parent / "drive that is away"
    c.execute("INSERT INTO recycle_guards(guard_path, original_path) VALUES(?,?)",
              (str(away / ".rulz-guard-2.jpg"), str(away / "b.jpg")))
    page = c.execute("SELECT rootpage FROM sqlite_master WHERE name='people'").fetchone()[0]
    size = c.execute("PRAGMA page_size").fetchone()[0]
    c.close()
    with open(path, "r+b") as f:
        f.seek((page - 1) * size)
        f.write(b"\xaa" * size)
    was = path.read_bytes()
    damaged.answers = [RESTORE, world.backup.zip, "Restore"]
    win = damaged.open()
    assert win.names == ["From the backup"] and not damaged.told
    kept, = damaged.data.glob("before-restore-*")
    assert (kept / "library.db").read_bytes()[(page - 1) * size:page * size] == b"\xaa" * size and len(was)
    with pytest.raises(sqlite3.ProgrammingError):
        damaged.built[0].db.one("SELECT 1")


def test_the_whole_app_with_a_damaged_library(world, here, tmp_path):
    """The real windows, in a process of its own: nothing closes early, and the restored library opens."""
    (here / "rulz.lock").unlink()
    (here / "library.db").write_bytes(b"this is not a library " * 900)
    env = {**os.environ, "RULZ_THEME": "dark", "QT_QPA_PLATFORM": "offscreen",
           "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}
    got = subprocess.run([sys.executable, "-c", WHOLE_APP, world.backup.zip], env=env, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=25)
    assert got.returncode == 0, got.stderr[-3000:]
    assert got.stdout.split("\n")[:4] == [
        "Your library is damaged > Restore from backup\u2026", "Restore this backup? > Restore",
        "window: From the backup, done", "closed 0"], got.stdout + got.stderr[-3000:]


WHOLE_APP = """
import sys
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QPushButton
sys.stdout.reconfigure(encoding="utf-8")
from rulz import app
from rulz.ui import dialogs, main_window

app._tell = lambda title, text: print("told:", text, flush=True)
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (sys.argv[1], ""))
wanted = ["Restore from backup\u2026", "Restore"]
real_exec = QDialog.exec

def run(dlg):
    def press():
        text = wanted.pop(0)
        print(dlg.windowTitle(), ">", text, flush=True)
        next(b for b in dlg.findChildren(QPushButton) if b.text() == text).click()
    QTimer.singleShot(50, press)
    return dlg.exec() == QDialog.Accepted

dialogs.run = run
join = app._run_with_note

def slow(a, work, name, text):  # long enough for the note to show, and to be the last window that closes
    import time
    join(a, lambda: (time.sleep(1.2), work()), name, text)

app._run_with_note = slow

def start_up(self, had_folders):
    names = ", ".join(p.name for p in self.db.named_people())
    print(f"window: {names}, {self.restore_outcome.status}", flush=True)
    self.close()

main_window.MainWindow._start_up = start_up
argv, sys.argv = sys.argv, sys.argv[:]
code = app.main()
print("closed", code, flush=True)
sys.exit(code)
"""
