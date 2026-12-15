"""One photo to the Recycle Bin: what can happen to it, and what a stopped RulZ leaves behind (rulz/recycle.py)."""
import os
import sqlite3
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from conftest import REAL_RECYCLE
from PIL import Image

from rulz import duplicates, recycle, scanner
from rulz.db import Database
from test_transfer import _id, _scan, _sync, _tag


class Crash(BaseException):
    """RulZ (or the PC) stops right here: nothing in RulZ catches it."""


def crash(*_):
    raise Crash


def _lib(db, folder, names=("keep.jpg", "extra.jpg")):
    """Identical photos, scanned; the second is a favourite, in an album, and has a face named Mom."""
    folder.mkdir(parents=True, exist_ok=True)
    Image.radial_gradient("L").resize((320, 240)).convert("RGB").save(folder / names[0])
    for n in names[1:]:
        (folder / n).write_bytes((folder / names[0]).read_bytes())
    db.add_folder(str(folder))
    _sync(db)
    db.x("UPDATE photos SET faces_done=1, width=320, height=240")
    ids = [_id(db, folder / n) for n in names]
    _tag(db, ids[1])
    db.set_favorite([ids[1]])
    db.add_to_album(db.create_album("Trip"), [ids[1]])
    return ids


def _guards(folder):
    return [n for n in os.listdir(folder) if n.startswith(recycle.GUARD_PREFIX)]


def _rows(db):
    return [tuple(r) for r in db.q("SELECT photo_id, keeper_id, state FROM recycle_guards")]


def _work(db, pid):
    """(favourite, album names, people on it) of a photo."""
    return (db.one("SELECT favorite FROM photos WHERE id=?", (pid,))[0],
            [r[0] for r in db.q("SELECT a.name FROM albums a JOIN album_photos p ON p.album_id=a.id WHERE p.photo_id=?",
                                (pid,))],
            [r[0] for r in db.q("SELECT n.name FROM faces f JOIN people n ON n.id=f.person_id WHERE f.photo_id=?",
                                (pid,))])


ALL = (1, ["Trip"], ["Mom"])


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "photos"


# ---- the outcomes ----------------------------------------------------------------------------------------------------
def test_done(db, folder, fake_bin):
    keep, extra = _lib(db, folder)
    path, seen = str(folder / "extra.jpg"), []

    def on_recycled():
        assert db.conn.in_transaction and not os.path.exists(path)
        assert len(_guards(folder)) == 1 and _rows(db) == [(extra, keep, 0)]  # the copy is there until it is saved
        seen.append(1)

    size = os.path.getsize(path)
    bins = recycle.Bins()
    res = recycle.recycle(db, path, on_recycled, extra, keep, bins)
    assert (res.status, res.size, seen) == (recycle.DONE, size, [1])
    assert os.listdir(folder) == ["keep.jpg"] and len(fake_bin.files()) == 1 and not _rows(db)
    assert bins._volume(os.path.realpath(path)).used == size
    assert db.one("PRAGMA synchronous")[0] == 1  # back to what the library normally uses


def test_the_guard_row_is_saved_before_the_guard_and_the_guard_before_windows_is_asked(db, folder, fake_bin,
                                                                                       monkeypatch):
    keep, extra = _lib(db, folder)
    other = sqlite3.connect(str(db.conn.execute("PRAGMA database_list").fetchone()[2]))
    steps = []
    link = os.link

    def spy(src, dst):
        steps.append(("link", other.execute("SELECT COUNT(*) FROM recycle_guards").fetchone()[0],
                      db.one("PRAGMA synchronous")[0]))
        link(src, dst)

    monkeypatch.setattr(os, "link", spy)
    fake_bin.before = lambda p: steps.append(("ask", len(_guards(folder))))
    recycle.recycle(db, str(folder / "extra.jpg"), lambda: None, extra, keep)
    other.close()
    assert steps == [("link", 1, 2), ("ask", 1)]


def test_a_photo_windows_leaves_there_is_skipped(db, folder, fake_bin):
    _, extra = _lib(db, folder)
    fake_bin.mode = "locked"
    res = recycle.recycle(db, str(folder / "extra.jpg"), crash, extra)
    assert res.status == recycle.SKIPPED and "in use" in res.reason
    assert sorted(os.listdir(folder)) == ["extra.jpg", "keep.jpg"] and not _rows(db)


@pytest.mark.parametrize("mode", ["permanent", "silent", "wrong item"])
def test_a_photo_not_proven_in_the_bin_gets_its_name_back(db, folder, fake_bin, mode):
    _, extra = _lib(db, folder)
    path = folder / "extra.jpg"
    data = path.read_bytes()
    fake_bin.mode = mode
    res = recycle.recycle(db, str(path), crash, extra)
    assert res.status == recycle.STOPPED and "put it back" in res.reason
    assert path.read_bytes() == data and not _guards(folder) and not _rows(db)
    _sync(db)
    assert _work(db, extra) == ALL


def test_a_name_that_is_taken_meanwhile_is_never_overwritten(db, folder, fake_bin):
    _, extra = _lib(db, folder)
    (folder / "extra (2).jpg").write_bytes(b"taken too")
    data = (folder / "extra.jpg").read_bytes()
    fake_bin.mode = "replaced"
    res = recycle.recycle(db, str(folder / "extra.jpg"), crash, extra)
    assert res.status == recycle.STOPPED and "extra (3).jpg" in res.reason
    assert (folder / "extra.jpg").read_bytes() == b"a new file of another program"
    assert (folder / "extra (2).jpg").read_bytes() == b"taken too"
    assert (folder / "extra (3).jpg").read_bytes() == data and not _guards(folder) and not _rows(db)
    assert db.one("SELECT path FROM photos WHERE id=?", (extra,))[0] == str(folder / "extra (3).jpg")
    _sync(db)
    assert _work(db, extra) == ALL  # its names went with it, not to the stranger


def test_a_library_that_cant_be_updated_gives_the_photo_back(db, folder, fake_bin):
    _, extra = _lib(db, folder)

    def fails():
        db.x("UPDATE photos SET favorite=0")
        raise sqlite3.OperationalError("disk I/O error")

    res = recycle.recycle(db, str(folder / "extra.jpg"), fails, extra)
    assert res.status == recycle.STOPPED and "disk I/O error" in res.reason and "in the Recycle Bin too" in res.reason
    assert (folder / "extra.jpg").exists() and not _guards(folder) and not _rows(db)
    assert len(fake_bin.files()) == 1 and _work(db, extra) == ALL


def test_a_commit_that_fails_gives_the_photo_back(db, folder, fake_bin, monkeypatch):
    keep, extra = _lib(db, folder)
    db.x("CREATE TEMP TRIGGER no_mark BEFORE UPDATE OF state ON recycle_guards BEGIN SELECT RAISE(ABORT, 'full'); END")
    res = duplicates.remove_duplicates(db, [_req(db, folder, keep, extra)])
    assert res.stopped and not res.removed and not res.deleted_photos
    assert (folder / "extra.jpg").exists() and _work(db, extra) == ALL and _work(db, keep)[0] == 0


def test_a_folder_that_vanishes_keeps_guard_and_row(db, folder, fake_bin, monkeypatch):
    _, extra = _lib(db, folder)
    away = folder.with_name("away")
    fake_bin.after = lambda p: os.rename(folder, away)
    res = recycle.recycle(db, str(folder / "extra.jpg"), crash, extra)
    assert res.status == recycle.STOPPED and recycle.GUARD_PREFIX in res.reason
    assert len(_guards(away)) == 1 and _rows(db) == [(extra, None, 0)]
    _sync(db)  # the drive is still away
    assert _rows(db) == [(extra, None, 0)] and _work(db, extra) == ALL
    os.rename(away, folder)
    _sync(db)
    assert (folder / "extra.jpg").exists() and not _guards(folder) and not _rows(db) and _work(db, extra) == ALL


def test_a_guard_that_cant_be_removed_yet_is_removed_by_the_next_scan(db, folder, fake_bin, monkeypatch):
    keep, extra = _lib(db, folder)
    with monkeypatch.context() as m:
        m.setattr(recycle, "_unlink", lambda p: False)
        res = duplicates.remove_duplicates(db, [_req(db, folder, keep, extra)])
    assert res.removed == 1 and len(_guards(folder)) == 1 and _rows(db) == [(extra, keep, 1)]
    _sync(db)
    assert os.listdir(folder) == ["keep.jpg"] and not _rows(db)
    assert _work(db, keep)[:2] == ALL[:2] and db.stats()["photos"] == 1


# ---- a stop at every step --------------------------------------------------------------------------------------------
def _req(db, folder, keep, extra, kind=duplicates.IDENTICAL):
    return duplicates.Request(extra, str(folder / "extra.jpg"), keep, str(folder / "keep.jpg"), kind)


def _only_after(monkeypatch, name, after):
    """``recycle.<name>`` stops RulZ: before it did its work, or right after."""
    real = getattr(recycle, name)

    def wrapper(*args):
        if after:
            real(*args)
        raise Crash

    monkeypatch.setattr(recycle, name, wrapper)


STEPS = ["before the link", "before windows", "after windows", "in the transaction", "after the commit",
         "after the guard is removed", "after the row is removed"]


@pytest.mark.parametrize("step", STEPS)
def test_a_stop_at_any_step_loses_nothing(db, folder, fake_bin, monkeypatch, step):
    keep, extra = _lib(db, folder)
    with monkeypatch.context() as m:
        if step == "before the link":
            m.setattr(os, "link", crash)
        elif step == "before windows":
            fake_bin.before = crash
        elif step == "after windows":
            fake_bin.after = crash
        elif step == "in the transaction":
            real = duplicates.move_work

            def half(*a):
                real(*a)
                raise Crash

            m.setattr(duplicates, "move_work", half)
        elif step == "after the commit":
            _only_after(m, "_unlink", False)
        elif step == "after the guard is removed":
            _only_after(m, "_unlink", True)
        else:
            _only_after(m, "_forget", True)
        with pytest.raises(Crash):
            duplicates.remove_duplicates(db, [_req(db, folder, keep, extra)])
    path = db.conn.execute("PRAGMA database_list").fetchone()[2]
    db.close()
    again = Database(path)  # the next start
    try:
        _sync(again)
        assert not _guards(folder) and not _rows(again) and (folder / "keep.jpg").exists()
        if STEPS.index(step) < STEPS.index("after the commit"):
            assert (folder / "extra.jpg").exists() and again.stats()["photos"] == 2
            assert _work(again, extra) == ALL and _work(again, keep) == (0, [], [])
        else:
            assert not (folder / "extra.jpg").exists() and again.stats()["photos"] == 1
            assert _work(again, keep) == ALL and len(fake_bin.files()) == 1
    finally:
        again.close()


@pytest.mark.parametrize("step", ["before the name is back", "after the name is back"])
def test_a_stop_while_a_photo_is_put_back_loses_nothing(db, folder, fake_bin, monkeypatch, step):
    keep, extra = _lib(db, folder)
    fake_bin.mode = "permanent"
    with monkeypatch.context() as m:
        _only_after(m, "_put_back" if step.startswith("before") else "_forget", False)
        with pytest.raises(Crash):
            duplicates.remove_duplicates(db, [_req(db, folder, keep, extra)])
    _sync(db)
    assert (folder / "extra.jpg").exists() and not _guards(folder) and not _rows(db) and _work(db, extra) == ALL


# ---- recover_guards: what can't be sorted out stays ------------------------------------------------------------------
def _left(db, folder, pid, state=0, remove=True):
    """As a stopped RulZ leaves it: guard and row, the photo gone from its folder."""
    guard = folder / (recycle.GUARD_PREFIX + "0123456789abcdef.jpg")
    os.link(folder / "extra.jpg", guard)
    if remove:
        os.unlink(folder / "extra.jpg")
    db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id, state, at) VALUES(?,?,?,?,0)",
         (str(guard), str(folder / "extra.jpg"), pid, state))
    return guard


def test_another_file_under_the_name_keeps_the_guard_and_the_row(db, folder):
    _, extra = _lib(db, folder)
    guard = _left(db, folder, extra)
    (folder / "extra.jpg").write_bytes(b"somebody else's")
    assert recycle.recover_guards(db) == {extra}
    assert guard.exists() and len(_rows(db)) == 1 and (folder / "extra.jpg").read_bytes() == b"somebody else's"
    os.unlink(folder / "extra.jpg")  # gone again: the photo gets its name
    assert recycle.recover_guards(db) == set()
    assert not guard.exists() and (folder / "extra.jpg").exists()


def test_the_scan_never_drops_or_moves_the_row_of_a_photo_it_is_unsure_about(db, folder, monkeypatch):
    _, extra = _lib(db, folder)
    guard = _left(db, folder, extra)
    with monkeypatch.context() as m:
        m.setattr(recycle.transfer, "_claim", lambda a, b: (_ for _ in ()).throw(PermissionError(13, "denied")))
        (folder / "copy.jpg").write_bytes(guard.read_bytes())  # the same picture, new: not the missing photo, moved
        _sync(db)
    assert db.one("SELECT path FROM photos WHERE id=?", (extra,))[0] == str(folder / "extra.jpg")
    assert _work(db, extra) == ALL and guard.exists() and len(_rows(db)) == 1
    _sync(db)
    assert (folder / "extra.jpg").exists() and not _rows(db) and _work(db, extra) == ALL


def test_a_guard_whose_folder_cant_be_read_keeps_its_row(db, folder, monkeypatch):
    _, extra = _lib(db, folder)
    _left(db, folder, extra)
    with monkeypatch.context() as m:
        m.setattr(recycle, "_probe", lambda p: recycle.UNKNOWN)
        assert recycle.recover_guards(db) == {extra}
    assert len(_rows(db)) == 1
    os.rename(folder, folder.with_name("x"))  # the real answer for a folder that isn't there
    assert recycle._probe(str(folder / "extra.jpg")) == recycle.UNKNOWN
    assert recycle.recover_guards(db) == {extra} and len(_rows(db)) == 1


def test_a_row_whose_guard_is_gone_goes_and_a_photo_still_there_loses_only_the_guard(db, folder):
    _, extra = _lib(db, folder)
    guard = _left(db, folder, extra, remove=False)
    assert recycle.recover_guards(db) == set() and not guard.exists() and (folder / "extra.jpg").exists()
    db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id, state, at) VALUES(?,?,?,0,0)",
         (str(guard), str(folder / "extra.jpg"), extra))
    assert recycle.recover_guards(db) == set() and not _rows(db) and (folder / "extra.jpg").exists()


# ---- what is refused -------------------------------------------------------------------------------------------------
def _refused(db, path, fake_bin):
    res = recycle.recycle(db, str(path), crash)
    assert res.status == recycle.SKIPPED and not fake_bin.asked and not _rows(db) and not _guards(Path(path).parent)
    return res.reason


def test_refusals_that_depend_on_the_file(db, tmp_path, fake_bin, monkeypatch):
    a = tmp_path / "a.jpg"
    a.write_bytes(b"x" * 10)
    os.link(a, tmp_path / "b.jpg")
    assert "another name" in _refused(db, a, fake_bin)
    os.unlink(tmp_path / "b.jpg")
    os.chmod(a, stat.S_IREAD)
    assert "read-only" in _refused(db, a, fake_bin)
    os.chmod(a, stat.S_IREAD | stat.S_IWRITE)
    assert "can't be read" in _refused(db, tmp_path / "missing.jpg", fake_bin)
    (tmp_path / "dir.jpg").mkdir()
    assert "link" in _refused(db, tmp_path / "dir.jpg", fake_bin)
    try:
        os.symlink(a, tmp_path / "s.jpg")
    except OSError:
        pass  # needs a right this PC may not give
    else:
        assert "link" in _refused(db, tmp_path / "s.jpg", fake_bin)
    with monkeypatch.context() as m:
        m.setattr(recycle, "MAX_PATH", len(os.path.realpath(a)))
        assert "too long" in _refused(db, a, fake_bin)
        m.setattr(recycle, "MAX_PATH", len(os.path.realpath(a)) + 5)  # the photo fits, its guard doesn't
        assert "too long" in _refused(db, a, fake_bin)
    with monkeypatch.context() as m:
        m.setattr(os, "link", lambda s, d: (_ for _ in ()).throw(OSError(1, "not on exFAT")))
        assert "safety copy" in _refused(db, a, fake_bin)
    assert a.read_bytes() == b"x" * 10


@pytest.mark.parametrize("attr, words", [(0x1000, "cloud"), (0x40000, "cloud"), (0x400000, "cloud"), (0x400, "link")])
def test_cloud_files_and_reparse_points_are_refused(db, tmp_path, fake_bin, monkeypatch, attr, words):
    a = tmp_path / "a.jpg"
    a.write_bytes(b"x")
    real = os.lstat

    class Stat:
        def __init__(self, st):
            self._st = st

        def __getattr__(self, name):
            return attr if name == "st_file_attributes" else getattr(self._st, name)

    monkeypatch.setattr(os, "lstat", lambda p, **k: Stat(real(p, **k)) if str(p).endswith("a.jpg") else real(p, **k))
    assert words in _refused(db, a, fake_bin)


def test_refusals_that_depend_on_the_drive(db, tmp_path, fake_bin, monkeypatch):
    a = tmp_path / "a.jpg"
    a.write_bytes(b"x" * 100)
    for vol, words in ((recycle._Volume("it is on a network drive"), "network"),
                       (recycle._Volume(None, 99, 0), "room"), (recycle._Volume(None, 1000, 901), "room")):
        monkeypatch.setattr(recycle, "_read_volume", lambda root, vol=vol: vol)
        assert words in _refused(db, a, fake_bin)
    monkeypatch.setattr(recycle, "_read_volume", lambda root: (_ for _ in ()).throw(OSError("no answer")))
    assert "can't be checked" in _refused(db, a, fake_bin)
    monkeypatch.setattr(recycle, "_com_ok", False)
    monkeypatch.setattr(recycle, "_load_com", lambda: False)
    assert recycle.available() == recycle.NO_BIN and "can't be used" in _refused(db, a, fake_bin)
    assert "network" in recycle.Bins()._volume(r"\\server\share\a.jpg").problem
    assert "network" in recycle.Bins()._volume(r"\\?\UNC\server\share\a.jpg").problem


def test_the_room_in_the_bin_is_counted_as_photos_go_in_and_each_drive_is_read_once(db, tmp_path, monkeypatch):
    reads = []
    monkeypatch.setattr(recycle, "_read_volume", lambda root: reads.append(root) or recycle._Volume(None, 250, 0))
    bins = recycle.Bins()
    got = []
    for n in range(4):
        p = tmp_path / f"d{n % 2}" / f"{n}.jpg"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"x" * 100)
        got.append(recycle.recycle(db, str(p), lambda: None, bins=bins).status)
    assert got == [recycle.DONE, recycle.DONE, recycle.SKIPPED, recycle.SKIPPED] and len(reads) == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
@pytest.mark.parametrize("values, kind, problem, capacity", [
    ({}, 3, None, 50), ({"MaxCapacity": 7}, 3, None, 7 << 20), ({"NukeOnDelete": 1}, 3, "turned off", 0),
    ({"NoRecycleFiles": 1}, 3, "turned off", 0), ({"RecycleBinSize": 2}, 3, None, 20), ({}, 4, "network", 0),
    ({}, 2, "removable", 0), ({}, 1, "removable", 0), ({"links": 0}, 3, "NTFS", 0)])
def test_what_is_read_about_a_drive(tmp_path, monkeypatch, values, kind, problem, capacity):
    import ctypes

    class Kernel:
        def GetDriveTypeW(self, root):
            return kind

        def GetVolumeInformationW(self, root, a, b, c, d, features, e, f):
            features._obj.value = 0x400000 if values.get("links", 1) else 0x6
            return 1

        def GetVolumeNameForVolumeMountPointW(self, root, buf, n):
            buf.value = "\\\\?\\Volume{0-1}\\"
            return 1

        def GetDiskFreeSpaceExW(self, root, a, total, b):
            total._obj.value = 1000
            return 1

    class Shell:
        def SHQueryRecycleBinW(self, root, info):
            info._obj.i64Size = 5
            return 0

    monkeypatch.setattr(ctypes, "WinDLL", lambda name, **k: Kernel() if name == "kernel32" else Shell())
    monkeypatch.setattr(recycle, "_reg_dword", lambda hive, key, name: values.get(name))
    vol = REAL_RECYCLE["_read_volume"]("T:\\")
    if problem:
        assert problem in vol.problem
    else:
        assert (vol.problem, vol.capacity, vol.used) == (None, capacity, 5)


# ---- the real thing --------------------------------------------------------------------------------------------------
def _real(monkeypatch):
    for name, fn in REAL_RECYCLE.items():
        monkeypatch.setattr(recycle, name, fn)


@pytest.mark.real_bin
@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_the_real_recycle_bin(db, tmp_path, monkeypatch):
    """One small file of our own goes through the real Recycle Bin, from a background thread as in RulZ."""
    _real(monkeypatch)
    f = tmp_path / f"{recycle.SELF_TEST_PREFIX}{os.getpid()}.jpg"
    f.write_bytes(b"RulZ self test, safe to delete")
    why = recycle.available() or recycle.Bins().problem(str(f))
    if why:
        pytest.skip(f"no Recycle Bin here: {why}")
    out = []

    def work():
        from rulz import config

        own = Database(config.db_path())
        out.append(recycle.recycle(own, str(f), lambda: out.append("saved")))
        out.append(own.one("SELECT COUNT(*) FROM recycle_guards")[0])
        own.close()

    t = threading.Thread(target=work)
    t.start()
    t.join(60)
    assert out and out[0] == "saved" and out[1].status == recycle.DONE and out[2] == 0, out
    assert os.listdir(tmp_path) == ["data"]


def test_the_self_test_switch_refuses_other_files(tmp_path):
    """``--self-test-recycle`` ends before any window or library opens."""
    f = tmp_path / "holiday.jpg"
    f.write_bytes(b"mine")
    run = Path(__file__).resolve().parent.parent / "run.py"
    env = dict(os.environ, RULZ_DATA_DIR=str(tmp_path / "library"))
    for args in ([str(f)], [str(tmp_path / "rulz-selftest-missing.jpg")], []):
        p = subprocess.run([sys.executable, str(run), "--self-test-recycle", *args], env=env, timeout=120,
                           capture_output=True, text=True)
        assert p.returncode == 2, p.stderr
    assert f.read_bytes() == b"mine" and not (tmp_path / "library").exists()


def test_the_self_test_uses_a_library_of_its_own(data_dir, tmp_path, fake_bin):
    f = tmp_path / "rulz-selftest-1.jpg"
    f.write_bytes(b"x")
    assert recycle.self_test(str(f)) == 0 and not f.exists() and not data_dir.exists()
    assert os.environ["RULZ_DATA_DIR"] == str(data_dir)
    f.write_bytes(b"x")
    fake_bin.mode = "permanent"
    assert recycle.self_test(str(f)) == 1 and f.read_bytes() == b"x"
