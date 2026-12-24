"""One photo to the Recycle Bin: what can happen to it, and what a stopped RulZ leaves behind (rulz/recycle.py)."""
import os
import shutil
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
from test_duplicates_find import version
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
    res = recycle.recycle(db, path, on_recycled, extra, keep)
    assert (res.status, res.size, seen) == (recycle.DONE, size, [1])
    assert os.listdir(folder) == ["keep.jpg"] and len(fake_bin.files()) == 1 and not _rows(db)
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


class _Conn:
    """A connection whose next COMMIT reports an error once ``armed``: after it was saved all the same, or before."""

    def __init__(self, conn, saved):
        self._conn, self.saved, self.armed = conn, saved, False

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def execute(self, sql, *args):
        if sql == "COMMIT" and self.armed:
            self.armed = False
            if self.saved:
                self._conn.execute(sql)
            raise sqlite3.OperationalError("disk I/O error")
        return self._conn.execute(sql, *args)


@pytest.mark.parametrize("saved", [True, False])
def test_the_commit_itself_fails(db, folder, fake_bin, saved):
    """What counts is what is in the library afterwards, not what COMMIT said."""
    keep, extra = _lib(db, folder)
    real, db.conn = db.conn, _Conn(db.conn, saved)
    fake_bin.after = lambda p: setattr(db.conn, "armed", True)
    res = duplicates.remove_duplicates(db, [_req(db, folder, keep, extra)])
    assert not db.conn.armed and not real.in_transaction
    db.conn = real
    assert not _guards(folder) and not _rows(db) and len(fake_bin.files()) == 1
    if saved:
        assert (res.removed, res.stopped, res.deleted_photos) == (1, False, [extra])
        assert os.listdir(folder) == ["keep.jpg"] and _work(db, keep) == ALL
    else:
        assert (res.removed, res.stopped, res.deleted_photos) == (0, True, []) and "put it back" in res.problems[0][1]
        assert (folder / "extra.jpg").exists() and _work(db, extra) == ALL and _work(db, keep) == (0, [], [])


# ---- the file that is checked is the file that goes ------------------------------------------------------------------
def test_nobody_can_write_to_the_photo_from_the_check_until_it_is_in_the_bin(db, folder, fake_bin):
    _, extra = _lib(db, folder)
    path, tried = folder / "extra.jpg", []

    def write(*_):
        try:
            with open(path, "r+b") as f:
                f.write(b"edited")
            tried.append("written")
        except PermissionError:
            tried.append("refused")

    def verify(photo):
        assert photo.read() == path.read_bytes() and len(_guards(folder)) == 1 and _rows(db) == [(extra, None, 0)]
        write()

    fake_bin.before = write
    res = recycle.recycle(db, str(path), lambda: None, extra, verify=verify)
    assert res.status == recycle.DONE and (os.name != "nt" or tried == ["refused", "refused"])


def _take_the_name(path, how="replaced"):
    """What an editor can do to a held photo: it renames it away, and may save a new file under its name."""
    os.rename(path, str(path) + ".old")
    if how == "replaced":
        Path(path).write_bytes(b"the edited photo")
    elif how == "deleted":
        os.unlink(str(path) + ".old")


@pytest.mark.parametrize("how", ["replaced", "renamed", "deleted"])
@pytest.mark.parametrize("when, says", [("during the check", "yes"), ("during the check", "no"),
                                        ("during the check", "cancelled"), ("before windows acts", "yes")])
def test_the_name_is_taken_before_windows_acts(db, folder, fake_bin, how, says, when):
    """The photo always keeps a name with its names and album; the other file stays, and Windows does nothing."""
    _, extra = _lib(db, folder)
    path = folder / "extra.jpg"
    data = path.read_bytes()

    def verify(photo):
        if when == "during the check":
            _take_the_name(path, how)
        if says == "cancelled":
            raise duplicates.Cancelled
        return None if says == "yes" else "no"

    if when == "before windows acts":
        fake_bin.before = lambda p: _take_the_name(p, how)
    res = recycle.recycle(db, str(path), crash, extra, verify=verify)
    assert res.status == (recycle.STOPPED if says == "cancelled" else recycle.SKIPPED)
    assert bool(fake_bin.asked) == (when == "before windows acts")
    assert recycle.MOVED in res.reason and "RulZ put it back" in res.reason and not fake_bin.files()
    back = folder / ("extra (2).jpg" if how == "replaced" else "extra.jpg")
    assert back.read_bytes() == data and (how != "replaced" or "as extra (2).jpg" in res.reason)
    assert how != "replaced" or path.read_bytes() == b"the edited photo"
    assert not _guards(folder) and not _rows(db) and _work(db, extra) == ALL
    assert db.one("SELECT path FROM photos WHERE id=?", (extra,))[0] == str(back)


def test_the_name_cant_be_checked_after_the_check(db, folder, fake_bin, monkeypatch):
    """Nothing is asked and nothing is dropped; the next scan puts it right."""
    _, extra = _lib(db, folder)
    with monkeypatch.context() as m:
        res = recycle.recycle(db, str(folder / "extra.jpg"), crash, extra,
                              verify=lambda f: m.setattr(recycle, "_same", lambda a, b: None))
    assert res.status == recycle.STOPPED and recycle.GUARD_PREFIX in res.reason and not fake_bin.asked
    assert len(_guards(folder)) == 1 and _rows(db) == [(extra, None, 0)]
    _sync(db)
    assert not _guards(folder) and not _rows(db) and _work(db, extra) == ALL


@pytest.mark.parametrize("then", ["gone", "back"])
def test_another_file_that_went_to_the_bin_is_told(db, folder, fake_bin, then):
    """The name was taken after the last check: Windows recycled the other file."""
    _, extra = _lib(db, folder)
    path = folder / "extra.jpg"
    data = path.read_bytes()
    fake_bin.too_late = _take_the_name
    if then == "back":
        fake_bin.after = lambda p: os.rename(p + ".old", p)
    res = recycle.recycle(db, str(path), crash, extra)
    assert res.status == recycle.STOPPED and recycle.STRAY in res.reason
    assert [(fake_bin.folder / n).read_bytes() for n in fake_bin.files()] == [b"the edited photo"]
    assert path.read_bytes() == data and not _guards(folder) and not _rows(db) and _work(db, extra) == ALL


def test_a_photo_that_is_being_written_is_skipped(db, folder, fake_bin):
    _, extra = _lib(db, folder)
    with open(folder / "extra.jpg", "r+b"):
        res = recycle.recycle(db, str(folder / "extra.jpg"), crash, extra)
    assert res.status == recycle.SKIPPED and "open to change it" in res.reason and not fake_bin.asked
    assert not _guards(folder) and not _rows(db) and _work(db, extra) == ALL


def test_a_photo_that_fails_the_check_stays(db, folder, fake_bin):
    _, extra = _lib(db, folder)
    res = recycle.recycle(db, str(folder / "extra.jpg"), crash, extra, verify=lambda f: "no")
    assert (res.status, res.reason) == (recycle.SKIPPED, "no")
    with pytest.raises(duplicates.Cancelled):
        recycle.recycle(db, str(folder / "extra.jpg"), crash, extra,
                        verify=lambda f: (_ for _ in ()).throw(duplicates.Cancelled))
    assert not fake_bin.asked and not _guards(folder) and not _rows(db) and (folder / "extra.jpg").exists()


@pytest.mark.parametrize("what", ["other bytes", "other date"])
def test_a_photo_that_changes_right_before_it_is_held_is_seen(db, folder, fake_bin, monkeypatch, what):
    keep, extra = _lib(db, folder)
    path, link = folder / "extra.jpg", os.link

    def edit_first(src, dst):
        st = os.stat(path)
        data = path.read_bytes()
        path.write_bytes(data[:-9] + b"X" + data[-8:] if what == "other bytes" else data)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + (0 if what == "other bytes" else 5 * 10 ** 9)))
        link(src, dst)

    monkeypatch.setattr(os, "link", edit_first)
    kind = duplicates.IDENTICAL if what == "other bytes" else duplicates.ALIKE
    res = duplicates.remove_duplicates(db, [_req(db, folder, keep, extra, kind)])
    assert (res.removed, res.skipped, res.stopped) == (0, 1, False) and not fake_bin.asked
    assert "changed since" in res.problems[0][1]
    assert path.exists() and not _guards(folder) and not _rows(db)


def test_a_folder_that_vanishes_keeps_guard_and_row(db, folder, fake_bin, monkeypatch):
    _, extra = _lib(db, folder)
    with monkeypatch.context() as m:
        fake_bin.after = lambda p: m.setattr(recycle, "_probe", lambda p: recycle.UNKNOWN)
        res = recycle.recycle(db, str(folder / "extra.jpg"), crash, extra)
        assert res.status == recycle.STOPPED and recycle.GUARD_PREFIX in res.reason
        assert len(_guards(folder)) == 1 and _rows(db) == [(extra, None, 0)]
        _sync(db)  # it still can't be read
        assert _rows(db) == [(extra, None, 0)] and _work(db, extra) == ALL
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
    return duplicates.Request(extra, str(folder / "extra.jpg"), version(db, extra), keep, str(folder / "keep.jpg"),
                              version(db, keep), kind)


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


@pytest.mark.parametrize("step", ["before the name", "after the name"])
def test_a_stop_while_a_photo_gets_another_name_loses_nothing(db, folder, fake_bin, monkeypatch, step):
    """Another program took its name: the rows already point at the new one when RulZ stops."""
    keep, extra = _lib(db, folder)
    data, real = (folder / "extra.jpg").read_bytes(), recycle.transfer._claim
    fake_bin.mode = "replaced"

    def claim(src, dst):
        if dst.endswith("(2).jpg"):
            assert db.one("SELECT path FROM photos WHERE id=?", (extra,))[0] == dst
            assert db.one("SELECT original_path FROM recycle_guards")[0] == os.path.realpath(dst)
            if step == "after the name":
                real(src, dst)
            raise Crash
        real(src, dst)

    with monkeypatch.context() as m:
        m.setattr(recycle.transfer, "_claim", claim)
        with pytest.raises(Crash):
            duplicates.remove_duplicates(db, [_req(db, folder, keep, extra)])
    _sync(db)
    assert (folder / "extra (2).jpg").read_bytes() == data and not _guards(folder) and not _rows(db)
    assert db.one("SELECT path FROM photos WHERE id=?", (extra,))[0] == str(folder / "extra (2).jpg")
    assert _work(db, extra) == ALL and _work(db, _id(db, folder / "extra.jpg")) == (0, [], [])


def test_a_photo_never_gets_a_name_the_library_doesnt_know(db, folder, fake_bin):
    """The library can't be written when the photo needs another name: guard and row wait for the next scan."""
    keep, extra = _lib(db, folder)
    fake_bin.mode = "replaced"
    db.x("CREATE TEMP TRIGGER busy BEFORE UPDATE OF original_path ON recycle_guards "
         "BEGIN SELECT RAISE(ABORT, 'full'); END")
    res = duplicates.remove_duplicates(db, [_req(db, folder, keep, extra)])
    assert res.stopped and recycle.GUARD_PREFIX in res.problems[0][1] and "the next scan" in res.problems[0][1]
    assert len(_guards(folder)) == 1 and _rows(db) == [(extra, keep, 0)] and not (folder / "extra (2).jpg").exists()
    assert db.one("SELECT path FROM photos WHERE id=?", (extra,))[0] == str(folder / "extra.jpg")
    _sync(db)
    assert len(_guards(folder)) == 1 and _work(db, extra) == ALL
    db.x("DROP TRIGGER busy")
    _sync(db)
    assert (folder / "extra (2).jpg").exists() and not _guards(folder) and _work(db, extra) == ALL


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


def _stranger(folder):
    Image.linear_gradient("L").resize((300, 200)).convert("RGB").save(folder / "extra.jpg")
    return (folder / "extra.jpg").read_bytes()


def test_a_full_scan_with_another_file_under_the_name(db, folder):
    """The photo becomes "extra (2).jpg" with its names, album and heart; the other file is a new photo."""
    keep, extra = _lib(db, folder)
    data, guard = (folder / "extra.jpg").read_bytes(), _left(db, folder, extra)
    (folder / "extra (2).jpg").write_bytes(data)  # a copy the library doesn't know yet has the next name
    other = _stranger(folder)
    _scan(db)
    assert not guard.exists() and not _rows(db) and (folder / "extra.jpg").read_bytes() == other
    assert (folder / "extra (3).jpg").read_bytes() == data
    assert db.one("SELECT path FROM photos WHERE id=?", (extra,))[0] == str(folder / "extra (3).jpg")
    assert _work(db, extra) == ALL
    new = _id(db, folder / "extra.jpg")
    assert new not in (keep, extra) and _work(db, new)[:2] == (0, []) and db.stats()["photos"] == 4
    assert db.one("SELECT COUNT(*) FROM faces WHERE photo_id=? AND assigned_by='user'", (new,))[0] == 0


@pytest.mark.parametrize("under_the_name", ["nothing", "another file", "a copy"])
def test_a_full_scan_leaves_the_row_of_a_photo_it_is_unsure_about_alone(db, folder, monkeypatch, under_the_name):
    _, extra = _lib(db, folder)
    guard = _left(db, folder, extra)
    if under_the_name == "another file":
        _stranger(folder)
    elif under_the_name == "a copy":  # size and date are the row's, but it isn't the photo
        shutil.copy2(guard, folder / "extra.jpg")
    db.x("UPDATE faces SET attrs_done=0, body_done=0")

    def state():
        return [tuple(r) for sql in ("SELECT * FROM photos WHERE id=?", "SELECT * FROM faces WHERE photo_id=?")
                for r in db.q(sql, (extra,))]

    for done in (1, 0):
        db.x("UPDATE photos SET faces_done=?, meta_done=0 WHERE id=?", (done, extra))
        before = state()
        with monkeypatch.context() as m:
            m.setattr(recycle.transfer, "_claim", lambda a, b: (_ for _ in ()).throw(PermissionError(13, "denied")))
            m.setattr(recycle, "_point_at", lambda *a: True)
            m.setattr(scanner, "_prepare", lambda row, engine: pytest.fail("read") if row["id"] == extra else
                      _prepare(row, engine))
            _scan(db)
        assert state() == before and guard.exists() and len(_rows(db)) == 1
    db.x("UPDATE faces SET attrs_done=1, body_done=1")
    _sync(db)
    assert not _rows(db) and not guard.exists() and _work(db, extra) == ALL


_prepare = scanner._prepare


def test_when_it_cant_be_told_whether_it_is_the_same_file_nothing_is_touched(db, folder, monkeypatch):
    _, extra = _lib(db, folder)
    guard = _left(db, folder, extra, remove=False)
    with monkeypatch.context() as m:
        m.setattr(os.path, "samefile", lambda a, b: (_ for _ in ()).throw(PermissionError(13, "denied")))
        assert recycle.recover_guards(db) == {extra}
    assert guard.exists() and len(_rows(db)) == 1 and sorted(os.listdir(folder))[1:] == ["extra.jpg", "keep.jpg"]


def test_a_left_over_guard_never_comes_back_over_an_edit(db, folder, fake_bin, monkeypatch):
    """Windows left the photo there, the guard couldn't go yet, and then the user's editor saved the photo anew."""
    _, extra = _lib(db, folder)
    fake_bin.mode = "locked"
    with monkeypatch.context() as m:
        m.setattr(recycle, "_unlink", lambda p: False)
        assert recycle.recycle(db, str(folder / "extra.jpg"), crash, extra).status == recycle.SKIPPED
        assert _rows(db) == [(extra, None, 1)] and recycle.recover_guards(db) == set()
    os.unlink(folder / "extra.jpg")
    edited = _stranger(folder)
    _sync(db)
    assert sorted(os.listdir(folder)) == ["extra.jpg", "keep.jpg"] and not _rows(db)
    assert (folder / "extra.jpg").read_bytes() == edited and _work(db, extra) == ALL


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
                       (recycle._Volume(None, 99, 0), "room"), (recycle._Volume(None, 1000, 851), "room")):
        monkeypatch.setattr(recycle, "_read_volume", lambda root, vol=vol: vol)
        assert words in _refused(db, a, fake_bin)
    monkeypatch.setattr(recycle, "_read_volume", lambda root: (_ for _ in ()).throw(OSError("no answer")))
    assert "can't be checked" in _refused(db, a, fake_bin)
    monkeypatch.setattr(recycle, "_read_volume", lambda root: recycle._Volume(None, 1000, 850))
    assert recycle.Bins().problem(str(a)) is None  # 5% stays free
    monkeypatch.setattr(recycle, "_com_ok", False)
    monkeypatch.setattr(recycle, "_load_com", lambda: False)
    assert recycle.available() == recycle.NO_BIN and "can't be used" in _refused(db, a, fake_bin)
    assert "network" in recycle.Bins()._volume(r"\\server\share\a.jpg").problem
    assert "network" in recycle.Bins()._volume(r"\\?\UNC\server\share\a.jpg").problem


def test_windows_is_asked_about_the_bin_again_before_each_photo(db, tmp_path, monkeypatch, fake_bin):
    """Other programs fill the bin too. A page that asks about thousands of photos reads each drive once."""
    reads, others = [], [0]

    def read(root):
        reads.append(root)
        mine = sum(os.path.getsize(fake_bin.folder / n) for n in fake_bin.files())
        return recycle._Volume(None, 1000, mine + others[0])

    monkeypatch.setattr(recycle, "_read_volume", read)
    bins, files = recycle.Bins(), []
    for n in range(4):
        files.append(tmp_path / f"d{n % 2}" / f"{n}.jpg")
        files[-1].parent.mkdir(exist_ok=True)
        files[-1].write_bytes(b"x" * 100)
    assert [bins.problem(str(p)) for p in files] == [None] * 4 and len(reads) == 1
    assert [recycle.recycle(db, str(p), lambda: None, bins=bins).status for p in files[:2]] == [recycle.DONE] * 2
    others[0] = 700
    res = recycle.recycle(db, str(files[2]), lambda: None, bins=bins)
    assert res.status == recycle.SKIPPED and "room" in res.reason
    others[0] = 0  # it was emptied
    assert recycle.recycle(db, str(files[3]), lambda: None, bins=bins).status == recycle.DONE and len(reads) == 5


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
    other = tmp_path / f"{recycle.SELF_TEST_PREFIX}{os.getpid()}-other.jpg"
    other.write_bytes(b"RulZ self test, safe to delete")
    why = recycle.available() or recycle.Bins().problem(str(f))
    if why:
        pytest.skip(f"no Recycle Bin here: {why}")
    out = []

    def work():
        from rulz import config

        # Another file has the photo's name when Windows is about to act: it does nothing.
        out.append(recycle._shell_recycle(str(f), str(other)))
        own = Database(config.db_path())
        out.append(recycle.recycle(own, str(f), lambda: out.append("saved")))
        out.append(own.one("SELECT COUNT(*) FROM recycle_guards")[0])
        own.close()

    t = threading.Thread(target=work)
    t.start()
    t.join(60)
    assert out and out[0] == (None, recycle.MOVED), out
    assert out[1] == "saved" and out[2].status == recycle.DONE and out[3] == 0, out
    assert sorted(os.listdir(tmp_path)) == ["data", other.name]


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


# ---- a row RulZ never made (a made-up backup was restored) -----------------------------------------------------------
@pytest.mark.parametrize("state", [0, 1])
@pytest.mark.parametrize("guard, original", [
    ("diary.txt", "extra.jpg"), ("diary.txt", "gone.txt"), ("sub/.rulz-guard-0123456789abcdef.txt", "gone.txt"),
    (".rulz-guard-0123456789abcdef.txt", "sub/gone.txt"), (".rulz-guard-diary.txt", "gone.txt"),
    (".rulz-guard-0123456789abcdef.txt", "gone.jpg"), (".rulz-guard-0123456789abcdef0.txt", "gone.txt"),
    (".rulz-guard-0123456789abcdef.txt", ".."), ("sub/../diary.txt", "sub/../gone.txt")])
def test_a_row_that_isnt_a_guards_is_dropped_and_no_file_touched(db, folder, guard, original, state):
    ids = _lib(db, folder)
    (folder / "sub").mkdir()
    (folder / guard).write_bytes(b"dear diary")
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id, state, at) VALUES(?,?,?,?,0)",
         (f"{folder}/{guard}", f"{folder}/{original}", ids[1], state))
    assert recycle.recover_guards(db) == set()
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before
    assert _rows(db) == [] and _id(db, folder / "extra.jpg") == ids[1]


def test_a_row_with_no_path_in_it_is_dropped(db, folder, monkeypatch):
    _lib(db, folder)
    monkeypatch.chdir(folder)
    (folder / ".rulz-guard-1.jpg").write_bytes(b"x")
    for row in ((b"\xff\x00", "a.jpg"), (".rulz-guard-1.jpg", "a.jpg"), (str(folder / ".rulz-guard-1.jpg\0"), "a.jpg"),
                ("", "")):
        db.x("INSERT INTO recycle_guards(guard_path, original_path) VALUES(?,?)", row)
    assert recycle.recover_guards(db) == set() and _rows(db) == []
    assert (folder / ".rulz-guard-1.jpg").exists()


def test_every_guard_rulz_makes_has_the_form_it_looks_for(db, tmp_path, monkeypatch, fake_bin):
    for n, name in enumerate(("a.jpg", "B.JPG", "no end", "two.dots.jpeg", ".jpg", "ü (2).HEIC")):
        folder = tmp_path / str(n)
        folder.mkdir()
        (folder / name).write_bytes(b"x")
        seen = []
        fake_bin.before = lambda *_: seen.extend(
            recycle.is_guard(*r) for r in db.q("SELECT guard_path, original_path FROM recycle_guards"))
        recycle.recycle(db, str(folder / name), lambda: None)
        assert seen == [True], name
