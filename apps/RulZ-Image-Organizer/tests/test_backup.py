"""Backing up the library: what is in the zip, that it can be trusted, and that nothing is left when it goes wrong."""
import errno
import io
import json
import os
import re
import sqlite3
import time
import zipfile

import numpy as np
import pytest
from PIL import Image

from rulz import backup, config, db as db_mod, recycle, transfer
from rulz.db import Database

NEVER_THE_SAME = ("undo_steps", "undo_changes", "undo_values")


def jpeg(shade) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (20, 20), (shade % 256, shade * 7 % 256, 90)).save(out, "JPEG")
    return out.getvalue()


def fill(db, folder, photos=6, name="Ann Ö 名前") -> None:
    """A library with some of everything the user made, without the photo files."""
    db.x("INSERT INTO folders(path, added_at) VALUES(?, 1)", (str(folder),))
    fid = db.one("SELECT MAX(id) FROM folders")[0]
    person = db.create_person(name)
    rng = np.random.default_rng(photos)
    album = db.create_album(f"Best of {name}")
    for i in range(photos):
        pid = db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, width, height, taken_at, faces_done, "
                   "meta_done, favorite) VALUES(?,?,?,?,?,64,48,?,1,1,?)",
                   (fid, os.path.join(str(folder), f"{name} {i}.jpg"), 100 + i, 5.25 + i, f"fp{i}", 1e9 + i,
                    i % 2)).lastrowid
        face = db.x("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, person_id, assigned_by, ignored) "
                    "VALUES(?,.1,.2,.3,.4,.9,?,?,'user',?)",
                    (pid, rng.random(128, np.float32).tobytes(), person, int(i == photos - 1))).lastrowid
        for path in (config.face_crop_path(face), config.thumb_path(pid)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(jpeg(face))
        db.add_to_album(album, [pid])
        db.x("INSERT INTO ai_tags(photo_id, fp, tags) VALUES(?,?,' dog ')", (pid, f"fp{i}"))


def dump(path) -> dict[str, list]:
    """Every table's rows, except the undo history."""
    c = sqlite3.connect(str(path))
    try:
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {t: sorted(map(repr, c.execute(f'SELECT * FROM "{t}"'))) for t in tables if t not in NEVER_THE_SAME}
    finally:
        c.close()


def rewrite(path, change, out=None):
    """The zip at ``path`` again, with its files changed: ``change(files)`` gets {name: bytes}."""
    with zipfile.ZipFile(path) as z:
        files = {i.filename: z.read(i) for i in z.infolist()}
    change(files)
    with zipfile.ZipFile(out or path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out or path


def manifest(files, **values):
    files["manifest.json"] = json.dumps({**json.loads(files["manifest.json"]), **values}).encode()


@pytest.fixture
def lib(db, tmp_path):
    fill(db, tmp_path / "pics")
    return db


@pytest.fixture
def dest(tmp_path):
    d = tmp_path / "Sicherung ü"
    d.mkdir()
    return d


def test_what_is_in_a_backup(lib, dest):
    got = backup.create(dest)
    assert re.fullmatch(r"RulZ library backup \d{4}-\d\d-\d\d \d{4}\.zip", os.path.basename(got.path))
    assert os.listdir(dest) == [os.path.basename(got.path)] and got.size == os.path.getsize(got.path)
    assert (got.photos, got.people, got.faces, got.missing_crops) == (6, 1, 5, 0)
    assert "6 photos, 1 person and 5 faces" in got.summary() and "missing" not in got.summary()
    with zipfile.ZipFile(got.path) as z:
        assert z.testzip() is None
        how = {i.filename: i.compress_type for i in z.infolist()}
        ids = [r[0] for r in lib.q("SELECT id FROM faces")]
        assert set(how) == {"manifest.json", "library.db"} | {f"faces/{i % 256:02x}/{i}.jpg" for i in ids}
        assert how["library.db"] == zipfile.ZIP_DEFLATED and how["faces/01/1.jpg"] == zipfile.ZIP_STORED
        assert z.read("faces/01/1.jpg") == config.face_crop_path(1).read_bytes()
        copy = dest / "copy.db"
        copy.write_bytes(z.read("library.db"))
    assert dump(copy) == dump(lib.path)
    info = backup.inspect(got.path)
    assert (info.photos, info.people, info.faces, info.has_faces) == (6, 1, 5, True)
    assert info.app_version == config.APP_VERSION and abs(info.created - time.time()) < 60
    assert not (config.data_dir() / backup.WORK).exists()


def test_edits_still_in_the_write_ahead_log_are_in_it(lib, dest):
    lib.x("PRAGMA wal_autocheckpoint=0")
    lib.create_person("Only in the log")
    assert b"Only in the log" not in config.db_path().read_bytes()
    with zipfile.ZipFile(backup.create(dest).path) as z:
        assert b"Only in the log" in z.read("library.db")


def test_no_undo_history_and_no_secret_goes_along(lib, dest):
    assert lib.enable_undo()
    with lib.undoable("Rename"):
        lib.rename_person(1, "Zebulon-before")
    with lib.undoable("Rename"):
        lib.rename_person(1, "Now")
    lib.set_setting("some_api_key", "sk-hidden-123")
    lib.set_setting("transfer_dir", "kept")
    with zipfile.ZipFile(backup.create(dest).path) as z:
        raw = z.read("library.db")
    assert b"Zebulon-before" not in raw and b"sk-hidden-123" not in raw and b"kept" in raw
    assert lib.one("SELECT COUNT(*) FROM undo_steps")[0] == 2  # the library's own is as it was
    assert lib.get_setting("some_api_key") == "sk-hidden-123"


def test_missing_face_pictures_are_counted_and_the_set_aside_ones_found(lib, dest):
    config.face_crop_path(1).unlink()
    config.face_crop_path(2).write_bytes(b"")          # never finished: as good as missing
    config.face_crop_path(6).unlink()                  # "not a face": nobody misses that one
    aside = config.data_dir() / "undo" / "9" / "3.jpg"  # deleted by the user after the library was copied
    aside.parent.mkdir(parents=True)
    os.rename(config.face_crop_path(3), aside)
    got = backup.create(dest)
    assert got.missing_crops == 2 and "2 face pictures were missing" in got.summary()
    with zipfile.ZipFile(got.path) as z:
        assert z.read("faces/03/3.jpg") == aside.read_bytes()
        assert not {"faces/01/1.jpg", "faces/02/2.jpg", "faces/06/6.jpg"} & set(z.namelist())
    assert backup.inspect(got.path).missing_crops == 2


def test_without_face_pictures(lib, dest):
    got = backup.create(dest, faces=False)
    with zipfile.ZipFile(got.path) as z:
        assert sorted(z.namelist()) == ["library.db", "manifest.json"]
    assert got.missing_crops == 0 and not backup.inspect(got.path).has_faces


def test_a_backup_never_overwrites_another(lib, dest, monkeypatch):
    monkeypatch.setattr(backup.time, "strftime", lambda *a: "2026-12-24 1530")
    names = [os.path.basename(backup.create(dest).path) for _ in range(3)]
    assert names == ["RulZ library backup 2026-12-24 1530.zip", "RulZ library backup 2026-12-24 1530 (2).zip",
                     "RulZ library backup 2026-12-24 1530 (3).zip"]
    assert len(backup.list_backups(dest)) == 3


def test_progress_ends_at_the_total(lib, dest):
    heard = []
    backup.create(dest, lambda *a: heard.append(a))
    assert heard and all(0 <= done <= total for done, total, _ in heard)


def test_a_cancel_at_any_time_leaves_nothing(lib, dest):
    for n in range(1, 200):
        asked = []

        def stop():
            asked.append(1)
            return len(asked) >= n

        try:
            backup.create(dest, None, stop)
        except backup.Cancelled:
            assert os.listdir(dest) == [] and not (config.data_dir() / backup.WORK).exists()
        else:
            break
    assert 15 < n < 199  # it was asked before every file, and in the end it was let through


# ---- what can go wrong ---------------------------------------------------------------------------------------------
def test_the_folder_is_missing(lib, dest):
    with pytest.raises(backup.BackupError, match="can't be found"):
        backup.create(dest / "gone")
    with pytest.raises(backup.BackupError, match="can't be found"):
        backup.create(config.db_path())


def test_rulz_own_folders_are_refused_but_library_folders_are_fine(lib, tmp_path):
    with pytest.raises(backup.BackupError, match="another folder"):
        backup.create(config.data_dir() / "faces" / "01")
    (tmp_path / "pics").mkdir()  # a library folder
    assert backup.create(tmp_path / "pics").photos == 6


def test_there_is_no_library_yet(data_dir, dest):
    with pytest.raises(backup.BackupError, match="no library"):
        backup.create(dest)
    assert not config.db_path().exists()


def test_a_full_drive_says_so_and_leaves_nothing(lib, dest, monkeypatch):
    real = zipfile.ZipFile.writestr

    def full(self, info, data):
        if "faces/03" in getattr(info, "filename", info):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, info, data)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", full)
    with pytest.raises(backup.BackupError, match="enough room") as e:
        backup.create(dest)
    assert str(dest) in str(e.value) and os.listdir(dest) == []


def test_the_drive_of_the_library_is_full(lib, dest, monkeypatch):
    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(backup, "backup_library", full)
    with pytest.raises(backup.BackupError, match="enough room") as e:
        backup.create(dest)
    assert str(config.data_dir()) in str(e.value) and os.listdir(dest) == []


def test_a_drive_that_writes_something_else_is_noticed(lib, dest, monkeypatch):
    real = os.fsync

    def bad(fd):  # one bit turns over on its way to the disk
        real(fd)
        os.lseek(fd, 300, 0)
        os.write(fd, b"\xff\x00\xff")

    monkeypatch.setattr(backup.os, "fsync", bad)
    with pytest.raises(backup.BackupError, match="doesn't read back right"):
        backup.create(dest)
    assert os.listdir(dest) == []


def test_a_library_that_is_locked(lib, dest, monkeypatch):
    monkeypatch.setattr(db_mod, "BUSY_WAIT", 0.2)
    lib.close()
    holder = sqlite3.connect(str(config.db_path()), isolation_level=None)
    holder.execute("PRAGMA locking_mode=EXCLUSIVE")
    holder.execute("BEGIN EXCLUSIVE")
    holder.execute("UPDATE settings SET value=value")
    try:
        with pytest.raises(backup.BackupError, match="Another program is using your library"):
            backup.create(dest)
    finally:
        holder.close()
    assert os.listdir(dest) == []


@pytest.mark.parametrize("how", ["page", "cut", "text"])
def test_a_damaged_library_is_never_backed_up(lib, dest, how):
    lib.x("PRAGMA wal_checkpoint(TRUNCATE)")
    lib.close()
    raw = bytearray(config.db_path().read_bytes())
    if how == "page":
        raw[4096 * 3:4096 * 40] = b"\xaa" * (4096 * 37)
    raw = {"page": bytes(raw), "cut": bytes(raw[:4096 * 9 + 100]), "text": b"hello " * 2000}[how]
    config.db_path().write_bytes(raw)
    with pytest.raises(backup.BackupError, match="damaged"):
        backup.create(dest)
    assert os.listdir(dest) == [] and config.db_path().read_bytes() == raw


def test_a_name_that_a_scanner_holds_for_a_moment(lib, dest, monkeypatch):
    real, tries = transfer._claim, []

    def held(src, final):
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError(errno.EACCES, "in use")
        real(src, final)

    monkeypatch.setattr(backup, "MOVE_WAIT", 0)
    monkeypatch.setattr(transfer, "_claim", held)
    assert os.path.exists(backup.create(dest).path) and len(tries) == 3


def test_unfinished_backups_of_a_stopped_rulz_go(lib, dest):
    base = "RulZ library backup 2026-01-01 1200.zip"
    ours = dest / f"{base}.{backup.library_tag()}.0123abcd.part"
    others = dest / f"{base}.{'0' * 12}.0123abcd.part"        # another PC may be writing it now
    old = dest / f"{base}.{'1' * 12}.0123abcd.part"
    mine = dest / "holiday.part"
    for p in (ours, others, old, mine):
        p.write_bytes(b"x")
    os.utime(old, (1e9, 1e9))
    (config.data_dir() / backup.WORK).mkdir()
    (config.data_dir() / backup.WORK / "library.db").write_bytes(b"left over")
    got = backup.create(dest)
    assert sorted(os.listdir(dest)) == sorted([os.path.basename(got.path), others.name, mine.name])
    assert not (config.data_dir() / backup.WORK).exists()


# ---- reading backups -----------------------------------------------------------------------------------------------
def test_inspect_says_what_is_wrong(lib, dest):
    good = backup.create(dest).path
    bad = dest / "bad.zip"

    def refused(words):
        with pytest.raises(backup.BackupError, match=words):
            backup.inspect(bad)

    refused("can't be found")
    bad.write_bytes(b"not a zip at all")
    refused("isn't a RulZ")
    bad.write_bytes(b"")
    refused("isn't a RulZ")
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("holiday.jpg", b"x")
    refused("isn't a RulZ")
    bad.write_bytes(open(good, "rb").read()[:-200])  # a copy that was cut off
    refused("damaged")
    for change, words in (
            (lambda f: manifest(f, format=2), "newer version"),
            (lambda f: manifest(f, app_version="99.0.0"), r"newer version .*99\.0\.0"),
            (lambda f: manifest(f, app_version="x"), "damaged"),
            (lambda f: manifest(f, app="Something else"), "isn't a RulZ"),
            (lambda f: manifest(f, photos="many"), "damaged"),
            (lambda f: manifest(f, parts={}), "damaged"),
            (lambda f: f.update({"manifest.json": b"[1]"}), "isn't a RulZ"),
            (lambda f: f.update({"manifest.json": b"{"}), "isn't a RulZ"),
            (lambda f: f.pop("library.db"), "damaged"),
            (lambda f: f.pop("faces/01/1.jpg"), "damaged"),
            (lambda f: f.update({"../evil.txt": b"x"}), "damaged"),
            (lambda f: f.update({"faces/01/2.jpg": b"x"}), "damaged")):
        rewrite(good, change, bad)
        refused(words)
    assert backup.inspect(good).photos == 6


def test_an_older_backup_is_fine(lib, dest):
    path = backup.create(dest).path
    assert backup.inspect(rewrite(path, lambda f: manifest(f, app_version="2.0"))).app_version == "2.0"


def _made(dest, day, prefix=backup.PREFIX, **values):
    """A backup of that day."""
    made = backup.create(dest).path
    path = dest / f"{prefix} 2026-01-{day:02d} 0900.zip"
    rewrite(made, lambda f: manifest(f, created=1.77e9 + day * 86400, **values), path)
    os.unlink(made)
    return path.name


def test_prune_only_ever_deletes_this_librarys_oldest_backups(lib, dest):
    days = [_made(dest, d) for d in (1, 2, 3, 4)]
    other_pc = _made(dest, 5, library="0" * 12)
    before_move = _made(dest, 6, prefix="RulZ before moving a folder")
    damaged = dest / "RulZ library backup 2025-01-01 0900.zip"
    damaged.write_bytes(b"PK\x03\x04 broken")
    renamed = dest / "My RulZ library backup 2025-01-01 0900.zip"
    renamed.write_bytes((dest / days[0]).read_bytes())
    foreign = dest / "RulZ library backup 2025-01-02 0900.zip"  # our name, but not our file
    with zipfile.ZipFile(foreign, "w") as z:
        z.writestr("notes.txt", b"x")
    assert [os.path.basename(i.path) for i in backup.list_backups(dest)] == [other_pc, *reversed(days)]
    assert before_move in [os.path.basename(i.path) for i in backup.list_backups(dest, None)]

    assert [os.path.basename(p) for p in backup.prune(dest, 2)] == [days[1], days[0]]
    left = {days[2], days[3], other_pc, before_move, damaged.name, renamed.name, foreign.name}
    assert set(os.listdir(dest)) == left
    assert backup.prune(dest, 2) == []
    assert [os.path.basename(p) for p in backup.prune(dest, 0)] == [days[2]]  # the newest always stays
    assert backup.prune(dest / "gone", 1) == [] and backup.list_backups(dest / "gone") == []


def test_a_backup_in_use_stays_and_the_others_still_go(lib, dest, monkeypatch):
    days = [_made(dest, d) for d in (1, 2, 3)]
    real = os.unlink

    def unlink(path, *a, **k):
        if os.path.basename(path) == days[1]:
            raise PermissionError(errno.EACCES, "in use")
        return real(path, *a, **k)

    monkeypatch.setattr(backup.os, "unlink", unlink)
    assert [os.path.basename(p) for p in backup.prune(dest, 1)] == [days[0]]


def test_face_pictures_are_read_without_holding_on_to_them(lib, dest, monkeypatch):
    """On Windows a plain open() would make the user's "remove this face" fail while its picture is being read."""
    real, opened = recycle.open_unlocked, []
    monkeypatch.setattr(recycle, "open_unlocked", lambda path: opened.append(path) or real(path))
    backup.create(dest)
    assert opened == [str(config.face_crop_path(i)) for i in range(1, 7)]


def test_the_window_can_write_while_a_backup_is_made(lib, dest):
    """Neither the library nor the face pictures are held on to: an edit in between just isn't in it."""
    ui = Database(timeout=0.1)
    done = []

    def progress(*_):
        if not done:
            done.append(1)
            ui.rename_person(1, "Renamed meanwhile")

    backup.create(dest, progress)
    assert ui.person(1).name == "Renamed meanwhile"
    ui.close()


# ---- which old backups go ------------------------------------------------------------------------------------------
def _dated(dest, name, created, photos=6):
    made = backup.create(dest).path
    path = dest / f"{backup.PREFIX} {name}.zip"
    rewrite(made, lambda f: manifest(f, created=created, photos=photos), path)
    os.unlink(made)
    return path.name


def test_the_backup_just_made_is_never_deleted(lib, dest):
    """The clock was hours ahead once, so older backups look newer than the one just made."""
    now = time.time()
    ahead = [_dated(dest, f"2026-01-0{n} 0900", now + n * 3600) for n in (1, 2, 3)]
    new = backup.create(dest).path
    assert [os.path.basename(p) for p in backup.prune(dest, 2, new=new)] == [ahead[1], ahead[0]]
    assert sorted(os.listdir(dest)) == sorted([ahead[2], os.path.basename(new)])
    assert [os.path.basename(p) for p in backup.prune(dest, 1, new=new)] == [ahead[2]]
    assert os.listdir(dest) == [os.path.basename(new)] and backup.prune(dest, 1, new=new) == []


@pytest.mark.parametrize("told", [True, False])
def test_a_backup_from_the_future_takes_no_place_and_stays(lib, dest, told):
    now = time.time()
    future = _dated(dest, "2039-01-01 0900", now + 400 * 86400)
    old = [_dated(dest, f"2026-01-0{n} 0900", now - 9e5 + n * 86400) for n in (1, 2, 3)]
    new = backup.create(dest).path
    gone = backup.prune(dest, 3, new=new if told else None)
    assert [os.path.basename(p) for p in gone] == [old[0]]
    assert set(os.listdir(dest)) == {future, old[1], old[2], os.path.basename(new)}


def test_an_empty_library_pushes_out_no_good_backup(lib, dest):
    now = time.time()
    good = [_dated(dest, f"2026-01-0{n} 0900", now - 9e5 + n * 86400) for n in (1, 2, 3)]
    lib.x("DELETE FROM photos")
    empty = [backup.create(dest).path for _ in range(3)]
    assert backup.inspect(empty[0]).photos == 0
    for path in empty:
        assert backup.prune(dest, 1, new=path) == []
    assert len(os.listdir(dest)) == 6
    # and once there are photos again, the empty ones go first
    new = _dated(dest, "2026-02-01 0900", now)
    assert sorted(backup.prune(dest, 3, new=dest / new)) == sorted([*empty, str(dest / good[0])])
    assert set(os.listdir(dest)) == {good[1], good[2], new}


def test_nothing_is_deleted_when_the_new_backup_cant_be_found(lib, dest):
    old = _dated(dest, "2026-01-01 0900", time.time() - 9e5)
    new = backup.create(dest).path
    with open(new, "r+b") as f:
        f.truncate(100)
    assert backup.prune(dest, 1, new=new) == [] and backup.prune(dest, 1, new=dest / "gone.zip") == []
    assert old in os.listdir(dest)


# ---- manifests somebody made up --------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    b"[" * 200_000, b'{"a":' * 200_000,
    b'{"app": "RulZ Image Organizer", "app_version": ' + b"[" * 200_000 + b"]" * 200_000 + b"}"])
def test_a_manifest_nested_without_end_is_refused(lib, dest, text):
    path = rewrite(backup.create(dest).path, lambda f: f.update({"manifest.json": text}))
    with pytest.raises(backup.BackupError):
        backup.inspect(path)
    assert backup.list_backups(dest) == []


@pytest.mark.parametrize("values", [
    {"created": 1e17}, {"created": 2 ** 61}, {"created": -5}, {"created": float("nan")}, {"created": float("inf")},
    {"created": "now"}, {"app_version": [2]}, {"app_version": 2.0}, {"library": [[[[[["x"]]]]]]}],
    ids=lambda v: str(v)[:30])
def test_a_manifest_with_absurd_values_is_refused(lib, dest, values):
    path = rewrite(backup.create(dest).path, lambda f: manifest(f, **values))
    with pytest.raises(backup.BackupError, match="damaged"):
        backup.inspect(path)
    assert backup.list_backups(dest) == [] and backup.prune(dest, 1) == []


def test_a_safety_record_that_isnt_rulzs_own_doesnt_make_the_backup_useless(lib, dest, tmp_path):
    good = (str(tmp_path / ".rulz-guard-0123456789abcdef.jpg"), str(tmp_path / "a.jpg"))
    for row in (good, (str(tmp_path / "diary.txt"), str(tmp_path / "a.jpg"))):
        lib.x("INSERT INTO recycle_guards(guard_path, original_path) VALUES(?,?)", row)
    path = backup.create(dest).path
    backup.stage_restore(path)
    lib.close()  # Windows moves no file that is open
    assert backup.finish_restore().status == "done"
    db = Database()
    assert [tuple(r) for r in db.q("SELECT guard_path, original_path FROM recycle_guards")] == [good]
    db.close()
