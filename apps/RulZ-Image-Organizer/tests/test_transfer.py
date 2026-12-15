"""Copy / move photos to a folder: the file logic in rulz/transfer.py."""
import os
import shutil
import sqlite3

import numpy as np
import pytest
from PIL import Image

from rulz import config, scanner, transfer
from rulz.faces import DetectedFace, FaceAttrs


def _never():
    return False


class _Engine:
    body = None

    def detect(self, bgr):
        return [DetectedFace((0.25, 0.25, 0.5, 0.5), 0.9, np.ones(128, np.float32) / np.sqrt(128), FaceAttrs())]


def _photo(folder, name, shade):
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (shade, 90, 160)).save(folder / name)
    return folder / name


def _scan(db):
    return scanner.full_scan(db, _Engine, lambda *a: None, lambda: None, _never)


def _sync(db):
    scanner.sync_files(db, lambda *a: None, _never)


def _id(db, path):
    return db.one("SELECT id FROM photos WHERE path=?", (str(path),))[0]


def _tag(db, photo_id, name="Mom"):
    """A photo that is fully processed, with one face the user named."""
    db.x("UPDATE photos SET faces_done=1 WHERE id=?", (photo_id,))
    person = db.create_person(name)
    emb = np.ones(128, np.float32) / np.sqrt(128)
    fid = db.insert_face(photo_id, DetectedFace((0.1, 0.1, 0.3, 0.3), 0.9, emb, FaceAttrs()))
    db.x("UPDATE faces SET person_id=?, assigned_by='user' WHERE id=?", (person, fid))
    return fid, person


def _assert_row_as_scanned(db, pid, path):
    """Straight after a move, before any scan could repair it by fingerprint: the row already says what the
    scan will see, so the scan finds nothing to change."""
    row = db.one("SELECT path, size, mtime FROM photos WHERE id=?", (pid,))
    st = os.stat(path)
    assert row["path"] == str(path)
    assert row["size"] == st.st_size and abs(row["mtime"] - st.st_mtime) < 0.01
    assert scanner.sync_files(db, lambda *a: None, _never) == 0
    assert db.one("SELECT path FROM photos WHERE id=?", (pid,))[0] == str(path)


def _run(db, ids, dest, keep, **kw):
    return transfer.transfer_photos(db, ids, str(dest), keep, **kw)


def test_move_between_library_folders_keeps_the_row_and_survives_a_scan(db, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    src = _photo(a, "x.jpg", 10)
    b.mkdir()
    db.add_folder(str(a))
    db.add_folder(str(b))
    _sync(db)
    pid = _id(db, src)
    fid, person = _tag(db, pid)
    res = _run(db, [pid], b, False)
    assert (res.moved, res.copied, res.skipped, res.problems) == (1, 0, 0, [])
    assert (b / "x.jpg").exists() and not src.exists()
    row = db.one("SELECT path, folder_id FROM photos WHERE id=?", (pid,))
    assert row["folder_id"] == db.one("SELECT id FROM folders WHERE path=?", (str(b),))[0]
    _scan(db)  # as the real scan does: the row must count as unchanged, not as a delete plus a new photo
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 1
    row = db.one("SELECT id, path, faces_done FROM photos")
    assert row["id"] == pid and row["path"] == str(b / "x.jpg") and row["faces_done"] == 1
    face = db.one("SELECT id, person_id, assigned_by FROM faces WHERE photo_id=?", (pid,))
    assert (face["id"], face["person_id"], face["assigned_by"]) == (fid, person, "user")
    assert db.one("SELECT name FROM people WHERE id=?", (person,))[0] == "Mom"


def test_move_into_a_subfolder_of_a_library_folder(db, tmp_path):
    a = tmp_path / "a"
    src = _photo(a, "x.jpg", 10)
    db.add_folder(str(a))
    _sync(db)
    pid = _id(db, src)
    _tag(db, pid)
    res = _run(db, [pid], a / "Trip" / "Day 1", False)
    assert res.moved == 1
    _assert_row_as_scanned(db, pid, a / "Trip" / "Day 1" / "x.jpg")
    _scan(db)
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 1
    assert db.one("SELECT id, path FROM photos")["path"] == str(a / "Trip" / "Day 1" / "x.jpg")
    assert db.one("SELECT COUNT(*) FROM faces WHERE person_id IS NOT NULL")[0] == 1


def test_move_spelled_in_another_case_still_matches_the_scan(db, tmp_path):
    a = tmp_path / "Pics"
    src = _photo(a, "x.jpg", 10)
    (a / "Trip").mkdir()
    db.add_folder(str(a))
    _sync(db)
    pid = _id(db, src)
    _run(db, [pid], str(a).lower() + os.sep + "TRIP", False)
    _assert_row_as_scanned(db, pid, a / "Trip" / "x.jpg")  # the folder's real spelling, as the scan sees it
    _scan(db)
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 1
    assert db.one("SELECT id FROM photos")[0] == pid


def test_move_out_of_the_library_removes_the_photo(db, tmp_path):
    a = tmp_path / "a"
    src = _photo(a, "x.jpg", 10)
    db.add_folder(str(a))
    _sync(db)
    pid = _id(db, src)
    fid, person = _tag(db, pid, name=None)
    thumb = config.thumb_path(pid)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    thumb.write_bytes(b"jpg")
    out = tmp_path / "elsewhere"
    res = _run(db, [pid], out, False)
    assert res.moved == 1 and res.deleted_photos == [pid] and res.deleted_faces == [fid]
    assert (out / "x.jpg").exists() and not src.exists()
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 0
    assert db.one("SELECT COUNT(*) FROM faces")[0] == 0
    assert db.one("SELECT COUNT(*) FROM people")[0] == 0  # the unnamed group went with its only photo
    assert not thumb.exists()
    _scan(db)
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 0


def test_move_into_a_hidden_folder_of_the_library_leaves_it(db, tmp_path):
    a = tmp_path / "a"
    src = _photo(a, "x.jpg", 10)
    db.add_folder(str(a))
    _sync(db)
    pid = _id(db, src)
    _run(db, [pid], a / ".hidden", False)  # the scan skips folders starting with "."
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 0
    assert (a / ".hidden" / "x.jpg").exists()


def test_copy_into_a_library_folder_adds_a_photo_on_the_next_scan(db, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    src = _photo(a, "x.jpg", 10)
    b.mkdir()
    db.add_folder(str(a))
    db.add_folder(str(b))
    _sync(db)
    pid = _id(db, src)
    before = tuple(db.one("SELECT id, path, folder_id, size, mtime FROM photos"))
    res = _run(db, [pid], b, True)
    assert (res.copied, res.moved) == (1, 0) and res.deleted_photos == []
    assert src.exists() and (b / "x.jpg").exists()
    assert tuple(db.one("SELECT id, path, folder_id, size, mtime FROM photos")) == before
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 1
    _scan(db)
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 2
    assert db.one("SELECT path FROM photos WHERE id=?", (pid,))[0] == str(src)
    # the copy keeps the file date, which the timeline falls back to
    assert abs((b / "x.jpg").stat().st_mtime - src.stat().st_mtime) < 2


def test_a_name_that_differs_only_in_case_counts_as_taken(db, tmp_path):
    p = _photo(tmp_path / "one", "X.JPG", 50)
    dest = tmp_path / "out"
    keep = _photo(dest, "x.jpg", 200)
    keep_bytes = keep.read_bytes()
    db.add_folder(str(tmp_path / "one"))
    _sync(db)
    res = _run(db, [_id(db, p)], dest, True)
    assert res.copied == 1
    assert sorted(os.listdir(dest)) == ["X (2).JPG", "x.jpg"]
    assert keep.read_bytes() == keep_bytes


def test_same_name_twice_in_one_batch_and_an_existing_file(db, tmp_path):
    p1 = _photo(tmp_path / "one", "x.jpg", 10)
    p2 = _photo(tmp_path / "two", "x.jpg", 50)
    dest = tmp_path / "out"
    keep = _photo(dest, "x.jpg", 200)
    keep_bytes = keep.read_bytes()
    db.add_folder(str(tmp_path / "one"))
    db.add_folder(str(tmp_path / "two"))
    _sync(db)
    res = _run(db, [_id(db, p1), _id(db, p2)], dest, True)
    assert res.copied == 2
    assert sorted(os.listdir(dest)) == ["x (2).jpg", "x (3).jpg", "x.jpg"]  # no temp files left either
    assert keep.read_bytes() == keep_bytes
    assert (dest / "x (2).jpg").read_bytes() == p1.read_bytes()
    assert (dest / "x (3).jpg").read_bytes() == p2.read_bytes()


def test_a_stale_row_at_the_would_be_name_is_skipped(db, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    src = _photo(a, "x.jpg", 10)
    b.mkdir()
    db.add_folder(str(a))
    db.add_folder(str(b))
    _sync(db)
    pid = _id(db, src)
    # A row for b\x.jpg whose file is gone (not scanned yet): moving onto its name would break UNIQUE(path).
    db.x("INSERT INTO photos(folder_id, path, size, mtime, fp) VALUES(?,?,?,?,?)",
         (db.one("SELECT id FROM folders WHERE path=?", (str(b),))[0], str(b / "x.jpg"), 1, 1.0, "stale"))
    res = _run(db, [pid], b, False)
    assert (res.moved, res.problems) == (1, [])
    assert (b / "x (2).jpg").exists()
    assert db.one("SELECT path FROM photos WHERE id=?", (pid,))[0] == str(b / "x (2).jpg")


def test_a_name_taken_in_the_last_moment_is_not_overwritten(db, tmp_path, monkeypatch):
    src = _photo(tmp_path / "a", "x.jpg", 10)
    dest = tmp_path / "out"
    dest.mkdir()
    db.add_folder(str(tmp_path / "a"))
    _sync(db)
    pid = _id(db, src)
    real = shutil.copy2

    def copy2(s, d, **kw):
        out = real(s, d, **kw)
        (dest / "x.jpg").write_bytes(b"someone else's")  # appears after the free-name check
        return out

    monkeypatch.setattr(shutil, "copy2", copy2)
    res = _run(db, [pid], dest, True)
    assert res.copied == 1
    assert (dest / "x.jpg").read_bytes() == b"someone else's"
    assert (dest / "x (2).jpg").read_bytes() == src.read_bytes()


def test_a_failure_mid_batch_leaves_that_photo_and_its_row_alone(db, tmp_path, monkeypatch):
    paths = [_photo(tmp_path / "a", f"p{i}.jpg", 10 + i * 20) for i in range(3)]
    dest = tmp_path / "out"
    db.add_folder(str(tmp_path / "a"))
    _sync(db)
    ids = [_id(db, p) for p in paths]
    row = tuple(db.one("SELECT * FROM photos WHERE id=?", (ids[1],)))
    monkeypatch.setattr(transfer, "_same_drive", lambda x, y: False)  # moves go through a copy
    real = shutil.copy2

    def copy2(s, d, **kw):
        real(s, d, **kw)  # the partial file exists when it fails
        if s.endswith("p1.jpg"):
            raise OSError(28, "No space left on device")
        return d

    monkeypatch.setattr(shutil, "copy2", copy2)
    res = _run(db, ids, dest, False)
    assert (res.moved, res.skipped) == (2, 1)
    assert res.problems[0][0] == str(paths[1]) and "No space" in res.problems[0][1]
    assert paths[1].exists() and not paths[0].exists() and not paths[2].exists()
    assert sorted(os.listdir(dest)) == ["p0.jpg", "p2.jpg"]  # no temp or partial file of p1
    assert tuple(db.one("SELECT * FROM photos WHERE id=?", (ids[1],))) == row
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 1  # the two moved ones left the library


def test_a_failed_rename_keeps_the_source_and_carries_on(db, tmp_path, monkeypatch):
    paths = [_photo(tmp_path / "a", f"p{i}.jpg", 10 + i * 20) for i in range(3)]
    dest = tmp_path / "out"
    db.add_folder(str(tmp_path / "a"))
    _sync(db)
    ids = [_id(db, p) for p in paths]
    real = os.rename

    def rename(s, d, *a, **kw):
        if str(s).endswith("p1.jpg"):
            raise PermissionError(13, "Access is denied")
        return real(s, d, *a, **kw)

    monkeypatch.setattr(os, "rename", rename)
    res = _run(db, ids, dest, False)
    assert (res.moved, res.skipped) == (2, 1)
    assert paths[1].exists() and sorted(os.listdir(dest)) == ["p0.jpg", "p2.jpg"]
    assert db.one("SELECT path FROM photos")[0] == str(paths[1])
    assert "Access is denied" in res.problems[0][1]


def test_a_move_to_another_drive_copies_first_and_removes_the_original(db, tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    src = _photo(a, "x.jpg", 10)
    b.mkdir()
    db.add_folder(str(a))
    db.add_folder(str(b))
    _sync(db)
    pid = _id(db, src)
    _tag(db, pid)
    data = src.read_bytes()
    monkeypatch.setattr(transfer, "_same_drive", lambda x, y: False)
    calls = []
    real_copy = shutil.copy2
    monkeypatch.setattr(shutil, "copy2", lambda s, d, **kw: calls.append((s, d)) or real_copy(s, d, **kw))
    res = _run(db, [pid], b, False)
    assert res.moved == 1 and len(calls) == 1
    assert (b / "x.jpg").read_bytes() == data and not src.exists()
    assert sorted(os.listdir(b)) == ["x.jpg"]
    _scan(db)
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 1 and db.one("SELECT id FROM photos")[0] == pid
    assert db.one("SELECT COUNT(*) FROM faces WHERE person_id IS NOT NULL")[0] == 1


def test_a_move_to_another_drive_keeps_both_when_the_original_cannot_be_removed(db, tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    src = _photo(a, "x.jpg", 10)
    b.mkdir()
    db.add_folder(str(a))
    _sync(db)
    pid = _id(db, src)
    monkeypatch.setattr(transfer, "_same_drive", lambda x, y: False)
    real = os.remove

    def remove(p, *args, **kw):
        if str(p) == str(src):
            raise PermissionError(32, "The process cannot access the file")
        return real(p, *args, **kw)

    monkeypatch.setattr(os, "remove", remove)
    res = _run(db, [pid], b, False)
    assert (res.copied, res.moved, res.skipped) == (1, 0, 0)
    assert "original could not be removed" in res.problems[0][1]
    assert src.exists() and (b / "x.jpg").exists()
    assert db.one("SELECT path FROM photos WHERE id=?", (pid,))[0] == str(src)  # no library change


def test_a_move_to_another_drive_keeps_the_original_when_the_copy_reads_back_different(db, tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    src = _photo(a, "x.jpg", 10)
    b.mkdir()
    db.add_folder(str(a))
    _sync(db)
    pid = _id(db, src)
    data = src.read_bytes()
    monkeypatch.setattr(transfer, "_same_drive", lambda x, y: False)
    real_copy = shutil.copy2

    def bad_copy(s, d, **kw):  # right size, one byte wrong: a flaky drive
        real_copy(s, d, **kw)
        with open(d, "r+b") as f:
            f.seek(len(data) // 2)
            f.write(bytes([data[len(data) // 2] ^ 0xFF]))

    monkeypatch.setattr(shutil, "copy2", bad_copy)
    res = _run(db, [pid], b, False)
    assert (res.moved, res.copied, res.skipped) == (0, 0, 1)
    assert "not moved" in res.problems[0][1] and "does not match" in res.problems[0][1]
    assert src.read_bytes() == data  # the original is untouched
    assert os.listdir(b) == []  # the bad copy is gone again
    assert db.one("SELECT path FROM photos WHERE id=?", (pid,))[0] == str(src)


def _between_two_library_folders(db, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    src = _photo(a, "x.jpg", 10)
    b.mkdir()
    db.add_folder(str(a))
    db.add_folder(str(b))
    _sync(db)
    pid = _id(db, src)
    fid, person = _tag(db, pid)
    return src, b, pid, fid, person


def _failing_update(monkeypatch):
    def fail(*a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(transfer, "_point_row", fail)


def _tags_kept_after_scan(db, src, pid, fid, person):
    _scan(db)
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 1
    assert tuple(db.one("SELECT id, path FROM photos")) == (pid, str(src))
    assert db.one("SELECT person_id FROM faces WHERE id=?", (fid,))[0] == person


@pytest.mark.parametrize("cross_drive", [False, True])
def test_a_failed_library_update_leaves_the_photo_where_it_was(db, tmp_path, monkeypatch, cross_drive):
    # The scan only recognizes a move inside one library folder: a row left on the old path would be dropped
    # with its names. So the file goes back (same drive) or the copy is removed (another drive).
    src, b, pid, fid, person = _between_two_library_folders(db, tmp_path)
    data = src.read_bytes()
    if cross_drive:
        monkeypatch.setattr(transfer, "_same_drive", lambda x, y: False)
    _failing_update(monkeypatch)
    res = _run(db, [pid], b, False)
    assert (res.moved, res.copied, res.skipped) == (0, 0, 1)
    assert "left where it was" in res.problems[0][1]
    assert src.read_bytes() == data and os.listdir(b) == []
    keep = os.environ["RULZ_DATA_DIR"]  # undo() would also drop the test's own library folder
    monkeypatch.undo()
    monkeypatch.setenv("RULZ_DATA_DIR", keep)
    _tags_kept_after_scan(db, src, pid, fid, person)


def test_another_drive_original_that_cannot_be_removed_puts_the_row_back(db, tmp_path, monkeypatch):
    src, b, pid, fid, person = _between_two_library_folders(db, tmp_path)
    monkeypatch.setattr(transfer, "_same_drive", lambda x, y: False)
    real = os.remove

    def remove(p, *args, **kw):
        if str(p) == str(src):
            raise PermissionError(32, "The process cannot access the file")
        return real(p, *args, **kw)

    monkeypatch.setattr(os, "remove", remove)
    res = _run(db, [pid], b, False)
    assert (res.copied, res.moved) == (1, 0) and src.exists() and (b / "x.jpg").exists()
    row = db.one("SELECT path, folder_id FROM photos WHERE id=?", (pid,))
    assert row["path"] == str(src)  # back on the original, which keeps its names
    keep = os.environ["RULZ_DATA_DIR"]  # undo() would also drop the test's own library folder
    monkeypatch.undo()
    monkeypatch.setenv("RULZ_DATA_DIR", keep)
    _scan(db)
    assert db.one("SELECT person_id FROM faces WHERE id=?", (fid,))[0] == person
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 2  # the copy is a new photo


def test_an_id_that_names_another_photo_by_now_is_skipped(db, tmp_path):
    a, out = tmp_path / "a", tmp_path / "out"
    src = _photo(a, "x.jpg", 10)
    db.add_folder(str(a))
    _sync(db)
    pid = _id(db, src)
    res = _run(db, [pid], out, False, expected_paths={pid: str(a / "what the user saw.jpg")})
    assert (res.moved, res.copied, res.skipped) == (0, 0, 1)
    assert "changed in your library" in res.problems[0][1]
    assert src.exists() and not (out / "x.jpg").exists()
    res = _run(db, [pid], out, False, expected_paths={pid: str(src)})  # the same photo: goes ahead
    assert res.moved == 1 and (out / "x.jpg").exists()


def test_a_photo_replaced_since_the_scan_is_not_moved_with_its_old_row(db, tmp_path):
    src, b, pid, fid, person = _between_two_library_folders(db, tmp_path)
    before = tuple(db.one("SELECT * FROM photos WHERE id=?", (pid,)))
    Image.new("RGB", (300, 200), (200, 10, 10)).save(src)  # another picture under the same name
    data = src.read_bytes()
    res = _run(db, [pid], b, False)
    assert (res.moved, res.copied, res.skipped) == (0, 0, 1)
    assert res.problems == [(str(src), "changed since the last scan; scan first")]
    assert src.read_bytes() == data and os.listdir(b) == []
    assert tuple(db.one("SELECT * FROM photos WHERE id=?", (pid,))) == before  # the next scan still sees the change
    # A copy and a move out of the library keep no row, so an edited photo can still go there.
    assert _run(db, [pid], b, True).copied == 1 and _run(db, [pid], tmp_path / "out", False).moved == 1
    assert (tmp_path / "out" / src.name).read_bytes() == data


def test_missing_source_and_move_to_the_same_folder_are_skipped_and_reported(db, tmp_path):
    a = tmp_path / "a"
    gone = _photo(a, "gone.jpg", 10)
    stay = _photo(a, "stay.jpg", 50)
    db.add_folder(str(a))
    _sync(db)
    ids = [_id(db, gone), _id(db, stay)]
    gone.unlink()
    res = _run(db, ids, a, False)
    assert (res.moved, res.copied, res.skipped) == (0, 0, 2)
    reasons = dict(res.problems)
    assert "missing" in reasons[str(gone)] and "already in that folder" in reasons[str(stay)]
    assert stay.exists() and db.one("SELECT COUNT(*) FROM photos")[0] == 2
    assert res.deleted_photos == []


def test_a_photo_that_is_not_in_the_library_any_more_is_reported(db, tmp_path):
    res = _run(db, [4242], tmp_path / "out", True)
    assert res.skipped == 1 and "no longer" in res.problems[0][1]


def test_stop_is_checked_between_files_only(db, tmp_path):
    paths = [_photo(tmp_path / "a", f"p{i}.jpg", 10 + i * 20) for i in range(4)]
    db.add_folder(str(tmp_path / "a"))
    _sync(db)
    ids = [_id(db, p) for p in paths]
    seen = []
    res = _run(db, ids, tmp_path / "out", True, progress=lambda d, t, m: seen.append((d, t)),
               should_stop=lambda: len(seen) >= 2)
    assert res.stopped and res.copied == 2 and res.skipped == 2
    assert sorted(os.listdir(tmp_path / "out")) == ["p0.jpg", "p1.jpg"]
    assert "stopped early" in res.summary()


def test_summary_wording(db):
    r = transfer.TransferResult(copied=12)
    assert r.summary() == "12 photos copied"
    r = transfer.TransferResult(moved=11, skipped=1, keep_originals=False)
    assert r.summary() == "11 photos moved · 1 skipped"
    assert transfer.TransferResult(moved=1).summary() == "1 photo moved"
    assert transfer.TransferResult(skipped=2).summary() == "No photos copied · 2 skipped"


def test_a_folder_that_cannot_be_made_skips_everything(db, tmp_path):
    p = _photo(tmp_path / "a", "x.jpg", 10)
    db.add_folder(str(tmp_path / "a"))
    _sync(db)
    blocker = tmp_path / "file.txt"
    blocker.write_text("not a folder")
    res = _run(db, [_id(db, p)], blocker / "sub", True)
    assert res.skipped == 1 and res.copied == 0 and res.problems
    assert p.exists()


def test_a_sidecar_made_while_the_batch_runs_is_noticed(db, tmp_path, monkeypatch):
    a, out = tmp_path / "a", tmp_path / "out"
    one, two = _photo(a, "a.jpg", 10), _photo(a, "a.png", 50)
    db.add_folder(str(a))
    _sync(db)
    real = transfer.shutil.copy2

    def copy2(src, dst, *args, **kw):
        if str(src) == str(two):
            (out / "a (2).xmp").write_text("theirs")  # another program, after the folder was listed
        return real(src, dst, *args, **kw)

    monkeypatch.setattr(transfer.shutil, "copy2", copy2)
    assert _run(db, [_id(db, one), _id(db, two)], out, True).copied == 2
    assert sorted(os.listdir(out)) == ["a (2).xmp", "a (3).png", "a.jpg"]
