"""The date the user gives a photo (2.10.0): it is never lost or overwritten by a scan, a changed or removed file, an
older RulZ or another time zone; a year or month alone is never read as more than that; undo; searches; exports."""
import csv
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

import test_video as video_kit
from rulz import backup, config, dates, duplicates, export, scanner
from rulz import db as db_mod
from rulz.db import Database, Photo, Shifted
from rulz.duplicates import ALIKE, IDENTICAL
from rulz.faces import DetectedFace, FaceAttrs
from test_dates_search import _find, _lib, _ts
from test_duplicates_find import SAME, Lib
from test_photo_details import _backfill, _older, _photo
from test_transfer import _Engine, _id, _scan, _sync

EXIF = "2015:06:14 15:30:00"
EXIF_TS = _ts(2015, 6, 14, 15, 30)


def never():
    return False


def _dates(db, **kw):
    return scanner.backfill_dates(db, kw.get("progress", lambda *a: None), kw.get("changed", lambda: None),
                                  kw.get("should_stop", never))


def _row(db, pid):
    return db.one("SELECT * FROM photos WHERE id=?", (pid,))


def _taken(db, pid):
    return _row(db, pid)["taken_at"]


def _unread(db):
    """As a library that 2.9.0 left behind: it has the columns, and nothing was read into them."""
    db.x("UPDATE photos SET date_file=NULL, date_fp=NULL")


@pytest.fixture
def lib(db, tmp_path):
    """Two photos on disk, scanned: one with an EXIF date, one without."""
    folder = tmp_path / "photos"
    _photo(folder / "exif.jpg", 1, EXIF)
    _photo(folder / "plain.jpg", 2)
    db.add_folder(str(folder))
    _scan(db)
    db.a, db.b = _id(db, folder / "exif.jpg"), _id(db, folder / "plain.jpg")
    return folder


# ---- the text ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, want", [
    ("1987", (1987, None, None, None)), ("1987-06", (1987, 6, None, None)), ("1988-02-29", (1988, 2, 29, None))])
def test_parse(text, want):
    assert tuple(dates.parse(text)) == want


@pytest.mark.parametrize("text", ["", "87", "1987-6", "1987-13", "1987-00", "1987-02-29", "1987-06-31",
                                  "1987-06-14T15:30", "1987-06-14T24:00:00",
                                  "1987-06-14T10:60:00", "1987-06-14 15:30:00", " 1987", "1987\n",
                                  "١٩٨٧", "0000", "1987-06-14T15:30:00Z", None, 1987])
def test_what_is_no_date(text):
    with pytest.raises(ValueError):
        dates.parse(text)


def test_the_allowed_range(monkeypatch):
    monkeypatch.setattr(dates, "today", lambda: date(2026, 12, 31))
    for ok in ("1800", "1800-01-01", "2026", "2027", "2027-01", "2027-01-01", "2027-01-01T23:59:59"):
        assert dates.check(ok) == ok
    for bad in ("1799", "1799-12-31T23:59:59", "2027-01-02", "2027-02", "2028"):
        with pytest.raises(ValueError):
            dates.check(bad)
    assert dates.check_born("2026-12-31") and dates.check_born("2026")
    for bad in ("2027", "2027-01-01", "1799", "1990-05-14T10:00:00"):
        with pytest.raises(ValueError):
            dates.check_born(bad)


def test_first_and_last_day():
    assert (dates.first_day("1988"), dates.last_day("1988")) == (date(1988, 1, 1), date(1988, 12, 31))
    assert (dates.first_day("1988-02"), dates.last_day("1988-02")) == (date(1988, 2, 1), date(1988, 2, 29))
    assert dates.first_day("1988-02-03T10:00:00") == dates.last_day("1988-02-03") == date(1988, 2, 3)


def test_sort_time():
    assert dates.sort_time("1987") == _ts(1987, 1, 1, 0) == dates.sort_time("1987-01")
    assert dates.sort_time("1987-06") == _ts(1987, 6, 1, 0)
    assert dates.sort_time("1987-06-14") == _ts(1987, 6, 14, 12)
    assert dates.sort_time("1850-06-14T15:30:00") == _ts(1850, 6, 14, 15, 30)


def test_what_people_read():
    def said(date_user=None, taken_at=0):
        return dates.known(Photo(1, "x", taken_at, 0, 0, 0, False, 0, date_user=date_user))

    assert said("1987") == "1987" and said("1987-06") == "June 1987"
    assert said("1987-06-14") == "Sunday, June 14, 1987"
    assert said("1987-06-14T15:30:00") == said(None, _ts(1987, 6, 14, 15, 30)) == "Sunday, June 14, 1987 · 03:30 PM"
    assert said() == "Unknown"
    assert dates.text("1990-05-14", weekday=False) == "May 14, 1990"


def test_section_keys():
    def key(date_user=None, taken_at=0):
        p = Photo(1, "x", taken_at, 0, 0, 0, False, 0, date_user=date_user)
        return dates.month_key(p), dates.year_key(p)

    assert key("1987", _ts(1986, 12, 31, 23)) == ((1987, None), 1987)  # taken_at is never asked
    assert key("1987-06") == ((1987, 6), 1987)
    assert key(None, _ts(1987, 6, 30, 23, 59)) == ((1987, 6), 1987)
    assert key() == (None, None)


# ---- set_dates and shift_dates -------------------------------------------------------------------------------------
def test_set_and_take_back(db, lib):
    assert _row(db, db.a)["date_file"] == EXIF_TS == _taken(db, db.a)
    assert db.set_dates([db.a, db.b, db.a, 999], "1987-06") == 2
    assert _taken(db, db.a) == _ts(1987, 6, 1, 0) and _row(db, db.a)["date_user"] == "1987-06"
    assert db.set_dates([db.a, db.b], "1987-06") == 0
    assert db.set_dates([db.a, db.b], None) == 2
    assert _taken(db, db.a) == EXIF_TS and _taken(db, db.b) == _row(db, db.b)["mtime"]
    assert db.set_dates([db.a], None) == db.set_dates([], None) == db.set_dates([], "1987") == 0


@pytest.mark.parametrize("bad", ["", "1987-02-30", "1799", "2999", "nonsense"])
def test_a_wrong_date_writes_nothing(db, lib, bad):
    before = [tuple(r) for r in db.q("SELECT * FROM photos")]
    with pytest.raises(ValueError):
        db.set_dates([db.a, db.b], bad)
    assert [tuple(r) for r in db.q("SELECT * FROM photos")] == before


def test_keep_time(db, lib):
    c, d, e = _lib(db, [None, None, None])
    db.set_dates([c], "2000-01-02T08:09:10")
    db.set_dates([d], "2000-01-02")
    db.set_dates([e], "2000")
    assert db.set_dates([db.a, db.b, c, d, e], "1987-06-14", keep_time=True) == 5
    assert [_row(db, i)["date_user"] for i in (db.a, db.b, c, d, e)] == [
        "1987-06-14T15:30:00", "1987-06-14", "1987-06-14T08:09:10", "1987-06-14", "1987-06-14"]
    db.set_dates([db.a], "1988", keep_time=True)  # only a day can have a time
    assert _row(db, db.a)["date_user"] == "1988"


def test_keep_time_of_photos_not_read_yet(db, lib):
    """Right after an update from 2.9.0, or on a drive that is away: taken_at is all that is known of the file's date.
    The file's own date on disk is no time of day, nor is what a file had that was replaced since."""
    c, d, e = _lib(db, [None, None, None])
    db.set_dates([c], "2000-01-02")
    db.x("UPDATE photos SET faces_done=1")
    _unread(db)
    db.x("UPDATE photos SET taken_at=5 WHERE id=?", (d,))
    db.x(scanner._READ_AGAIN, (1, 2.0, "newer", d))
    assert db.set_dates([db.a, db.b, c, d, e], "1987-06-14", keep_time=True) == 5
    assert [_row(db, i)["date_user"] for i in (db.a, db.b, c, d, e)] == [
        "1987-06-14T15:30:00"] + ["1987-06-14"] * 4


def _another_day(db, lib, how):
    """The file without a date gets another date on disk: RulZ goes on showing the one it had. Returns that one."""
    was, path = _taken(db, db.b), lib / "plain.jpg"
    if how == "moved":
        os.renames(path, lib / "sub" / "plain.jpg")
        path = lib / "sub" / "plain.jpg"
    os.utime(path, (_ts(2031, 1, 1), _ts(2031, 1, 1)))
    _scan(db)
    assert _taken(db, db.b) == was != _row(db, db.b)["mtime"]
    return was


@pytest.mark.parametrize("read", [True, False])
@pytest.mark.parametrize("how", ["touched", "moved"])
def test_a_file_without_a_date_gets_back_the_one_it_had(db, lib, how, read):
    was = _another_day(db, lib, how)
    if not read:
        _unread(db)
    db.set_dates([db.b], "1987"), db.set_dates([db.b], "1988-05")
    if not read:
        _dates(db)  # finds no date in the file
    db.set_dates([db.b], None)
    assert _taken(db, db.b) == was
    db.enable_undo()
    with db.undoable("Change the date"):
        db.set_dates([db.b], "1987")
    with db.undoable("Back to the file's date"):
        db.set_dates([db.b], None)
    with db.undoable("Both"):
        db.set_dates([db.b], "1987"), db.set_dates([db.b], None)
    assert db.undo_last().status in ("done", "empty") and _taken(db, db.b) == was
    assert db.undo_last().status == "done" and _taken(db, db.b) == _ts(1987, 1, 1, 0)
    assert db.undo_last().status == "done" and _taken(db, db.b) == was


def test_touched_while_it_has_a_date(db, lib):
    was = _taken(db, db.b)
    db.set_dates([db.b], "1987")
    os.utime(lib / "plain.jpg", (_ts(2031, 1, 1), _ts(2031, 1, 1)))
    _scan(db)
    db.set_dates([db.b], None)
    assert _taken(db, db.b) == was


@pytest.mark.parametrize("older", [False, True])
def test_a_changed_file_without_a_date_does_not_get_the_old_ones(db, lib, older):
    db.set_dates([db.a, db.b], "1987")
    for n, name in enumerate(("exif.jpg", "plain.jpg")):
        _photo(lib / name, 7 + n, size=(400, 300))
        os.utime(lib / name, (_ts(2031, 1, 1 + n), _ts(2031, 1, 1 + n)))
    if older:  # 2.9.0 reads them: it doesn't know the new columns
        keep = db.q("SELECT date_file, date_fp, date_before, id FROM photos")
        _scan(db)
        db.conn.executemany("UPDATE photos SET date_file=?, date_fp=?, date_before=? WHERE id=?", map(tuple, keep))
        _dates(db)
    else:
        _scan(db)
    db.set_dates([db.a, db.b], None)
    assert (_taken(db, db.a), _taken(db, db.b)) == (_ts(2031, 1, 1), _ts(2031, 1, 2))


def test_shift(db, lib):
    day, month, year, none, old, late = _lib(db, [None] * 6)
    db.set_dates([day], "1987-12-31"), db.set_dates([month], "1987-06"), db.set_dates([year], "1987")
    db.set_dates([old], "1800-01-01T00:30:00")
    db.set_dates([late], date.today().isoformat() + "T12:00:00")
    ids = [db.a, day, month, year, none, old, late, 999]
    assert db.shift_dates(ids, 0) == Shifted(0, 0)
    assert db.shift_dates(ids, -3600) == Shifted(2, 5)  # done: a, late
    assert _row(db, db.a)["date_user"] == "2015-06-14T14:30:00" and _taken(db, db.a) == EXIF_TS - 3600
    assert _row(db, day)["date_user"] == "1987-12-31" and _row(db, month)["date_user"] == "1987-06"
    assert db.shift_dates([day, late], 5 * 86400) == Shifted(1, 1)
    assert _row(db, day)["date_user"] == "1988-01-05"
    assert db.shift_dates([db.a], 10 ** 15) == Shifted(0, 1)


def test_set_dates_is_one_transaction(db, lib, monkeypatch):
    real, n = db_mod.dates.sort_time, []

    def fails(text):
        n.append(1)
        if len(n) > 1:
            raise RuntimeError
        return real(text)

    db.set_dates([db.a], "2000-01-01T01:00:00")
    db.set_dates([db.b], "2000-01-01T02:00:00")
    monkeypatch.setattr(db_mod.dates, "sort_time", fails)
    with pytest.raises(RuntimeError):
        db.shift_dates([db.a, db.b], 60)
    assert _row(db, db.a)["date_user"] == "2000-01-01T01:00:00"


def test_photos_say_what_is_known(db, lib):
    """Every query that makes a Photo."""
    album = db.create_album("x")
    db.add_to_album(album, [db.a, db.b])
    for photos in (db.photos(), db.album_photos(album), [db.photo(db.a), db.photo(db.b)]):
        assert {p.id: (p.date_user, p.dated) for p in photos} == {db.a: (None, True), db.b: (None, False)}
    db.set_dates([db.b], "1987")
    assert (db.photo(db.b).date_user, db.photo(db.b).dated) == ("1987", True)
    assert [p.id for p in db.album_photos(album)] == [db.a, db.b] == [p.id for p in db.photos()]
    _unread(db)
    db.x("UPDATE photos SET date_file=1")  # an older file's
    assert not db.photo(db.a).dated


# ---- scanning ----------------------------------------------------------------------------------------------------
def test_a_correction_made_while_the_photo_is_analyzed(db, tmp_path):
    path = _photo(tmp_path / "p" / "a.jpg", 1, EXIF)
    db.add_folder(str(path.parent))

    class Slow(_Engine):
        def detect(self, bgr):
            ui = Database()  # the window has its own connection
            assert ui.set_dates([1], "1987") == 1
            ui.close()
            return super().detect(bgr)

    _sync(db)
    assert scanner.process_pending(db, lambda *a: None, lambda: None, never, Slow) == 1
    r = _row(db, 1)
    assert (r["date_user"], r["taken_at"], r["date_file"], r["error"]) == ("1987", _ts(1987, 1, 1, 0), EXIF_TS, None)
    db.set_dates([1], None)
    assert _taken(db, 1) == EXIF_TS


def test_a_changed_file_keeps_the_users_date(db, lib):
    db.set_dates([db.a], "1987-06")
    _photo(lib / "exif.jpg", 7, "2016:01:02 03:04:05", size=(400, 300))
    _sync(db)
    assert _row(db, db.a)["date_fp"] is None and not db.one(
        f"SELECT {db_mod.FILE_DATED} FROM photos WHERE id=?", (db.a,))[0]
    _scan(db)
    r = _row(db, db.a)
    assert (r["date_user"], r["taken_at"], r["date_file"], r["width"]) == (
        "1987-06", _ts(1987, 6, 1, 0), _ts(2016, 1, 2, 3, 4) + 5, 400)
    db.set_dates([db.a], None)
    assert _taken(db, db.a) == _ts(2016, 1, 2, 3, 4) + 5


def test_a_moved_file_keeps_it_and_a_folder_added_again_does_not(db, lib):
    db.set_dates([db.a], "1987-06")
    os.renames(lib / "exif.jpg", lib / "sub" / "other.jpg")
    _scan(db)
    r = _row(db, db.a)
    assert r["path"].endswith("other.jpg") and r["date_user"] == "1987-06" and r["taken_at"] == _ts(1987, 6, 1, 0)
    db.remove_folder(db.one("SELECT id FROM folders")[0])
    db.add_folder(str(lib))
    _scan(db)
    assert db.one("SELECT COUNT(*), COUNT(date_user) FROM photos")[:] == (2, 0)


def test_a_photo_with_a_date_has_work(db, lib):
    assert not scanner._has_work(db, db.a)
    db.set_dates([db.a], "1987")
    assert scanner._has_work(db, db.a)


def test_older_libraries_are_read_once(db, lib):
    _unread(db)
    db.x("UPDATE photos SET taken_at=5 WHERE id=?", (db.a,))
    db.x("UPDATE photos SET taken_at=77 WHERE id=?", (db.b,))
    called = []
    assert _dates(db, changed=lambda: called.append(1)) == 2
    assert _taken(db, db.a) == EXIF_TS and _taken(db, db.b) == 77  # without a date in the file it stays as it was
    assert db.photo(db.a).dated and not db.photo(db.b).dated
    assert _dates(db) == 0


def test_the_pass_leaves_the_users_date(db, lib):
    db.set_dates([db.a], "1987")
    _unread(db)
    _dates(db)
    r = _row(db, db.a)
    assert (r["taken_at"], r["date_file"]) == (_ts(1987, 1, 1, 0), EXIF_TS)


def test_the_pass_does_not_decode(db, lib, monkeypatch):
    im = Image.new("RGB", (40, 30))
    exif = Image.Exif()
    exif[306] = EXIF
    text = PngImagePlugin.PngInfo()
    text.add(b"tEXt", b"note\0behind the picture", after_idat=True)
    im.save(lib / "with.png", exif=exif)
    im.save(lib / "without.png")
    im.save(lib / "behind.png", pnginfo=text)
    _scan(db)
    want = {r["path"]: r["date_file"] for r in db.q("SELECT path, date_file FROM photos")}
    _unread(db)
    loaded, real = [], PngImagePlugin.PngImageFile.load
    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load",
                        lambda self: (loaded.append(os.path.basename(self.filename)), real(self))[1])
    monkeypatch.setattr("PIL.JpegImagePlugin.JpegImageFile.load", lambda self: pytest.fail("decoded"))
    _dates(db)
    assert {r["path"]: r["date_file"] for r in db.q("SELECT path, date_file FROM photos")} == want
    assert want[str(lib / "with.png")] == EXIF_TS and set(loaded) <= {"behind.png"}


def test_what_the_details_pass_reads_is_not_read_again(db, lib, monkeypatch):
    _older(db), _unread(db)
    _backfill(db)
    assert _row(db, db.a)["date_file"] == EXIF_TS
    monkeypatch.setattr(scanner, "_read_date", lambda row: pytest.fail("read twice"))
    assert _dates(db) == 0


def test_where_the_details_pass_found_another_date_taken_at_follows(db, lib):
    _older(db), _unread(db)
    db.x("UPDATE photos SET taken_at=5")
    _scan(db)
    assert _taken(db, db.a) == EXIF_TS and _taken(db, db.b) == 5
    assert _dates(db) == 0


def test_damaged_files_are_not_tried_forever_and_missing_ones_are(db, lib):
    _unread(db)
    (lib / "plain.jpg").write_bytes(b"no picture at all")
    st = os.stat(lib / "plain.jpg")
    db.x("UPDATE photos SET size=?, mtime=?, error='damaged' WHERE id=?", (st.st_size, st.st_mtime, db.b))
    (lib / "exif.jpg").rename(lib / "away")
    _dates(db)
    assert _row(db, db.b)["date_fp"] == _row(db, db.b)["fp"] and _row(db, db.a)["date_fp"] is None
    (lib / "away").rename(lib / "exif.jpg")
    assert _dates(db) == 1 and _row(db, db.a)["date_file"] == EXIF_TS and _dates(db) == 0


def test_a_photo_without_a_fingerprint_is_read_once(db, lib):
    _unread(db)
    db.x("UPDATE photos SET fp=NULL")
    assert _dates(db) == 2 and db.photo(db.a).dated and _dates(db) == 0


def test_the_pass_only_writes_about_the_file_of_the_row(db, lib, monkeypatch):
    _unread(db)
    real = scanner._read_date

    def changes(row):
        got = real(row)
        other = Database()
        other.x("UPDATE photos SET fp='new', size=1 WHERE id=?", (row["id"],))
        other.close()
        return got

    monkeypatch.setattr(scanner, "_read_date", changes)
    _dates(db)
    assert db.one("SELECT COUNT(date_fp) FROM photos")[0] == 0


def test_the_pass_can_be_stopped_and_goes_on(db, tmp_path, monkeypatch):
    folder = tmp_path / "many"
    for n in range(12):
        _photo(folder / f"{n}.jpg", n, EXIF, size=(32, 24))
    db.add_folder(str(folder))
    _scan(db)
    _unread(db)
    monkeypatch.setattr(scanner, "META_BATCH", 2)
    seen = []
    with pytest.raises(scanner.Cancelled):
        _dates(db, progress=lambda n, *a: seen.append(n), should_stop=lambda: len(seen) >= 5)
    done = db.one("SELECT COUNT(date_fp) FROM photos")[0]
    assert 5 <= done < 12
    assert _dates(db) == 12 - done


def test_an_unreachable_drive_is_left_for_later(db, lib, monkeypatch):
    _unread(db)
    monkeypatch.setattr(scanner, "_away", lambda _db: {1})
    monkeypatch.setattr(scanner, "_read_date", lambda row: pytest.fail("asked the drive"))
    assert _dates(db) == 0


def test_a_video(db, tmp_path):
    folder = tmp_path / "v"
    folder.mkdir()
    folder.joinpath("a.mov").write_bytes(video_kit.mov(
        video_kit.mvhd(), video_kit.apple_meta({video_kit.CREATED: "2019-07-14T18:30:05+0200"})))
    db.add_folder(str(folder))
    db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, taken_at, kind, meta_done, faces_done) "
         "VALUES(1,?,?,?,'f',5,1,1,1)", (str(folder / "a.mov"), *_stat(folder / "a.mov")))
    assert _dates(db) == 1 and _dates(db) == 0
    assert _row(db, 1)["date_file"] == _taken(db, 1) == _ts(2019, 7, 14, 18, 30) + 5  # the clock where it was taken


def _stat(path):
    st = os.stat(path)
    return st.st_size, st.st_mtime


def test_the_look_at_a_video_leaves_the_users_date(db, tmp_path):
    folder = tmp_path / "v"
    folder.mkdir()
    video_kit.make_video(folder / "a.mp4", [(1, "red")])
    db.add_folder(str(folder))
    _sync(db)
    db.set_dates([1], "1987")
    scanner.full_scan(db, _Engine, lambda *a: None, lambda: None, never)
    r = _row(db, 1)
    assert r["meta_done"] == 1 and r["taken_at"] == _ts(1987, 1, 1, 0) and r["date_fp"] == r["fp"]


# ---- an older RulZ, another PC ---------------------------------------------------------------------------------------
def _schema_290(schema):
    """The SCHEMA without what 2.10.0 added."""
    notes = r"\n(?:\s*--[^\n]*\n)+\s*"
    s = re.sub(rf",[^\n]*{notes}date_user TEXT,{notes}date_file REAL, date_fp TEXT,{notes}date_before REAL", "", schema)
    s = re.sub(r"(merged INTEGER NOT NULL DEFAULT 0),([^\n]*)\n\s*born TEXT[^\n]*", r"\1 \2", s)
    assert not re.search(r"date_user|date_file|date_fp|date_before|born", s)
    return s


def test_a_library_of_2_9_0_is_upgraded(data_dir):
    path = config.db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    after = "\n".join(line for line in db_mod.AFTER_MIGRATIONS.splitlines() if "date_user" not in line)
    c = sqlite3.connect(str(path))
    c.executescript(_schema_290(db_mod.SCHEMA) + after)
    c.execute("INSERT INTO folders(id, path) VALUES(1, 'x')")
    c.execute("INSERT INTO photos(id, folder_id, path, fp, taken_at, mtime) VALUES(1, 1, 'x/a', 'f', 5, 6)")
    c.execute("INSERT INTO people(id, name, created_at) VALUES(1, 'Emma', 0)")
    c.commit(), c.close()
    d = Database()
    assert d.upgrade_ids() == "current" and d.enable_undo()
    assert d.photo(1) == Photo(1, "x/a", 5, 0, 0, 0, False, 0) and d.person(1).born is None
    d.set_dates([1], "1987"), d.set_born(1, "1980")
    d.set_dates([1], None)
    assert _taken(d, 1) == 5  # the file's date isn't read yet: what it was
    d.close()


def test_an_older_rulz_reads_the_changed_file_and_we_repair_it(db, lib):
    db.set_dates([db.a], "1987")
    # What 2.9.0 writes when it reads a changed file: it doesn't know the new columns.
    db.x("UPDATE photos SET fp='newer', taken_at=123456, mtime=? WHERE id IN (?,?)",
         (os.stat(lib / "exif.jpg").st_mtime, db.a, db.b))
    db.close()
    d = Database()
    assert _taken(d, db.a) == _ts(1987, 1, 1, 0) and _taken(d, db.b) == 123456
    assert not d.one(f"SELECT {db_mod.FILE_DATED} FROM photos WHERE id=?", (db.a,))[0]
    _dates(d)
    assert _row(d, db.a)["date_fp"] == "newer" and _row(d, db.a)["date_file"] == EXIF_TS
    d.close()


def test_opening_only_writes_when_something_is_wrong(db, lib, monkeypatch):
    db.set_dates([db.a], "1987")
    version = db.one("PRAGMA data_version")[0]
    for _ in range(3):
        Database().close()
    assert db.one("PRAGMA data_version")[0] == version
    db.x("UPDATE photos SET taken_at=1 WHERE id=?", (db.a,))  # while others were opened and closed
    Database().close()
    assert _taken(db, db.a) == _ts(1987, 1, 1, 0)


def test_opening_a_busy_library_does_not_fail(db, lib):
    db.set_dates([db.a], "1987")
    other = Database(timeout=0.1)
    db.x("UPDATE photos SET taken_at=1 WHERE id=?", (db.a,))
    db.x("BEGIN IMMEDIATE")
    try:
        other._repair_dates()
    finally:
        db.x("ROLLBACK")
    other._repair_dates()
    assert _taken(db, db.a) == _ts(1987, 1, 1, 0)
    other.close()


def test_a_backup_and_restore_keep_dates_and_birthdays(db, lib, tmp_path):
    db.set_dates([db.a], "1987-06")
    who = db.create_person("Emma")
    db.set_born(who, "1980-05")
    (tmp_path / "backups").mkdir()
    saved = backup.create(tmp_path / "backups").path
    db.set_dates([db.a], None), db.set_born(who, None)
    db.close()
    backup.stage_restore(saved)
    assert backup.finish_restore() is not None
    d = Database()
    assert _row(d, db.a)["date_user"] == "1987-06" and _taken(d, db.a) == _ts(1987, 6, 1, 0)
    assert d.person(who).born == "1980-05"
    d.close()


ZONE_TEST = """
import sys, time
time.tzset()
from datetime import date, datetime
from rulz import dates, search
from rulz.db import Database
db = Database()
if sys.argv[1] == "make":
    db.x("INSERT INTO folders(id, path) VALUES(1, 'x')")
    for i, d in enumerate(["1987", "1987-01", "1987-12-31T23:59:59", "1960", "1960-06-14",
                           "1970", "2020-03-29T02:30:00", "2020-10-25T02:30:00"], 1):
        db.x("INSERT INTO photos(id, folder_id, path, fp, taken_at, mtime) VALUES(?,1,?,'f',5,5)", (i, str(i)))
        assert db.set_dates([i], d) == 1
for i, d, t in db.q("SELECT id, date_user, taken_at FROM photos"):
    p = dates.parse(d)
    assert t and t == dates.sort_time(d), (d, t)
    local = dates._local(t)
    clock = (p.time.hour, p.time.minute, p.time.second) if p.time else (12 if p.day else 0,)
    off = abs((local - datetime(p.year, p.month or 1, p.day or 1, *clock)).total_seconds())
    # (02:30 doesn't exist on the night the clock goes forward: it sorts within the hour)
    assert off <= (3600 if d.startswith("2020-03") else 1), (d, local)
find = lambda text: search.search(db, text, None, today=date(2026, 6, 14)).photo_ids
assert find("1987") == {1, 2, 3} and find("1960") == {4, 5} and find("1986") == find("1988") == set()
assert find("january 1987") == {2} and find("december 1987") == {3} and find("1970") == {6} and find("1969") == set()
assert find("on this day") == {5} and [y for y, _ in db.on_this_day(date(2026, 6, 14))] == [1960]
assert db.shift_dates([7], 3600) == (1, 0) and db.shift_dates([7], -3600) == (1, 0)
assert db.one("SELECT date_user FROM photos WHERE id=7")[0] == "2020-03-29T02:30:00"
db.close()
"""


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="Windows has no tzset")
def test_other_time_zones(data_dir):
    """One library made in UTC-11 and then opened in others, as on a PC that moves."""
    for n, zone in enumerate(["<-11>11", "<+14>-14", "CET-1CEST,M3.5.0,M10.5.0/3", "America/New_York", "UTC"]):
        subprocess.run([sys.executable, "-c", ZONE_TEST, "make" if n == 0 else "open"], check=True, timeout=60,
                       cwd=Path(__file__).parent.parent, env={**os.environ, "TZ": zone})


# ---- undo --------------------------------------------------------------------------------------------------------
def test_undo_of_dates(db, lib):
    db.enable_undo()
    with db.undoable("Change the date"):
        db.set_dates([db.a, db.b], "1987")
    with db.undoable("Shift"):
        db.set_dates([db.a], "1987-06-14")
        db.shift_dates([db.a], 86400)
    assert _row(db, db.a)["date_user"] == "1987-06-15"
    assert db.undo_last().status == "done"
    assert (_row(db, db.a)["date_user"], _taken(db, db.a)) == ("1987", _ts(1987, 1, 1, 0))
    assert db.undo_last().status == "done"
    assert (_row(db, db.a)["date_user"], _taken(db, db.a)) == (None, EXIF_TS)
    assert (_row(db, db.b)["date_user"], _taken(db, db.b)) == (None, _row(db, db.b)["mtime"])


def test_undo_after_the_file_changed(db, lib):
    db.enable_undo()
    with db.undoable("Change the date"):
        db.set_dates([db.a], "1987")
    _photo(lib / "exif.jpg", 7, "2016:01:02 03:04:00", size=(400, 300))
    other = Database()  # the scan has its own connection
    _scan(other)
    other.close()
    assert db.undo_last().status == "done"
    assert (_row(db, db.a)["date_user"], _taken(db, db.a)) == (None, _ts(2016, 1, 2, 3, 4))


def test_undo_of_a_favourite_leaves_dates(db, lib):
    db.enable_undo()
    db.set_dates([db.a], "1987")  # not a step of its own
    with db.undoable("Favourite"):
        db.set_favorite([db.a, db.b], True)
    db.x("UPDATE photos SET taken_at=42 WHERE id=?", (db.b,))
    assert db.undo_last().status == "done"
    assert (_row(db, db.a)["date_user"], _taken(db, db.a), _taken(db, db.b)) == ("1987", _ts(1987, 1, 1, 0), 42)


def test_undo_before_the_file_was_read(db, lib):
    _unread(db)
    db.x("UPDATE photos SET taken_at=77")
    db.enable_undo()
    with db.undoable("Change the date"):
        db.set_dates([db.b], "1987"), db.set_dates([db.b], "1988")
    assert db.undo_last().status == "done"
    assert _taken(db, db.b) == 77 and not db.photo(db.b).dated


# ---- duplicates --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", [IDENTICAL, ALIKE])
def test_removing_a_duplicate_keeps_its_date(db, tmp_path, fake_bin, kind):
    files = Lib(db, tmp_path / "dup")
    data = [SAME] if kind == IDENTICAL else []
    a, b, c, d = (files.add(f"{n}.jpg", *data) for n in "abcd")
    db.set_dates([b], "1987"), db.set_dates([c], "1990"), db.set_dates([d], "1987")
    res = duplicates.remove_duplicates(db, [files.req(i, a, kind) for i in (b, c, d)])
    assert (res.removed, res.dates_dropped) == (3, 1)
    assert _row(db, a)["date_user"] == "1987" and _taken(db, a) == _ts(1987, 1, 1, 0)


def test_a_date_makes_a_photo_the_one_to_keep(db, tmp_path):
    files = Lib(db, tmp_path / "dup")
    a, b = files.add("a.jpg", SAME), files.add("b.jpg", SAME)
    assert duplicates.find(db).identical[0].members[0].id == a
    db.set_dates([b], "1987")
    assert duplicates.find(db).identical[0].members[0].id == b


@pytest.mark.parametrize("mine, theirs, want, dropped", [
    (None, "1987", "1987", 0), ("1990", "1987", "1990", 1), ("1990", "1990", "1990", 0), ("1990", None, "1990", 0)])
def test_move_work(db, lib, mine, theirs, want, dropped):
    for kind in (IDENTICAL, ALIKE):
        db.x("UPDATE photos SET date_user=NULL")
        if mine:
            db.set_dates([db.a], mine)
        if theirs:
            db.set_dates([db.b], theirs)
        with db.transaction():
            assert duplicates.move_work(db, db.b, db.a, kind) == bool(dropped)
        r = _row(db, db.a)
        assert r["date_user"] == want and r["taken_at"] == _ts(int(want), 1, 1, 0)


def test_the_result_says_that_a_date_was_dropped():
    res = duplicates.RemoveResult(removed=2, total=2)
    plain = res.summary()
    res.dates_dropped = 1
    assert res.summary().startswith(plain) and "1 of them had another date from you" in res.summary()


# ---- searches ----------------------------------------------------------------------------------------------------
@pytest.fixture
def found(db):
    ids = _lib(db, [(1987, 6, 14), (1986, 12, 31, 23, 59), (1988, 1, 1, 0, 0), None, None, None, None, None])
    for i, d in zip(ids[3:], ["1987", "1987-06", "1987-06-14", "1987-06-14T00:00:00", "1987-01"]):
        db.set_dates([i], d)
    return dict(zip(("file", "before", "after", "year", "month", "day", "time", "january"), ids))


@pytest.mark.parametrize("text, want", [
    ("1987", "file year month day time january"), ("1986", "before"), (
    "1986-1987", "before file year month day time january"),
    ("june 1987", "file month day time"), ("june", "file month day time"), ("january 1987", "january"),
    ("january", "january after"), ("on this day", "file day time"), ("1980-1989", "all")])
def test_date_searches(db, found, text, want):
    names = found if want == "all" else want.split()
    assert _find(db, text, today=date(2026, 6, 14)).photo_ids == {found[n] for n in names}


def test_a_date_user_beats_the_files_date(db):
    a, = _lib(db, [(2019, 6, 15)])
    db.set_dates([a], "1987")
    assert not _find(db, "2019").photo_ids and _find(db, "1987").photo_ids == {a}


def test_on_this_day_needs_the_day(db, found):
    got = db.on_this_day(date(2026, 6, 14))
    assert [(y, {i for i, _ in photos}) for y, photos in got] == [
        (1987, {found["file"], found["day"], found["time"]})]
    assert db.on_this_day(date(2026, 1, 1)) == [(1988, [(found["after"], "x\\2.jpg")])]  # not the year and month ones


def test_newest_first_a_year_comes_last(db, found):
    order = [p.id for p in db.photos()]
    names = [next(k for k, v in found.items() if v == i) for i in order]
    assert names[0] == "after" and names[-1] == "before" and set(names[-3:-1]) == {"year", "january"}


# ---- export ------------------------------------------------------------------------------------------------------
def test_the_family_export_writes_what_is_known(db, lib, tmp_path):
    who = db.create_person("Emma")
    emb = np.ones(128, np.float32) / np.sqrt(128)
    for i in (db.a, db.b):
        db.x("DELETE FROM faces WHERE photo_id=?", (i,))
        fid = db.insert_face(i, DetectedFace((.2, .2, .5, .5), .9, emb, FaceAttrs()))
        db.x("UPDATE faces SET person_id=?, assigned_by='user' WHERE id=?", (who, fid))

    def run(n):
        dest = tmp_path / f"out{n}"
        export.export_family_tree(db, who, str(dest), lambda *a: None)
        with open(dest / "photos.csv", encoding="utf-8-sig", newline="") as f:
            return {os.path.basename(r[2]): (r[0], r[1]) for r in list(csv.reader(f))[1:]}

    assert run(1) == {"exif.jpg": ("Emma_2015-06-14_exif.jpg", "2015-06-14 15:30:00"),
                      "plain.jpg": ("Emma_undated_plain.jpg", "")}
    for n, (given, name, full) in enumerate([
            ("1987", "1987", "1987"), ("1987-06", "1987-06", "1987-06"), ("1987-06-14", "1987-06-14", "1987-06-14"),
            ("1987-06-14T01:02:03", "1987-06-14", "1987-06-14 01:02:03")], 2):
        db.set_dates([db.a, db.b], given)
        assert run(n) == {"exif.jpg": (f"Emma_{name}_exif.jpg", full), "plain.jpg": (f"Emma_{name}_plain.jpg", full)}
