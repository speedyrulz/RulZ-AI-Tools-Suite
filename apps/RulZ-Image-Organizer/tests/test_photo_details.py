"""What a scan reads about a photo besides its faces (hashes, position, old dates), the one re-read of photos
analyzed before 1.12.0, and libraries from before it."""
import os
from datetime import datetime

import numpy as np
import pytest
from PIL import Image

from old_schemas import ORIGINAL, V1_8_0, V1_9_0, V1_10_0, V1_11_0
from rulz import config, export, imaging, scanner
from rulz.db import Database, Photo
from test_dates_search import _find
from test_transfer import _Engine, _id, _scan, _sync
from test_upgrade_ids import make_old_library

COLS = "phash, dhash, lat, lon, meta_done"


def _photo(path, seed=1, date=None, gps=None, size=(320, 240)):
    """A picture with enough in it to have hashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.random.default_rng(seed).integers(0, 255, (6, 8, 3), dtype=np.uint8)
    exif = Image.Exif()
    if date:
        exif.get_ifd(0x8769)[36867] = date
    if gps:
        exif.get_ifd(0x8825).update(gps)
    Image.fromarray(a).resize(size, Image.Resampling.BICUBIC).save(path, "JPEG", exif=exif, quality=92)
    return path


GPS = {1: "N", 2: (52.0, 30.0, 36.0), 3: "W", 4: (13.0, 15.0, 0.0)}
PLACE = (52.51, -13.25)


def _details(db, pid):
    return tuple(db.one(f"SELECT {COLS} FROM photos WHERE id=?", (pid,)))


def _backfill(db, **kw):
    return scanner.backfill_meta(db, kw.get("progress", lambda *a: None), kw.get("changed", lambda: None),
                                 kw.get("should_stop", lambda: False))


def _older(db):
    """As if every photo had been analyzed by 1.11.0."""
    db.x("UPDATE photos SET phash=NULL, dhash=NULL, lat=NULL, lon=NULL, meta_done=0")


@pytest.fixture
def lib(db, tmp_path):
    folder = tmp_path / "photos"
    for n in range(5):
        _photo(folder / f"{n}.jpg", n, "1899:06:01 10:00:00" if n == 1 else None, GPS if n == 2 else None)
    db.add_folder(str(folder))
    _scan(db)
    return folder


# ---- EXIF --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gps, want", [
    (GPS, PLACE), ({**GPS, 1: "S", 3: "E"}, (-52.51, 13.25)), ({2: (10.5,), 4: (20.25,)}, (10.5, 20.25)),
    ({1: "N", 2: (0.0, 0.0, 0.0), 3: "E", 4: (0.0, 0.0, 0.0)}, None), ({1: "N", 2: (91.0, 0.0, 0.0), 4: (1.0,)}, None),
    ({2: (1.0,), 4: (180.0, 1.0)}, None), ({1: "N", 2: (10.0, 0.0, 0.0)}, None), ({1: "N"}, None),
    ({2: (float("nan"),), 4: (1.0,)}, None), ({2: (-1.0,), 4: (1.0,)}, None), ({2: "x", 4: (1.0,)}, None),
    ({1: b"S\x00", 2: (1.0,), 3: b"W\x00", 4: (2.0,)}, (-1.0, -2.0))])
def test_positions(gps, want):
    class Exif:
        def get_ifd(self, tag):
            assert tag == 0x8825
            return gps

    got = imaging._exif_position(Exif())
    assert got == want if want is None else got == pytest.approx(want)


@pytest.mark.parametrize("text, want", [
    ("1900:07:14 12:00:00", datetime(1900, 7, 14, 12)), ("1899:06:01 10:00:00", datetime(1899, 6, 1, 10)),
    ("1800:01:01 00:00:00", datetime(1800, 1, 1)), ("1900:01:01 00:00:01", datetime(1900, 1, 1, 0, 0, 1)),
    ("1899:12:29 00:00:00", datetime(1899, 12, 29)), ("1899:12:30 00:00:00", None), ("1899:12:30 13:00:00", None),
    ("1900:01:01 00:00:00", None), ("1799:12:31 23:59:59", None), ("0000:00:00 00:00:00", None)])
def test_old_dates_and_placeholders(text, want):
    exif = Image.Exif()
    exif[306] = text
    got = imaging._exif_date(exif)
    assert got is None if want is None else imaging.local_datetime(got) == want


# ---- the scan ----------------------------------------------------------------------------------------------------
def test_a_scan_reads_everything_at_once(db, lib):
    ids = [_id(db, lib / f"{n}.jpg") for n in range(5)]
    for n, pid in enumerate(ids):
        p, d, lat, lon, done = _details(db, pid)
        assert (p, d) == imaging.look_hashes(imaging.load(str(lib / f"{n}.jpg"), config.DETECT_MAX_SIDE).image)
        assert p is not None and done == 1
        assert (lat, lon) == (pytest.approx(PLACE) if n == 2 else (None, None))
    assert imaging.local_datetime(db.photo(ids[1]).taken_at) == datetime(1899, 6, 1, 10)
    assert _backfill(db) == 0


def test_a_changed_file_is_read_again(db, lib):
    pid = _id(db, lib / "2.jpg")
    before = _details(db, pid)
    _photo(lib / "2.jpg", 99, size=(400, 300))
    _sync(db)
    assert _details(db, pid) == (None, None, None, None, 0)
    _scan(db)
    after = _details(db, pid)
    assert after[4] == 1 and after[2:4] == (None, None) and after[0] != before[0]


def test_older_photos_are_read_once_in_the_background(db, lib):
    want = [tuple(r) for r in db.q(f"SELECT {COLS}, taken_at FROM photos ORDER BY id")]
    _older(db)
    db.x("UPDATE photos SET taken_at=mtime")  # 1.11.0 took 1899 for no date
    told, changed = [], []
    assert _backfill(db, progress=lambda *a: told.append(a), changed=lambda: changed.append(1)) == 5
    assert [tuple(r) for r in db.q(f"SELECT {COLS}, taken_at FROM photos ORDER BY id")] == want
    assert told[-1] == (5, 5, "Reading photo details… 5 of 5") and _backfill(db) == 0


def test_only_dates_before_1901_are_filled_in(db, tmp_path):
    folder = tmp_path / "photos"
    for name, date in (("a", "1965:01:01 10:00:00"), ("b", "1900:12:31 23:00:00"), ("c", None)):
        _photo(folder / f"{name}.jpg", date=date)
    db.add_folder(str(folder))
    _scan(db)
    _older(db)
    db.x("UPDATE photos SET taken_at=12345678")
    _backfill(db)
    assert db.photo(_id(db, folder / "a.jpg")).taken_at == 12345678
    assert imaging.local_datetime(db.photo(_id(db, folder / "b.jpg")).taken_at) == datetime(1900, 12, 31, 23)
    assert db.photo(_id(db, folder / "c.jpg")).taken_at == 12345678


def test_a_cancelled_reading_goes_on_where_it_stopped(db, lib, monkeypatch):
    _older(db)
    reads = []
    real = scanner._read_meta
    monkeypatch.setattr(scanner, "_read_meta", lambda path, *a: reads.append(path) or real(path, *a))
    stops = iter([False, False, True])
    with pytest.raises(scanner.Cancelled):
        _backfill(db, should_stop=lambda: next(stops))
    assert db.one("SELECT COUNT(*) FROM photos WHERE meta_done=1")[0] == 2
    reads.clear()
    assert _backfill(db) == 3 and len(reads) == 3
    assert db.one("SELECT COUNT(*) FROM photos WHERE meta_done=1 AND phash IS NOT NULL")[0] == 5


def test_a_file_that_changes_while_it_is_read_is_left_for_the_next_scan(db, lib, monkeypatch):
    _older(db)
    real = imaging.load

    def load(path, *a, **k):
        li = real(path, *a, **k)
        if path.endswith("3.jpg"):
            st = os.stat(path)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))  # within the second the scan allows
        return li

    monkeypatch.setattr(imaging, "load", load)
    _backfill(db)
    assert [r[0] for r in db.q("SELECT meta_done FROM photos ORDER BY path")] == [1, 1, 1, 0, 1]


def test_a_row_that_changes_while_its_file_is_read_is_not_written(db, lib, monkeypatch):
    _older(db)
    pid = _id(db, lib / "0.jpg")
    other = Database(config.db_path())
    real = scanner._read_meta

    def read(path, size, mtime):
        if path.endswith("0.jpg"):
            other_rows.append(1)
        return real(path, size, mtime)

    other_rows = []
    monkeypatch.setattr(scanner, "_read_meta", read)
    told = []

    def progress(*a):
        if not told:
            other.x("UPDATE photos SET mtime=mtime + 5 WHERE id=?", (pid,))  # between the read and the save
        told.append(a)

    _backfill(db, progress=progress)
    other.close()
    assert other_rows and _details(db, pid) == (None, None, None, None, 0)


def test_files_that_are_away_wait_and_broken_ones_dont(db, lib, tmp_path):
    _older(db)
    gone, broken = lib / "0.jpg", lib / "1.jpg"
    os.rename(gone, tmp_path / "0.jpg")
    st = os.stat(broken)
    broken.write_bytes(b"x" * st.st_size)
    os.utime(broken, ns=(st.st_atime_ns, st.st_mtime_ns))
    _backfill(db)
    assert _details(db, _id(db, gone))[4] == 0 and _details(db, _id(db, broken)) == (None, None, None, None, 1)
    os.rename(tmp_path / "0.jpg", gone)
    assert _backfill(db) == 1 and _details(db, _id(db, gone))[4] == 1


@pytest.mark.parametrize("error, done", [
    (OSError(5, "I/O error"), 0), (OSError(22, "Invalid argument"), 0), (MemoryError(), 0),
    (OSError("image file is truncated"), 1), (SyntaxError("broken PNG file"), 1), (ValueError("bad"), 1)])
def test_a_failing_drive_isnt_a_damaged_picture(db, lib, monkeypatch, error, done):
    _older(db)
    pid, real = _id(db, lib / "3.jpg"), imaging.load

    def load(path, *a, **k):
        if path.endswith("3.jpg"):
            raise error
        return real(path, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(imaging, "load", load)
        _backfill(db)
    assert _details(db, pid) == (None, None, None, None, done)
    assert _backfill(db) == 1 - done and db.one("SELECT COUNT(*) FROM photos WHERE meta_done=0")[0] == 0


def test_a_library_folder_that_is_away_isnt_asked_photo_by_photo(db, lib, monkeypatch):
    _older(db)
    os.rename(lib, lib.with_name("away"))
    monkeypatch.setattr(scanner, "_read_meta", lambda *a: pytest.fail("asked"))
    assert _backfill(db) == 0 and db.one("SELECT COUNT(*) FROM photos WHERE meta_done=0")[0] == 5


def test_photos_with_errors_or_waiting_for_their_faces_are_left(db, lib):
    _older(db)
    db.x("UPDATE photos SET error='bad' WHERE id=1")
    db.x("UPDATE photos SET faces_done=0 WHERE id=2")
    assert _backfill(db) == 3


def test_a_scan_runs_the_reading(db, lib):
    _older(db)
    said = []
    scanner.full_scan(db, _Engine, lambda a, b, text: said.append(text), lambda: None, lambda: False)
    assert db.one("SELECT COUNT(*) FROM photos WHERE meta_done=1")[0] == 5
    first = next(i for i, s in enumerate(said) if s.startswith("Reading photo details"))
    assert said.index("Grouping faces…") < first  # People doesn't wait for it


def test_the_new_columns_dont_disturb_undo(data_dir):
    db = Database()
    try:
        db.x("INSERT INTO folders(id, path) VALUES(1, 'x')")
        db.x("INSERT INTO photos(id, folder_id, path, size) VALUES(1, 1, 'a', 1)")
        assert db.enable_undo()
        with db.undoable("Mark as favourite"):
            db.set_favorite([1])
        n = db.one("SELECT COUNT(*) FROM undo_changes")[0]
        db.x("UPDATE photos SET phash=1, dhash=2, lat=3, lon=4, meta_done=1 WHERE id=1")
        assert db.one("SELECT COUNT(*) FROM undo_changes")[0] == n
        db.undo_last()
        assert tuple(db.one(f"SELECT favorite, {COLS} FROM photos")) == (0, 1, 2, 3, 4, 1)
    finally:
        db.close()


# ---- libraries from before ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("schema", [ORIGINAL, V1_8_0, V1_9_0, V1_10_0, V1_11_0],
                         ids=["original", "1.8.0", "1.9.0", "1.10.0", "1.11.0"])
def test_an_older_library_gets_the_columns_and_tables(data_dir, schema):
    make_old_library(schema)
    db = Database()
    try:
        n = db.one("SELECT COUNT(*) FROM photos")[0]
        assert n and db.one("SELECT COUNT(*) FROM photos WHERE meta_done=0 AND phash IS NULL AND lat IS NULL")[0] == n
        for table in ("recycle_guards", "dup_dismissed"):
            assert db.one(f"SELECT COUNT(*) FROM {table}")[0] == 0
        result = db.upgrade_ids()
        db._check_id_columns()
        assert db.ids_never_reused(), result
        assert db.one("SELECT COUNT(*) FROM photos")[0] == n
        a, b = [r[0] for r in db.q("SELECT id FROM photos ORDER BY id LIMIT 2")]
        db.x("INSERT INTO dup_dismissed VALUES(?,?)", (a, b))  # the rebuilt table is the one it refers to
        db.delete_photos([a])
        assert not db.one("SELECT 1 FROM dup_dismissed") and not db.q("PRAGMA foreign_key_check")
    finally:
        db.close()


# ---- old dates everywhere else -----------------------------------------------------------------------------------
def test_old_dates_in_search_sections_and_exports(db):
    from rulz.ui.common import month_sections, year_sections

    db.x("INSERT INTO folders(id, path) VALUES(1, 'x')")
    whens = [datetime(1899, 6, 1, 10), datetime(1900, 1, 1, 12), datetime(1842, 3, 9, 8), datetime(2020, 6, 1, 10)]
    ts = [imaging.local_timestamp(w) for w in whens]
    for i, t in enumerate(ts, 1):
        db.x("INSERT INTO photos(id, folder_id, path, size, taken_at, faces_done) VALUES(?,1,?,1,?,1)", (i, str(i), t))
    assert _find(db, "1899").photo_ids == {1} and _find(db, "june 1899").photo_ids == {1}
    assert _find(db, "1800-1899").photo_ids == {1, 3} and _find(db, "1842 to 1900").photo_ids == {1, 2, 3}
    assert _find(db, "june").photo_ids == {1, 4}
    assert export._date_part(ts[0]) == "1899-06-01" and export._date_full(ts[2]) == "1842-03-09 08:00:00"
    ph = [Photo(i, str(i), t, 1, 1, 1) for i, t in enumerate(ts, 1)]
    assert [s.title for s in month_sections(ph[:3], lambda p: p)] == ["June 1899", "January 1900", "March 1842"]
    assert [s.title for s in year_sections(ph[:1], lambda p: p)] == ["1899"]
