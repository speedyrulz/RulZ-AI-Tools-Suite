"""Fixes from the code audit: photos renamed onto each other's names, passing errors, odd EXIF, HEIC with several
pictures, rotated TIFFs, videos whose pixels aren't square, and a folder added around the one being scanned."""
import errno
import os
import random
import struct

import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps

from rulz import config, imaging, scanner, video
from rulz.db import Database


def _never():
    return False


def _quiet(*_a):
    pass


class NoFaces:
    def detect(self, _bgr):
        return []


def analyze(db):
    return scanner.process_pending(db, _quiet, lambda: None, _never, NoFaces)


# ---- #8: renamed onto each other's names ---------------------------------------------------------------------------
class Library:
    """A library folder of small files (only their bytes matter to sync_files) and what the user did with them."""

    def __init__(self, db, root):
        self.db, self.root, self.clock = db, root, 1_600_000_000
        root.mkdir(parents=True, exist_ok=True)
        db.add_folder(str(root))
        self.deleted = []

    def write(self, name, content: str):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())
        self.clock += 100
        os.utime(p, (self.clock, self.clock))

    def rename(self, *pairs):
        """All at once: (old, new), ..."""
        for old, _ in pairs:
            (self.root / old).rename(self.root / (old + ".tmp"))
        for old, new in pairs:
            (self.root / new).parent.mkdir(parents=True, exist_ok=True)
            (self.root / (old + ".tmp")).replace(self.root / new)

    def scan(self):
        n = scanner.sync_files(self.db, _quiet, _never, lambda photos, faces: self.deleted.extend(photos))
        self.db.x("UPDATE photos SET faces_done=1")
        assert not self.db.q("SELECT 1 FROM photos WHERE path LIKE '?%'")
        return n

    def rows(self) -> dict[str, int]:
        """name -> id"""
        return {os.path.relpath(r["path"], self.root).replace(os.sep, "/"): r["id"]
                for r in self.db.q("SELECT id, path FROM photos") if r["path"].startswith(str(self.root) + os.sep)}

    def favourite(self, name):
        self.db.set_favorite([self.rows()[name]])
        album = self.db.create_album(f"Album of {name}")
        self.db.add_to_album(album, [self.rows()[name]])

    def favourites(self) -> list[str]:
        ids = self.db.favorite_ids()
        assert ids == {r[0] for r in self.db.q("SELECT photo_id FROM album_photos")}
        return sorted(n for n, i in self.rows().items() if i in ids)


@pytest.fixture
def lib(db, tmp_path):
    return Library(db, tmp_path / "pics")


def test_swapped_names(lib):
    lib.write("a.jpg", "photo A")
    lib.write("b.jpg", "photo B")  # the same size: only the date tells that something happened
    lib.write("c.jpg", "a longer photo C")
    lib.scan()
    lib.favourite("a.jpg")
    before = lib.rows()
    lib.rename(("a.jpg", "b.jpg"), ("b.jpg", "a.jpg"))
    assert lib.scan() == 0
    assert lib.favourites() == ["b.jpg"]
    assert lib.rows() == {"a.jpg": before["b.jpg"], "b.jpg": before["a.jpg"], "c.jpg": before["c.jpg"]}
    # three passed round, and nothing is left to do afterwards
    lib.rename(("a.jpg", "b.jpg"), ("b.jpg", "c.jpg"), ("c.jpg", "a.jpg"))
    lib.scan()
    assert lib.favourites() == ["c.jpg"]
    lib.db.x("UPDATE photos SET faces_done=1")
    assert lib.scan() == 0 and not lib.deleted


def test_renumbered(lib):
    for n in range(1, 6):
        lib.write(f"{n}.jpg", f"photo {n}" * n)
    lib.scan()
    lib.favourite("1.jpg")
    lib.favourite("5.jpg")
    before = lib.rows()
    lib.rename(*((f"{n}.jpg", f"{n + 1}.jpg") for n in range(1, 6)))
    assert lib.scan() == 0
    assert lib.rows() == {f"{n + 1}.jpg": before[f"{n}.jpg"] for n in range(1, 6)}
    assert lib.favourites() == ["2.jpg", "6.jpg"] and not lib.deleted


def test_deleted_and_another_renamed_to_its_name(lib):
    for n in "abc":
        lib.write(f"{n}.jpg", f"photo {n}" * ord(n))
    lib.scan()
    lib.favourite("a.jpg")
    lib.favourite("c.jpg")
    before = lib.rows()
    (lib.root / "c.jpg").unlink()
    lib.rename(("a.jpg", "c.jpg"))
    lib.scan()
    assert lib.rows() == {"b.jpg": before["b.jpg"], "c.jpg": before["a.jpg"]}
    assert lib.favourites() == ["c.jpg"]
    assert lib.deleted == [before["c.jpg"]]  # its cached thumbnail is dropped


def test_an_edit_keeps_its_row_also_with_a_backup_of_the_old_file(lib):
    lib.write("a.jpg", "photo A")
    lib.write("b.jpg", "a longer photo B")
    lib.scan()
    lib.favourite("a.jpg")
    before = lib.rows()
    lib.rename(("a.jpg", "a_original.jpg"))
    lib.write("a.jpg", "photo A, edited")
    assert lib.scan() == 2
    assert {n: i for n, i in lib.rows().items() if n in before} == before
    assert lib.favourites() == ["a.jpg"]
    # and with the old file saved over a photo that is known
    lib.rename(("a.jpg", "b.jpg"))
    lib.write("a.jpg", "photo A, edited once more")
    lib.scan()
    assert {n: i for n, i in lib.rows().items() if n in before} == before
    assert lib.favourites() == ["a.jpg"] and not lib.deleted


def test_a_copy_pasted_over_another_photo_moves_nothing(lib):
    lib.write("a.jpg", "photo A")
    lib.write("b.jpg", "a longer photo B")
    lib.scan()
    lib.favourite("a.jpg")
    before = lib.rows()
    lib.write("b.jpg", "photo A")
    assert lib.scan() == 1
    assert lib.rows() == before and lib.favourites() == ["a.jpg"]


def test_equal_photos_each_get_one_row(lib):
    for n in ("one.jpg", "two.jpg"):
        lib.write(n, "the same photo")
    lib.write("other.jpg", "quite another photo")
    lib.write("last.jpg", "and the last of these photos")
    lib.scan()
    lib.favourite("one.jpg")
    lib.favourite("two.jpg")
    before = lib.rows()
    # one goes to a folder and keeps its name, two takes the name of other, other the one of last, last a new one
    lib.rename(("one.jpg", "sub/one.jpg"), ("two.jpg", "other.jpg"), ("other.jpg", "last.jpg"), ("last.jpg", "new.jpg"))
    lib.scan()
    assert lib.rows() == {"sub/one.jpg": before["one.jpg"], "other.jpg": before["two.jpg"],
                          "last.jpg": before["other.jpg"], "new.jpg": before["last.jpg"]}
    assert not lib.deleted


def test_a_missing_photo_goes_to_its_new_name_before_a_changed_one(lib):
    """Renamed, and a copy pasted over another photo: as for any renamed photo."""
    lib.write("a.jpg", "photo A")
    lib.write("b.jpg", "a longer photo B")
    lib.scan()
    lib.favourite("a.jpg")
    before = lib.rows()
    lib.write("b.jpg", "photo A")
    lib.rename(("a.jpg", "new.jpg"))
    lib.scan()
    assert lib.rows() == {"new.jpg": before["a.jpg"], "b.jpg": before["b.jpg"]}


@pytest.mark.parametrize("locked", ["2.jpg", "3.jpg", "4.jpg"])
def test_a_file_that_cannot_be_read_costs_no_row(lib, monkeypatch, locked):
    """1 > 2 > 3 > 4, and one of the files is locked just then: the next scan sorts it out."""
    for n in range(1, 4):
        lib.write(f"{n}.jpg", f"photo {n}")
    lib.write("x.jpg", "photo x, another size")
    lib.scan()
    for n in range(1, 4):
        lib.favourite(f"{n}.jpg")
    before = lib.rows()
    lib.rename(*((f"{n}.jpg", f"{n + 1}.jpg") for n in range(1, 4)))
    real = imaging.fingerprint
    monkeypatch.setattr(imaging, "fingerprint", lambda p, size: "" if os.path.basename(p) == locked else real(p, size))
    lib.scan()
    assert set(before.values()) <= set(lib.rows().values()) and not lib.deleted
    monkeypatch.setattr(imaging, "fingerprint", real)
    lib.scan()
    assert lib.rows() == {"x.jpg": before["x.jpg"], **{f"{n + 1}.jpg": before[f"{n}.jpg"] for n in range(1, 4)}}
    assert lib.favourites() == ["2.jpg", "3.jpg", "4.jpg"] and not lib.deleted


def test_two_library_folders_keep_to_themselves(lib, db, tmp_path):
    other = Library(db, tmp_path / "other")
    for where, what in ((lib, "here"), (other, "over there")):
        where.write("1.jpg", f"photo 1 {what}")
        where.write("2.jpg", f"photo 2 {what}")
    lib.scan()
    here, there = lib.rows(), other.rows()
    for where in (lib, other):
        where.rename(("1.jpg", "2.jpg"), ("2.jpg", "1.jpg"))
    lib.scan()
    assert lib.rows() == {"1.jpg": here["2.jpg"], "2.jpg": here["1.jpg"]}
    assert other.rows() == {"1.jpg": there["2.jpg"], "2.jpg": there["1.jpg"]}
    # A swap across two folders: as before, a move to another library folder isn't followed.
    lib.write("1.jpg", "photo 1 over there")
    other.write("2.jpg", "photo 2 here")
    lib.scan()
    assert set(lib.rows().values()) == set(here.values()) and set(other.rows().values()) == set(there.values())


def test_the_library_changed_while_files_were_read(lib, monkeypatch):
    """The user removes a photo from the library in between: nothing is half done, and the next scan finishes."""
    lib.write("a.jpg", "photo A")
    lib.write("b.jpg", "photo B")
    lib.scan()
    before = lib.rows()
    lib.rename(("a.jpg", "b.jpg"), ("b.jpg", "a.jpg"))
    real, ui = imaging.fingerprint, Database(lib.db.path)

    def fingerprint(path, size):
        ui.x("DELETE FROM photos WHERE id=?", (before["a.jpg"],))
        return real(path, size)

    monkeypatch.setattr(imaging, "fingerprint", fingerprint)
    lib.scan()
    assert lib.rows() == {"b.jpg": before["b.jpg"]}
    monkeypatch.setattr(imaging, "fingerprint", real)
    ui.close()
    lib.scan()
    rows = lib.rows()
    assert set(rows) == {"a.jpg", "b.jpg"} and before["b.jpg"] in rows.values()


def test_bitmaps_are_read_again_when_their_date_did_not_come_along(lib):
    """Start, end and size of a .bmp don't prove what is in the middle."""
    for n, name in enumerate(("a.bmp", "b.bmp", "c.bmp", "d.bmp")):
        lib.write(name, f"bitmap {n}")
    lib.scan()
    lib.rename(("a.bmp", "b.bmp"), ("b.bmp", "a.bmp"), ("c.bmp", "d.bmp"), ("d.bmp", "c.bmp"))
    os.utime(lib.root / "a.bmp", (1_700_000_000, 1_700_000_000))
    before = lib.rows()
    scanner.sync_files(lib.db, _quiet, _never)
    assert lib.rows() == {"a.bmp": before["b.bmp"], "b.bmp": before["a.bmp"],
                          "c.bmp": before["d.bmp"], "d.bmp": before["c.bmp"]}
    assert [r[0] for r in lib.db.q("SELECT id FROM photos WHERE faces_done=0")] == [before["b.bmp"]]


@pytest.mark.parametrize("seed", range(12))
def test_any_renaming_keeps_every_row_with_its_photo(lib, seed):
    rnd = random.Random(seed)
    names = [f"{i:02}.jpg" for i in range(14)]
    for i, name in enumerate(names):
        lib.write(name, f"photo {i:02}" + "." * rnd.choice((0, 0, 5)))
    lib.scan()
    row_of = {(lib.root / n).read_bytes(): i for n, i in lib.rows().items()}
    for _ in range(3):
        have = sorted(lib.rows())
        for name in rnd.sample(have, rnd.randint(0, 2)):
            (lib.root / name).unlink()
        have = [n for n in have if (lib.root / n).exists()]
        some = rnd.sample(have, rnd.randint(1, len(have)))
        free = [n for n in names + [f"new{i}.jpg" for i in range(6)] if n in some or not (lib.root / n).exists()]
        lib.rename(*zip(some, rnd.sample(free, len(some))))
        lib.scan()
        files = {p.name: p.read_bytes() for p in lib.root.iterdir()}
        assert lib.rows() == {n: row_of[data] for n, data in files.items()}


def test_many_renumbered_photos_are_quick_and_stoppable(lib):
    for n in range(1500):
        lib.write(f"{n:04}.jpg", f"photo {n:04}")
    lib.scan()
    before = lib.rows()
    lib.rename(*((f"{n:04}.jpg", f"{(n + 1) % 1500:04}.jpg") for n in range(1500)))  # one circle of all of them
    calls = []
    with pytest.raises(scanner.Cancelled):
        scanner.sync_files(lib.db, _quiet, lambda: calls.append(1) or len(calls) > 20)
    assert lib.rows() == before
    lib.scan()
    assert lib.rows() == {f"{(n + 1) % 1500:04}.jpg": before[f"{n:04}.jpg"] for n in range(1500)}


# ---- #7: a folder around the scanned one is added ------------------------------------------------------------------
def _scan_while(db, root, monkeypatch, act):
    for n in range(3):
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{n}.jpg").write_bytes(b"photo %d" % n)
    db.add_folder(str(root))
    real, ui, done = imaging.fingerprint, Database(db.path), []

    def fingerprint(path, size):
        if not done:
            done.append(act(ui))
        return real(path, size)

    monkeypatch.setattr(imaging, "fingerprint", fingerprint)
    try:
        return scanner.sync_files(db, _quiet, _never)
    finally:
        ui.close()


def test_adding_the_parent_folder_during_a_scan(db, tmp_path, monkeypatch):
    parent = tmp_path / "pics"
    assert _scan_while(db, parent / "2024", monkeypatch, lambda ui: ui.add_folder(str(parent))) == 3
    assert [(r["path"], r["n"]) for r in db.folders()] == [(str(parent), 3)]
    assert scanner.sync_files(db, _quiet, _never) == 0


def test_removing_the_folder_during_a_scan(db, tmp_path, monkeypatch):
    def remove(ui):
        ui.remove_folder(ui.folders()[0]["id"])

    assert _scan_while(db, tmp_path / "pics", monkeypatch, remove) == 0
    assert not db.q("SELECT 1 FROM photos")


# ---- #9: errors that pass ------------------------------------------------------------------------------------------
def _photo(db, tmp_path):
    root = tmp_path / "pics"
    root.mkdir()
    Image.new("RGB", (64, 48), (10, 90, 160)).save(root / "a.jpg")
    db.add_folder(str(root))
    scanner.sync_files(db, _quiet, _never)
    return root / "a.jpg"


def _state(db):
    return tuple(db.one("SELECT faces_done, error FROM photos"))


@pytest.mark.parametrize("where, error", [
    ("save_thumbnail", OSError(errno.ENOSPC, "No space left on device")), ("load", OSError(errno.EIO, "read failed")),
    ("load", MemoryError())])
def test_a_passing_error_is_tried_again(db, tmp_path, monkeypatch, where, error):
    _photo(db, tmp_path)

    def fails(*_a, **_k):
        raise error

    with monkeypatch.context() as m:
        m.setattr(imaging, where, fails)
        assert analyze(db) == 0
    assert _state(db) == (0, None)
    assert analyze(db) == 1 and _state(db) == (1, None)


def test_out_of_memory_while_looking_for_faces_is_tried_again(db, tmp_path):
    class Fails:
        def __init__(self, error):
            self.error = error

        def detect(self, _bgr):
            raise self.error

    _photo(db, tmp_path)
    no_memory = cv2.error("Insufficient memory")
    no_memory.code = -4
    for error in (MemoryError(), no_memory):
        scanner.process_pending(db, _quiet, lambda: None, _never, lambda: Fails(error))
        assert _state(db) == (0, None)
    scanner.process_pending(db, _quiet, lambda: None, _never, lambda: Fails(ValueError("no")))
    assert _state(db) == (1, "Face detection failed: no")


def test_a_damaged_photo_is_still_given_up(db, tmp_path):
    path = _photo(db, tmp_path)
    path.write_bytes(path.read_bytes()[:200])
    scanner.sync_files(db, _quiet, _never)
    assert analyze(db) == 1
    done, error = _state(db)
    assert done == 1 and error
    assert analyze(db) == 0


def test_photos_given_up_by_earlier_releases_are_tried_once_more(db, tmp_path):
    _photo(db, tmp_path)
    for error, again in (("ValueError: bad", 0), ("OSError: image file is truncated", 0), ("MemoryError: ", 1)):
        db.x("DELETE FROM settings")
        db.x("UPDATE photos SET faces_done=1, error=?", (error,))
        assert analyze(db) == again
        assert _state(db) == (1, None if again else error)
    stuck = "OSError: [Errno 28] No space left on device"
    db.x("DELETE FROM settings")
    db.x("UPDATE photos SET faces_done=1, error=?", (stuck,))
    assert analyze(db) == 1 and _state(db) == (1, None)
    db.x("UPDATE photos SET error=?", (stuck,))  # only once
    assert analyze(db) == 0 and _state(db) == (1, stuck)


# ---- #10, #13, #14: pictures ---------------------------------------------------------------------------------------
def _two_colours(size=(400, 300)) -> Image.Image:
    im = Image.new("RGB", size, (250, 0, 0))
    im.paste((0, 0, 250), (size[0] // 2, 0, size[0], size[1]))
    return im


def _tiff_exif(*entries: tuple[int, int, int, bytes]) -> bytes:
    """EXIF with these (tag, type, count, 4 bytes of value), whatever they say."""
    body = b"".join(struct.pack("<HHI", tag, kind, count) + value for tag, kind, count, value in entries)
    return b"Exif\0\0II*\0" + struct.pack("<IH", 8, len(entries)) + body + bytes(4)


ORIENTATION_6 = (274, 3, 1, struct.pack("<HH", 6, 0))


@pytest.mark.parametrize("odd", [(296, 8, 1, struct.pack("<hh", -1, 0)), (282, 2, 3, b"72\0\0")],
                         ids=["negative unit", "resolution as text"])
def test_a_rotated_photo_with_an_odd_tag(tmp_path, odd):
    path = str(tmp_path / "odd.jpg")
    _two_colours().save(path, exif=_tiff_exif(*sorted((ORIENTATION_6, odd))))
    li = imaging.load(path, 1600)
    assert li.image.size == li.full_size == (300, 400)
    assert li.image.getpixel((150, 20))[0] > 200 < li.image.getpixel((150, 380))[2]  # its left side is at the top


@pytest.mark.parametrize("ext", ["png", "webp"])
def test_damaged_exif_is_no_reason_to_reject_a_photo(tmp_path, ext):
    path = str(tmp_path / f"bad.{ext}")
    _two_colours().save(path, exif=b"Exif\0\0garbagegarbage")
    li = imaging.load(path, 1600)
    assert (li.image.size, li.full_size, li.taken_at, li.position) == ((400, 300), (400, 300), None, None)
    assert imaging.read_taken_at(path) is None


@pytest.mark.parametrize("ext", ["jpg", "png", "webp", "tif"])
@pytest.mark.parametrize("max_side", [1600, 100])
def test_every_orientation_has_its_picture_and_size(tmp_path, ext, max_side):
    source = _two_colours((160, 120))
    source.paste((0, 250, 0), (0, 60, 160, 120))
    for orientation in range(1, 9):
        exif = Image.Exif()
        exif[274] = orientation
        path = str(tmp_path / f"{orientation}.{ext}")
        source.save(path, exif=exif)
        plain = source.copy()
        plain.getexif()[274] = orientation
        want = ImageOps.exif_transpose(plain)
        li = imaging.load(path, max_side)
        assert li.full_size == want.size
        assert (li.image.width > li.image.height) == (want.width > want.height)
        got = np.asarray(li.image.resize(want.size)).astype(int)
        assert np.abs(got - np.asarray(want).astype(int)).mean() < 12


def test_a_heic_shows_its_primary_picture(tmp_path):
    heif = pytest.importorskip("pillow_heif")
    both = heif.from_pillow(Image.new("RGB", (400, 300), "red"))
    both.add_from_pillow(Image.new("RGB", (640, 200), "blue"))
    path = str(tmp_path / "two.heic")
    both.save(path, primary_index=1)
    li = imaging.load(path, 1600)
    assert li.image.size == li.full_size == (640, 200)
    assert li.image.getpixel((5, 5))[2] > 200


# ---- #15: videos whose pixels aren't square ------------------------------------------------------------------------
def _wide_pixels(path, num, den, turned=False) -> str:
    """A video of 320 x 240 pixels that says how wide each one is."""
    w = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    assert w.isOpened()
    frame = np.asarray(_two_colours((320, 240)))[:, :, ::-1].copy()
    for _ in range(30):
        w.write(frame)
    w.release()
    data = bytearray(path.read_bytes())
    if turned:
        at = data.index(b"tkhd") + 4 + 40
        data[at:at + 36] = struct.pack(">9i", 0, 1 << 16, 0, -(1 << 16), 0, 0, 240 << 16, 0, 1 << 30)
    shape = struct.pack(">I4sII", 16, b"pasp", num, den)
    at = data.find(b"pasp")
    if at > 0:
        data[at - 4:at + 12] = shape
    else:  # a new atom at the end of the sample's description: every atom around it gets longer
        for kind in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"mp4v"):
            at = data.index(kind, at + 1) - 4
            size = struct.unpack_from(">I", data, at)[0]
            struct.pack_into(">I", data, at, size + 16)
            at += 4
        data[at - 4 + size:at - 4 + size] = shape
    path.write_bytes(data)
    return str(path)


@pytest.mark.parametrize("num, den, turned, size", [
    (2, 1, False, (640, 240)), (8, 9, False, (284, 240)), (1, 1, False, (320, 240)), (1000, 1, False, (320, 240)),
    (2, 1, True, (240, 640))])
def test_a_video_is_shown_in_its_own_shape(tmp_path, num, den, turned, size):
    path = _wide_pixels(tmp_path / "wide.mp4", num, den, turned)
    about, shown = video.look(path)
    assert (about.width, about.height) == size == shown.size
    assert video.frame_at(path, 1000).size == size
    _, bgr = next(iter(video.sample(path)))
    assert bgr.shape[1::-1] == size
    small = video.frame_at(path, 1000, max_side=160).size  # the limit is about the size it is shown at
    assert max(small) == 160 and abs(small[0] / small[1] - size[0] / size[1]) < 0.02


def test_the_largest_side_is_kept_for_wide_pixels(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DETECT_MAX_SIDE", 400)
    assert video.look(_wide_pixels(tmp_path / "wide.mp4", 2, 1))[1].size == (400, 150)


# ---- what the user did isn't lost ----------------------------------------------------------------------------------
def _scene(seed, shift=0):
    grid = np.random.default_rng(seed).integers(20, 220, (6, 8, 3)) + shift
    return Image.fromarray(grid.astype(np.uint8)).resize((640, 480), Image.Resampling.BICUBIC)


@pytest.mark.parametrize("copy, kept", [(_scene(1, 6), "a.jpg"), (_scene(2), None)])
def test_an_edited_copy_that_replaces_its_original_keeps_the_favourite(lib, copy, kept):
    """a-edited.jpg renamed to a.jpg is an edit; another photo renamed to a.jpg isn't."""
    _scene(1).save(lib.root / "a.jpg")
    copy.save(lib.root / "a-edited.jpg")
    lib.scan()
    lib.db.x("UPDATE photos SET faces_done=0")  # (scan() here marks them as done)
    analyze(lib.db)
    lib.favourite("a.jpg")
    before = lib.rows()
    os.replace(lib.root / "a-edited.jpg", lib.root / "a.jpg")
    os.utime(lib.root / "a.jpg", (1_700_000_000,) * 2)
    lib.scan()
    assert lib.rows() == {"a.jpg": before["a.jpg" if kept else "a-edited.jpg"]}
    assert lib.favourites() == ([kept] if kept else [])
    assert lib.deleted == [before["a-edited.jpg" if kept else "a.jpg"]]


def test_a_drawn_face_on_a_sideways_tiff_of_an_older_library_stays(db, tmp_path):
    root = tmp_path / "pics"
    root.mkdir()
    exif = Image.Exif()
    exif[274] = 6
    path = root / "r.tif"
    _scene(3).save(path, exif=exif)
    db.add_folder(str(root))
    scanner.sync_files(db, _quiet, _never)
    analyze(db)
    assert tuple(db.one("SELECT width, height FROM photos")) == (480, 640)
    db.x("UPDATE photos SET width=640, height=480")  # as 2.2.0 stored it
    db.x("INSERT INTO faces(photo_id, x, y, w, h, manual) SELECT id, 0.1, 0.1, 0.3, 0.3, 1 FROM photos")
    os.utime(path, (1_700_000_000,) * 2)
    scanner.sync_files(db, _quiet, _never)
    assert analyze(db) == 1
    assert db.one("SELECT COUNT(*) FROM faces")[0] == 1


def test_photos_rejected_for_their_exif_are_tried_once_more(db, tmp_path):
    root = tmp_path / "pics"
    root.mkdir()
    errors = ["SyntaxError: not a TIFF file", "TypeError: bad", "error: ushort format",
              "OSError: image file is truncated"]
    for i in range(len(errors)):
        _scene(i).save(root / f"{i}.jpg")
    db.add_folder(str(root))
    scanner.sync_files(db, _quiet, _never)
    for i, e in enumerate(errors):
        db.x("UPDATE photos SET faces_done=1, error=? WHERE path=?", (e, str(root / f"{i}.jpg")))
    assert analyze(db) == 3
    assert [r[0] for r in db.q("SELECT error FROM photos WHERE error IS NOT NULL")] == errors[3:]


# ---- names the library can't hold ------------------------------------------------------------------------------------
HALF = "\ud83d" if os.name == "nt" else "\udcff"  # half an emoji, as a program leaves it that cuts a long title


def test_a_file_with_a_broken_name_does_not_stop_the_scan(db, tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    for folder in (good, bad / f"trip {HALF}"):
        folder.mkdir(parents=True)
    for i in range(3):
        _scene(i).save(good / f"{i}.jpg")
        _scene(3 + i).save(bad / f"{i}.jpg")
    _scene(6).save(bad / f"funny cat {HALF}.jpg")
    db.add_folder(str(bad))
    db.add_folder(str(good))

    def scan():
        return scanner.full_scan(db, NoFaces, _quiet, lambda: None, _never)

    msg = scan()
    assert db.one("SELECT COUNT(*), SUM(faces_done) FROM photos")[:] == (6, 6)
    assert msg.startswith("Analyzed 6 photos.") and msg.endswith(
        " · 1 file left out because of a broken character in the name: funny cat ?.jpg. Rename it and scan again")
    _scene(7).save(bad / f"trip {HALF}" / "a.jpg")
    assert "2 files left out" in (msg := scan()) and "and 1 more. Rename them and scan again" in msg
    msg.encode("utf-8")
    os.replace(bad / f"funny cat {HALF}.jpg", bad / "funny cat.jpg")
    os.replace(bad / f"trip {HALF}" / "a.jpg", bad / "a.jpg")
    assert "left out" not in scan() and db.one("SELECT COUNT(*) FROM photos")[0] == 8


def test_a_photo_that_got_a_broken_name_is_kept_until_it_has_a_good_one(db, tmp_path):
    lib = Library(db, tmp_path / "pics")
    lib.write("a.jpg", "a photo")
    lib.write("b.jpg", "another photo")
    lib.scan()
    before = lib.rows()
    lib.favourite("a.jpg")
    (lib.root / "a.jpg").rename(lib.root / f"a {HALF}.jpg")
    names = []
    assert scanner.sync_files(db, _quiet, _never, bad_names=names) == 0
    assert names == [f"a {HALF}.jpg"] and lib.rows() == before
    (lib.root / f"a {HALF}.jpg").rename(lib.root / "c.jpg")
    lib.scan()
    assert lib.rows() == {"c.jpg": before["a.jpg"], "b.jpg": before["b.jpg"]} and lib.favourites() == ["c.jpg"]
