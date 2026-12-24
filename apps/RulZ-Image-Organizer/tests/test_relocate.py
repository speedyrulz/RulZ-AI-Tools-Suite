"""A library folder that is somewhere else now: relocate.check and relocate.relocate."""
import os
import shutil
import sqlite3
import unicodedata

import numpy as np
import pytest
from PIL import Image

from rulz import imaging, recycle, relocate, scanner, video, xmp
from rulz.db import Database
from test_scanner import _tagged_face

OLD_DATE, NEW_DATE = 1_600_000_000, 1_700_000_000


def _never():
    return False


def _quiet(*_a):
    pass


class NoFaces:
    """Notes every photo that is analyzed."""
    body = None

    def __init__(self):
        self.seen = 0

    def detect(self, _bgr):
        self.seen += 1
        return []


def write(path, data: bytes, date=OLD_DATE):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (date, date))


def link(at, folder):
    """A second path to a folder. On Windows a junction, which needs no special rights."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(folder), str(at))
    else:
        at.symlink_to(folder, target_is_directory=True)


class Library:
    def __init__(self, db, root, names=("a.jpg", "b.jpg", "sub/c.jpg", "sub/deep/d.jpg")):
        self.db, self.root = db, root
        self.deleted = []
        for n in names:
            write(root / n, f"photo {n}".encode())
        root.mkdir(parents=True, exist_ok=True)
        assert db.add_folder(str(root)) is None
        self.fid = db.one("SELECT id FROM folders WHERE path=?", (str(root),))[0]
        self.scan()

    def scan(self):
        n = scanner.sync_files(self.db, _quiet, _never, lambda photos, faces: self.deleted.extend(photos))
        self.db.x("UPDATE photos SET faces_done=1")
        return n

    def paths(self) -> dict[int, str]:
        return {r["id"]: r["path"] for r in self.db.q("SELECT id, path FROM photos WHERE folder_id=?", (self.fid,))}

    def id(self, name) -> int:
        return self.db.one("SELECT id FROM photos WHERE path LIKE ?", (f"%{name}",))[0]

    def check(self, new, **kw):
        return relocate.check(self.db, self.fid, str(new), **kw)

    def go(self, new):
        c = self.check(new)
        assert c.problem is None
        return relocate.relocate(self.db, c)


@pytest.fixture
def lib(db, tmp_path):
    return Library(db, tmp_path / "old")


def dump(db):
    """Everything in the library."""
    return {t: [tuple(r) for r in db.q(f"SELECT * FROM {t}")] for (t,) in
            db.q("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}


# ---- the move --------------------------------------------------------------------------------------------------------
def test_everything_the_user_did_comes_along(lib, db, tmp_path):
    a, d = lib.id("a.jpg"), lib.id("d.jpg")
    db.set_favorite([a])
    db.add_to_album(db.create_album("Trip"), [a, d])
    face = _tagged_face(db, d, db.create_person("Mom"))
    db.ai_save_tags([(a, db.one("SELECT fp FROM photos WHERE id=?", (a,))[0], ["beach"], "model")])
    lib.scan()  # (picks Mom's profile photo)
    before = dump(db)
    new = tmp_path / "new"
    lib.root.rename(new)
    c = lib.check(new)
    assert (c.folder_id, c.old, c.new, c.total, c.found, c.missing, c.problem) == \
        (lib.fid, str(lib.root), str(new), 4, 4, [], None)
    assert dump(db) == before  # it only looked
    assert relocate.relocate(db, c) == 4
    after = dump(db)
    changed = {t for t in before if before[t] != after[t]}
    assert changed == {"folders", "photos"}
    assert lib.paths() == {r[0]: str(new) + r[2][len(str(lib.root)):] for r in before["photos"]}
    assert db.one("SELECT path FROM folders")[0] == str(new)
    lib.db.x("UPDATE photos SET faces_done=1")
    now = dump(db)
    assert lib.scan() == 0 and dump(db) == now and not lib.deleted  # nothing new, nothing gone
    assert db.favorite_ids() == {a} and db.albums()[0].photo_count == 2 and db.ai_tag_matches("beach") == {a}
    assert db.one("SELECT assigned_by FROM faces WHERE id=?", (face,))[0] == "user"


def test_a_copy_with_new_dates_is_not_analyzed_again(db, tmp_path):
    """A copy can have today's dates. The next scan reads the start and end of each file, and sees that it is the same
    photo; only a BMP or TIFF is read again, because an edit doesn't always show there."""
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    for i in range(4):
        Image.new("RGB", (64, 48), (i * 50, 90, 160)).save(old / f"{i}.jpg")
    Image.new("RGB", (64, 48), (1, 2, 3)).save(old / "x.bmp")
    db.add_folder(str(old))
    engine = NoFaces()
    scanner.full_scan(db, engine, _quiet, lambda: None, _never)
    scanner.process_pending(db, _quiet, lambda: None, _never, lambda: engine)
    face = _tagged_face(db, db.one("SELECT id FROM photos WHERE path LIKE '%0.jpg'")[0], db.create_person("Mom"))
    shutil.copytree(old, new)
    for p in new.iterdir():
        os.utime(p, (NEW_DATE, NEW_DATE))
    c = relocate.check(db, db.folders()[0]["id"], str(new))
    assert relocate.relocate(db, c) == 5
    ids = {r[0] for r in db.q("SELECT id FROM photos")}
    assert scanner.sync_files(db, _quiet, _never) == 1
    assert [os.path.basename(r[0]) for r in db.q("SELECT path FROM photos WHERE faces_done=0")] == ["x.bmp"]
    assert {r[0] for r in db.q("SELECT id FROM photos")} == ids
    assert {r[0] for r in db.q("SELECT mtime FROM photos")} == {NEW_DATE}
    assert db.one("SELECT 1 FROM faces WHERE id=?", (face,))
    assert scanner.sync_files(db, _quiet, _never) == 0


def test_photos_that_are_not_there_wait_for_the_user(lib, db, tmp_path):
    ids = lib.paths()
    new = tmp_path / "new"
    lib.root.rename(new)
    (new / "sub" / "c.jpg").unlink()
    c = lib.check(new)
    assert (c.found, c.missing, c.problem) == (3, [os.path.join("sub", "c.jpg")], None)
    assert relocate.relocate(db, c) == 3
    held, = scanner.held_folders(db)
    assert (held.path, held.missing, held.total, held.asked) == (str(new), 1, 4, False)
    for _ in range(2):
        lib.scan()  # one of four photos: without the hold it would be gone now
        assert not lib.deleted and scanner.held_folders(db)[0].missing == 1
    assert lib.paths().keys() == ids.keys()
    write(new / "sub" / "c.jpg", b"photo sub/c.jpg", NEW_DATE)
    lib.scan()
    assert scanner.held_folders(db) == [] and not lib.deleted


def test_a_photo_that_is_under_another_name_there_is_found_by_the_scan(lib, db, tmp_path):
    c_id = lib.id("c.jpg")
    new = tmp_path / "new"
    lib.root.rename(new)
    (new / "sub" / "c.jpg").rename(new / "renamed.jpg")
    lib.go(new)
    lib.scan()
    assert lib.paths()[c_id] == str(new / "renamed.jpg") and scanner.held_folders(db) == [] and not lib.deleted


def _noise(path, seed, brighter=0, date=OLD_DATE):
    img = Image.fromarray(np.random.default_rng(seed).integers(20, 220, (6, 8, 3), dtype=np.uint8))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((320, 240), Image.Resampling.BICUBIC).point(lambda v: min(255, v + brighter)).save(path)
    os.utime(path, (date, date))


@pytest.mark.parametrize("edited", [True, False])
def test_a_file_of_another_size_is_the_photo_only_when_it_is_an_edit(db, tmp_path, edited):
    old, new = tmp_path / "old", tmp_path / "new"
    for i in range(4):
        _noise(old / f"{i}.jpg", i)
    lib = Library(db, old, [])
    scanner.full_scan(db, NoFaces(), _quiet, lambda: None, _never)
    scanner.process_pending(db, _quiet, lambda: None, _never, NoFaces)
    a = lib.id("0.jpg")
    _tagged_face(db, a, db.create_person("Mom"))
    old.rename(new)
    _noise(new / "0.jpg", 0 if edited else 50, brighter=12, date=NEW_DATE)
    c = lib.check(new)
    assert c.found == 3 and c.missing == ["0.jpg"]
    relocate.relocate(db, c)
    assert scanner.held_folders(db)[0].ids == {a}
    assert not os.path.exists(lib.paths()[a])  # until the scan looked at the picture it is on nothing
    assert lib.scan() == 1 and not lib.deleted
    assert db.one("SELECT COUNT(*) FROM faces WHERE photo_id=?", (a,))[0] == 1
    if edited:
        assert lib.paths()[a] == str(new / "0.jpg") and scanner.held_folders(db) == [] and len(lib.paths()) == 4
    else:
        assert not os.path.exists(lib.paths()[a]) and scanner.held_folders(db)[0].ids == {a}
        assert len(lib.paths()) == 5


def _shows(lib):
    return {i: open(p, "rb").read() if os.path.isfile(p) else None for i, p in lib.paths().items()}


def test_half_of_the_names_are_other_photos(db, tmp_path):
    lib = Library(db, tmp_path / "old", [f"{i:02d}.jpg" for i in range(20)])
    was, new = _shows(lib), tmp_path / "new"
    db.set_favorite([lib.id("15.jpg")])
    lib.root.rename(new)
    for i in range(10, 20):
        write(new / f"{i:02d}.jpg", b"an unrelated picture of a car %d" % i)
    assert lib.go(new) == 10
    for n in (20, 30, 30):
        assert len(lib.paths()) == n and scanner.held_folders(db)[0].missing == 10
        assert all(_shows(lib)[i] in (None, was[i]) for i in was)
        lib.scan()
    assert not lib.deleted and db.favorite_ids() <= was.keys() and db.favorite_ids()


@pytest.mark.parametrize("others, ok", [(5, True), (6, False), (50, False)])
def test_the_content_has_to_be_the_same_nearly_everywhere(db, tmp_path, others, ok):
    """The same names and sizes, but some of the files are other photos."""
    lib = Library(db, tmp_path / "old", [f"{i:03d}.jpg" for i in range(100)])
    was, new = _shows(lib), tmp_path / "new"
    lib.root.rename(new)
    for i in range(others):
        write(new / f"{i * 2:03d}.jpg", b"PHOTO %03d.jpg" % (i * 2))
    if not ok:
        refused(lib, new, "other photos")
        return
    c = lib.check(new)
    assert (c.problem, c.found, c.missing) == (None, 95, [f"{i * 2:03d}.jpg" for i in range(5)])
    assert relocate.relocate(db, c) == 95
    for _ in range(2):
        assert scanner.held_folders(db)[0].missing == 5
        assert all(_shows(lib)[i] in (None, was[i]) for i in was)
        lib.scan()
    assert not lib.deleted and len(lib.paths()) == 105


def test_one_difference_in_the_sample_has_all_of_them_compared(db, tmp_path):
    lib = Library(db, tmp_path / "old", [f"{i:03d}.jpg" for i in range(400)])
    was, new = _shows(lib), tmp_path / "new"
    lib.root.rename(new)
    for i in (0, 1, 201, 399):  # only the even ones are in the sample
        write(new / f"{i:03d}.jpg", b"PHOTO %03d.jpg" % i)
    assert lib.go(new) == 396
    lib.scan()
    assert all(_shows(lib)[i] in (None, was[i]) for i in was) and scanner.held_folders(db)[0].missing == 4


def test_kept_photos_whose_names_were_taken_are_found_at_the_new_place(db, tmp_path):
    """Another camera card was copied over the emptied folder; then the user points at the drive that has the photos."""
    lib = Library(db, tmp_path / "old", [f"{i}.jpg" for i in range(12)])
    was, new = _shows(lib), tmp_path / "new"
    lib.root.rename(new)
    lib.root.mkdir()
    lib.scan()
    for i in range(12):
        write(lib.root / f"{i}.jpg", b"card two %d" % i)
    lib.scan()
    assert len(lib.paths()) == 24 and scanner.held_folders(db)[0].missing == 12
    cards = lib.paths().keys() - was.keys()
    assert lib.go(new) == 12
    shows = _shows(lib)
    assert {i: shows[i] for i in was} == was and {shows[i] for i in cards} == {None}
    assert scanner.held_folders(db)[0].ids == cards
    lib.scan()
    assert not lib.deleted and scanner.held_folders(db)[0].ids == cards


def test_what_was_held_before_is_settled_by_the_move(db, tmp_path):
    lib = Library(db, tmp_path / "old", [f"{i}.jpg" for i in range(60)])
    lib.root.rename(tmp_path / "new")
    lib.root.mkdir()
    lib.scan()
    assert scanner.held_folders(db)[0].missing == 60
    assert lib.go(tmp_path / "new") == 60
    assert scanner.held_folders(db) == []


def test_a_yes_for_the_old_place_is_not_a_yes_for_the_new_one(db, tmp_path):
    lib = Library(db, tmp_path / "old", [f"{i}.jpg" for i in range(60)])
    lib.root.rename(tmp_path / "new")
    lib.root.mkdir()
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    (tmp_path / "new" / "0.jpg").unlink()
    lib.go(tmp_path / "new")
    lib.scan()
    assert not lib.deleted and scanner.held_folders(db)[0].missing == 1


def test_photos_that_were_missing_before_say_nothing_about_the_place(db, tmp_path):
    lib = Library(db, tmp_path / "old", [f"{i:03d}.jpg" for i in range(100)])
    for i in range(60):
        (lib.root / f"{i:03d}.jpg").unlink()
    lib.scan()
    write(lib.root / "000.jpg", b"another photo with that name")
    lib.scan()  # one of the 60 has lost its name to that one
    scanner.mark_asked(db, lib.fid)
    assert scanner.held_folders(db)[0].missing == 60 and len(lib.paths()) == 101
    new, part = tmp_path / "new", tmp_path / "part"
    shutil.copytree(lib.root, part)
    for i in range(70, 100):
        (part / f"{i:03d}.jpg").unlink()
    c = refused(lib, part, "Only 11 of the 41 photos and videos", "not counting 60 that were missing before")
    assert (c.found, c.total) == (11, 101)
    (tmp_path / "empty").mkdir()
    refused(lib, tmp_path / "empty", "Only 0 of the 41 photos and videos", "not counting 60")
    lib.root.rename(new)
    c = lib.check(new)
    assert (c.problem, c.found, c.total, len(c.missing)) == (None, 41, 101, 60)
    assert relocate.relocate(db, c) == 41
    lib.scan()
    assert not lib.deleted and scanner.held_folders(db)[0].missing == 60


def test_a_place_with_none_of_the_missing_photos(db, tmp_path):
    lib = Library(db, tmp_path / "old", [f"{i}.jpg" for i in range(12)])
    for p in lib.root.iterdir():
        p.unlink()
    lib.scan()
    (tmp_path / "new").mkdir()
    refused(lib, tmp_path / "new", "None of your photos")
    for i in range(12):
        write(tmp_path / "new" / f"{i}.jpg", f"PHOTO {i}.jpg".encode())
    refused(lib, tmp_path / "new", "other photos")


@pytest.mark.parametrize("readable", [True, False])
def test_missing_photos_are_always_compared(db, tmp_path, monkeypatch, readable):
    """A file with the name and size of a photo that was missing already is another one. (Of the 401 found by name and
    size it isn't one of the 200 in the sample.)"""
    lib = Library(db, tmp_path / "old", [f"{i:03d}.jpg" for i in range(599)])
    was, new = _shows(lib), tmp_path / "new"
    pid = lib.id("303.jpg")
    db.set_favorite([pid])
    for i in range(201, 401):
        (lib.root / f"{i:03d}.jpg").unlink()
    lib.scan()
    assert scanner.held_folders(db)[0].missing == 200
    lib.root.rename(new)
    write(new / "303.jpg", b"PHOTO 303.jpg")
    write(new / "304.jpg", b"photo 304.jpg")  # and this one is back
    real = imaging.fingerprint
    with monkeypatch.context() as m:
        if not readable:
            m.setattr(imaging, "fingerprint", lambda p, s: "" if str(p).endswith("303.jpg") else real(p, s))
        assert lib.go(new) == 400
    for _ in range(2):
        assert all(_shows(lib)[i] in (None, was[i]) for i in was)
        assert pid in scanner.held_folders(db)[0].ids and len(scanner.held_folders(db)[0].ids) == 199
        lib.scan()
    assert not lib.deleted and db.favorite_ids() == {pid}


def test_undo_still_works_after_it(lib, db, tmp_path):
    db.upgrade_ids(backup=False)
    assert db.enable_undo()
    a = lib.id("a.jpg")
    face = _tagged_face(db, a, db.create_person("Mom"))
    with db.undoable("Favourite"):
        db.set_favorite([a])
    with db.undoable("Ignore face"):
        db.ignore_faces([face])
    lib.root.rename(tmp_path / "new")
    lib.go(tmp_path / "new")
    assert len(db.undo_steps()) == 2  # nothing of the move is in the history
    assert [db.undo_last().status, db.undo_last().status] == ["done", "done"]
    assert not db.favorite_ids() and db.one("SELECT ignored FROM faces WHERE id=?", (face,))[0] == 0
    assert lib.paths()[a] == str(tmp_path / "new" / "a.jpg")


# ---- spelling --------------------------------------------------------------------------------------------------------
@pytest.fixture
def windows_case(monkeypatch):
    """Names that only differ in upper and lower case are one name."""
    monkeypatch.setattr(relocate.os.path, "normcase", str.lower)


def test_the_spelling_on_the_disk_is_taken_over(lib, db, tmp_path, windows_case):
    new = tmp_path / "new"
    write(new / "A.JPG", b"photo a.jpg")
    write(new / "b.jpg", b"photo b.jpg")
    write(new / "Sub" / "c.jpg", b"photo sub/c.jpg")
    write(new / "Sub" / "Deep" / "d.jpg", b"photo sub/deep/d.jpg")
    ids = lib.paths().keys()
    assert lib.go(new) == 4
    assert set(lib.paths().values()) == {str(new / p) for p in ("A.JPG", "b.jpg", "Sub/c.jpg", "Sub/Deep/d.jpg")}
    now = dump(db)
    assert lib.scan() == 0 and lib.paths().keys() == ids and dump(db) == now


def test_two_rows_for_one_file_do_not_collide(lib, db, tmp_path, windows_case):
    """A library can have a row left under another spelling. One gets the file, the other waits for the user."""
    db.x("INSERT INTO photos(folder_id, path, size, fp) VALUES(?,?,?,'x')", (lib.fid, str(lib.root / "A.JPG"), 11))
    lib.root.rename(tmp_path / "new")
    c = lib.check(tmp_path / "new")
    assert c.found == 4 and c.missing == ["A.JPG"]
    relocate.relocate(db, c)
    assert set(map(os.path.basename, lib.paths().values())) == {"a.jpg", "A.JPG", "b.jpg", "c.jpg", "d.jpg"}


def test_accents_written_the_other_way(db, tmp_path):
    name = "Zoë/été 日本 😀.jpg"
    lib = Library(db, tmp_path / "old", [unicodedata.normalize("NFC", name)])
    new = tmp_path / "Fotos ü"
    write(new / unicodedata.normalize("NFD", name), b"photo " + unicodedata.normalize("NFC", name).encode())
    assert lib.go(new) == 1
    now = dump(db)
    assert lib.scan() == 0 and dump(db) == now


def test_the_path_below_a_folder():
    sep = os.sep
    root = f"{sep}data{sep}pics"
    assert relocate._rel(f"{root}{sep}a{sep}b.jpg", root) == f"a{sep}b.jpg"
    assert relocate._rel(f"{root}{sep}a.jpg", root + sep) == "a.jpg"
    assert relocate._rel(f"{sep}data{sep}pics2{sep}a.jpg", root) is None
    assert relocate._rel(root, root) is None
    assert relocate._rel(f"{sep}data{sep}a.jpg", sep) == f"data{sep}a.jpg"  # a whole drive


def test_a_place_typed_with_a_separator_at_its_end(db, tmp_path):
    lib = Library(db, tmp_path / "old", ["sub/x.jpg", "y.jpg"])
    lib.root.rename(tmp_path / "new")
    assert lib.go(str(tmp_path / "new") + os.sep) == 2
    assert db.one("SELECT path FROM folders")[0] == str(tmp_path / "new")


# ---- refused ---------------------------------------------------------------------------------------------------------
def refused(lib, new, *words):
    before = dump(lib.db)
    c = lib.check(new)
    assert c.problem and all(w in c.problem for w in words), c.problem
    with pytest.raises(relocate.RelocateError) as e:
        relocate.relocate(lib.db, c)
    assert str(e.value) == c.problem and dump(lib.db) == before
    return c


def test_no_folder(lib, tmp_path):
    refused(lib, tmp_path / "nowhere", "no folder")
    refused(lib, lib.root / "a.jpg", "no folder")
    refused(lib, "", "Choose")


def test_a_folder_that_left_the_library(lib, db, tmp_path):
    (tmp_path / "new").mkdir()
    db.remove_folder(lib.fid)
    refused(lib, tmp_path / "new", "isn't in your library")


def test_the_same_place(lib, tmp_path):
    refused(lib, lib.root, "already")
    refused(lib, str(lib.root) + os.sep, "already")
    link(tmp_path / "link", lib.root)
    refused(lib, tmp_path / "link", "already")


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("where, words", [
    ("other", "a folder of its own"), ("other/below", "is inside"), ("", "is in your library already")])
def test_another_library_folder(lib, db, tmp_path, where, words, linked):
    write(tmp_path / "around" / "other" / "below" / "x.jpg", b"x")
    db.add_folder(str(tmp_path / "around" / "other"))
    place = tmp_path / "around" / where
    if linked:
        link(tmp_path / "link", place)
        place = tmp_path / "link"
    refused(lib, place, words)


def test_a_library_folder_that_is_away_counts_too(lib, db, tmp_path):
    db.x("INSERT INTO folders(path) VALUES(?)", (str(tmp_path / "new" / "away"),))
    (tmp_path / "new").mkdir()
    refused(lib, tmp_path / "new", "is in your library already")


def test_photos_of_another_folder_are_there(lib, db, tmp_path):
    other = Library(db, tmp_path / "other", ["x.jpg"])
    db.x("UPDATE photos SET path=? WHERE folder_id=?", (str(tmp_path / "new" / "x.jpg"), other.fid))
    (tmp_path / "new").mkdir()
    refused(lib, tmp_path / "new", "already has photos")


def test_too_few(lib, tmp_path):
    new = tmp_path / "new"
    write(new / "a.jpg", b"photo a.jpg")
    write(new / "b.jpg", b"another size of photo")
    c = refused(lib, new, "Only 1 of the 4")
    assert c.found == 1 and c.total == 4
    write(new / "b.jpg", b"photo b.jpg")  # half of them: enough to ask the user
    assert lib.check(new).problem is None


def test_the_same_names_and_sizes_but_other_photos(lib, tmp_path):
    new = tmp_path / "new"
    shutil.copytree(lib.root, new)
    for p in ("a.jpg", "b.jpg", "sub/c.jpg"):
        write(new / p, bytes(len((new / p).read_bytes())))
    refused(lib, new, "other photos")


def test_photos_that_cannot_be_read(lib, tmp_path, monkeypatch):
    shutil.copytree(lib.root, tmp_path / "new")
    monkeypatch.setattr(imaging, "fingerprint", lambda *_a: "")
    refused(lib, tmp_path / "new", "can't be read")


def test_a_folder_that_cannot_be_listed(lib, tmp_path, monkeypatch):
    shutil.copytree(lib.root, tmp_path / "new")

    def scandir(path):
        raise PermissionError(13, "Access is denied", path)

    monkeypatch.setattr(scanner.os, "scandir", scandir)
    refused(lib, tmp_path / "new", "can't be read")


def test_the_sample_is_spread_and_limited(db, tmp_path, monkeypatch):
    lib = Library(db, tmp_path / "old", [f"{i:03d}.jpg" for i in range(300)])
    lib.root.rename(tmp_path / "new")
    read, real = [], imaging.fingerprint
    monkeypatch.setattr(imaging, "fingerprint", lambda p, s: read.append(p) or real(p, s))
    assert lib.check(tmp_path / "new").problem is None
    assert len(set(read)) == len(read) == relocate.SAMPLE
    assert os.path.basename(read[0]) == "000.jpg" and os.path.basename(read[-1]) >= "298.jpg"


def test_it_can_be_stopped(lib, db, tmp_path):
    lib.root.rename(tmp_path / "new")
    before = dump(db)
    with pytest.raises(scanner.Cancelled):
        lib.check(tmp_path / "new", should_stop=lambda: True)
    said = []
    lib.check(tmp_path / "new", progress=lambda *a: said.append(a))
    assert said and dump(db) == before


# ---- nested with the old place ---------------------------------------------------------------------------------------
def test_moved_down_into_a_new_subfolder(lib, db, tmp_path):
    lib.root.rename(tmp_path / "tmp")
    lib.root.mkdir()
    (tmp_path / "tmp").rename(lib.root / "all")
    assert lib.go(lib.root / "all") == 4
    now = dump(db)
    assert lib.scan() == 0 and dump(db) == now


def test_a_subfolder_the_library_shows_already(db, tmp_path):
    """A full copy inside the folder: half of the rows would lose their file to the other half."""
    lib = Library(db, tmp_path / "old", ["a.jpg", "b.jpg", "backup/a.jpg", "backup/b.jpg"])
    for n in "ab":
        write(lib.root / "backup" / f"{n}.jpg", f"photo {n}.jpg".encode())
    lib.scan()
    refused(lib, lib.root / "backup", "already has photos")


def test_moved_up_with_names_that_shift(db, tmp_path):
    """pics/x.jpg and pics/pics/x.jpg go one up: one photo's new path is the other one's old path."""
    top = tmp_path / "top"
    lib = Library(db, top / "pics", ["x.jpg", "pics/x.jpg", "y.jpg"])
    ids = {n: db.one("SELECT id FROM photos WHERE path=?", (str(lib.root / n),))[0] for n in ("x.jpg", "pics/x.jpg")}
    lib.root.rename(tmp_path / "tmp")
    top.rmdir()
    (tmp_path / "tmp").rename(top)
    assert lib.go(top) == 3
    assert lib.paths()[ids["x.jpg"]] == str(top / "x.jpg")
    assert lib.paths()[ids["pics/x.jpg"]] == str(top / "pics" / "x.jpg")
    now = dump(db)
    assert lib.scan() == 0 and dump(db) == now


# ---- looked at again -------------------------------------------------------------------------------------------------
def test_photos_that_went_since_the_user_said_yes(lib, db, tmp_path):
    lib.root.rename(tmp_path / "new")
    c = lib.check(tmp_path / "new")
    (tmp_path / "new" / "a.jpg").unlink()
    before = dump(db)
    with pytest.raises(relocate.RelocateError, match="look for the folder again"):
        relocate.relocate(db, c)
    shutil.rmtree(tmp_path / "new")
    with pytest.raises(relocate.RelocateError, match="no folder"):
        relocate.relocate(db, c)
    assert dump(db) == before


def test_the_library_changes_while_it_looks(lib, db, tmp_path, monkeypatch):
    """The window has a connection of its own."""
    lib.root.rename(tmp_path / "new")
    c = lib.check(tmp_path / "new")
    ui, real = Database(), imaging.fingerprint

    def fingerprint(path, size):
        ui.x("DELETE FROM photos WHERE path LIKE '%a.jpg'")
        return real(path, size)

    monkeypatch.setattr(imaging, "fingerprint", fingerprint)
    try:
        with pytest.raises(relocate.RelocateError, match="look for the folder again"):
            relocate.relocate(db, c)
    finally:
        ui.close()
    assert db.one("SELECT path FROM folders")[0] == str(lib.root) and len(lib.paths()) == 3


def test_a_photo_of_another_folder_gets_there_while_it_looks(lib, db, tmp_path, monkeypatch):
    other = Library(db, tmp_path / "other", ["x.jpg"])
    lib.root.rename(tmp_path / "new")
    c = lib.check(tmp_path / "new")
    ui, real = Database(), imaging.fingerprint

    def fingerprint(path, size):
        ui.x("UPDATE photos SET path=? WHERE folder_id=?", (str(tmp_path / "new" / "x.jpg"), other.fid))
        return real(path, size)

    monkeypatch.setattr(imaging, "fingerprint", fingerprint)
    try:
        with pytest.raises(relocate.RelocateError, match="look for the folder again"):
            relocate.relocate(db, c)
    finally:
        ui.close()
    assert set(lib.paths().values()) == {str(lib.root / n) for n in ("a.jpg", "b.jpg", "sub/c.jpg", "sub/deep/d.jpg")}


def test_an_edit_while_it_looks_is_no_reason_to_stop(lib, db, tmp_path, monkeypatch):
    lib.root.rename(tmp_path / "new")
    c = lib.check(tmp_path / "new")
    ui, real, a = Database(), imaging.fingerprint, lib.id("a.jpg")
    monkeypatch.setattr(imaging, "fingerprint", lambda p, s: ui.set_favorite([a]) and False or real(p, s))
    try:
        assert relocate.relocate(db, c) == 4
    finally:
        ui.close()
    assert db.favorite_ids() == {a}


@pytest.mark.parametrize("table", ["folders", "photos", "live_clips", "xmp_written", "recycle_guards", "settings"])
def test_an_error_at_any_point_changes_nothing(lib, db, tmp_path, table, monkeypatch):
    """Every table is written in the one transaction: here the library refuses each one in turn."""
    _clip(db, lib.root / "clip.mov")
    xmp._remember(db, str(lib.root / "a.xmp"), "1" * 64)
    _guard_row(db, lib, "a.jpg", 0)
    new = tmp_path / "new"
    lib.root.rename(new)
    (new / "b.jpg").unlink()
    (new / ".rulz-guard-1.jpg").write_bytes(b"x")
    c = lib.check(new)
    monkeypatch.setattr(recycle, "recover_guards", lambda _db: set())
    before = dump(db)
    for op in ("INSERT", "UPDATE", "DELETE"):
        db.x(f"CREATE TEMP TRIGGER no_{op} BEFORE {op} ON main.{table} BEGIN SELECT RAISE(ABORT, 'disk full'); END")
    with pytest.raises(sqlite3.Error):
        relocate.relocate(db, c)
    assert not db.conn.in_transaction and dump(db) == before


def test_not_inside_a_transaction(lib, db, tmp_path):
    lib.root.rename(tmp_path / "new")
    c = lib.check(tmp_path / "new")
    with db.transaction(), pytest.raises(RuntimeError):
        relocate.relocate(db, c)


# ---- what else has paths ---------------------------------------------------------------------------------------------
def _clip(db, path, size=4, date=OLD_DATE):
    db.x("INSERT OR REPLACE INTO live_clips(path, size, mtime) VALUES(?,?,?)", (str(path), size, date))


def _records(db):
    return {r["path"]: r["sha256"] for r in db.q("SELECT path, sha256 FROM xmp_written")}


def test_sidecars_stay_rulzs_own(lib, db, tmp_path):
    a = lib.id("a.jpg")
    db.set_favorite([a])
    assert xmp.write_sidecars(db, ("photos", [a])).written == 1
    lib.root.rename(tmp_path / "new")
    lib.go(tmp_path / "new")
    assert list(_records(db)) == [str(tmp_path / "new" / "a.xmp")]
    _tagged_face(db, a, db.create_person("Mom"))
    assert xmp.write_sidecars(db, ("photos", [a])).written == 1  # it is still known as one RulZ may replace


@pytest.mark.parametrize("on_disk, kept", [(b"moved", b"moved"), (b"left", b"left"), (b"edited", None), (None, None)])
def test_the_sidecar_record_that_fits_the_file_stays(lib, db, tmp_path, on_disk, kept):
    """The new folder was in the library once, and its records are still there."""
    new = tmp_path / "new"
    lib.root.rename(new)
    if on_disk is not None:
        (new / "a.xmp").write_bytes(on_disk)
    xmp._remember(db, str(lib.root / "a.xmp"), xmp.sha256(b"moved"))
    xmp._remember(db, str(new / "A.xmp"), xmp.sha256(b"left"))  # SQLite ignores the case of this column
    xmp._remember(db, str(new / "other.xmp"), "2" * 64)
    xmp._remember(db, str(tmp_path / "elsewhere.xmp"), "3" * 64)
    lib.go(new)
    got = _records(db)
    assert len(got) == 3 and got[str(new / "other.xmp")] == "2" * 64
    assert got[str(tmp_path / "elsewhere.xmp")] == "3" * 64
    record = next(s for p, s in got.items() if p.lower() == str(new / "a.xmp").lower())
    assert record in ({xmp.sha256(kept)} if kept else {xmp.sha256(b"moved"), xmp.sha256(b"left")})


def test_live_clips_come_along(db, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(video, "is_video_file", lambda p: True)
    monkeypatch.setattr(video, "read_mp4", lambda p: opened.append(p) or type("I", (), {"duration_ms": 2000})())
    lib = Library(db, tmp_path / "old", ["a.jpg", "a.mov", "b.jpg", "b.mov"])
    assert len(opened) == 2 and len(lib.paths()) == 2
    new = tmp_path / "new"
    lib.root.rename(new)
    _clip(db, new / "a.mov", 999)                 # left from when that folder was in the library, and wrong
    _clip(db, new / "c.mov", 5)
    lib.go(new)
    clips = {r["path"]: r["size"] for r in db.q("SELECT path, size FROM live_clips")}
    assert clips == {str(new / "a.mov"): 11, str(new / "b.mov"): 11, str(new / "c.mov"): 5}
    assert lib.scan() == 0 and len(opened) == 2   # none was opened again


def test_the_clip_row_that_fits_the_file_stays(lib, db, tmp_path):
    new = tmp_path / "new"
    lib.root.rename(new)
    write(new / "a.mov", b"clip", NEW_DATE)
    _clip(db, lib.root / "a.mov", 4, OLD_DATE)
    _clip(db, new / "a.mov", 4, NEW_DATE)
    lib.go(new)
    assert [tuple(r) for r in db.q("SELECT path, size, mtime FROM live_clips")] == [(str(new / "a.mov"), 4, NEW_DATE)]


def test_the_new_folder_was_in_the_library_before(lib, db, tmp_path):
    new = tmp_path / "new"
    shutil.copytree(lib.root, new)
    other = Library(db, new, [])
    assert len(other.paths()) == 4
    refused(lib, new, "a folder of its own")
    db.remove_folder(other.fid)
    ids = lib.paths().keys()
    assert lib.go(new) == 4 and lib.paths().keys() == ids


# ---- photos on their way to the Recycle Bin --------------------------------------------------------------------------
def _guard_row(db, lib, name, state, root=None, guard=".rulz-guard-1.jpg"):
    root = root or lib.root
    pid = lib.id(name) if name else None
    db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id, state, at) VALUES(?,?,?,?,0)",
         (str(root / guard), str(root / (name or "gone.jpg")), pid, state))
    return pid


def _guards(db):
    return [tuple(r) for r in db.q("SELECT guard_path, original_path, state FROM recycle_guards")]


@pytest.mark.parametrize("linked", ["no", "yes", "gone"])
def test_a_pending_removal_is_finished_at_the_new_place(db, tmp_path, linked):
    """RulZ stopped when the photo only had its second name left, then the drive got another letter. The guard's row has
    resolved paths; the link they were resolved from may be gone too."""
    real = tmp_path / "real"
    root = real
    if linked != "no":
        real.mkdir()
        root = tmp_path / "link"
        link(root, real)
    lib = Library(db, root, ["a.jpg", "b.jpg", "sub/c.jpg"])
    c_id = lib.id("c.jpg")
    db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id, state, at) VALUES(?,?,?,0,0)",
         (str(real / "sub" / ".rulz-guard-1.jpg"), str(real / "sub" / "c.jpg"), c_id))
    (real / "sub" / "c.jpg").rename(real / "sub" / ".rulz-guard-1.jpg")
    new = tmp_path / "new"
    real.rename(new)
    if linked == "gone":
        root.unlink()
    c = lib.check(new)
    assert (c.found, c.missing) == (2, [os.path.join("sub", "c.jpg")])
    relocate.relocate(db, c)
    assert (new / "sub" / "c.jpg").read_bytes() == b"photo sub/c.jpg" and not _guards(db)
    assert not (new / "sub" / ".rulz-guard-1.jpg").exists()
    assert lib.scan() == 0 and not lib.deleted and scanner.held_folders(db) == []
    assert lib.paths()[c_id] == str(new / "sub" / "c.jpg")


def test_a_guard_that_did_not_come_along_keeps_its_record(lib, db, tmp_path):
    """Only the pictures were copied. The record is all that knows of the photo's other name on the old drive."""
    pid = _guard_row(db, lib, "a.jpg", 0)
    (lib.root / "a.jpg").rename(lib.root / ".rulz-guard-1.jpg")
    new = tmp_path / "new"
    shutil.copytree(lib.root, new, ignore=shutil.ignore_patterns(".rulz-*"))
    lib.root.rename(tmp_path / "away")
    before = _guards(db)
    assert lib.go(new) == 3
    assert _guards(db) == before
    lib.scan()
    assert pid in lib.paths() and not lib.deleted
    (tmp_path / "away").rename(lib.root)  # the old drive is back
    lib.scan()
    assert (lib.root / "a.jpg").read_bytes() == b"photo a.jpg" and not _guards(db)
    assert pid in lib.paths() and not lib.deleted and scanner.held_folders(db)[0].missing == 1


def test_a_pending_removal_is_finished_at_the_old_place_when_it_is_there(lib, db, tmp_path):
    _guard_row(db, lib, "a.jpg", 0)
    (lib.root / "a.jpg").rename(lib.root / ".rulz-guard-1.jpg")
    new = tmp_path / "new"
    shutil.copytree(lib.root, new, ignore=shutil.ignore_patterns(".rulz-*"))
    lib.go(new)
    assert (lib.root / "a.jpg").exists() and not _guards(db) and scanner.held_folders(db)[0].missing == 1


def test_two_names_of_one_photo_that_were_copied(lib, db, tmp_path):
    """RulZ stopped right after it made the second name. In a copy of the folder both are files of their own."""
    pid = _guard_row(db, lib, "a.jpg", 0)
    new = tmp_path / "new"
    shutil.copytree(lib.root, new)
    shutil.copy2(new / "a.jpg", new / ".rulz-guard-1.jpg")
    lib.root.rename(tmp_path / "away")
    assert lib.go(new) == 4
    assert sorted(p.name for p in new.iterdir()) == ["a.jpg", "b.jpg", "sub"] and not _guards(db)
    assert lib.scan() == 0 and lib.paths()[pid] == str(new / "a.jpg")


def test_another_photo_under_the_name_is_not_overwritten(lib, db, tmp_path):
    pid = _guard_row(db, lib, "a.jpg", 0)
    new = tmp_path / "new"
    lib.root.rename(new)
    (new / "a.jpg").rename(new / ".rulz-guard-1.jpg")
    write(new / "a.jpg", b"PHOTO A.JPG")  # the same size
    lib.go(new)
    assert (new / "a.jpg").read_bytes() == b"PHOTO A.JPG" and (new / "a (2).jpg").read_bytes() == b"photo a.jpg"
    assert lib.paths()[pid] == str(new / "a (2).jpg")


def test_a_left_over_guard_goes(lib, db, tmp_path):
    _guard_row(db, lib, None, 1)
    new = tmp_path / "new"
    lib.root.rename(new)
    (new / ".rulz-guard-1.jpg").write_bytes(b"in the bin already")
    lib.go(new)
    assert not (new / ".rulz-guard-1.jpg").exists() and not _guards(db)


def test_guards_of_other_folders_stay(lib, db, tmp_path):
    db.x("INSERT INTO recycle_guards(guard_path, original_path, state, at) VALUES(?,?,0,0)",
         (str(tmp_path / "away" / "sub" / ".rulz-guard-9.jpg"), str(tmp_path / "away" / "sub" / "c.jpg")))
    before = _guards(db)
    lib.root.rename(tmp_path / "new")
    lib.go(tmp_path / "new")
    assert _guards(db) == before


def test_a_library_that_is_busy_afterwards_is_no_error(lib, db, tmp_path, monkeypatch):
    lib.root.rename(tmp_path / "new")
    c = lib.check(tmp_path / "new")
    calls = []

    def recover(_db):
        calls.append(1)
        if len(calls) == 2:
            raise sqlite3.OperationalError("database is locked")
        return set()

    monkeypatch.setattr(recycle, "recover_guards", recover)
    assert relocate.relocate(db, c) == 4 and len(calls) == 2


def test_an_empty_folder_can_move(db, tmp_path):
    lib = Library(db, tmp_path / "old", [])
    (tmp_path / "new").mkdir()
    assert lib.go(tmp_path / "new") == 0
    assert db.one("SELECT path FROM folders")[0] == str(tmp_path / "new")
