"""The scan guard: a scan that finds a large part of a library folder gone keeps those photos and asks first."""
import json
import os
import shutil
import sqlite3
from dataclasses import astuple

import numpy as np
import pytest
from PIL import Image

from rulz import backup, config, export, imaging, recycle, scanner, transfer, video, xmp
from rulz.db import Database
from test_scanner import _tagged_face


def _never():
    return False


def _quiet(*_a):
    pass


class Library:
    """A library folder of small files (only their bytes matter to sync_files), every photo with work of the user."""

    def __init__(self, db, root, n=100):
        self.db, self.root = db, root
        root.mkdir(parents=True, exist_ok=True)
        db.add_folder(str(root))
        self.fid = db.one("SELECT id FROM folders WHERE path=?", (str(root),))[0]
        self.deleted: list[int] = []
        self.content: dict[str, bytes] = {}
        self.write(*(f"{i:03d}.jpg" for i in range(n)))
        self.scan()

    def write(self, *names):
        for name in names:
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            self.content.setdefault(name, f"photo {name}".encode())
            p.write_bytes(self.content[name])
            os.utime(p, (1_600_000_000, 1_600_000_000))

    def lose(self, numbers):
        for i in numbers:
            (self.root / f"{i:03d}.jpg").unlink()

    def rename(self, number, to):
        """With a date of its own, as photos have."""
        new = self.root / f"{to:03d}.jpg"
        (self.root / f"{number:03d}.jpg").rename(new)
        os.utime(new, (1_600_000_000 + number * 10,) * 2)

    def back(self, numbers):
        self.write(*(f"{i:03d}.jpg" for i in numbers))

    def scan(self, should_stop=_never):
        n = scanner.sync_files(self.db, _quiet, should_stop, lambda photos, faces: self.deleted.extend(photos))
        self.db.x("UPDATE photos SET faces_done=1")
        return n

    def ids(self) -> dict[str, int]:
        """Name -> photo; one whose name another photo has now is under "?" and the name it had."""
        out = {}
        for r in self.db.q("SELECT id, path FROM photos WHERE folder_id=?", (self.fid,)):
            name = os.path.relpath(scanner.unparked(r["path"]), self.root).replace(os.sep, "/")
            out[name if scanner.unparked(r["path"]) == r["path"] else "?" + name] = r["id"]
        return out

    def shows(self) -> dict[int, bytes | None]:
        """Photo -> what is in the file its row names now."""
        return {r["id"]: open(r["path"], "rb").read() if os.path.isfile(r["path"]) else None
                for r in self.db.q("SELECT id, path FROM photos WHERE folder_id=?", (self.fid,))}

    def held(self):
        """(missing, total, asked) of this folder, or None."""
        found = [h for h in scanner.held_folders(self.db) if h.folder_id == self.fid]
        return (found[0].missing, found[0].total, found[0].asked) if found else None


@pytest.fixture
def lib(db, tmp_path):
    return Library(db, tmp_path / "pics")


def _state(db):
    return json.loads(db.get_setting(scanner.HELD_KEY, "{}"))


# ---- when it holds -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("total, lost, held", [
    (100, 49, False),   # not many
    (100, 50, True),
    (260, 52, False),   # exactly 20%: a small part of the folder
    (260, 53, True),
    (9, 9, False),      # a handful
    (10, 10, True),     # all of them
    (10, 9, False),
])
def test_the_limits(db, tmp_path, total, lost, held):
    lib = Library(db, tmp_path / "pics", total)
    before = lib.ids()
    lib.lose(range(lost))
    lib.scan()
    assert len(lib.ids()) == (total if held else total - lost)
    assert sorted(lib.deleted) == ([] if held else sorted(before[f"{i:03d}.jpg"] for i in range(lost)))
    assert lib.held() == ((lost, total, False) if held else None)


def test_an_emptied_folder_keeps_names_albums_and_favourites(lib, db):
    pid = lib.ids()["003.jpg"]
    db.set_favorite([pid])
    db.add_to_album(db.create_album("Trip"), [pid])
    face = _tagged_face(db, pid, db.create_person("Mom"))
    lib.lose(range(100))
    for _ in range(3):  # RulZ scans at every start
        lib.scan()
    assert db.favorite_ids() == {pid} and db.albums()[0].photo_count == 1
    assert db.one("SELECT person_id FROM faces WHERE id=?", (face,))[0] == db.person_by_name("Mom").id
    assert astuple(scanner.held_folders(db)[0])[:5] == (lib.fid, str(lib.root), 100, 100, False)


def test_files_that_come_back_resolve_it(lib, db):
    before = lib.ids()
    lib.lose(range(100))
    lib.scan()
    lib.back(range(100))
    assert lib.scan() == 0
    assert lib.held() is None and _state(db) == {} and lib.ids() == before and not lib.deleted


def test_held_photos_are_still_found_under_another_name(lib, db):
    before = lib.ids()
    lib.lose(range(60))
    lib.scan()
    for i in range(60):
        lib.content[f"moved/n{i}.jpg"] = lib.content[f"{i:03d}.jpg"]
        lib.write(f"moved/n{i}.jpg")
    assert lib.scan() == 0
    assert lib.held() is None and not lib.deleted
    assert {lib.ids()[f"moved/n{i}.jpg"] for i in range(60)} == {before[f"{i:03d}.jpg"] for i in range(60)}


def test_what_was_kept_stays_kept_while_the_rest_comes_back(lib):
    """A folder that is being copied back: the last photos still to come must not go because the loss got small."""
    lib.lose(range(60))
    lib.scan()
    lib.back(range(58))
    lib.scan()
    assert lib.held() == (2, 100, False) and len(lib.ids()) == 100
    lib.back((58, 59))
    lib.scan()
    assert lib.held() is None and len(lib.ids()) == 100


def test_most_of_a_small_folder_is_a_large_loss(db, tmp_path):
    lib = Library(db, tmp_path / "pics", 45)
    lib.lose(range(40))
    lib.scan()
    assert lib.held() == (40, 45, False) and len(lib.ids()) == 45


def test_half_of_a_small_folder_goes_as_before(db, tmp_path):
    lib = Library(db, tmp_path / "pics", 40)
    lib.lose(range(20))
    lib.scan()
    assert lib.held() is None and len(lib.ids()) == 20


def test_photos_that_only_moved_are_no_loss(lib):
    before = set(lib.ids().values())
    (lib.root / "new").mkdir()
    for i in range(100):
        (lib.root / f"{i:03d}.jpg").rename(lib.root / "new" / f"{i:03d}.jpg")
    lib.scan()
    assert lib.held() is None and set(lib.ids().values()) == before


def test_new_photos_beside_a_loss_are_added(lib):
    lib.lose(range(60))
    lib.write("x.jpg", "y.jpg")
    assert lib.scan() == 2
    assert lib.held() == (60, 102, False) and len(lib.ids()) == 102


def test_a_drive_that_is_away_changes_nothing(lib, tmp_path):
    lib.lose(range(60))
    lib.scan()
    lib.root.rename(tmp_path / "away")
    lib.scan()
    assert lib.held() == (60, 100, False) and len(lib.ids()) == 100


def test_other_folders_are_not_held_up(lib, db, tmp_path):
    other = Library(db, tmp_path / "other", 20)
    lib.lose(range(100))
    other.lose(range(3))
    lib.scan()
    assert lib.held() and other.held() is None and len(other.ids()) == 17


# ---- things that can't be told right now ---------------------------------------------------------------------------
def _unreadable(monkeypatch, name):
    real = os.scandir

    def scandir(path):
        if os.path.basename(path) == name:
            raise PermissionError(13, "Access is denied", path)
        return real(path)

    monkeypatch.setattr(scanner.os, "scandir", scandir)


def test_held_photos_that_cannot_be_checked_still_count(db, tmp_path, monkeypatch):
    """80 held; now 50 of them are in a subfolder that can't be read. The other 30 alone are under the limit, but
    nothing says that the loss got any smaller."""
    lib = Library(db, tmp_path / "pics", 50)
    lib.write(*(f"sub/{i}.jpg" for i in range(50)))
    lib.scan()
    for i in range(50):
        (lib.root / "sub" / f"{i}.jpg").unlink()
    lib.lose(range(30))
    lib.scan()
    assert lib.held() == (80, 100, False)
    _unreadable(monkeypatch, "sub")
    lib.scan()
    assert lib.held() == (80, 100, False) and len(lib.ids()) == 100 and not lib.deleted


def test_nothing_seen_at_all_is_everything_gone(db, tmp_path, monkeypatch):
    """12 photos: 6 gone, the other 6 in a subfolder that can't be read. Not one of the folder's photos was seen."""
    lib = Library(db, tmp_path / "pics", 6)
    lib.write(*(f"sub/{i}.jpg" for i in range(6)))
    lib.scan()
    lib.lose(range(6))
    _unreadable(monkeypatch, "sub")
    lib.scan()
    assert len(lib.ids()) == 12 and lib.held() == (6, 12, False)


def test_a_file_that_is_back_when_the_scan_gets_to_deleting_stays(lib, monkeypatch):
    """Checking new files can take minutes: a drive that comes back, or a copy that goes on, in that time."""
    lib.lose(range(10))
    lib.write("new.jpg")
    real = scanner.imaging.fingerprint

    def fingerprint(path, size):
        lib.back(range(4))
        return real(path, size)

    monkeypatch.setattr(scanner.imaging, "fingerprint", fingerprint)
    lib.scan()
    assert len(lib.deleted) == 6 and {f"{i:03d}.jpg" for i in range(4)} <= set(lib.ids())


def test_a_case_only_rename_with_an_edit_is_not_taken_for_a_file_that_is_back(lib, monkeypatch):
    """On Windows "001.JPG" also answers to "001.jpg": the old row must go, as before."""
    old = lib.root / "001.jpg"
    old.unlink()
    (lib.root / "001.JPG").write_bytes(b"edited")
    real = os.path.isfile
    monkeypatch.setattr(scanner.os.path, "isfile", lambda p: real(p) or os.path.basename(p) == "001.jpg")
    monkeypatch.setattr(scanner.os.path, "normcase", str.lower)
    lib.scan()
    assert "001.jpg" not in lib.ids() and "001.JPG" in lib.ids()


# ---- the user's answers --------------------------------------------------------------------------------------------
def test_not_now_is_not_asked_again_until_more_are_missing(lib, db):
    lib.lose(range(60))
    lib.scan()
    scanner.mark_asked(db, lib.fid)
    assert lib.held() == (60, 100, True)
    lib.scan()
    assert lib.held() == (60, 100, True)
    lib.back([0])
    lib.scan()
    assert lib.held() == (59, 100, True)
    lib.lose([0])               # one the user was told about
    lib.scan()
    assert lib.held() == (60, 100, True)
    lib.lose([70])
    lib.scan()
    assert lib.held() == (61, 100, False)


def test_remove_them(lib, db):
    before = lib.ids()
    lib.lose(range(60))
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    assert len(lib.ids()) == 100  # not before the scan looked again
    assert lib.held() == (60, 100, True)
    lib.scan()
    assert sorted(lib.deleted) == sorted(before[f"{i:03d}.jpg"] for i in range(60))
    assert lib.held() is None and _state(db) == {} and len(lib.ids()) == 40


def test_remove_only_what_the_user_was_told_about(lib, db):
    before = lib.ids()
    lib.lose(range(60))
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    lib.back(range(5))          # five are back
    lib.scan()
    assert sorted(lib.deleted) == sorted(before[f"{i:03d}.jpg"] for i in range(5, 60))
    assert lib.held() is None and set(lib.ids()) == {f"{i:03d}.jpg" for i in (*range(5), *range(60, 100))}


def test_the_rest_is_judged_by_itself(db, tmp_path):
    lib = Library(db, tmp_path / "pics", 200)
    lib.lose(range(60))
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    lib.lose(range(60, 130))    # 70 of the 140 that are left
    lib.scan()
    assert len(lib.deleted) == 60 and lib.held() == (70, 140, False)
    lib.scan()                  # the yes was for one scan and those photos
    assert len(lib.deleted) == 60 and lib.held() == (70, 140, False)


def test_the_share_is_of_the_photos_that_are_left(db, tmp_path):
    lib = Library(db, tmp_path / "pics", 300)
    lib.lose(range(80))
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    lib.lose(range(80, 135))    # 55: under a fifth of 300, but over a fifth of the 220 that are left
    lib.scan()
    assert len(lib.deleted) == 80 and lib.held() == (55, 220, False)


def test_a_yes_that_could_only_be_half_carried_out_is_asked_again(db, tmp_path, monkeypatch):
    lib = Library(db, tmp_path / "pics", 50)
    lib.write(*(f"sub/{i}.jpg" for i in range(50)))
    lib.scan()
    for i in range(50):
        (lib.root / "sub" / f"{i}.jpg").unlink()
    lib.lose(range(30))
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    _unreadable(monkeypatch, "sub")
    lib.scan()
    assert len(lib.deleted) == 30 and lib.held() == (50, 70, False)


def test_a_small_rest_goes_as_usual(lib, db):
    lib.lose(range(60))
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    lib.lose(range(60, 63))
    lib.scan()
    assert len(lib.deleted) == 63 and lib.held() is None


def test_the_answer_is_only_for_the_photos_that_were_shown(db, tmp_path):
    """A scan can run between the question and the answer."""
    lib = Library(db, tmp_path / "pics", 200)
    lib.lose(range(60))
    lib.scan()
    shown = scanner.held_folders(db)[0]
    lib.lose(range(60, 120))
    lib.scan()
    scanner.mark_asked(db, lib.fid, shown.ids)
    assert lib.held() == (120, 200, False)
    scanner.allow_removal(db, lib.fid, shown.ids)
    lib.scan()
    assert set(lib.deleted) == set(shown.ids) and len(lib.deleted) == 60 and lib.held() == (60, 140, False)


def test_a_yes_does_not_outlive_a_scan_that_could_not_look(lib, db, tmp_path):
    lib.lose(range(60))
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    lib.root.rename(tmp_path / "away")
    lib.scan()
    (tmp_path / "away").rename(lib.root)
    lib.scan()
    assert not lib.deleted and lib.held() == (60, 100, False)


def test_a_yes_survives_a_cancelled_scan(lib, db):
    lib.lose(range(60))
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    with pytest.raises(scanner.Cancelled):
        lib.scan(lambda: True)
    assert not lib.deleted
    lib.scan()
    assert len(lib.deleted) == 60


def test_not_now_takes_a_yes_back(lib, db):
    lib.lose(range(60))
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    scanner.mark_asked(db, lib.fid)
    lib.scan()
    assert not lib.deleted and lib.held() == (60, 100, True)


def test_a_yes_and_its_deletion_are_saved_together(lib, db, monkeypatch):
    lib.lose(range(60))
    lib.scan()
    scanner.allow_removal(db, lib.fid)
    with monkeypatch.context() as m:
        def fail(*_a):
            raise sqlite3.OperationalError("disk I/O error")

        m.setattr(scanner, "_save_held", fail)
        with pytest.raises(sqlite3.OperationalError):
            lib.scan()
    assert len(lib.ids()) == 100
    lib.scan()
    assert len(lib.ids()) == 40


def test_answers_from_another_connection_during_a_scan_are_kept(lib, db):
    lib.lose(range(60))
    lib.scan()
    lib.write("new.jpg")
    ui = Database(timeout=1)
    asked = []

    def progress(_n, _total, text):
        if not asked:
            asked.append(scanner.mark_asked(ui, lib.fid))

    try:
        scanner.sync_files(db, progress, _never)
    finally:
        ui.close()
    assert lib.held() == (60, 101, True)


def test_answers_for_a_folder_that_is_not_held_do_nothing(lib, db):
    scanner.mark_asked(db, lib.fid)
    scanner.allow_removal(db, lib.fid)
    scanner.allow_removal(db, 999)
    assert not db.get_setting(scanner.HELD_KEY) or _state(db) == {}


# ---- the state stays true ------------------------------------------------------------------------------------------
def test_keeping_more_does_not_let_go_of_what_is_kept(lib, db):
    ids = lib.ids()
    lib.lose(range(60))
    lib.scan()
    scanner.keep_missing(db, lib.fid, [ids["070.jpg"]], back=[ids["000.jpg"]])
    assert lib.held() == (60, 100, False)
    assert scanner.held_folders(db)[0].ids == {ids[f"{i:03d}.jpg"] for i in (*range(1, 60), 70)}


def test_the_state_of_a_removed_folder_goes(lib, db, tmp_path):
    lib.lose(range(60))
    lib.scan()
    db.remove_folder(lib.fid)
    assert scanner.held_folders(db) == []
    again = Library(db, tmp_path / "another", 60)   # SQLite hands it the id of the old folder
    assert again.fid == lib.fid and again.held() is None and _state(db) == {}


def test_photos_that_left_the_library_are_not_counted(lib, db):
    lib.lose(range(60))
    lib.scan()
    db.delete_photos([lib.ids()["000.jpg"]])
    assert lib.held() == (59, 99, False)


def test_a_folder_added_around_a_held_one_keeps_them(db, tmp_path):
    """60 of 100 were held; as part of a folder of 500 they are a small part, but nobody was asked."""
    lib = Library(db, tmp_path / "all" / "pics")
    for i in range(400):
        (tmp_path / "all" / f"b{i}.jpg").write_bytes(b"other %d" % i)
    lib.lose(range(60))
    lib.scan()
    db.add_folder(str(tmp_path / "all"))
    for _ in range(2):
        lib.scan()
        held = scanner.held_folders(db)
        assert [(h.path, h.missing, h.total, h.asked) for h in held] == [(str(tmp_path / "all"), 60, 500, False)]
    assert not lib.deleted


@pytest.mark.parametrize("value", ["", "not json", "[]", '{"1": 5}', '{"x": {}}', '{"1": {"missing": ["a"]}}'])
def test_a_damaged_state_is_no_crash(lib, db, value):
    db.set_setting(scanner.HELD_KEY, value)
    assert scanner.held_folders(db) == []
    lib.lose(range(60))
    lib.scan()
    assert lib.held() == (60, 100, False)


def test_kept_whatever_their_number(lib, db):
    """What relocate asks for: also three photos wait for the user's answer, over any number of scans."""
    ids = lib.ids()
    lib.lose(range(3))
    scanner.keep_missing(db, lib.fid, [ids[f"{i:03d}.jpg"] for i in range(3)])
    assert lib.held() == (3, 100, False)
    lib.scan()
    scanner.mark_asked(db, lib.fid)
    lib.scan()
    assert lib.held() == (3, 100, True) and not lib.deleted
    lib.lose([50])               # deleted by the user: goes as usual, and doesn't bring the question back
    lib.scan()
    assert lib.deleted == [ids["050.jpg"]] and lib.held() == (3, 99, True)
    lib.back([0])
    scanner.allow_removal(db, lib.fid)
    lib.scan()
    assert lib.held() is None and "000.jpg" in lib.ids() and len(lib.ids()) == 97


# ---- the other place that deletes: photos renamed over others ------------------------------------------------------
def _renumber(lib, first):
    """Delete the first photos and number the rest from 000 again: each row's name is taken by another photo."""
    lib.lose(range(first))
    for i in range(first, 100):
        (lib.root / f"{i:03d}.jpg").rename(lib.root / f"{i - first:03d}.jpg")
        os.utime(lib.root / f"{i - first:03d}.jpg", (1_600_000_000 + i * 10,) * 2)


def test_renumbered_after_a_small_loss(lib):
    before = lib.ids()
    _renumber(lib, 3)
    lib.scan()
    assert sorted(lib.deleted) == sorted(before[f"{i:03d}.jpg"] for i in range(3))
    assert lib.ids()["000.jpg"] == before["003.jpg"] and lib.held() is None


def test_renumbered_after_a_large_loss(lib, db):
    """The photos that are there take their new names at once; the ones they took them from are kept without one."""
    before = lib.ids()
    _renumber(lib, 50)
    for _ in range(2):
        lib.scan()
        assert not lib.deleted and lib.held() == (50, 100, False)
        assert lib.ids() == {**{f"{i:03d}.jpg": before[f"{i + 50:03d}.jpg"] for i in range(50)},
                             **{f"?{i:03d}.jpg": before[f"{i:03d}.jpg"] for i in range(50)}}
    scanner.allow_removal(db, lib.fid)
    lib.scan()
    assert sorted(lib.deleted) == sorted(before[f"{i:03d}.jpg"] for i in range(50))
    assert lib.ids() == {f"{i:03d}.jpg": before[f"{i + 50:03d}.jpg"] for i in range(50)} and lib.held() is None


def test_a_kept_photo_whose_name_was_taken_is_still_kept(lib, db):
    before = lib.ids()
    scanner.keep_missing(db, lib.fid, [before["000.jpg"]])
    _renumber(lib, 1)
    for _ in range(2):
        lib.scan()
        assert not lib.deleted and lib.held() == (1, 100, False)
        assert lib.ids()["?000.jpg"] == before["000.jpg"] and lib.ids()["000.jpg"] == before["001.jpg"]
    scanner.allow_removal(db, lib.fid)
    lib.scan()
    assert lib.deleted == [before["000.jpg"]] and lib.ids()["000.jpg"] == before["001.jpg"] and lib.held() is None


def test_photos_that_took_a_name_are_seen(db, tmp_path):
    """10 of 20 deleted, 10 others renamed to their names: not one is under its own name any more, but 10 are there."""
    lib = Library(db, tmp_path / "pics", 20)
    lib.lose(range(10))
    for i in range(10, 20):
        (lib.root / f"{i:03d}.jpg").rename(lib.root / f"{i - 10:03d}.jpg")
        os.utime(lib.root / f"{i - 10:03d}.jpg", (1_600_000_000 + i * 10,) * 2)
    lib.scan()
    assert len(lib.deleted) == 10 and len(lib.ids()) == 10 and lib.held() is None


def test_both_kinds_of_loss_count_together(db, tmp_path):
    lib = Library(db, tmp_path / "pics", 100)
    lib.lose(range(60, 90))          # 30 plainly gone
    lib.lose(range(30))              # 30 gone, their names taken by others
    for i in range(30, 60):
        (lib.root / f"{i:03d}.jpg").rename(lib.root / f"{i - 30:03d}.jpg")
        os.utime(lib.root / f"{i - 30:03d}.jpg", (1_600_000_000 + i * 10,) * 2)
    before = lib.ids()
    lib.scan()
    assert not lib.deleted and lib.held() == (60, 100, False)
    assert lib.ids()["000.jpg"] == before["030.jpg"] and lib.ids()["?000.jpg"] == before["000.jpg"]


def test_a_few_names_taken_among_many_missing_do_not_go_first(lib):
    """60 of 100 gone, 9 of their names taken: those 9 alone would be a small loss."""
    lib.lose(range(60))
    for i in range(9):
        lib.rename(60 + i, i)
    lib.scan()
    assert not lib.deleted and lib.held() == (60, 100, False)


def test_no_row_is_ever_on_another_photo(db, tmp_path):
    """200 photos: 60 deleted, the other 140 numbered from 000 again, so that some names of the moved ones are taken
    by moved ones too."""
    lib = Library(db, tmp_path / "pics", 200)
    was = lib.shows()
    db.set_favorite([lib.ids()["060.jpg"]])
    lib.lose(range(60))
    for i in range(60, 200):
        lib.rename(i, i - 60)
    for _ in range(3):
        lib.scan()
        assert lib.held() == (60, 200, lib.held()[2]) and not lib.deleted
        assert all(now in (None, was[i]) for i, now in lib.shows().items())
        assert sum(now is None for now in lib.shows().values()) == 60
        scanner.mark_asked(db, lib.fid)
    assert db.favorite_ids() == {lib.ids()["000.jpg"]}


def test_a_stop_between_the_renames_and_the_question_loses_nothing(lib):
    was = lib.shows()
    _renumber(lib, 50)
    calls = []

    def stop():
        calls.append(1)
        return any("?" in name for name in lib.ids())  # as soon as the names are changed

    with pytest.raises(scanner.Cancelled):
        lib.scan(stop)
    assert not lib.deleted and len(lib.ids()) == 100
    assert all(now in (None, was[i]) for i, now in lib.shows().items())
    lib.scan()
    assert not lib.deleted and lib.held() == (50, 100, False)


# ---- another file under the name of a photo that is kept -----------------------------------------------------------
def test_other_photos_with_the_old_names_are_new_photos(db, tmp_path):
    """A camera card: IMG_0001.jpg is on every one of them."""
    lib = Library(db, tmp_path / "pics", 30)
    before, was = lib.ids(), lib.shows()
    db.set_favorite([before["000.jpg"]])
    lib.lose(range(30))
    lib.scan()
    for i in range(30):
        lib.content[f"{i:03d}.jpg"] = b"card two %d" % i
    lib.back(range(30))
    assert lib.scan() == 30
    for _ in range(2):
        assert not lib.deleted and lib.held() == (30, 60, False)
        assert {n[1:]: i for n, i in lib.ids().items() if n[0] == "?"} == before
        assert all(lib.shows()[i] is None for i in was)
        assert lib.scan() == 0
    assert db.favorite_ids() == {before["000.jpg"]}
    scanner.allow_removal(db, lib.fid)
    lib.scan()
    assert sorted(lib.deleted) == sorted(before.values()) and len(lib.ids()) == 30 and lib.held() is None


def test_another_photo_with_the_same_size_and_date_is_seen(lib):
    before = lib.ids()
    lib.lose(range(60))
    lib.scan()
    lib.content["000.jpg"] = b"PHOTO 000.JPG"  # Library.write gives every file the same date
    lib.back([0])
    assert lib.scan() == 1
    assert lib.held() == (60, 101, False) and lib.ids()["?000.jpg"] == before["000.jpg"]


def test_the_photo_itself_comes_back_after_all(lib, db):
    """First another photo has its name, then its own file is there again: under a new name, or in place of it."""
    before = lib.ids()
    lib.lose(range(60))
    lib.scan()
    own = {i: lib.content[f"{i:03d}.jpg"] for i in range(3)}
    for i in range(3):
        lib.content[f"{i:03d}.jpg"] = b"another photo %d" % i
    lib.back(range(3))
    lib.scan()
    other = lib.ids()["001.jpg"]
    lib.content["found.jpg"] = own[0]
    lib.write("found.jpg")
    lib.content["001.jpg"] = own[1]
    lib.back([1])
    (lib.root / "002.jpg").unlink()
    lib.content["002.jpg"] = own[2]
    lib.back([2])
    os.utime(lib.root / "001.jpg", (1_600_001_000,) * 2)
    os.utime(lib.root / "002.jpg", (1_600_001_000,) * 2)
    lib.scan()
    ids = lib.ids()
    assert [ids[n] for n in ("found.jpg", "001.jpg", "002.jpg")] == [before[f"{i:03d}.jpg"] for i in range(3)]
    assert lib.held()[0] >= 57 and before["003.jpg"] in ids.values()
    assert ids.get("?001.jpg") == other  # part of the loss that is asked about, like the rest


def _picture(path, seed, brighter=0, date=1_600_000_000):
    noise = np.random.default_rng(seed).integers(20, 220, (6, 8, 3), dtype=np.uint8)
    img = Image.fromarray(noise).resize((320, 240), Image.Resampling.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.point(lambda v: min(255, v + brighter)).save(path, quality=92)
    os.utime(path, (date, date))


@pytest.fixture
def pictures(db, tmp_path):
    """12 real pictures, analyzed as far as an edit is recognised by, then gone and kept."""
    lib = Library(db, tmp_path / "pics", 0)
    for i in range(12):
        _picture(lib.root / f"{i:03d}.jpg", i)
    lib.scan()
    for r in db.q("SELECT id, path FROM photos"):
        db.x("UPDATE photos SET phash=?, dhash=? WHERE id=?",
             (*imaging.look_hashes(imaging.load(r["path"], 1600).image), r["id"]))
    lib.lose(range(12))
    lib.scan()
    assert lib.held() == (12, 12, False)
    return lib


@pytest.mark.parametrize("name_taken_first", [False, True])
def test_an_edited_copy_that_comes_back_is_the_photo(pictures, db, name_taken_first):
    lib, before = pictures, pictures.ids()
    db.set_favorite([before["000.jpg"]])
    if name_taken_first:
        _picture(lib.root / "000.jpg", 99)
        lib.scan()
        assert lib.ids()["?000.jpg"] == before["000.jpg"]
        other = lib.ids()["000.jpg"]
        (lib.root / "000.jpg").unlink()
        db.delete_photos([other])
    _picture(lib.root / "000.jpg", 0, brighter=12, date=1_600_005_000)
    n = scanner.sync_files(db, _quiet, _never)
    assert n == 1 and lib.ids()["000.jpg"] == before["000.jpg"] and lib.held() == (11, 12, False)
    assert db.one("SELECT faces_done FROM photos WHERE id=?", (before["000.jpg"],))[0] == 0  # looked at again


def test_another_picture_is_not_taken_for_an_edit(pictures):
    lib, before = pictures, pictures.ids()
    _picture(lib.root / "000.jpg", 77)
    (lib.root / "001.jpg").write_bytes(b"no picture at all")
    lib.scan()
    assert lib.held() == (12, 14, False)
    assert lib.ids()["?000.jpg"] == before["000.jpg"] and lib.ids()["?001.jpg"] == before["001.jpg"]


@pytest.mark.parametrize("over_another", [False, True])
def test_the_photo_itself_comes_before_an_edited_copy(pictures, db, over_another):
    """It is back under another name, and the next shot of the burst has its old one."""
    lib, before = pictures, pictures.ids()
    db.set_favorite([before["000.jpg"]])
    to = "zoo.jpg"
    if over_another:
        to = "005.jpg"
        _picture(lib.root / to, 5)
        lib.scan()
        assert lib.held() == (11, 12, False)
    _picture(lib.root / to, 0, date=1_600_009_000)
    _picture(lib.root / "000.jpg", 0, brighter=12, date=1_600_005_000)
    own = (lib.root / to).read_bytes()
    lib.scan()
    assert lib.ids()[to] == before["000.jpg"] and lib.shows()[before["000.jpg"]] == own
    assert lib.ids()["000.jpg"] not in before.values() and lib.held() == (11, 13, False)
    assert not lib.deleted


def test_a_file_that_may_be_the_photo_itself_is_waited_for(pictures, db, monkeypatch):
    lib, before = pictures, pictures.ids()
    _picture(lib.root / "zoo.jpg", 0)
    _picture(lib.root / "000.jpg", 0, brighter=12, date=1_600_005_000)
    real = imaging.fingerprint
    with monkeypatch.context() as m:
        m.setattr(imaging, "fingerprint", lambda p, size: "" if str(p).endswith("zoo.jpg") else real(p, size))
        lib.scan()
    assert lib.held() == (12, 12, False)
    lib.scan()
    assert lib.ids()["zoo.jpg"] == before["000.jpg"] and lib.held() == (11, 13, False)


def test_a_picture_that_cannot_be_judged_now_does_not_get_the_row(pictures, db, monkeypatch):
    lib, before = pictures, pictures.ids()
    pid = before["000.jpg"]
    was = tuple(db.one("SELECT size, fp FROM photos WHERE id=?", (pid,)))
    _picture(lib.root / "000.jpg", 99)
    with monkeypatch.context() as m:
        m.setattr(scanner, "_edited", lambda *_a: None)  # the drive or the memory failed
        lib.scan()
    assert tuple(db.one("SELECT size, fp FROM photos WHERE id=?", (pid,))) == was and lib.held() == (12, 12, False)
    lib.scan()
    assert lib.ids()["?000.jpg"] == pid and lib.held() == (12, 13, False)


# ---- photos that were kept before they were analyzed ---------------------------------------------------------------
class _NoFaces:
    body = None

    def detect(self, _bgr):
        return []


def _analyze(db):
    return scanner.process_pending(db, _quiet, lambda: None, _never, _NoFaces)


@pytest.fixture
def pending(db, tmp_path):
    """12 real pictures that no scan has got to analyzing yet."""
    lib = Library(db, tmp_path / "pics", 0)
    for i in range(12):
        _picture(lib.root / f"{i:03d}.jpg", i)
    lib.scan()
    db.x("UPDATE photos SET faces_done=0")
    return lib


def _facts(db, pid):
    return tuple(db.one("SELECT faces_done, error, width, phash FROM photos WHERE id=?", (pid,)))


@pytest.mark.parametrize("same_size", [False, True])
@pytest.mark.parametrize("other", ["picture", "damaged"])
def test_a_kept_photo_is_not_analyzed_from_another_file(pending, db, other, same_size):
    lib, pid = pending, pending.ids()["003.jpg"]
    db.set_favorite([pid])
    path = lib.root / "003.jpg"
    size = path.stat().st_size
    lib.lose(range(12))
    scanner.sync_files(db, _quiet, _never)
    assert lib.held() == (12, 12, False)
    _picture(path, 200)  # while the scan goes on
    if other == "damaged":
        path.write_bytes(b"no picture at all")
    if same_size:
        path.write_bytes(path.read_bytes()[:size].ljust(size, b"\0"))
    assert _analyze(db) == 0
    assert _facts(db, pid) == (0, None, None, None) and not config.thumb_path(pid).exists()
    scanner.sync_files(db, _quiet, _never)
    assert lib.ids()["?003.jpg"] == pid and lib.held() == (12, 13, False) and db.favorite_ids() == {pid}


@pytest.mark.parametrize("damaged", [False, True])
def test_a_file_that_changes_while_it_is_read_is_left_for_the_next_scan(pending, db, monkeypatch, damaged):
    lib, pid = pending, pending.ids()["003.jpg"]
    real = imaging.load

    def load(path, *a, **kw):
        li = real(path, *a, **kw)
        if str(path).endswith("003.jpg"):
            _picture(lib.root / "003.jpg", 200, date=1_600_005_000)
            if damaged:
                raise ValueError("half a picture")
        return li

    with monkeypatch.context() as m:
        m.setattr(imaging, "load", load)
        assert _analyze(db) == 11
    assert _facts(db, pid) == (0, None, None, None) and not config.thumb_path(pid).exists()


def test_new_and_edited_photos_are_analyzed(pending, db):
    lib, pid = pending, pending.ids()["003.jpg"]
    db.x("UPDATE photos SET fp=NULL WHERE id=?", (lib.ids()["004.jpg"],))  # as very old libraries have
    assert _analyze(db) == 12
    before = _facts(db, pid)
    _picture(lib.root / "003.jpg", 200, date=1_600_005_000)
    assert scanner.sync_files(db, _quiet, _never) == 1 and _analyze(db) == 1
    assert _facts(db, pid)[:3] == (1, None, 320) and _facts(db, pid) != before


def test_a_photo_changed_in_place_with_the_same_size_and_date_is_analyzed(pending, db):
    lib, pid = pending, pending.ids()["003.jpg"]
    path = lib.root / "003.jpg"
    st, fp = path.stat(), db.one("SELECT fp FROM photos WHERE id=?", (pid,))[0]
    Image.new("RGB", (64, 48), "navy").save(path)
    assert path.stat().st_size < st.st_size
    path.write_bytes(path.read_bytes().ljust(st.st_size, b"\0"))
    os.utime(path, (st.st_atime, st.st_mtime))
    assert scanner.sync_files(db, _quiet, _never) == 0 and _analyze(db) == 12
    now = db.one("SELECT fp FROM photos WHERE id=?", (pid,))[0]
    assert _facts(db, pid)[:3] == (1, None, 64) and now != fp and now == imaging.fingerprint(str(path), st.st_size)


# ---- names, and files that can't be read ---------------------------------------------------------------------------
def test_a_renamed_photo_is_found_beside_another_one_with_its_old_name(lib):
    """The same name and size in another folder, as pictures without compression have, don't make it the same photo."""
    before = lib.ids()
    (lib.root / "000.jpg").rename(lib.root / "zoo.jpg")
    lib.content["trip/000.jpg"] = b"PHOTO 000.JPG"
    lib.write("trip/000.jpg")
    lib.scan()
    assert lib.ids()["zoo.jpg"] == before["000.jpg"] and not lib.deleted and len(lib.ids()) == 101


def test_a_file_that_cannot_be_read_now_is_left_for_later(lib, monkeypatch):
    before = lib.ids()
    lib.lose(range(60))
    lib.scan()
    lib.back([0])
    with monkeypatch.context() as m:
        m.setattr(imaging, "fingerprint", lambda *_a: "")
        lib.scan()
    assert lib.held() == (60, 100, False) and lib.ids() == before
    lib.scan()
    assert lib.held() == (59, 100, False) and lib.ids() == before


def test_looking_at_what_came_back_goes_on_after_a_stop(lib, monkeypatch):
    lib.lose(range(60))
    lib.scan()
    lib.back(range(60))
    read, real = [], imaging.fingerprint
    monkeypatch.setattr(imaging, "fingerprint", lambda p, s: read.append(p) or real(p, s))
    with pytest.raises(scanner.Cancelled):
        lib.scan(lambda: len(read) >= 40)
    assert lib.held() == (20, 100, False)
    lib.scan()
    assert lib.held() is None and len(read) == 60 and not lib.deleted


def test_a_name_in_other_upper_and_lower_case(lib, db, monkeypatch):
    """On Windows "000.JPG" is what is opened for "000.jpg": the kept row must let go of the name."""
    before = lib.ids()
    lib.lose(range(60))
    (lib.root / "000.JPG").write_bytes(b"another photo")
    monkeypatch.setattr(scanner.os.path, "normcase", str.lower)
    lib.scan()
    assert lib.held() == (60, 101, False)
    assert lib.ids()["?000.jpg"] == before["000.jpg"] and "000.JPG" in lib.ids()
    (lib.root / "001.JPG").write_bytes(b"one more")   # after the photo is kept already
    lib.scan()
    assert lib.held() == (60, 102, False) and lib.ids()["?001.jpg"] == before["001.jpg"]


def test_a_different_file_that_turns_up_during_the_scan_does_not_get_the_row(lib, monkeypatch):
    before = lib.ids()
    lib.lose(range(3))
    lib.write("new.jpg")
    real = imaging.fingerprint

    def fingerprint(path, size):
        if path.endswith("new.jpg"):
            (lib.root / "000.jpg").write_bytes(b"something else entirely")
        return real(path, size)

    monkeypatch.setattr(imaging, "fingerprint", fingerprint)
    lib.scan()
    assert sorted(lib.deleted) == [before["001.jpg"], before["002.jpg"]]
    lib.scan()
    assert lib.ids()["?000.jpg"] == before["000.jpg"] and "000.jpg" in lib.ids()


def test_everything_else_takes_a_row_without_a_name_for_a_missing_photo(db, tmp_path):
    lib = Library(db, tmp_path / "pics", 30)
    pid = lib.ids()["000.jpg"]
    db.set_favorite([pid])
    lib.lose(range(30))
    lib.scan()
    lib.content["000.jpg"] = b"another photo"
    lib.back([0])
    lib.scan()
    ph = db.photo(pid)
    assert os.path.basename(ph.path) == "000.jpg" and not os.path.exists(ph.path) and not ph.is_video
    assert ph.path.startswith(str(lib.root) + os.sep) and "?" in ph.path  # no file on Windows can have that
    for keep in (True, False):
        got = transfer.transfer_photos(db, [pid], str(tmp_path / "out"), keep)
        assert got.skipped == 1 and not os.listdir(tmp_path / "out")
    side = xmp.write_sidecars(db, ("photos", [pid]))
    assert side.written == 0 and not [p for p in lib.root.iterdir() if p.suffix == ".xmp"]
    mom = db.create_person("Mom")
    _tagged_face(db, pid, mom)
    export.export_family_tree(db, mom, str(tmp_path / "family"))
    assert not [f for _, _, files in os.walk(tmp_path / "family") for f in files if f == "000.jpg"]
    shutil.rmtree(tmp_path / "family")
    db.add_folder(str(tmp_path))      # a folder around it
    lib.fid = db.one("SELECT id FROM folders")[0]
    lib.scan()
    assert pid in lib.ids().values() and [h.missing for h in scanner.held_folders(db)] == [30]


def test_the_name_without_the_mark():
    path = os.path.join(os.sep + "pics", "a", "IMG_1.jpg")
    parked = scanner.parked(path, 12)
    assert parked != path and scanner.unparked(parked) == path and scanner.unparked(path) == path
    assert scanner.parked(parked, 12) == parked and scanner.unparked(os.path.join(".missing?12", "a.jpg")) == "a.jpg"


# ---- what isn't a loss ---------------------------------------------------------------------------------------------
def test_clips_that_are_left_out_are_no_loss(db, tmp_path, monkeypatch):
    """The files are there: the clips beside Live Photos only stop being shown as videos."""
    lib = Library(db, tmp_path / "pics", 0)
    lib.write(*(f"{i:03d}.mov" for i in range(60)))
    monkeypatch.setattr(video, "is_video_file", lambda p: True)
    monkeypatch.setattr(video, "read_mp4", lambda p: type("Info", (), {"duration_ms": 2000})())
    lib.scan()
    assert len(lib.ids()) == 60
    lib.write(*(f"{i:03d}.jpg" for i in range(60)))
    lib.scan()
    assert set(lib.ids()) == {f"{i:03d}.jpg" for i in range(60)} and lib.held() is None


def _damaged_videos(db, tmp_path, n, favourites):
    lib = Library(db, tmp_path / "pics", 0)
    for i in range(n):
        lib.content[f"{i:03d}.mts"] = (b"\x47" + b"a" * 187) * 2 + b"%d" % i
    lib.write(*lib.content, *(f"{i:03d}.jpg" for i in range(60)))
    lib.scan()
    assert len(lib.ids()) == n + 60
    db.set_favorite([lib.ids()[f"{i:03d}.mts"] for i in range(favourites)])
    for i in range(n):
        (lib.root / f"{i:03d}.mts").write_bytes(b"\0" * 377)
    return lib


@pytest.mark.parametrize("favourites, held", [(60, 60), (55, 55), (12, None), (0, None)])
def test_damaged_videos_with_work_of_the_user_are_a_loss(db, tmp_path, favourites, held):
    """A file that isn't a video any more is left out. What the user did with it would go with its row."""
    lib = _damaged_videos(db, tmp_path, 60, favourites)
    before = lib.ids()
    for _ in range(2):
        lib.scan()
        assert (lib.held() and lib.held()[0]) == held
        assert len(db.favorite_ids()) == (held or 0)
    if held:
        lib.write(*(f"{i:03d}.mts" for i in range(60)))
        lib.scan()
        assert lib.held() is None and db.favorite_ids() == {before[f"{i:03d}.mts"] for i in range(favourites)}


def test_rulzs_own_pictures_are_no_loss(db, tmp_path, data_dir):
    """The library folder holds the data folder: what an older version took in from there goes without a question."""
    assert {backup.WORK, backup.STAGED} <= set(scanner.OWN_FOLDERS)
    own = ["thumbs/01/1.jpg", "faces/01/1.jpg", "undo/x/1.jpg", f"{backup.STAGED}/faces/01/1.jpg",
           f"{backup.WORK}/1.jpg", "before-restore-2026-12-24 1530/thumbs/01/1.jpg"]
    lib = Library(db, tmp_path, 3)
    for sub in own:
        p = data_dir / sub
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"own " + sub.encode())
    lib.scan()
    assert len(lib.ids()) == 3  # none is taken in
    for sub in own:
        for i in range(20):
            db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, faces_done) VALUES(?,?,1,1,'x',1)",
                 (lib.fid, str(data_dir / sub).replace("1.jpg", f"{i}.jpg")))
    lib.scan()
    assert len(lib.ids()) == 3 and lib.held() is None and len(lib.deleted) == 120


# ---- the last look before the question -----------------------------------------------------------------------------
def test_the_last_look_is_cheap_when_whole_folders_are_gone(db, tmp_path, monkeypatch):
    lib = Library(db, tmp_path / "pics", 5)
    lib.write(*(f"trip/{d}/{i}.jpg" for d in range(5) for i in range(100)))
    lib.scan()
    shutil.rmtree(lib.root / "trip")
    asked, real, isfile = [], os.scandir, os.path.isfile
    monkeypatch.setattr(scanner.os, "scandir", lambda p: asked.append(p) or real(p))
    monkeypatch.setattr(scanner.os.path, "isfile", lambda p: asked.append(p) or isfile(p))
    lib.scan()
    assert lib.held() == (500, 505, False) and len(asked) < 10


def test_the_last_look_can_be_stopped(db, tmp_path):
    lib = Library(db, tmp_path / "pics", 0)
    lib.write(*(f"{d}/{i}.jpg" for d in range(30) for i in range(5)))
    lib.scan()
    for d in range(30):
        for i in range(5):
            (lib.root / f"{d}/{i}.jpg").unlink()
    said = []

    def progress(_n, _total, text):
        said.append(text)

    with pytest.raises(scanner.Cancelled):
        scanner.sync_files(db, progress, lambda: any("missing" in t for t in said))
    assert len(lib.ids()) == 150 and lib.held() is None
    lib.scan()
    assert lib.held() == (150, 150, False)


def test_a_folder_that_goes_away_during_the_scan_is_no_loss(lib, tmp_path, monkeypatch):
    lib.lose(range(5))
    lib.write("new.jpg")
    real = imaging.fingerprint

    def fingerprint(path, size):
        got = real(path, size)
        if lib.root.exists():
            lib.root.rename(tmp_path / "away")
        return got

    monkeypatch.setattr(imaging, "fingerprint", fingerprint)
    lib.scan()
    assert not lib.deleted and len(lib.ids()) == 101


def test_a_photo_on_its_way_to_the_recycle_bin_is_left_to_that(lib, db, monkeypatch):
    pid = lib.ids()["000.jpg"]
    monkeypatch.setattr(recycle, "recover_guards", lambda _db: {pid})
    lib.lose(range(100))
    lib.scan()
    assert lib.held() == (99, 100, False) and len(lib.ids()) == 100


# ---- the message ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lost, text", [(range(60), "60 missing photos"), ([0], None)])
def test_the_closing_message_says_what_was_kept(lib, db, lost, text):
    class NoFaces:
        body = None

        def detect(self, _bgr):
            return []

    lib.lose(lost)
    msg = scanner.full_scan(db, NoFaces(), _quiet, lambda: None, _never)
    if text:
        assert text in msg and "kept" in msg
    else:
        assert "missing" not in msg


def test_a_lost_test_library_is_noticed_by_the_next_start(lib, db):
    """The state is in the library itself, not in memory."""
    lib.lose(range(100))
    lib.scan()
    again = Database()
    try:
        assert [h.missing for h in scanner.held_folders(again)] == [100]
    finally:
        again.close()
