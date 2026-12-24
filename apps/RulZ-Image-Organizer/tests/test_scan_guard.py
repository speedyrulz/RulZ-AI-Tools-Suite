"""The scan guard: a scan that finds a large part of a library folder gone keeps those photos and asks first."""
import json
import os
import sqlite3
from dataclasses import astuple

import pytest

from rulz import recycle, scanner, video
from rulz.db import Database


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

    def back(self, numbers):
        self.write(*(f"{i:03d}.jpg" for i in numbers))

    def scan(self, should_stop=_never):
        n = scanner.sync_files(self.db, _quiet, should_stop, lambda photos, faces: self.deleted.extend(photos))
        self.db.x("UPDATE photos SET faces_done=1")
        return n

    def ids(self) -> dict[str, int]:
        return {os.path.relpath(r["path"], self.root).replace(os.sep, "/"): r["id"]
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
    from test_scanner import _tagged_face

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


def test_renumbered_after_a_large_loss_waits(lib, db):
    before = lib.ids()
    _renumber(lib, 50)
    for _ in range(2):
        lib.scan()
        assert not lib.deleted and lib.held() == (50, 100, False)
        assert lib.ids() == before  # no row is on the wrong photo: nothing was moved half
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
        assert not lib.deleted and lib.held() == (1, 100, False) and lib.ids() == before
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
    lib.scan()
    assert len(lib.deleted) == 30 and lib.held()[0] == 30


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
