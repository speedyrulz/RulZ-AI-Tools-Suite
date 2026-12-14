"""Favourites and albums in the library: the upgrade of an older library, the data calls, the search words, and
that they survive what the scanner and Copy to folder do to a photo's row."""
import os
import sqlite3

import numpy as np
import pytest
from PIL import Image

from rulz import config, scanner, search, transfer
from rulz.db import AlbumGone, AlbumNameTaken, Database
from rulz.faces import DetectedFace, FaceAttrs


def _never():
    return False


# What a library made by 1.8.0 looks like: no favourites, no albums, and (older still) no face attributes.
OLD_SCHEMA = """
CREATE TABLE folders(id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, added_at REAL);
CREATE TABLE photos(id INTEGER PRIMARY KEY, folder_id INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    path TEXT UNIQUE NOT NULL, size INTEGER, mtime REAL, fp TEXT, width INTEGER, height INTEGER, taken_at REAL,
    faces_done INTEGER NOT NULL DEFAULT 0, error TEXT);
CREATE TABLE people(id INTEGER PRIMARY KEY, name TEXT, cover_face_id INTEGER, hidden INTEGER NOT NULL DEFAULT 0,
    created_at REAL);
CREATE TABLE faces(id INTEGER PRIMARY KEY, photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x REAL, y REAL, w REAL, h REAL, score REAL, embedding BLOB,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL, assigned_by TEXT,
    ignored INTEGER NOT NULL DEFAULT 0, manual INTEGER NOT NULL DEFAULT 0);
CREATE TABLE rejections(face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE, PRIMARY KEY(face_id, person_id));
CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT);
INSERT INTO folders VALUES(1, 'C:\\pics', 0);
INSERT INTO photos(id, folder_id, path, size, mtime, fp, width, height, taken_at, faces_done)
    VALUES(1, 1, 'C:\\pics\\a.jpg', 10, 1, 'fa', 100, 80, 1560000000, 1),
          (2, 1, 'C:\\pics\\b.jpg', 11, 2, 'fb', 100, 80, 1570000000, 1);
INSERT INTO people(id, name, cover_face_id, created_at) VALUES(1, 'Mom', 1, 0);
INSERT INTO faces(id, photo_id, x, y, w, h, score, person_id, assigned_by) VALUES(1, 1, .1, .1, .2, .2, .9, 1, 'user');
INSERT INTO settings VALUES('match_threshold', '0.35');
"""


def _old_library(path):
    conn = sqlite3.connect(path)
    conn.executescript(OLD_SCHEMA)
    conn.commit()
    conn.close()


def _columns(db, table):
    return {r[1] for r in db.q(f"PRAGMA table_info({table})")}


def test_a_library_from_1_8_0_opens_and_upgrades_without_losing_anything(tmp_path):
    path = tmp_path / "old.db"
    _old_library(path)
    db = Database(path)
    try:
        assert "favorite" in _columns(db, "photos") and "expression" in _columns(db, "faces")
        assert {"albums", "album_photos"} <= {r[0] for r in db.q("SELECT name FROM sqlite_master WHERE type='table'")}
        assert [(p.id, p.path, p.favorite) for p in db.photos()] == [(2, "C:\\pics\\b.jpg", False),
                                                                    (1, "C:\\pics\\a.jpg", False)]
        assert db.person(1).name == "Mom" and db.face(1).person_id == 1
        assert db.get_setting("match_threshold") == "0.35"
        # faces from before expressions and poses existed are still flagged for the one-time analysis
        assert db.one("SELECT attrs_done, body_done FROM faces WHERE id=1")[:] == (0, 0)
        assert db.albums() == [] and db.favorite_ids() == set()
        index_names = {r[1] for r in db.q("PRAGMA index_list(photos)")} | {r[1] for r in db.q("PRAGMA index_list(album_photos)")}
        assert {"ix_photos_favorite", "ix_album_photos_photo"} <= index_names
        assert any(r[1] == "ix_faces_photo_ignored_person" for r in db.q("PRAGMA index_list(faces)"))
        # and it works as a 1.9.0 library from here on
        db.set_favorite([1])
        album = db.create_album("Trip")
        db.add_to_album(album, [1, 2])
        assert db.favorite_ids() == {1} and db.album_photo_ids(album) == {1, 2}
    finally:
        db.close()
    again = Database(path)  # opening it again changes nothing and does not fail
    try:
        assert again.favorite_ids() == {1} and [a.name for a in again.albums()] == ["Trip"]
    finally:
        again.close()


def test_a_second_opener_that_loses_the_race_for_a_column_is_fine(tmp_path):
    """The window and the scanner open the library at the same moment: the other one may have added the column."""
    path = tmp_path / "old.db"
    _old_library(path)
    Database(path).close()  # the columns now exist

    class Lying:  # says no column exists, as a connection that looked just before the other one added them
        def __init__(self, conn):
            self.c = conn

        def execute(self, sql, *a):
            if sql.startswith("PRAGMA table_info"):
                return self.c.execute("SELECT 0, 'nothing'")
            return self.c.execute(sql, *a)

        def executescript(self, sql):
            return self.c.executescript(sql)

    db = Database(path)
    real = db.conn
    db.conn = Lying(real)
    db._migrate()  # every ALTER says "duplicate column name": ignored
    db.conn = real
    db.close()


def test_a_migration_that_fails_for_another_reason_is_not_hidden(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    _old_library(path)
    from rulz import db as dbmod

    monkeypatch.setattr(dbmod, "COLUMN_MIGRATIONS", [("faces", "oops", "NOT A TYPE ((")])
    with pytest.raises(sqlite3.OperationalError):
        Database(path)


def test_a_new_library_has_the_same_shape_as_an_upgraded_one(tmp_path, db):
    old = tmp_path / "old.db"
    _old_library(old)
    up = Database(old)
    try:
        for table in ("photos", "faces", "albums", "album_photos"):
            assert _columns(db, table) == _columns(up, table)
    finally:
        up.close()


# ---- the data calls ---------------------------------------------------------------------------------------
def _photos(db, n, start=1.6e9):
    db.x("INSERT OR IGNORE INTO folders(id, path) VALUES(1, 'x')")
    return [db.x("INSERT INTO photos(folder_id, path, fp, taken_at, faces_done) VALUES(1,?,?,?,1)",
                 (f"x\\{i}.jpg", f"fp{i}", start + i * 1000)).lastrowid for i in range(n)]


def test_favourites_toggle_on_one_or_many(db):
    a, b, c = _photos(db, 3)
    assert db.toggle_favorites([a]) is True and db.favorite_ids() == {a}
    assert db.toggle_favorites([a, b]) is True  # one is not yet: all of them become favourites
    assert db.favorite_ids() == {a, b}
    assert db.toggle_favorites([a, b]) is False  # all already are: take them off
    assert db.favorite_ids() == set()
    assert db.photo(c).favorite is False
    db.set_favorite([c])
    assert db.photo(c).favorite is True and [p.favorite for p in db.photos()] == [True, False, False]


def test_favourites_of_a_deleted_photo_are_gone_and_unknown_ids_are_ignored(db):
    a, b = _photos(db, 2)
    assert db.toggle_favorites([a, 999]) is True  # 999 is not a photo: counted as nothing
    db.delete_photos([a])
    assert db.favorite_ids() == set()


def test_album_names_are_unique_ignoring_case_and_extra_spaces(db):
    first = db.create_album("  Wedding  Day ")
    assert db.album(first).name == "Wedding Day"
    for same in ("wedding day", "WEDDING   DAY"):
        with pytest.raises(AlbumNameTaken):
            db.create_album(same)
    with pytest.raises(ValueError):
        db.create_album("   ")
    other = db.create_album("Trip")
    with pytest.raises(AlbumNameTaken):
        db.rename_album(other, "wedding day")
    db.rename_album(first, "WEDDING DAY")  # only the case changes: the same album
    assert db.album(first).name == "WEDDING DAY"
    assert db.album_by_name("wedding day").id == first and db.album_by_name("Åre") is None
    assert db.album_by_name("") is None
    with pytest.raises(AlbumGone):
        db.rename_album(999, "x")


def test_adding_a_photo_twice_is_a_no_op_and_unknown_photos_are_skipped(db):
    a, b, c = _photos(db, 3)
    album = db.create_album("Trip")
    assert db.add_to_album(album, [a, b, a]) == 2
    assert db.add_to_album(album, [b, c, 999]) == 1
    assert db.add_to_album(album, [a, b, c]) == 0
    assert db.album_photo_ids(album) == {a, b, c} and db.album(album).photo_count == 3
    with pytest.raises(AlbumGone):
        db.add_to_album(999, [a])


def test_a_photo_can_be_in_several_albums(db):
    a, = _photos(db, 1)
    one, two = db.create_album("One"), db.create_album("Two")
    db.add_to_album(one, [a])
    db.add_to_album(two, [a])
    assert [x.photo_count for x in db.albums()] == [1, 1]


def test_album_photos_are_newest_first_and_the_cover_defaults_to_the_newest(db):
    a, b, c = _photos(db, 3)  # a oldest
    album = db.create_album("Trip")
    assert db.album(album).cover_photo_id is None and db.album(album).photo_count == 0
    db.add_to_album(album, [a, b, c])
    assert [p.id for p in db.album_photos(album)] == [c, b, a]
    cover = db.album(album)
    assert cover.cover_photo_id == c and cover.cover_path == "x\\2.jpg"
    db.set_album_cover(album, a)
    assert db.album(album).cover_photo_id == a
    db.set_album_cover(album, 999)  # not a photo of the album: ignored
    assert db.album(album).cover_photo_id == a


def test_a_cover_that_leaves_the_album_or_the_library_gives_way_to_the_newest(db):
    a, b, c = _photos(db, 3)
    album = db.create_album("Trip")
    db.add_to_album(album, [a, b, c])
    db.set_album_cover(album, a)
    db.remove_from_album(album, [a])
    assert db.album(album).cover_photo_id == c and db.album_photo_ids(album) == {b, c}
    assert db.photo(a) is not None  # removing it from an album leaves it in the library
    db.set_album_cover(album, b)
    db.delete_photos([b])
    assert db.album(album).cover_photo_id == c and db.album(album).photo_count == 1
    assert db.one("SELECT cover_photo_id FROM albums WHERE id=?", (album,))[0] is None


def test_deleting_an_album_leaves_the_photos_and_their_files(db, tmp_path):
    files = []
    db.x("INSERT INTO folders(id, path) VALUES(1, ?)", (str(tmp_path),))
    ids = []
    for i in range(3):
        f = tmp_path / f"{i}.jpg"
        Image.new("RGB", (8, 8), (i, 0, 0)).save(f)
        files.append(f)
        ids.append(db.x("INSERT INTO photos(folder_id, path, fp, faces_done) VALUES(1,?,?,1)",
                        (str(f), f"fp{i}")).lastrowid)
    album, other = db.create_album("Trip"), db.create_album("Other")
    db.add_to_album(album, ids)
    db.add_to_album(other, ids[:1])
    db.set_favorite(ids[:1])
    db.delete_album(album)
    assert db.album(album) is None and db.one("SELECT COUNT(*) FROM album_photos WHERE album_id=?", (album,))[0] == 0
    assert db.album_photo_ids(other) == {ids[0]}  # another album is untouched
    assert [p.id for p in db.photos()] == sorted(ids, reverse=True)
    assert all(f.exists() for f in files) and db.favorite_ids() == {ids[0]}


def test_deleting_photos_removes_them_from_albums(db):
    a, b = _photos(db, 2)
    album = db.create_album("Trip")
    db.add_to_album(album, [a, b])
    db.delete_photos([a])
    assert db.album_photo_ids(album) == {b}
    assert db.one("SELECT COUNT(*) FROM album_photos WHERE photo_id=?", (a,))[0] == 0


def test_removing_a_library_folder_cleans_up_albums_too(db, tmp_path):
    folder = tmp_path / "f"
    db.add_folder(str(folder))
    fid = db.folders()[0]["id"]
    pid = db.x("INSERT INTO photos(folder_id, path, fp, faces_done) VALUES(?,?, 'x', 1)",
               (fid, str(folder / "a.jpg"))).lastrowid
    album = db.create_album("Trip")
    db.add_to_album(album, [pid])
    db.remove_folder(fid)
    assert db.album(album).photo_count == 0 and db.albums()[0].name == "Trip"


# ---- search words -----------------------------------------------------------------------------------------
def _person(db, name):
    return db.x("INSERT INTO people(name, created_at) VALUES(?,0)", (name,)).lastrowid


def _face(db, photo, person):
    db.x("INSERT INTO faces(photo_id, person_id, attrs_done, body_done, score) VALUES(?,?,1,1,0.9)", (photo, person))


@pytest.mark.parametrize("word", ["favourites", "favorites", "favourite", "favorite", "Favourites", "FAVORITE"])
def test_searching_favourites(db, word):
    a, b, c = _photos(db, 3)
    db.set_favorite([a, c])
    assert search.search(db, word).photo_ids == {a, c}


def test_favourites_with_people_dates_and_albums(db):
    a, b, c = _photos(db, 3)
    mom = _person(db, "Mom")
    for p in (a, b):
        _face(db, p, mom)
    db.set_favorite([a, c])
    album = db.create_album("Trip")
    db.add_to_album(album, [a, b])
    assert search.search(db, "Mom, favourites").photo_ids == {a}
    assert search.search(db, "favourites, album:Trip").photo_ids == {a}
    assert search.search(db, "favourites 2020").photo_ids == {a, c}  # taken in September 2020
    assert search.search(db, "favourites 2019").photo_ids == set()


def test_no_favourites_says_how_to_make_one(db):
    _photos(db, 2)
    r = search.search(db, "favourites")
    assert r.photo_ids == set() and "press H" in r.hint and r.problem is None


def test_a_tag_called_favourites_loses_to_the_real_favourites(db):
    a, b = _photos(db, 2)
    db.ai_save_tags([(b, "fp1", ["favourites", "sunset"], "m")])
    db.set_favorite([a])
    assert search.search(db, "favourites").photo_ids == {a}
    assert search.search(db, "“favourites”").photo_ids == {b}  # in quotes it is the tag


def test_a_person_called_favourites_beats_the_word(db):
    a, b = _photos(db, 2)
    who = _person(db, "Favourites")
    _face(db, b, who)
    db.set_favorite([a])
    assert search.search(db, "favourites").photo_ids == {b}


@pytest.mark.parametrize("text", ["album:Wedding", "ALBUM:wedding", 'album:"Wedding"', "album: wedding",
                                  "album:“Wedding”"])
def test_searching_an_album_by_name(db, text):
    a, b, c = _photos(db, 3)
    album = db.create_album("Wedding")
    db.add_to_album(album, [a, b])
    db.create_album("Wedding day")
    assert search.search(db, text).photo_ids == {a, b}


def test_album_names_with_spaces_commas_and_words_like_and(db):
    a, b, c = _photos(db, 3)
    for name, ids in (("Grandma's 90th", [a]), ("Rock and Roll", [b]), ("A, B", [c])):
        db.add_to_album(db.create_album(name), ids)
    assert search.search(db, 'album:"Grandma\'s 90th"').photo_ids == {a}
    assert search.search(db, "album:Grandma's 90th").photo_ids == {a}
    assert search.search(db, 'album:"Rock and Roll"').photo_ids == {b}
    assert search.search(db, "album:Rock and Roll").photo_ids == {b}
    assert search.search(db, 'album:"A, B"').photo_ids == {c}


def test_an_album_combines_with_people_and_expressions(db):
    a, b, c = _photos(db, 3)
    mom, dad = _person(db, "Mom"), _person(db, "Dad")
    for p in (a, b):
        _face(db, p, mom)
    _face(db, a, dad)
    album = db.create_album("Wedding")
    db.add_to_album(album, [a, b, c])
    assert search.search(db, "Mom, album:Wedding").photo_ids == {a, b}
    assert search.search(db, "album:Wedding, Dad").photo_ids == {a}
    assert search.search(db, "Mom album:Wedding").photo_ids == {a, b}
    assert search.search(db, "Mom, Dad, album:Wedding").photo_ids == {a}


def test_an_unknown_album_says_so_and_finds_nothing(db):
    _photos(db, 1)
    r = search.search(db, "album:Nope")
    assert r.photo_ids == set() and "Nope" in r.problem
    db.create_album("Empty")
    assert search.search(db, "album:empty").photo_ids == set()


def test_a_person_called_album_something_is_not_confused(db):
    a, b = _photos(db, 2)
    who = _person(db, "Albumina")
    _face(db, a, who)
    assert search.search(db, "Albumina").photo_ids == {a}


# ---- they survive what the scanner and Copy to folder do ---------------------------------------------------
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


def _id(db, path):
    return db.one("SELECT id FROM photos WHERE path=?", (str(path),))[0]


def _marked(db, pid):
    """Favourite and put the photo in an album; returns the album id."""
    db.set_favorite([pid])
    album = db.create_album("Keep")
    db.add_to_album(album, [pid])
    db.set_album_cover(album, pid)
    return album


def _still_marked(db, pid, album):
    return (db.photo(pid) is not None and db.photo(pid).favorite and db.album_photo_ids(album) == {pid}
            and db.album(album).cover_photo_id == pid)


def test_a_changed_file_that_is_analyzed_again_keeps_its_favourite_and_albums(db, tmp_path):
    a = tmp_path / "a"
    path = _photo(a, "x.jpg", 10)
    db.add_folder(str(a))
    _scan(db)
    pid = _id(db, path)
    album = _marked(db, pid)
    path.write_bytes(path.read_bytes() + b"metadata")  # a rating written into the file: new bytes, same picture
    assert scanner.sync_files(db, lambda *x: None, _never) == 1
    assert db.one("SELECT faces_done FROM photos WHERE id=?", (pid,))[0] == 0  # it is analyzed again
    _scan(db)
    assert _id(db, path) == pid and _still_marked(db, pid, album)
    Image.new("RGB", (64, 48), (200, 1, 1)).save(path)  # a new picture entirely
    _scan(db)
    assert _id(db, path) == pid and _still_marked(db, pid, album)


def test_a_file_moved_or_renamed_inside_a_library_folder_keeps_them(db, tmp_path):
    a = tmp_path / "a"
    path = _photo(a, "x.jpg", 10)
    db.add_folder(str(a))
    _scan(db)
    pid = _id(db, path)
    album = _marked(db, pid)
    (a / "Trip").mkdir()
    os.replace(path, a / "Trip" / "renamed.jpg")  # Explorer: the scan finds it again by its fingerprint
    _scan(db)
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 1
    assert _id(db, a / "Trip" / "renamed.jpg") == pid and _still_marked(db, pid, album)


def test_a_file_moved_to_another_library_folder_in_explorer_is_a_new_photo(db, tmp_path):
    """Like names and tags (README): a move between library folders in Explorer counts as a deletion plus a new
    photo, so the favourite and the albums go with the old row. Copy to folder… is the way that keeps them."""
    a, b = tmp_path / "a", tmp_path / "b"
    path = _photo(a, "x.jpg", 10)
    b.mkdir()
    db.add_folder(str(a))
    db.add_folder(str(b))
    _scan(db)
    pid = _id(db, path)
    album = _marked(db, pid)
    os.replace(path, b / "x.jpg")
    _scan(db)
    new = _id(db, b / "x.jpg")
    assert new != pid or not db.photo(new).favorite
    assert db.album(album).photo_count == 0 and db.favorite_ids() == set()


def test_a_move_with_copy_to_folder_keeps_them(db, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    path = _photo(a, "x.jpg", 10)
    b.mkdir()
    db.add_folder(str(a))
    db.add_folder(str(b))
    _scan(db)
    pid = _id(db, path)
    album = _marked(db, pid)
    res = transfer.transfer_photos(db, [pid], str(b), False)
    assert (res.moved, res.problems) == (1, [])
    assert _still_marked(db, pid, album)
    _scan(db)  # and the scan that follows agrees
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 1 and _still_marked(db, pid, album)
    assert db.one("SELECT path FROM photos WHERE id=?", (pid,))[0] == str(b / "x.jpg")


def test_a_move_into_a_subfolder_and_a_copy_keep_the_originals_marks(db, tmp_path):
    a = tmp_path / "a"
    path = _photo(a, "x.jpg", 10)
    (a / "Trip").mkdir()
    db.add_folder(str(a))
    _scan(db)
    pid = _id(db, path)
    album = _marked(db, pid)
    transfer.transfer_photos(db, [pid], str(a / "Trip"), False)
    assert _still_marked(db, pid, album)
    transfer.transfer_photos(db, [pid], str(a), True)  # a copy: the next scan adds a new, unmarked photo
    _scan(db)
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 2
    assert db.favorite_ids() == {pid} and db.album_photo_ids(album) == {pid}


def test_a_move_out_of_the_library_takes_the_photo_out_of_albums(db, tmp_path):
    a = tmp_path / "a"
    path = _photo(a, "x.jpg", 10)
    db.add_folder(str(a))
    _scan(db)
    pid = _id(db, path)
    album = _marked(db, pid)
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "elsewhere"), False)
    assert res.moved == 1 and (tmp_path / "elsewhere" / "x.jpg").exists()
    assert db.album(album).photo_count == 0 and db.favorite_ids() == set()
    assert db.one("SELECT COUNT(*) FROM album_photos")[0] == 0


def test_a_photo_deleted_in_explorer_leaves_its_albums_on_the_next_scan(db, tmp_path):
    a = tmp_path / "a"
    path = _photo(a, "x.jpg", 10)
    keep = _photo(a, "y.jpg", 99)
    db.add_folder(str(a))
    _scan(db)
    pid, kid = _id(db, path), _id(db, keep)
    album = _marked(db, pid)
    db.add_to_album(album, [kid])
    path.unlink()
    _scan(db)
    assert db.album_photo_ids(album) == {kid} and db.album(album).cover_photo_id == kid
