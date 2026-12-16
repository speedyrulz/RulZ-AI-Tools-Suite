"""Videos in the rest of the library (2.0.0): what leaves them out, grouping (videos never change how the faces in
photos are grouped), people together, search, and copying them."""
import csv
import os
import shutil
import sqlite3

import numpy as np
import pytest
from PIL import Image

import test_video as kit
from old_schemas import ORIGINAL, V1_8_0, V1_9_0, V1_10_0, V1_11_0, V1_14_0
from rulz import clustering, config, duplicates, export, places, scanner, search, transfer, video, xmp
from rulz.ai.jobs import ONLY_VIDEOS, AIController, Job
from rulz.db import Database
from rulz.faces import DetectedFace, FaceAttrs
from test_video_scan import FakeEngine, appearances, flickering, photo, row, scan, sync
from test_upgrade_ids import make_old_library


@pytest.fixture
def lib(db, tmp_path):
    folder = tmp_path / "pics"
    folder.mkdir()
    db.add_folder(str(folder))
    return folder


def listing(folder):
    return sorted((e.name, e.stat().st_size, e.stat().st_mtime_ns) for e in os.scandir(folder))


# ---- the guard test ------------------------------------------------------------------------------------------------
def test_nothing_that_leaves_videos_out_ever_takes_one(db, lib, tmp_path):
    """Two identical videos that are read, with a face the user named, marked as favourites: the best candidates there
    are for everything that must not touch them. Beside them two photos of the same person, for which it all works."""
    clips = lib / "clips"
    clips.mkdir()
    flickering(clips / "birthday.mp4", [(20, "red")])
    shutil.copy2(clips / "birthday.mp4", clips / "birthday copy.mp4")
    Image.fromarray(kit.picture("red", "", size=(800, 600))[:, :, ::-1]).save(lib / "one.png")
    shutil.copy2(lib / "one.png", lib / "two.png")
    sync(db)
    scanner.process_pending(db, lambda *a: None, lambda: None, lambda: False, FakeEngine)
    scan(db)
    videos = [row(db, n)["id"] for n in ("birthday.mp4", "birthday copy.mp4")]
    photos = [row(db, n)["id"] for n in ("one.png", "two.png")]
    everything = videos + photos
    assert all(row(db, n)["faces_done"] for n in ("birthday.mp4", "birthday copy.mp4"))
    mom = db.create_person("Mom")
    db.assign_faces([f.id for p in everything for f in db.faces_in_photo(p)], mom)
    db.set_favorite(everything)
    db.x("UPDATE people SET cover_face_id=? WHERE id=?", (db.faces_in_photo(videos[0])[0].id, mom))
    before = listing(clips)

    # duplicates: not found, not waited for, not removed even when asked to
    found = duplicates.find(db)
    assert [sorted(m.id for m in g.members) for g in found.identical] == [photos] and not found.alike
    db.x("UPDATE photos SET meta_done=0, faces_done=0 WHERE kind=1")
    assert duplicates.pending_details(db) == 0
    db.x("UPDATE photos SET meta_done=1, faces_done=1 WHERE kind=1")
    a, b = (db.one("SELECT * FROM photos WHERE id=?", (i,)) for i in videos)
    version = [(r["size"], r["mtime"], r["fp"]) for r in (a, b)]
    res = duplicates.remove_duplicates(db, [duplicates.Request(a["id"], a["path"], version[0], b["id"], b["path"],
                                                               version[1], duplicates.IDENTICAL)])
    assert res.removed == 0 and res.skipped == 1 and "videos" in res.problems[0][1]

    # sidecars, for the whole library and each way to choose
    for scope in (None, ("photos", everything), ("person", mom)):
        res = xmp.write_sidecars(db, scope)
        assert res.written + res.same == 2 and res.reasons == {"videos": 2} and not res.problems

    # what is given to the AI, and what is counted before
    look = db.ai_search_id("a cake", create=True)
    for ids in (None, everything):
        assert sorted(r[0] for r in db.ai_todo_tags(ids)) == sorted(photos) == \
            sorted(r[0] for r in db.ai_todo_tags(ids, True))
        assert sorted(r[0] for r in db.ai_todo_search(look, ids)) == sorted(photos)
        assert db.ai_todo_tags_count(ids) == db.ai_todo_search_count(look, ids) == 2
    assert db.ai_todo_tags(videos, True) == [] and db.ai_todo_tags_count(videos, True) == 0

    # the training set
    for crop in ("face", "photo"):
        assert export.count_training_faces(db, mom, crop=crop) == 2
        res = export.export_training_set(db, mom, str(tmp_path / crop), export.TrainingOptions(crop=crop))
        assert res.written == 2 and res.reasons == {"videos": 2} and "2 skipped (2 videos)" in res.summary()

    # the family tree: the videos are copied like photos, but the portrait is from a photo
    res = export.export_family_tree(db, mom, str(tmp_path / "family"))
    assert (res.written, res.videos, res.skipped, res.problems) == (4, 2, 0, [])
    assert "2 photos and 2 videos copied" in res.summary() and "portrait.jpg" in res.extras

    # Send to
    assert db.can_send_out([videos[0], photos[1], 999, videos[1], photos[0], photos[1]]) == [photos[1], photos[0]]
    assert db.can_send_out(videos) == []

    assert listing(clips) == before
    assert sorted(os.listdir(lib)) == ["clips", "one.png", "one.xmp", "two.png", "two.xmp"]


def test_the_ai_says_why_it_does_nothing_with_videos(db, lib):
    kit.make_video(lib / "a.mp4", [(4, "red")])
    scan(db)
    vid = row(db, "a.mp4")["id"]
    ai = AIController()
    assert ai._tag(db, Job("tag", [vid]), None, None, {"max_tags": 3, "tag_max_tokens": 9}) == ONLY_VIDEOS
    assert ai._look(db, Job("look", [vid], ["cake"]), None, None, {"look_max_tokens": 9}) == ONLY_VIDEOS


# ---- grouping ------------------------------------------------------------------------------------------------------
def add_photos(db, n, kind=0, start=1, fp=None):
    db.x("INSERT OR IGNORE INTO folders(id, path, added_at) VALUES(1, 'C:\\pics', 0)")
    for i in range(start, start + n):
        db.x("INSERT INTO photos(id, folder_id, path, size, fp, width, height, taken_at, faces_done, meta_done, kind) "
             "VALUES(?,1,?,10,?,1000,1000,?,1,1,?)", (i, f"C:\\pics\\{i}", fp or f"fp{i}", 1.5e9 + i, kind))


def add_face(db, photo_id, v, when=None, person=None, by=None, box=(0.1, 0.1, 0.2, 0.2), score=0.9):
    fid = db.insert_face(photo_id, DetectedFace(box, score, v, FaceAttrs()), when=when)
    if person or by:
        db.x("UPDATE faces SET person_id=?, assigned_by=? WHERE id=?", (person, by, fid))
    return fid


def partition(db, faces):
    """Which of these faces are together, and which have no one: as sets, whoever the people are."""
    who = dict(db.q("SELECT id, person_id FROM faces"))
    groups = {}
    for n, f in enumerate(faces):
        groups.setdefault(who[f], set()).add(n)
    alone = groups.pop(None, set())
    return sorted(map(sorted, groups.values())), alone


def test_videos_never_change_how_photo_faces_are_grouped(tmp_path, monkeypatch):
    """The same photos, with and without videos full of the same people, look-alikes in between and strangers; grouped
    again and again while photos and videos keep coming, and while the user names people."""
    results = []
    for with_videos in (False, True):
        monkeypatch.setenv("RULZ_DATA_DIR", str(tmp_path / f"data{with_videos}"))
        db = Database()
        rng, extra = np.random.default_rng(5), np.random.default_rng(6)
        people = rng.normal(size=(12, 128))

        def like(gen, who, spread):
            v = people[who] + gen.normal(size=128) * spread
            return (v / np.linalg.norm(v)).astype(np.float32)

        faces, steps, video_no = [], [], 5000
        for batch in range(4):
            add_photos(db, 60, start=1 + batch * 60)
            faces += [add_face(db, 1 + batch * 60 + i, like(rng, int(rng.integers(12)), float(rng.uniform(.5, 1.6))))
                      for i in range(60)]
            if with_videos:
                for _ in range(5):
                    add_photos(db, 1, kind=1, start=video_no)
                    for n in range(25):
                        a, b = extra.integers(12, size=2)
                        mixed = like(extra, a, 0.8) + like(extra, b, 0.8) * extra.uniform(0, 1)  # links two people
                        add_face(db, video_no, (mixed / np.linalg.norm(mixed)).astype(np.float32),
                                 (n * 9000, n * 9000, n * 9000 + 8000))
                    video_no += 1
            clustering.cluster(db)
            if batch == 1:  # the user names the biggest group of photos
                top = max(partition(db, faces)[0], key=lambda g: (len(g), g))
                db.rename_person(db.one("SELECT person_id FROM faces WHERE id=?", (faces[top[0]],))[0], "Mom")
            steps.append(partition(db, faces))
            if batch == 2:
                clustering.regroup(db)
                steps.append(partition(db, faces))
        if with_videos:
            assert db.one("SELECT COUNT(*) FROM faces WHERE from_ms IS NOT NULL AND person_id IS NOT NULL")[0] > 100
        db.close()
        results.append(steps)
    assert len(results[0][-1][0]) >= 8
    assert results[0] == results[1]


def owner(db, face_id):
    return db.one("SELECT person_id FROM faces WHERE id=?", (face_id,))[0]


def test_video_faces_go_to_the_people_there_are(db):
    add_photos(db, 3)
    add_photos(db, 1, kind=1, start=10)
    a, b = add_face(db, 1, kit.A), add_face(db, 2, kit.A)
    v = add_face(db, 10, kit.vec(1, 0.3), (0, 0, 2000))
    clustering.cluster(db)
    assert owner(db, a) == owner(db, b) == owner(db, v) is not None
    # one the user said no to stays out
    w = add_face(db, 10, kit.vec(1, 0.2), (90_000, 90_000, 91_000))
    db.reject_faces([w], owner(db, a))
    clustering.cluster(db)
    assert owner(db, w) is None


@pytest.mark.parametrize("stays, makes_a_person", [
    ([(1, 0, 29_999)], False), ([(1, 0, 30_000)], True),                                # long enough, or not
    ([(1, 0, 20_000), (1, 50_000, 59_000)], False), ([(1, 0, 20_000), (1, 50_000, 60_000)], True),
    ([(1, 0, 20_000), (1, 5000, 25_000)], False),                                       # time counts once
    ([(1, 0, 1000), (2, 0, 1000)], True),                                               # two videos
    ([(1, 0, 1000), (3, 0, 1000)], False), ([(1, 0, 20_000), (3, 0, 20_000)], False),   # a copy of the same one
])
def test_when_videos_make_a_new_person(db, stays, makes_a_person):
    add_photos(db, 1, kind=1, fp="one")
    add_photos(db, 1, kind=1, start=2)
    add_photos(db, 1, kind=1, start=3, fp="one")
    ids = [add_face(db, p, kit.A, (a, a, b)) for p, a, b in stays]
    clustering.cluster(db)
    assert {owner(db, i) is not None for i in ids} == {makes_a_person}
    assert len({owner(db, i) for i in ids}) == 1


def test_the_rule_is_looked_at_again_when_it_is_written(db, monkeypatch):
    """Meanwhile the user said that one of the two isn't a face."""
    add_photos(db, 2, kind=1)
    a, b = add_face(db, 1, kit.A, (0, 0, 1000)), add_face(db, 2, kit.A, (0, 0, 1000))
    real = clustering._seen_enough

    def then_the_user(db_, ids):
        good = real(db_, ids)
        if len(ids) == 2:
            db_.x("UPDATE faces SET ignored=1 WHERE id=?", (b,))
        return good

    monkeypatch.setattr(clustering, "_seen_enough", then_the_user)
    clustering.cluster(db)
    assert owner(db, a) is None and not db.people()


def test_someone_only_in_videos_is_found_in_the_next_one_and_suggested_in_photos(db):
    add_photos(db, 3, kind=1)
    add_photos(db, 1, start=9)
    soft = kit.vec(1, 0, 1.4)  # an appearance that looks less like them, with a worse face
    a = [add_face(db, 1, kit.A, (0, 0, 40_000)),
         add_face(db, 1, soft, (90_000, 90_000, 91_000), box=(.1, .1, .05, .05))]
    clustering.cluster(db)
    who = owner(db, a[0])
    assert who and owner(db, a[1]) == who
    b = add_face(db, 2, kit.vec(1, 0.5), (0, 0, 2000))
    like_the_soft_one = add_face(db, 3, kit.vec(0, 0, 1, 1.2), (0, 0, 2000))
    p = add_face(db, 9, kit.vec(1, 0.4))
    clustering.cluster(db)
    assert owner(db, b) == who and owner(db, like_the_soft_one) is None
    assert owner(db, p) is None  # a photo is never compared with what only automatic video faces say ...
    assert [f for f, _ in clustering.suggestions(db, who)] == [p]  # ... but "Is this them?" asks
    db.assign_faces([b], who)  # now the user said who this is: that counts for photos as well
    clustering.cluster(db)
    assert owner(db, p) == who


def test_the_profile_picture_is_from_a_photo_when_there_is_one(db):
    add_photos(db, 1, kind=1)
    add_photos(db, 1, start=2)
    mom = db.create_person("Mom")
    add_face(db, 1, kit.A, (0, 0, 2000), mom, "auto", box=(0, 0, .9, .9))
    db.cleanup_people()
    assert db.person(mom).cover_face_id
    db.x("UPDATE people SET cover_face_id=NULL")
    small = add_face(db, 2, kit.A, None, mom, "auto", box=(0, 0, .1, .1))
    db.cleanup_people()
    assert db.person(mom).cover_face_id == small


# ---- the library ---------------------------------------------------------------------------------------------------
def test_people_are_together_in_a_video_only_at_the_same_time(db):
    add_photos(db, 2)
    add_photos(db, 2, kind=1, start=3)
    mom, dad, eve = (db.create_person(n) for n in ("Mom", "Dad", "Eve"))
    for pid in (1, 2):
        add_face(db, pid, kit.A, person=mom, by="auto")
    add_face(db, 1, kit.B, person=dad, by="auto")
    add_face(db, 3, kit.A, (0, 0, 10_000), mom, "auto")
    add_face(db, 3, kit.A, (50_000, 50_000, 60_000), mom, "auto")
    add_face(db, 3, kit.B, (10_000, 10_000, 12_000), dad, "auto")
    add_face(db, 3, kit.B, (55_000, 55_000, 56_000), dad, "auto")
    add_face(db, 3, kit.B, (20_000, 20_000, 49_999), eve, "auto")
    assert [(c.name, c.shared) for c in db.companions(mom)] == [("Dad", 2)]
    assert [(c.name, c.shared) for c in db.companions(dad)] == [("Mom", 2)]
    assert db.companions(eve) == []


def test_undo_gives_a_videos_faces_back_as_they_were(db):
    db.enable_undo()
    add_photos(db, 1, kind=1)
    mom = db.create_person("Mom")
    f = add_face(db, 1, kit.A, (5000, 4000, 9000), mom, "user")
    before = tuple(db.one("SELECT * FROM faces WHERE id=?", (f,)))
    with db.undoable("Delete"):
        db.delete_faces([f])
    assert not db.faces_in_photo(1)
    db.undo_last()
    assert tuple(db.one("SELECT * FROM faces WHERE id=?", (f,))) == before
    g, = db.faces_in_photo(1)
    assert (g.frame_ms, g.from_ms, g.to_ms) == (5000, 4000, 9000)


def test_albums_and_places_know_a_video(db):
    add_photos(db, 1)
    add_photos(db, 1, kind=1, start=2)
    db.x("UPDATE photos SET duration_ms=4200, lat=48.8577, lon=2.295 WHERE id=2")
    album = db.create_album("Trip")
    db.add_to_album(album, [1, 2])
    assert {p.id: (p.is_video, p.duration_ms) for p in db.album_photos(album)} == {1: (False, None), 2: (True, 4200)}
    assert {p.id: p.is_video for p in db.photos()} == {1: False, 2: True}
    tile = places.overview(db).groups[0].tiles[0]
    assert [(p.id, p.is_video, p.duration_ms) for p in places.place_photos(db, tile.place)] == [(2, True, 4200)]


@pytest.mark.parametrize("schema", [ORIGINAL, V1_8_0, V1_9_0, V1_10_0, V1_11_0, V1_14_0],
                         ids=["original", "1.8.0", "1.9.0", "1.10.0", "1.11.0", "1.14.0"])
def test_an_older_library_opens_with_everything_it_had(data_dir, schema):
    make_old_library(schema)
    path = config.db_path()
    old = sqlite3.connect(str(path))
    tables = ("photos", "faces", "people", "rejections")
    cols = {t: ", ".join(r[1] for r in old.execute(f"PRAGMA table_info({t})")) for t in tables}
    had = {t: old.execute(f"SELECT {cols[t]} FROM {t} ORDER BY 1, 2").fetchall() for t in tables}
    old.close()
    db = Database()
    try:
        for _ in range(2):  # as it opens, and after its ids were renewed
            for t in tables:
                assert [tuple(r) for r in db.q(f"SELECT {cols[t]} FROM {t} ORDER BY 1, 2")] == had[t]
            assert db.one("SELECT COUNT(*) FROM photos WHERE kind=0 AND duration_ms IS NULL")[0] == len(had["photos"])
            assert db.one("SELECT COUNT(*) FROM faces WHERE COALESCE(frame_ms, from_ms, to_ms) IS NULL")[0] == \
                len(had["faces"])
            assert not db.q("SELECT 1 FROM live_clips") and not db.q("SELECT 1 FROM video_state")
            db._check_id_columns()
            db.upgrade_ids()
        pid = had["photos"][0][0]
        db.x("INSERT INTO video_state(photo_id, fp) VALUES(?, 'x')", (pid,))
        db.delete_photos([pid])
        assert not db.q("SELECT 1 FROM video_state") and not db.q("PRAGMA foreign_key_check")
    finally:
        db.close()


# ---- search --------------------------------------------------------------------------------------------------------
@pytest.fixture
def mixed(db):
    """Mom in photo 1 and video 3, Dad in video 4; 1 and 3 from 2019, 2 and 4 from 2020; 4 is a favourite."""
    add_photos(db, 2)
    add_photos(db, 2, kind=1, start=3)
    mom, dad = db.create_person("Mom"), db.create_person("Dad")
    add_face(db, 1, kit.A, person=mom, by="user")
    add_face(db, 3, kit.A, (0, 0, 9), mom, "user")
    add_face(db, 4, kit.B, (0, 0, 9), dad, "user")
    db.x("UPDATE faces SET expression='happy', expr_conf=0.9 WHERE photo_id=4")
    db.x("UPDATE photos SET taken_at=1560000000 WHERE id IN (1, 3)")
    db.x("UPDATE photos SET taken_at=1590000000 WHERE id IN (2, 4)")
    db.set_favorite([4])
    return db


@pytest.mark.parametrize("text, ids", [
    ("videos", {3, 4}), ("Videos", {3, 4}), ("Mom videos", {3}), ("videos of Mom", {3}), ("Mom's videos", {3}),
    ("Mom in videos", {3}), ("Mom, videos", {3}), ("videos 2019", {3}), ("videos from 2020", {4}),
    ("Mom videos 2020", set()), ("Mom videos 2019", {3}), ("favourite videos", {4}), ("smiling videos", {4}),
    ("videos, smiling", {4}), ("Mom", {1, 3}), ("2019", {1, 3}),
])
def test_the_word_videos(mixed, text, ids):
    assert search.search(mixed, text).photo_ids == ids, text


def test_the_word_videos_in_names_and_ai_searches(mixed):
    db = mixed
    old = db.create_person("Old Videos")
    add_face(db, 2, kit.vec(0, 0, 0, 1), person=old, by="user")
    assert search.search(db, "Old Videos").photo_ids == {2}
    assert search.search(db, "Old Videos 2020").photo_ids == {2}
    assert search.search(db, "Old Videos videos").photo_ids == set()
    sid = db.ai_search_id("kids watching videos", create=True)
    db.ai_save_answers(sid, [(1, "fp1", True, "m")])
    assert search.search(db, "kids watching videos").photo_ids == {1}
    db.ai_save_tags([(2, "fp2", ["videos"], "m")])  # a tag called that doesn't hide the real ones
    assert search.search(db, "videos").photo_ids == {3, 4}
    assert search.search(db, "“videos”").photo_ids == {2}


def test_without_videos_the_search_says_so(db):
    add_photos(db, 1)
    r = search.search(db, "videos")
    assert r.photo_ids == set() and r.hint == "There are no videos in your library."


# ---- copying -------------------------------------------------------------------------------------------------------
@pytest.fixture
def two(db, lib):
    """A photo and a video, scanned; (photo id, video id)."""
    photo(lib / "a.jpg")
    kit.make_video(lib / "b.mp4", [(4, "red")])
    scan(db)
    return row(db, "a.jpg")["id"], row(db, "b.mp4")["id"]


def test_copy_and_move_take_videos_along(db, lib, two, tmp_path):
    res = transfer.transfer_photos(db, list(two), str(tmp_path / "out"), True)
    assert res.summary() == "1 photo and 1 video copied"
    copy, original = tmp_path / "out" / "b.mp4", lib / "b.mp4"
    assert copy.read_bytes() == original.read_bytes()
    assert abs(copy.stat().st_mtime - original.stat().st_mtime) < 0.01
    faces = appearances(db, "b.mp4")
    res = transfer.transfer_photos(db, [two[1]], str(lib / "sub"), False)
    assert res.summary() == "1 video moved" and (lib / "sub" / "b.mp4").exists()
    assert sync(db) == 0 and appearances(db, "b.mp4") == faces and row(db, "b.mp4")["id"] == two[1]


def stop_in_the_copy(monkeypatch):
    """``should_stop`` that says so after the second piece of a video."""
    monkeypatch.setattr(transfer, "_PIECE", 1000)
    pieces = []
    real = transfer._copy_stoppable

    def copy(src, dest, should_stop):
        def stop():
            pieces.append(1)
            return len(pieces) == 2
        real(src, dest, stop)

    monkeypatch.setattr(transfer, "_copy_stoppable", copy)


@pytest.mark.parametrize("keep", [True, False])
def test_cancel_in_the_middle_of_a_video_leaves_nothing_of_it(db, lib, two, tmp_path, monkeypatch, keep):
    stop_in_the_copy(monkeypatch)
    monkeypatch.setattr(transfer, "_same_drive", lambda a, b: False)
    out = tmp_path / "out"
    res = transfer.transfer_photos(db, [two[0], two[1], 999], str(out), keep)
    assert res.stopped and res.skipped == 2 and (res.copied + res.moved) == 1
    assert os.listdir(out) == ["a.jpg"] and (lib / "b.mp4").exists() and db.photo(two[1])


def test_a_video_goes_to_another_drive_only_when_the_copy_is_right(db, lib, two, tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "_same_drive", lambda a, b: False)
    real = transfer._copy_stoppable

    def wrong(src, dest, stop):
        real(src, dest, stop)
        with open(dest, "r+b") as f:
            f.seek(500)
            f.write(b"\xff\x00\xff")

    with monkeypatch.context() as m:
        m.setattr(transfer, "_copy_stoppable", wrong)
        res = transfer.transfer_photos(db, [two[1]], str(tmp_path / "out"), False)
    assert "does not match" in res.problems[0][1] and (lib / "b.mp4").exists() and not os.listdir(tmp_path / "out")
    # cancelled while the copy is compared: the original stays, the copy goes
    with monkeypatch.context() as m:
        def stopped(*_a):
            raise transfer.Stopped
        m.setattr(transfer, "_same_contents", stopped)
        res = transfer.transfer_photos(db, [two[1]], str(tmp_path / "out"), False)
    assert res.stopped and (lib / "b.mp4").exists() and not os.listdir(tmp_path / "out")
    res = transfer.transfer_photos(db, [two[1]], str(tmp_path / "out"), False)
    assert res.summary() == "1 video moved" and not (lib / "b.mp4").exists() and db.photo(two[1]) is None


def test_a_family_tree_of_someone_only_in_videos(db, lib, two, tmp_path, monkeypatch):
    mom = db.create_person("Mom")
    db.assign_faces([f.id for f in db.faces_in_photo(two[1])], mom)
    monkeypatch.setattr(video, "read_taken_at", lambda p: 1560000000.0)
    res = export.export_family_tree(db, mom, str(tmp_path / "f"))
    assert res.summary().startswith("1 video copied") and "portrait.jpg" not in res.extras
    assert "only in videos" in res.problems[0][1]
    with open(tmp_path / "f" / "photos.csv", encoding="utf-8-sig", newline="") as f:
        assert next(csv.DictReader(f))["File"] == "Mom_2019-06-08_b.mp4"
    with monkeypatch.context() as m:
        stop_in_the_copy(m)
        res = export.export_family_tree(db, mom, str(tmp_path / "g"))
    assert res.stopped and res.written == 0 and os.listdir(tmp_path / "g") == ["photos.csv"]


def test_the_counts_for_the_pages(db, lib, two):
    s = db.stats()
    assert (s["photos"], s["videos"], s["pending"], s["videos_pending"]) == (2, 1, 0, 0)
    assert db.video_ids() == {two[1]}
