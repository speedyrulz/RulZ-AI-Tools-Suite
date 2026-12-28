"""Undo (1.10.0): every covered edit undoes to the exact rows it started from; an undo the library changed under
is refused whole and clears the older steps; the scanner's writes are never recorded; the history keeps 50
steps, survives a restart, and is cleared after a regroup, a folder removal and a version change."""
import sqlite3
import time

import numpy as np
import pytest

from rulz import clustering, config
from rulz.db import Database
from rulz.faces import DetectedFace, FaceAttrs
from rulz.undo import UNDO_LIMIT

TABLES = {
    "people": "id", "faces": "id", "rejections": "face_id, person_id", "albums": "id",
    "album_photos": "album_id, photo_id", "not_same": "a, b",
}


def dump(db):
    """Every row of the recorded tables, every column with its type, plus each photo's favourite."""
    out = {}
    for t, order in TABLES.items():
        cols = [r[1] for r in db.q(f"PRAGMA table_info({t})")]
        sel = ", ".join(f'"{c}", typeof("{c}")' for c in cols)
        out[t] = [tuple(r) for r in db.q(f"SELECT {sel} FROM {t} ORDER BY {order}")]
    out["favorite"] = [tuple(r) for r in db.q("SELECT id, favorite, typeof(favorite) FROM photos ORDER BY id")]
    return out


def _emb(rng):
    v = rng.normal(size=128).astype(np.float32)
    return (v / np.linalg.norm(v)).tobytes()


@pytest.fixture
def lib(data_dir):
    """A UI connection with undo on, and a small library: 6 photos, 3 named people, an unnamed group, faces with
    embeddings, covers, rejections, an album with a cover."""
    db = Database()
    rng = np.random.default_rng(7)
    db.x("INSERT INTO folders(id, path, added_at) VALUES(1, 'C:\\pics', 0)")
    for i in range(1, 7):
        db.x("INSERT INTO photos(id, folder_id, path, size, fp, width, height, taken_at, faces_done) "
             "VALUES(?,1,?,10,'fp',100,80,?,1)", (i, f"C:\\pics\\{i}.jpg", 1.5e9 + i))
    mom = db.create_person("Mom")
    dad = db.create_person("Dad")
    kid = db.create_person("Kid")
    unnamed = db.create_person()
    owners = [mom, mom, mom, dad, dad, kid, kid, unnamed, unnamed, None, None]
    for n, pid in enumerate(owners):
        db.x("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, person_id, assigned_by, expression, yaw) "
             "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
             (n % 6 + 1, 0.1 + n / 100, 0.2, 0.3, 0.25, 0.9, _emb(rng), pid, "auto" if pid else None,
              "happy" if n % 2 else None, 1.25 * n))
    for fid in range(1, 12):
        p = config.face_crop_path(fid)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"crop%d" % fid)
    db.x("INSERT INTO rejections VALUES(10, ?), (11, ?), (4, ?), (1, ?)", (mom, dad, kid, kid))
    db.cleanup_people()
    a = db.create_album("Trip")
    db.add_to_album(a, [1, 2, 3])
    db.set_album_cover(a, 2)
    db.set_favorite([5], True)
    db.enable_undo()
    db.ids = dict(mom=mom, dad=dad, kid=kid, unnamed=unnamed, album=a)
    yield db
    db.close()


def _steps(db):
    return db.undo_steps()


def _round_trip(db, edit, label="Edit"):
    before = dump(db)
    with db.undoable(label):
        edit()
    assert len(_steps(db)) == 1, "the edit made exactly one step"
    assert dump(db) != before, "the edit changed something"
    r = db.undo_last()
    assert r.status == "done", r
    assert dump(db) == before
    assert _steps(db) == []
    assert db.one("SELECT COUNT(*) FROM undo_changes")[0] == 0
    assert db.one("SELECT COUNT(*) FROM undo_values")[0] == 0


# ---- round trips -----------------------------------------------------------------------------------------
def test_people_edits_round_trip(lib):
    i = lib.ids
    _round_trip(lib, lambda: lib.rename_person(i["unnamed"], "Grandma"))       # naming an unnamed group
    _round_trip(lib, lambda: lib.rename_person(i["mom"], "Mother"))
    _round_trip(lib, lambda: lib.rename_person(i["mom"], None))
    _round_trip(lib, lambda: lib.set_hidden(i["dad"], True))

    def hide_two():
        with lib.transaction():
            lib.set_hidden(i["dad"], True)
            lib.set_hidden(i["kid"], True)
    _round_trip(lib, hide_two)
    _round_trip(lib, lambda: lib.set_cover(i["mom"], 2))


def test_merge_three_people_with_rejections_and_covers(lib):
    i = lib.ids
    assert lib.one("SELECT COUNT(*) FROM rejections WHERE person_id IN (?,?)", (i["dad"], i["kid"]))[0] == 3
    _round_trip(lib, lambda: lib.merge_people([i["dad"], i["kid"], i["unnamed"]], i["mom"]))


def test_merge_records_the_cascaded_rejection_deletes(lib):
    i = lib.ids
    with lib.undoable("Merge"):
        lib.merge_people([i["kid"]], i["mom"])
    ops = {(r[0], r[1]) for r in lib.q("SELECT tbl, op FROM undo_changes")}
    # Kid's rejections are deleted by ON DELETE CASCADE: the TEMP triggers see them.
    assert ("rejections", "D") in ops and ("people", "D") in ops and ("faces", "U") in ops
    assert lib.undo_last().status == "done"


def test_cleanup_records_set_null_on_faces(lib):
    i = lib.ids
    # An ignored face still points at the unnamed group: deleting the group sets it to NULL (ON DELETE SET NULL).
    lib.x("UPDATE faces SET ignored=1 WHERE person_id=? AND id=8", (i["unnamed"],))
    lib.cleanup_people()  # as the app keeps it: a profile photo is never an ignored face
    before = dump(lib)
    with lib.undoable("Not a face"):
        lib.ignore_faces([9])
    rows = lib.q("SELECT c.tbl, c.op, c.k1, v.col, v.old, v.new FROM undo_changes c JOIN undo_values v "
                 "ON v.change_id=c.id WHERE c.tbl='faces' AND c.k1=8")
    assert [(r[3], r[4], r[5]) for r in rows] == [("person_id", i["unnamed"], None)]
    assert lib.undo_last().status == "done"
    assert dump(lib) == before


def test_merge_into_both_ways_and_ungroup(lib):
    i = lib.ids
    _round_trip(lib, lambda: lib.merge_people([i["dad"]], i["mom"]))
    _round_trip(lib, lambda: lib.merge_people([i["unnamed"]], i["kid"]))
    _round_trip(lib, lambda: lib.ungroup_person(i["dad"]))

    def ungroup_two():
        with lib.transaction():
            lib.ungroup_person(i["dad"])
            lib.ungroup_person(i["unnamed"])
    _round_trip(lib, ungroup_two)


def test_rename_to_an_existing_name_merges_as_one_step(lib):
    i = lib.ids
    before = dump(lib)
    with lib.undoable("Name"):           # the viewer's "Name this person…" wraps dialogs.rename_person
        with lib.undoable("Merge “Unnamed” into “Mom”"):
            lib.merge_people([i["unnamed"]], i["mom"])
    assert len(_steps(lib)) == 1
    assert lib.undo_last().status == "done"
    assert dump(lib) == before


def test_face_corrections_round_trip(lib):
    i = lib.ids
    _round_trip(lib, lambda: lib.assign_faces([10], i["dad"]))           # Who is this? (also clears a rejection)
    _round_trip(lib, lambda: lib.assign_faces([1, 2], i["kid"]))         # Move to… (a rejection for Mom)
    _round_trip(lib, lambda: lib.assign_faces([4], i["dad"]))            # Confirm
    _round_trip(lib, lambda: lib.assign_faces([10, 11], i["mom"]))       # Review suggestions: Yes
    _round_trip(lib, lambda: lib.reject_faces([10, 11], i["kid"]))       # Review suggestions: No
    _round_trip(lib, lambda: lib.unassign_faces([1]))                    # Not Mom
    _round_trip(lib, lambda: lib.unassign_faces([8, 9]))                 # Not: the group empties and goes
    _round_trip(lib, lambda: lib.ignore_faces([6, 7]))                   # Not a face (Kid goes away)


def test_who_is_this_with_a_new_person_is_one_step(lib):
    before = dump(lib)
    with lib.undoable("Tag a face") as step:
        pid = lib.create_person("Aunt")                                  # the picker's new name
        step.label = "Tag a face as Aunt"
        with lib.undoable():                                             # the viewer's _apply joins it
            lib.assign_faces([10], pid)
    assert _steps(lib)[0][1] == "Tag a face as Aunt" and len(_steps(lib)) == 1
    assert lib.undo_last().status == "done"
    assert dump(lib) == before


def _write_crop(fid, data):
    p = config.face_crop_path(fid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def _detected(rng, box=(0.5, 0.5, 0.2, 0.2)):
    return DetectedFace(box, 0.99, np.frombuffer(_emb(rng), np.float32), FaceAttrs("neutral", 0.8, 1.0, 2.0, 3.0))


def test_tag_a_face_then_name_a_new_person(lib):
    rng = np.random.default_rng(3)
    before = dump(lib)
    with lib.undoable("Tag a face") as step:
        fid = lib.insert_face(3, _detected(rng), manual=True)
        _write_crop(fid, b"new crop")
        pid = lib.create_person("Neighbour")
        step.label = "Tag a face as Neighbour"
        lib.assign_faces([fid], pid)
    assert lib.one("SELECT name FROM people WHERE id=?", (pid,))[0] == "Neighbour"
    r = lib.undo_last()
    assert r.status == "done" and fid in r.faces
    assert dump(lib) == before
    assert not config.face_crop_path(fid).exists()
    assert not list(config.face_crop_path(fid).parent.glob("*.tmp"))


def test_tag_a_face_cancelled_leaves_no_step(lib):
    rng = np.random.default_rng(4)
    with lib.undoable("Tag a face") as step:
        fid = lib.insert_face(3, _detected(rng), manual=True)
        _write_crop(fid, b"new crop")
        lib.delete_faces([fid])
        step.drop()
    assert _steps(lib) == []
    assert lib.one("SELECT COUNT(*) FROM undo_changes")[0] == 0
    assert not (config.data_dir() / "undo").exists() or not any((config.data_dir() / "undo").iterdir())


def test_remove_this_face_tag_restores_the_crop(lib):
    lib.x("UPDATE faces SET manual=1, assigned_by='user' WHERE id=3")
    crop = config.face_crop_path(3)
    before = dump(lib)

    def remove():
        lib.delete_faces([3])
        lib.cleanup_people()
    with lib.undoable("Remove a face tag"):
        remove()
    assert not crop.exists()
    r = lib.undo_last()
    assert r.status == "done" and r.faces == [3]
    assert dump(lib) == before
    assert crop.read_bytes() == b"crop3"


def test_removing_the_last_face_of_a_person_and_undo(lib):
    i = lib.ids
    # Kid's last two faces: Kid (named) stays, the covers move; with the unnamed group it is deleted.
    _round_trip(lib, lambda: (lib.delete_faces([6, 7]), lib.cleanup_people()))
    _round_trip(lib, lambda: (lib.delete_faces([8, 9]), lib.cleanup_people()))
    assert lib.one("SELECT 1 FROM people WHERE id=?", (i["unnamed"],))
    for fid in (6, 7, 8, 9):
        assert config.face_crop_path(fid).read_bytes() == b"crop%d" % fid


def test_favourites_round_trip(lib):
    _round_trip(lib, lambda: lib.toggle_favorites([1, 2, 3, 5]))   # on for all (5 already was)
    _round_trip(lib, lambda: lib.toggle_favorites([5]))            # off
    _round_trip(lib, lambda: lib.set_favorite([4, 6], True))


def test_album_edits_round_trip(lib):
    a = lib.ids["album"]
    _round_trip(lib, lambda: lib.create_album("Beach"))
    _round_trip(lib, lambda: lib.rename_album(a, "Holiday"))
    _round_trip(lib, lambda: lib.delete_album(a))                  # with its photos and its cover
    _round_trip(lib, lambda: lib.add_to_album(a, [3, 4, 5]))
    _round_trip(lib, lambda: lib.remove_from_album(a, [2, 3]))     # the cover photo too
    _round_trip(lib, lambda: lib.set_album_cover(a, 3))

    def new_album_and_add():                                       # Add to album… with a new name
        b = lib.create_album("Party")
        lib.add_to_album(b, [1, 6])
    _round_trip(lib, new_album_and_add)


def test_ids_and_counts_are_unchanged_by_recording(lib):
    with lib.undoable("x"):
        pid = lib.create_person("Zed")
        assert lib.one("SELECT name FROM people WHERE id=?", (pid,))[0] == "Zed"
        aid = lib.create_album("Zed's")
        assert lib.one("SELECT name FROM albums WHERE id=?", (aid,))[0] == "Zed's"
        assert lib.add_to_album(aid, [1, 2, 2, 99]) == 2
        assert lib.add_to_album(aid, [1, 3]) == 1
        fid = lib.insert_face(1, _detected(np.random.default_rng(1)), manual=True)
        assert lib.one("SELECT manual FROM faces WHERE id=?", (fid,))[0] == 1
        lib.reject_faces([1, 1], pid)              # INSERT OR IGNORE with a duplicate: logged once
    assert lib.one("SELECT COUNT(*) FROM undo_changes WHERE tbl='rejections'")[0] == 1


def test_steps_are_reentrant_and_empty_ones_are_dropped(lib):
    i = lib.ids
    with lib.undoable("Nothing"):
        lib.rename_person(i["mom"], "Mom")          # same value: nothing changes
    with lib.undoable("Cancelled"):
        pass
    assert _steps(lib) == []
    with lib.undoable("Outer"):
        with lib.undoable("Inner"):
            lib.set_hidden(i["dad"], True)
        lib.set_hidden(i["kid"], True)
    assert _steps(lib) == [(_steps(lib)[0][0], "Outer")]
    with pytest.raises(RuntimeError):
        with lib.transaction():
            with lib.undoable("inside a transaction"):
                pass


def test_a_failed_edit_closes_the_step(lib):
    from rulz.db import PersonGone

    with pytest.raises(PersonGone):
        with lib.undoable("Move"):
            lib.assign_faces([1], 9999)
    assert lib.one("SELECT active FROM temp.undo_state")[0] == 0
    lib.set_hidden(lib.ids["dad"], True)            # no step open: not recorded
    assert _steps(lib) == []


# ---- the scanner -------------------------------------------------------------------------------------------
def test_scanner_writes_are_never_recorded(lib):
    other = Database()
    try:
        with lib.undoable("Hide"):
            other.x("UPDATE faces SET person_id=? WHERE id=10", (lib.ids["dad"],))
            other.x("INSERT INTO people(name) VALUES('Scanned')")
            other.set_favorite([6], True)
            lib.set_hidden(lib.ids["kid"], True)
    finally:
        other.close()
    rows = lib.q("SELECT tbl, op FROM undo_changes")
    assert [tuple(r) for r in rows] == [("people", "U")]


# ---- refusals ----------------------------------------------------------------------------------------------
def _older_step(db):
    with db.undoable("Older"):
        db.set_favorite([6], True)


def _refused(db, scanner_edit):
    """An edit by a second connection after the step: the undo must be refused, change nothing, and clear the
    older steps too."""
    other = Database()
    try:
        scanner_edit(other)
    finally:
        other.close()
    before = dump(db)
    r = db.undo_last()
    assert r.status == "refused", r
    assert r.cleared == 1
    assert dump(db) == before
    assert _steps(db) == []
    assert db.one("SELECT COUNT(*) FROM undo_changes")[0] == 0
    return r


def test_refused_when_a_moved_face_was_reassigned(lib):
    i = lib.ids
    _older_step(lib)
    with lib.undoable("Move"):
        lib.assign_faces([1], i["dad"])
    _refused(lib, lambda o: o.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=1", (i["kid"],)))


def test_refused_when_a_deleted_face_id_is_reused(lib):
    lib.x("UPDATE faces SET manual=1 WHERE id=11")
    _older_step(lib)
    with lib.undoable("Remove a face tag"):
        lib.delete_faces([11])
        lib.cleanup_people()
    r = _refused(lib, lambda o: o.x("INSERT INTO faces(id, photo_id, x, y, w, h, score) VALUES(11, 2, 0, 0, .1, .1, .5)"))
    assert "taken its place" in r.reason


def test_refused_when_a_deleted_person_id_is_reused(lib):
    i = lib.ids
    _older_step(lib)
    with lib.undoable("Merge"):
        lib.merge_people([i["unnamed"]], i["mom"])
    _refused(lib, lambda o: o.x("INSERT INTO people(id, name) VALUES(?, 'Someone')", (i["unnamed"],)))


def test_refused_when_a_new_person_got_more_faces(lib):
    _older_step(lib)
    with lib.undoable("Tag a face as Aunt"):
        pid = lib.create_person("Aunt")
        lib.assign_faces([10], pid)
    r = _refused(lib, lambda o: o.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=11", (pid,)))
    assert "added" in r.reason


def test_refused_when_a_new_album_got_another_photo(lib):
    _older_step(lib)
    with lib.undoable("Add 1 photo to “Party”"):
        b = lib.create_album("Party")
        lib.add_to_album(b, [1])
    _refused(lib, lambda o: o.add_to_album(b, [2]))


def test_refused_when_a_photo_was_deleted_since(lib):
    a = lib.ids["album"]
    _older_step(lib)
    with lib.undoable("Remove from album"):
        lib.remove_from_album(a, [3])
    r = _refused(lib, lambda o: o.delete_photos([3]))           # cascades its faces and album links
    assert "removed" in r.reason


def test_refused_when_a_favourited_photo_was_deleted(lib):
    _older_step(lib)
    with lib.undoable("Add 2 photos to favourites"):
        lib.set_favorite([1, 2], True)
    _refused(lib, lambda o: o.delete_photos([2]))


def test_refused_when_a_merged_face_was_rescanned_away(lib):
    i = lib.ids
    _older_step(lib)
    with lib.undoable("Merge"):
        lib.merge_people([i["dad"]], i["mom"])
    _refused(lib, lambda o: o.delete_faces([4]))


def test_busy_library_is_not_a_refusal(lib):
    with lib.undoable("Hide"):
        lib.set_hidden(lib.ids["dad"], True)
    slow = Database(timeout=0.05)
    slow.enable_undo()
    other = Database()
    try:
        other.x("BEGIN IMMEDIATE")
        r = slow.undo_last()
        assert r.status == "busy"
        other.x("ROLLBACK")
        assert len(_steps(lib)) == 1
        assert lib.undo_last().status == "done"
    finally:
        other.close()
        slow.close()


def test_undo_is_refused_while_a_step_is_open(lib):
    with lib.undoable("Hide"):
        lib.set_hidden(lib.ids["dad"], True)
    with lib.undoable("Open"):
        assert lib.undo_last().status == "busy"
    assert len(_steps(lib)) == 1


def test_undo_to_undoes_newest_first_and_stops_at_a_refusal(lib):
    i = lib.ids
    for name in ("A", "B", "C"):
        with lib.undoable(f"Rename to {name}"):
            lib.rename_person(i["dad"], name)
    first = _steps(lib)[-1][0]
    with lib.undoable("Hide Kid"):
        lib.set_hidden(i["kid"], True)
    results = lib.undo_to(first)
    assert [r.status for r in results] == ["done"] * 4
    assert lib.person(i["dad"]).name == "Dad" and not lib.person(i["kid"]).hidden
    # A refusal in the middle stops there; the steps before it are cleared too.
    for name in ("A", "B"):
        with lib.undoable(f"Rename to {name}"):
            lib.rename_person(i["dad"], name)
    with lib.undoable("Hide Kid"):
        lib.set_hidden(i["kid"], True)
    lib2 = Database()
    lib2.x("UPDATE people SET name='Scanner' WHERE id=?", (i["dad"],))
    lib2.close()
    results = lib.undo_to(_steps(lib)[-1][0])
    assert [r.status for r in results] == ["done", "refused"]
    assert _steps(lib) == []


# ---- history -----------------------------------------------------------------------------------------------
def test_history_keeps_fifty_steps_and_their_crops(lib):
    rng = np.random.default_rng(9)
    fids = []
    for n in range(UNDO_LIMIT + 5):
        with lib.undoable(f"Tag {n}"):
            fid = lib.insert_face(1 + n % 6, _detected(rng), manual=True)
        _write_crop(fid, b"x")
        with lib.undoable(f"Remove {n}"):
            lib.delete_faces([fid])
        fids.append(fid)
    steps = _steps(lib)
    assert len(steps) == UNDO_LIMIT
    assert steps[0][1] == f"Remove {UNDO_LIMIT + 4}"
    kept = {s for s, _ in steps}
    aside = config.data_dir() / "undo"
    assert {int(d.name) for d in aside.iterdir()} <= kept
    assert len(list(aside.iterdir())) == UNDO_LIMIT // 2


def test_history_survives_a_restart(lib, data_dir):
    i = lib.ids
    with lib.undoable("Merge"):
        lib.merge_people([i["dad"]], i["mom"])
    path = lib.path
    lib.close()
    db = Database(path)
    db.enable_undo()
    try:
        assert db.undo_steps()[0][1] == "Merge"
        assert db.undo_last().status == "done"
        assert db.person(i["dad"]).name == "Dad"
    finally:
        db.close()
    lib.conn = sqlite3.connect(":memory:")  # the fixture closes it again


def test_history_is_cleared_by_another_version(lib, monkeypatch):
    with lib.undoable("Hide"):
        lib.set_hidden(lib.ids["dad"], True)
    monkeypatch.setattr(config, "APP_VERSION", "99.0.0")
    db = Database()
    db.enable_undo()
    try:
        assert db.undo_steps() == []
    finally:
        db.close()


@pytest.mark.parametrize("job", ["regroup", "remove"])
def test_history_is_cleared_after_regroup_and_folder_removal(lib, qapp, job):
    from rulz.ui.worker import _Thread

    with lib.undoable("Hide"):
        lib.set_hidden(lib.ids["dad"], True)
    if job == "remove":
        lib.x("INSERT INTO folders(id, path) VALUES(2, 'D:\\other')")
    _Thread(job, 0.4 if job == "regroup" else 2).run()  # on this thread: the job's own connection
    assert lib.undo_steps() == []


def test_a_clear_under_an_open_step_leaves_no_partial_step(lib):
    with lib.undoable("Tag a face"):
        lib.set_hidden(lib.ids["dad"], True)
        other = Database()
        other.clear_undo_history()   # a regroup finished on the scan thread meanwhile
        other.close()
        lib.set_hidden(lib.ids["kid"], True)
    assert _steps(lib) == []
    assert lib.one("SELECT COUNT(*) FROM undo_changes")[0] == 0


# ---- speed -------------------------------------------------------------------------------------------------
def test_merge_of_thousands_of_faces_undoes_quickly(lib, capsys):
    rng = np.random.default_rng(5)
    big = lib.create_person("Big")
    lib.conn.executemany("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, person_id, assigned_by) "
                         "VALUES(?,0.1,0.1,0.2,0.2,0.9,?,?,'auto')",
                         [(1 + n % 6, _emb(rng), big) for n in range(6000)])
    before = dump(lib)
    t0 = time.perf_counter()
    with lib.undoable("Merge"):
        lib.merge_people([big], lib.ids["mom"])
    t1 = time.perf_counter()
    r = lib.undo_last()
    t2 = time.perf_counter()
    assert r.status == "done"
    assert dump(lib) == before
    with capsys.disabled():
        print(f"\n[undo timing] merge of 6,000 faces recorded in {t1 - t0:.3f} s, undone in {t2 - t1:.3f} s")


def test_refused_when_the_old_profile_photo_was_rescanned_away(lib):
    i = lib.ids
    old = lib.person(i["mom"]).cover_face_id
    new = next(f for f in (1, 2, 3) if f != old)
    _older_step(lib)
    with lib.undoable("Change the profile photo of Mom"):
        lib.set_cover(i["mom"], new)
    _refused(lib, lambda o: o.x("DELETE FROM faces WHERE id=?", (old,)))


def test_a_step_cleared_before_the_lock_is_not_reported_as_undone(lib):
    with lib.undoable("Hide"):
        lib.set_hidden(lib.ids["dad"], True)
    step_id, label = lib.undo_steps()[0]
    other = Database()
    other.clear_undo_history()   # the scan thread, between reading the newest step and taking the lock
    other.close()
    r = lib._undo(step_id, label)
    assert r.status == "empty"
    assert lib.person(lib.ids["dad"]).hidden


def test_a_crop_file_in_use_is_moved_back_at_the_next_start(lib, monkeypatch):
    # The files follow the undo once it is saved; one that can't be moved (another program has it open) stays
    # set aside, and the next start puts it back.
    import rulz.undo as undo_mod

    lib.x("UPDATE faces SET manual=1 WHERE id=3")
    with lib.undoable("Remove a face tag"):
        lib.delete_faces([3])
        lib.cleanup_people()

    def locked(src, dst):
        raise PermissionError("in use")
    with monkeypatch.context() as m:  # not monkeypatch.undo(): that would also drop the test's RULZ_DATA_DIR
        m.setattr(undo_mod.os, "replace", locked)
        assert lib.undo_last().status == "done"
    assert lib.face(3) is not None and not config.face_crop_path(3).exists()
    lib._undo_maintenance()  # what the next start does
    assert config.face_crop_path(3).read_bytes() == b"crop3"
    assert not any((config.data_dir() / "undo").iterdir())


# ---- review fixes (1.10.0) ---------------------------------------------------------------------------------
def test_a_new_face_never_takes_a_merged_face_id(lib):
    # The merged person owns the highest face; a scan deletes it and finds a new face for the target. The new face
    # gets a new id, so the undo can't move the unrelated face: it is refused.
    i = lib.ids
    lib.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=11", (i["kid"],))
    _older_step(lib)
    with lib.undoable("Merge"):
        lib.merge_people([i["kid"]], i["dad"])

    def rescan(o):
        o.x("DELETE FROM faces WHERE id=11")
        new = o.x("INSERT INTO faces(photo_id, x, y, w, h, score, person_id, assigned_by) "
                  "VALUES(2, 0, 0, .1, .1, .5, ?, 'auto')", (i["dad"],)).lastrowid
        assert new > 11
    _refused(lib, rescan)
    assert lib.one("SELECT person_id FROM faces WHERE id=12")[0] == i["dad"]


def test_a_new_photo_never_takes_a_removed_album_photo_id(lib):
    a = lib.ids["album"]
    lib.add_to_album(a, [6])
    _older_step(lib)
    with lib.undoable("Remove from album"):
        lib.remove_from_album(a, [6])

    def rescan(o):
        o.x("DELETE FROM photos WHERE id=6")
        assert o.x("INSERT INTO photos(folder_id, path) VALUES(1, 'C:\\pics\\new.jpg')").lastrowid > 6
    r = _refused(lib, rescan)
    assert "removed since" in r.reason
    assert lib.one("SELECT COUNT(*) FROM album_photos WHERE album_id=?", (a,))[0] == 3


def test_a_new_group_never_takes_a_deleted_group_id(lib):
    i = lib.ids
    lib.set_hidden(i["unnamed"], True)
    _older_step(lib)
    with lib.undoable("Unhide"):
        lib.set_hidden(i["unnamed"], False)

    def regroup(o):
        o.x("UPDATE faces SET person_id=NULL WHERE person_id=?", (i["unnamed"],))
        o.cleanup_people()
        new = o.create_person()
        assert new > i["unnamed"]
        o.x("UPDATE faces SET person_id=? WHERE id IN (8, 9)", (new,))
    _refused(lib, regroup)


def test_a_restored_profile_photo_must_be_that_persons_face(lib):
    i = lib.ids
    old = lib.person(i["mom"]).cover_face_id
    new = next(f for f in (1, 2, 3) if f != old)
    _older_step(lib)
    with lib.undoable("Change the profile photo of Mom"):
        lib.set_cover(i["mom"], new)
    # The old profile photo is someone else's face now.
    r = _refused(lib, lambda o: o.x("UPDATE faces SET person_id=? WHERE id=?", (i["dad"], old)))
    assert lib.person(i["mom"]).cover_face_id == new
    assert "changed or removed since" in r.reason


def test_a_restored_person_gets_its_profile_photo_checked_too(lib):
    i = lib.ids
    cover = lib.person(i["unnamed"]).cover_face_id
    _older_step(lib)
    with lib.undoable("Merge"):
        lib.merge_people([i["unnamed"]], i["mom"])
    # The merged person's profile photo is now marked "not a face" (its person is left alone).
    _refused(lib, lambda o: o.x("UPDATE faces SET ignored=1 WHERE id=?", (cover,)))


def test_a_rolled_back_face_delete_keeps_its_crop(lib):
    lib.x("UPDATE faces SET manual=1 WHERE id=3")
    before = dump(lib)
    with pytest.raises(RuntimeError):
        with lib.undoable("Remove a face tag"):
            with lib.transaction():
                lib.delete_faces([3])
                raise RuntimeError("the rest of the edit failed")
    assert dump(lib) == before
    assert config.face_crop_path(3).read_bytes() == b"crop3"
    assert _steps(lib) == []


def test_a_crop_that_cant_be_kept_stops_the_delete(lib, monkeypatch):
    import rulz.undo as undo_mod

    lib.x("UPDATE faces SET manual=1 WHERE id=3")
    before = dump(lib)

    def fail(src, dst):
        raise PermissionError("in use")
    monkeypatch.setattr(undo_mod.shutil, "copyfile", fail)
    with pytest.raises(undo_mod.CropKeepFailed):
        with lib.undoable("Remove a face tag"):
            lib.delete_faces([3])
    assert dump(lib) == before
    assert config.face_crop_path(3).read_bytes() == b"crop3"
    assert _steps(lib) == []


@pytest.mark.parametrize("job", ["regroup", "remove"])
def test_history_is_cleared_before_a_regroup_or_folder_removal_starts(lib, qapp, job, monkeypatch):
    from rulz.ui import worker

    with lib.undoable("Hide"):
        lib.set_hidden(lib.ids["dad"], True)
    seen = []
    if job == "regroup":
        real = worker.clustering.regroup
        monkeypatch.setattr(worker.clustering, "regroup",
                            lambda db, t: seen.append(db.undo_steps()) or real(db, t))
    else:
        lib.x("INSERT INTO folders(id, path) VALUES(2, 'D:\\other')")
        real = Database.remove_folder
        monkeypatch.setattr(Database, "remove_folder", lambda db, f: seen.append(db.undo_steps()) or real(db, f))
    worker._Thread(job, 0.4 if job == "regroup" else 2).run()
    assert seen == [[]]
    assert lib.undo_steps() == []


def test_album_renames_that_change_only_case_undo(lib):
    a = lib.ids["album"]
    _round_trip(lib, lambda: lib.rename_album(a, "TRIP"))
    _older_step(lib)
    with lib.undoable("Rename"):
        lib.rename_album(a, "TRIP")
    _refused(lib, lambda o: o.x("UPDATE albums SET name='trip' WHERE id=?", (a,)))  # changed again, by case only
    assert lib.album(a).name == "trip"


def test_an_inner_step_neither_names_nor_drops_the_outer_one(lib):
    with lib.undoable() as outer:
        lib.set_hidden(lib.ids["dad"], True)
        with lib.undoable("Inner label") as inner:
            lib.set_hidden(lib.ids["kid"], True)
            inner.label = "Inner set"
            inner.drop()
        assert outer.label is None
        outer.label = "Hide two people"
    assert [s[1] for s in _steps(lib)] == ["Hide two people"]
    assert lib.undo_last().status == "done"
    assert not lib.person(lib.ids["kid"]).hidden


def test_a_change_without_its_values_is_refused(lib):
    _older_step(lib)
    with lib.undoable("Hide"):
        lib.set_hidden(lib.ids["dad"], True)
    lib.x("DELETE FROM undo_values WHERE change_id=(SELECT MAX(id) FROM undo_changes)")
    before = dump(lib)
    r = lib.undo_last()
    assert r.status == "refused"
    assert dump(lib) == before


def test_a_batch_that_doesnt_match_falls_back_to_the_exact_reason(lib):
    with lib.undoable("Favourites"):
        lib.set_favorite([1, 2, 3, 4], True)
    other = Database()
    other.x("UPDATE photos SET favorite=0 WHERE id=3")
    other.close()
    before = dump(lib)
    r = lib.undo_last()
    assert r.status == "refused" and "changed since" in r.reason
    assert dump(lib) == before


def test_adding_100000_photos_to_an_album_undoes_quickly(lib, capsys):
    with lib.transaction():  # a commit per row would take minutes on a slow disk
        lib.conn.executemany("INSERT INTO photos(folder_id, path, taken_at) VALUES(1, ?, 0)",
                             [(f"C:\\pics\\big{n}.jpg",) for n in range(100_000)])
    ids = [r[0] for r in lib.q("SELECT id FROM photos WHERE path LIKE 'C:\\pics\\big%'")]
    a = lib.create_album("Everything")
    before = dump(lib)
    t0 = time.perf_counter()
    with lib.undoable("Add to album"):
        assert lib.add_to_album(a, ids) == 100_000
    t1 = time.perf_counter()
    r = lib.undo_last()
    t2 = time.perf_counter()
    assert r.status == "done"
    assert dump(lib) == before
    assert t2 - t1 < 5  # about 1 s on the dev PC; CI machines are slower
    with capsys.disabled():
        print(f"\n[undo timing] 100,000 album photos recorded in {t1 - t0:.3f} s, undone in {t2 - t1:.3f} s")


# ---- round 2 ---------------------------------------------------------------------------------------------
def test_refused_when_a_removed_faces_photo_was_changed(lib):
    # A scan keeps a photo's id when its file changes and reads it again: a removed face's box and embedding
    # belong to the old picture, so it isn't put back.
    lib.x("UPDATE faces SET manual=1 WHERE id=3")
    photo = lib.one("SELECT photo_id FROM faces WHERE id=3")[0]
    _older_step(lib)
    with lib.undoable("Remove a face tag"):
        lib.delete_faces([3])
        lib.cleanup_people()
    _refused(lib, lambda o: o.x("UPDATE photos SET fp='changed' WHERE id=?", (photo,)))
    assert lib.face(3) is None


def test_refused_when_a_tagged_faces_photo_was_changed(lib):
    rng = np.random.default_rng(11)
    _older_step(lib)
    with lib.undoable("Tag a face"):
        fid = lib.insert_face(3, _detected(rng), manual=True)
        lib.assign_faces([fid], lib.ids["mom"])
    _refused(lib, lambda o: o.x("UPDATE photos SET fp='changed' WHERE id=3"))
    assert lib.face(fid) is not None


def test_a_face_step_on_an_unchanged_photo_still_undoes(lib):
    lib.x("UPDATE faces SET manual=1 WHERE id=3")
    other = Database()
    other.x("UPDATE photos SET taken_at=1 WHERE id=1")  # another photo changed: no matter
    other.close()
    _round_trip(lib, lambda: (lib.delete_faces([3]), lib.cleanup_people()))


def test_undoing_a_merge_repairs_a_profile_photo_a_scan_picked_since(lib):
    i = lib.ids
    dad_faces = [r[0] for r in lib.q("SELECT id FROM faces WHERE person_id=?", (i["dad"],))]
    with lib.undoable("Merge"):
        lib.merge_people([i["dad"]], i["mom"])
    # A scan removed Mom's profile photo, and its cleanup picked one of Dad's former faces as hers.
    other = Database()
    cover = other.one("SELECT cover_face_id FROM people WHERE id=?", (i["mom"],))[0]
    other.x("UPDATE people SET cover_face_id=? WHERE id=?", (dad_faces[0], i["mom"]))
    other.x("UPDATE faces SET ignored=1 WHERE id=?", (cover,))
    other.close()
    assert lib.undo_last().status == "done"
    for pid in (i["mom"], i["dad"]):
        c = lib.one("SELECT cover_face_id FROM people WHERE id=?", (pid,))[0]
        assert lib.one("SELECT 1 FROM faces WHERE id=? AND person_id=? AND ignored=0", (c, pid)), pid


def test_undo_to_refuses_when_the_history_changed(lib):
    with lib.undoable("One"):
        lib.set_favorite([1], True)
    with lib.undoable("Two"):
        lib.set_favorite([2], True)
    one, two = [s for s, _ in reversed(_steps(lib))]
    before = dump(lib)
    # The menu showed [Three, Two, One] but Three is gone, or a new step came: nothing is undone.
    assert [r.status for r in lib.undo_to(one, [two + 5, two, one])] == ["changed"]
    assert [r.status for r in lib.undo_to(one, [one])] == ["changed"]
    assert [r.status for r in lib.undo_to(one + 100, [one + 100])] == ["changed"]
    assert dump(lib) == before and len(_steps(lib)) == 2
    # The toast's one step: only while it is the newest.
    assert [r.status for r in lib.undo_to(one, [one])] == ["changed"]
    assert [r.status for r in lib.undo_to(two, [two])] == ["done"]
    assert [r.status for r in lib.undo_to(one, [one])] == ["done"]
    assert lib.favorite_ids() == {5}


def test_only_the_newest_step_is_undone_even_when_asked_for_an_older_one(lib):
    with lib.undoable("One"):
        lib.set_favorite([1], True)
    with lib.undoable("Two"):
        lib.set_favorite([2], True)
    one = min(s for s, _ in _steps(lib))
    assert lib._undo(one, "One").status == "changed"
    assert lib.favorite_ids() == {1, 2, 5}


def test_a_face_delete_outside_a_step_that_rolls_back_keeps_its_crop(lib):
    # A scan's re-analysis whose later write fails: its face deletes roll back, and so must the crop unlinks.
    with pytest.raises(RuntimeError):
        with lib.transaction():
            lib.delete_faces([10, 11])
            raise RuntimeError("a later write failed")
    assert lib.face(10) is not None
    assert config.face_crop_path(10).read_bytes() == b"crop10"
    lib.delete_faces([10])
    assert not config.face_crop_path(10).exists()


def test_a_crash_after_the_undo_is_saved_is_finished_at_the_next_start(lib, monkeypatch):
    # The files follow the undo after its COMMIT; if RulZ stops in between, the next start puts the crops back.
    import rulz.undo as undo_mod

    lib.x("UPDATE faces SET manual=1 WHERE id IN (3, 4)")
    rng = np.random.default_rng(12)
    with lib.undoable("Edit"):
        lib.delete_faces([3, 4])
        new = lib.insert_face(2, _detected(rng), manual=True)
        _write_crop(new, b"new")
        lib.cleanup_people()
    with monkeypatch.context() as m:
        m.setattr(undo_mod, "_finish_files", lambda *a: None)  # "crashed" right after the COMMIT
        assert lib.undo_last().status == "done"
    assert not config.face_crop_path(3).exists() and lib.face(3) is not None
    lib._undo_maintenance()
    assert config.face_crop_path(3).read_bytes() == b"crop3"
    assert config.face_crop_path(4).read_bytes() == b"crop4"
    assert not any((config.data_dir() / "undo").iterdir())


def test_a_crash_before_the_undo_is_saved_leaves_the_step_and_files(lib, monkeypatch):
    lib.x("UPDATE faces SET manual=1 WHERE id=3")
    with lib.undoable("Remove a face tag"):
        lib.delete_faces([3])
        lib.cleanup_people()
    before = dump(lib)

    def crash(step_id):
        raise SystemExit("power cut")
    with monkeypatch.context() as m:  # not monkeypatch.undo(): that would also drop the test's RULZ_DATA_DIR
        m.setattr(lib, "_delete_step_rows", crash)
        with pytest.raises(SystemExit):
            lib.undo_last()
    assert dump(lib) == before and len(_steps(lib)) == 1
    lib._undo_maintenance()
    assert not config.face_crop_path(3).exists()
    assert lib.undo_last().status == "done"
    assert config.face_crop_path(3).read_bytes() == b"crop3"


def test_startup_maintenance_is_quick_with_a_big_history(lib, capsys):
    # 50 steps of 10,000 changes each (500,000 change rows), plus rows of a step cleared while it was recorded.
    for s in range(50):
        with lib.undoable(f"Step {s}"):
            lib.set_favorite([1], s % 2 == 0)
    steps = [sid for sid, _ in _steps(lib)]
    rows = [(steps[n % 50], "photos", "U", n, None) for n in range(500_000)]
    with lib.transaction():  # a commit per row would take minutes on a slow disk
        lib.conn.executemany("INSERT INTO undo_changes(step_id, tbl, op, k1, k2) VALUES(?,?,?,?,?)", rows)
    orphan = max(steps) + 7
    lib.x("INSERT INTO undo_changes(step_id, tbl, op, k1, k2) VALUES(?, 'photos', 'U', 1, NULL)", (orphan,))
    cid = lib.one("SELECT MAX(id) FROM undo_changes")[0]
    lib.x("INSERT INTO undo_values VALUES(?, 'favorite', 0, 1)", (cid,))
    t0 = time.perf_counter()
    lib._undo_maintenance()
    t = time.perf_counter() - t0
    assert lib.one("SELECT COUNT(*) FROM undo_changes WHERE step_id=?", (orphan,))[0] == 0
    assert lib.one("SELECT COUNT(*) FROM undo_values WHERE change_id=?", (cid,))[0] == 0
    assert len(_steps(lib)) == 50
    assert t < 1.0  # about 0.01 s on the dev PC
    with capsys.disabled():
        print(f"\n[maintenance timing] 500,000 logged changes in 50 steps: {t:.3f} s")


# ---- round 3 ---------------------------------------------------------------------------------------------
def test_refused_when_a_face_was_removed_while_its_picture_waited_to_be_read_again(lib):
    # A scan saw the file change: new fingerprint, faces_done=0, the old faces stay until it is read again. A
    # face removed in that window logs the new fingerprint, so the fingerprint alone can't tell.
    lib.x("UPDATE faces SET manual=1 WHERE id=3")
    photo = lib.one("SELECT photo_id FROM faces WHERE id=3")[0]
    other = Database()
    other.x("UPDATE photos SET fp='new', faces_done=0 WHERE id=?", (photo,))
    other.close()
    _older_step(lib)
    with lib.undoable("Remove a face tag"):
        lib.delete_faces([3])
        lib.cleanup_people()
    _refused(lib, lambda o: o.x("UPDATE photos SET faces_done=1 WHERE id=?", (photo,)))  # read again since
    assert lib.face(3) is None


def test_refused_while_a_faces_picture_is_waiting_to_be_read_again(lib):
    lib.x("UPDATE faces SET manual=1 WHERE id=3")
    photo = lib.one("SELECT photo_id FROM faces WHERE id=3")[0]
    _older_step(lib)
    with lib.undoable("Remove a face tag"):
        lib.delete_faces([3])
        lib.cleanup_people()
    # Same fingerprint (say, a scan was asked to read it again), but it is being read now.
    _refused(lib, lambda o: o.x("UPDATE photos SET faces_done=0 WHERE id=?", (photo,)))


def test_an_undo_inside_a_transaction_is_refused_before_it_changes_anything(lib):
    with lib.undoable("Favourites"):
        lib.set_favorite([1, 2], True)
    before = dump(lib)
    with lib.transaction():
        with pytest.raises(RuntimeError):
            lib.undo_last()
        with pytest.raises(RuntimeError):
            lib.undo_to(_steps(lib)[0][0])
    assert dump(lib) == before and len(_steps(lib)) == 1
    assert lib.undo_last().status == "done"


def test_undoing_an_add_resets_an_album_cover_set_meanwhile(lib):
    a = lib.ids["album"]
    with lib.undoable("Add to album"):
        lib.add_to_album(a, [4])
    other = Database()
    other.x("UPDATE albums SET cover_photo_id=4 WHERE id=?", (a,))  # another window made it the cover
    other.close()
    assert lib.undo_last().status == "done"
    assert lib.one("SELECT cover_photo_id FROM albums WHERE id=?", (a,))[0] is None
    assert not lib.one("SELECT 1 FROM album_photos WHERE album_id=? AND photo_id=4", (a,))


def test_undoing_an_album_step_keeps_a_cover_that_is_still_in_it(lib):
    a = lib.ids["album"]
    with lib.undoable("Add to album"):
        lib.add_to_album(a, [4])
    assert lib.undo_last().status == "done"
    assert lib.one("SELECT cover_photo_id FROM albums WHERE id=?", (a,))[0] == 2


def test_a_face_delete_in_a_library_that_still_reuses_ids_unlinks_under_the_lock(data_dir):
    # Not updated for 1.10.0 (the rebuild failed): a new face may take the id right after the commit, so the
    # old crop goes while the write lock is held, as before 1.10.0.
    db = Database()
    db.x("INSERT INTO folders(id, path, added_at) VALUES(1, 'C:\\pics', 0)")
    db.x("INSERT INTO photos(id, folder_id, path) VALUES(1, 1, 'C:\\pics\\1.jpg')")
    db.x("INSERT INTO faces(id, photo_id) VALUES(1, 1), (2, 1)")
    _write_crop(1, b"one")
    _write_crop(2, b"two")
    with db.transaction():
        db.delete_faces([1])
        assert config.face_crop_path(1).exists()  # an updated library: after the commit
    assert not config.face_crop_path(1).exists()
    sql = db.one("SELECT sql FROM sqlite_master WHERE name='faces'")[0]
    db.x("PRAGMA foreign_keys=OFF")
    with db.transaction():  # make it a library from before 1.10.0
        db.x("ALTER TABLE faces RENAME TO faces_x")
        db.x(sql.replace("AUTOINCREMENT", ""))
        db.x("INSERT INTO faces SELECT * FROM faces_x")
        db.x("DROP TABLE faces_x")
    db.x("PRAGMA foreign_keys=ON")
    assert not db.ids_never_reused()
    with db.transaction():
        db.delete_faces([2])
        assert not config.face_crop_path(2).exists()  # at once
    db.close()
