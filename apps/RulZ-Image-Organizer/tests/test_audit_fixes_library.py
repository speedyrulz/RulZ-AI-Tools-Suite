"""Fixes of the 2026 audit in the library itself: profile photos after a rescan, names in any language, edits of a
person who is gone, counts, regrouping with hidden groups, and the face behind a drawn box."""
import threading

import numpy as np
import pytest

from rulz import clustering
from rulz.db import Database, Gone, PersonGone
from rulz.faces import DetectedFace, FaceAttrs, FaceEngine


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def _library(db, n=4):
    db.x("INSERT INTO folders(id, path) VALUES(1, 'x')")
    db.conn.executemany("INSERT INTO photos(id, folder_id, path, faces_done) VALUES(?,1,?,1)",
                        [(i + 1, f"p{i}.jpg") for i in range(n)])


def _face(db, photo_id, person=None, emb=None, by="auto"):
    fid = db.insert_face(photo_id, DetectedFace((0.1, 0.1, 0.3, 0.3), 0.9, _unit(np.ones(128) if emb is None else emb),
                                                FaceAttrs()))
    if person is not None:
        db.x("UPDATE faces SET person_id=?, assigned_by=? WHERE id=?", (person, by, fid))
    return fid


def _cover(db, person):
    return db.one("SELECT cover_face_id FROM people WHERE id=?", (person,))[0]


# ---- 2: profile photos when a scan deletes faces ---------------------------------
@pytest.mark.parametrize("how", ["faces", "photo"])
def test_undo_works_after_a_scan_deleted_someone_elses_profile_photo(db, how):
    _library(db)
    anna, bob, group = db.create_person("Anna"), db.create_person("Bob"), db.create_person()
    a1, _a2 = _face(db, 1, anna), _face(db, 2, anna)
    b1, b2 = _face(db, 3, bob), _face(db, 4, bob)
    g1 = _face(db, 3, group)  # an unnamed group that is left empty
    db.cleanup_people()
    db.set_cover(bob, b1)
    db.enable_undo()
    scan = Database()  # the scan has a connection of its own
    try:
        if how == "faces":
            scan.delete_faces([b1, g1])
        else:
            scan.delete_photos([3])
    finally:
        scan.close()
    assert _cover(db, bob) == b2 and _cover(db, group) is None  # nobody ever sees one that is gone
    with db.undoable("Take 1 face away from Anna"):
        db.unassign_faces([a1])
    assert db.undo_last().status == "done"
    assert db.face(a1).person_id == anna and _cover(db, bob) == b2


def test_deleting_other_faces_leaves_a_chosen_profile_photo(db):
    _library(db)
    bob = db.create_person("Bob")
    faces = [_face(db, i, bob) for i in (1, 2, 3)]
    db.set_cover(bob, faces[1])
    db.delete_faces([faces[0]])
    db.delete_photos([3])
    assert _cover(db, bob) == faces[1]


# ---- 4 and 56: the same name in upper and lower case -----------------------------
@pytest.mark.parametrize("have, typed", [("Élodie", "élodie"), ("Jürgen", "JÜRGEN"), ("Ольга", "ольга"),
                                         ("Anna", " ANNA ")])
def test_person_by_name_ignores_case_in_any_language(db, have, typed):
    pid = db.create_person(have)
    db.create_person()
    assert db.person_by_name(typed).id == pid
    assert db.person_by_name("Someone else") is None and db.person_by_name("  ") is None


def test_person_by_name_prefers_the_exact_spelling(db):
    first, second = db.create_person("Élodie"), db.create_person("élodie")
    plain, lower = db.create_person("Bob"), db.create_person("bob")
    assert [db.person_by_name(n).id for n in ("Élodie", "élodie", "ÉLODIE", "Bob", "bob")] == \
        [first, second, first, plain, lower]


# ---- 5: an edit of a person who is gone ------------------------------------------
@pytest.mark.parametrize("edit", [
    lambda db, gone, anna, face: db.rename_person(gone, "Clara"),
    lambda db, gone, anna, face: db.set_hidden(gone, True),
    lambda db, gone, anna, face: db.set_cover(gone, face),
    lambda db, gone, anna, face: db.ungroup_person(gone),
    lambda db, gone, anna, face: db.merge_people([gone], anna),
    lambda db, gone, anna, face: db.merge_people([anna], gone),
], ids=["rename", "hide", "cover", "ungroup", "merge from", "merge into"])
def test_editing_a_person_who_is_gone_says_so(db, edit):
    _library(db)
    anna, group = db.create_person("Anna"), db.create_person()
    face = _face(db, 1, anna)
    db.x("DELETE FROM people WHERE id=?", (group,))  # e.g. a regroup, while the name dialog was open
    with pytest.raises(Gone):
        edit(db, group, anna, face)
    assert [p.name for p in db.people()] == ["Anna"] and db.face(face).person_id == anna


def test_merge_with_one_person_gone_changes_nothing(db):
    _library(db)
    anna, bob = db.create_person("Anna"), db.create_person("Bob")
    face = _face(db, 1, bob)
    with pytest.raises(PersonGone):
        db.merge_people([bob, 999], anna)
    assert db.person(bob).name == "Bob" and db.face(face).person_id == bob


def test_profile_photo_must_be_a_face_of_that_person(db):
    _library(db)
    anna, bob = db.create_person("Anna"), db.create_person("Bob")
    mine, theirs = _face(db, 1, anna), _face(db, 2, bob)
    db.set_cover(anna, mine)
    db.set_cover(anna, mine)  # the same again is fine
    for face in (theirs, 999):
        with pytest.raises(Gone):
            db.set_cover(anna, face)
    assert _cover(db, anna) == mine


# ---- 6: merging into someone who had no faces left -------------------------------
def test_merge_into_a_person_without_faces_picks_a_profile_photo(db):
    _library(db)
    anna, group = db.create_person("Anna"), db.create_person()
    face = _face(db, 1, group)
    db.cleanup_people()
    db.enable_undo()
    with db.undoable("Merge"):
        db.merge_people([group], anna)
    assert _cover(db, anna) == face
    assert db.undo_last().status == "done"
    assert _cover(db, anna) is None and _cover(db, group) == face


def test_merge_keeps_the_chosen_profile_photo(db):
    _library(db)
    anna, group = db.create_person("Anna"), db.create_person()
    chosen = _face(db, 1, anna)
    db.set_cover(anna, chosen)
    _face(db, 2, group, by="user")
    db.merge_people([group], anna)
    assert _cover(db, anna) == chosen


# ---- 12: regroup and hidden groups -----------------------------------------------
def test_regroup_keeps_hidden_groups_hidden(db):
    _library(db, 8)
    stranger, other = np.eye(128)[0], np.eye(128)[1]
    hidden, shown = db.create_person(), db.create_person()
    strangers = [_face(db, i, hidden, stranger) for i in (1, 2, 3, 4)]
    others = [_face(db, i, shown, other) for i in (5, 6, 7, 8)]
    db.set_hidden(hidden, True)
    clustering.regroup(db)
    assert {db.face(f).person_id for f in strangers} == {hidden} and db.person(hidden).hidden
    (visible,) = db.people()  # the other group is made anew
    assert visible.id != shown and {db.face(f).person_id for f in others} == {visible.id}


# ---- 59: counting people ---------------------------------------------------------
def test_stats_count_only_people_with_faces(db):
    _library(db)
    mom, dad = db.create_person("Mom"), db.create_person("Dad")
    group = db.create_person()
    _face(db, 1, mom)
    _face(db, 2, group)
    dads = _face(db, 3, dad)
    assert (db.stats()["people"], db.stats()["named"]) == (3, 2)
    db.ignore_faces([dads])
    assert (db.stats()["people"], db.stats()["named"]) == (2, 1) and len(db.people()) == 2
    assert db.person(dad) is not None  # the name itself is kept


# ---- 11: the face behind a drawn box ---------------------------------------------
@pytest.fixture
def embed():
    """Draws a box in a 1000 x 1000 picture in which the detector finds these faces; returns the box (x, y, w, h) of the
    face that was used, or None when the drawn box itself was embedded."""
    def run(drawn, found):
        eng = FaceEngine.__new__(FaceEngine)  # without the models
        x, y, w, h = drawn
        pad = 0.35 * max(w, h)
        x0, y0 = int(max(0, x - pad)), int(max(0, y - pad))

        def detect(crop, score_threshold=None):
            scale = crop.shape[1] / (int(min(1000, x + w + pad)) - x0)
            rows = np.zeros((len(found), 15), np.float32)
            for row, (fx, fy, fw, fh) in zip(rows, found):
                row[:4] = (fx - x0) * scale, (fy - y0) * scale, fw * scale, fh * scale
                row[14] = 0.9
            rows[:, 13] = range(len(found))
            return rows

        used = []
        eng._detect_raw = detect
        eng.analyze_row = lambda crop, row: (used.append(found[int(row[13])]) or np.ones(128, np.float32), FaceAttrs())
        eng.expression = lambda face: (None, None)
        eng.recognizer_lock = threading.Lock()
        eng.recognizer = type("R", (), {"feature": staticmethod(lambda face: np.ones((1, 128), np.float32))})()
        box = tuple(v / 1000 for v in drawn)
        face = eng._embed_region(np.zeros((1000, 1000, 3), np.uint8), box)
        assert face.box == box and face.score == pytest.approx(0.9 if used else 0)
        return used[0] if used else None

    return run


def test_drawn_box_never_takes_the_face_next_to_it(embed):
    beside = (510, 350, 100, 130)
    assert embed((200, 300, 300, 300), [beside]) is None
    assert embed((200, 300, 300, 300), [(460, 350, 100, 130)]) is None  # reaches into the box a little
    assert embed((440, 380, 50, 50), [(500, 350, 60, 80)]) is None      # a small box: the crop is enlarged


def test_drawn_box_takes_the_face_it_was_drawn_on(embed):
    face, beside = (300, 350, 120, 150), (505, 350, 100, 130)
    assert embed((200, 300, 300, 300), [beside, face]) == face  # a loose box
    assert embed((310, 385, 100, 30), [beside, face]) == face   # only the eyes
    assert embed((290, 340, 60, 70), [face]) == face            # a corner: the face's middle is just outside
    assert embed((200, 300, 300, 300), [(210, 310, 80, 90), face]) == face  # two in the box: the nearest its middle


def test_names_with_sharp_s_and_double_s_are_two_names(db):
    weiss = db.create_person("Weiß")
    assert db.person_by_name("Weiss") is None and db.person_by_name("weiß").id == weiss


# ---- regrouping keeps what the user merged ------------------------------------------------------------------------
def _two_looks(db):
    """Two unnamed groups of three faces each that look nothing alike, as one person can."""
    _library(db, 9)
    groups = []
    for look in (0, 1):
        pid = db.create_person()
        groups.append((pid, [_face(db, 3 * look + i, pid, np.eye(128)[look]) for i in (1, 2, 3)]))
    return groups


def _people_of(db, faces):
    return {db.face(f).person_id for f in faces}


def test_regroup_keeps_groups_the_user_merged(db):
    (a, a_faces), (b, b_faces) = _two_looks(db)
    alone = db.create_person()
    others = [_face(db, i, alone, np.eye(128)[2]) for i in (7, 8, 9)]
    db.merge_people([b], a)
    for _ in range(2):
        clustering.regroup(db)
        assert _people_of(db, a_faces + b_faces) == {a}
    assert len(db.people()) == 2 and alone not in _people_of(db, others)  # a group nobody merged is made anew
    assert {db.face(f).assigned_by for f in a_faces + b_faces} == {"auto"}  # nobody confirmed these faces
    db.merge_people([a], *_people_of(db, others))  # merged on into another group
    clustering.regroup(db)
    assert len(_people_of(db, a_faces + b_faces + others)) == 1


def test_a_merge_that_was_undone_or_never_was_one_is_not_kept(db):
    (a, a_faces), (b, b_faces) = _two_looks(db)
    db.merge_people([a], a)
    assert db.enable_undo() is not False
    with db.undoable("Merge"):
        db.merge_people([b], a)
    assert db.one("SELECT merged FROM people WHERE id=?", (a,))[0] == 1
    assert db.undo_last().status == "done"
    assert [r[0] for r in db.q("SELECT merged FROM people")] == [0, 0]
    clustering.regroup(db)
    assert _people_of(db, a_faces).isdisjoint(_people_of(db, b_faces)) and not {a, b} & _people_of(db, a_faces + b_faces)


def test_a_library_of_an_older_version_gets_the_merged_mark(db):
    db.create_person("Mom")
    path = db.path
    db.x("ALTER TABLE people DROP COLUMN merged")
    again = Database(path)
    assert [tuple(r) for r in again.q("SELECT name, merged FROM people")] == [("Mom", 0)]
    again.close()
