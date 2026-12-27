"""People cleanup (2.9.0), the part without a window: "these two are not the same person" and what grouping makes of it,
merge suggestions, faces that look least like a person, splitting a person, and the faces nobody has a name for.

The faces are made up: every person has a direction of their own in the 128 numbers, every face of theirs is near it."""
import hashlib
import re
import sqlite3

import numpy as np
import pytest

from rulz import backup, clustering, config, scanner, undo
from rulz import db as db_mod
from rulz.db import Database, PersonGone
from rulz.duplicates import IDENTICAL, move_work
from rulz.faces import DetectedFace, FaceAttrs
from test_scanner import _analyze, _photos
from test_undo import _round_trip, dump
from test_video_scan import app


# ---- making a library ---------------------------------------------------------------------------------------------
def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Look:
    """Made-up people. Two faces of one person are about 0.55 alike, of two people about ``0.55 * alike``."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.first = unit(self.rng.normal(size=128))

    def who(self, alike=0.0, to=None):
        a = self.first if to is None else to
        b = self.rng.normal(size=128)
        return unit(alike * a + np.sqrt(1 - alike * alike) * unit(b - a * (a @ b)))

    def faces(self, who, n, near=0.74):
        return [unit(near * who + np.sqrt(1 - near * near) * unit(self.rng.normal(size=128))) for _ in range(n)]


@pytest.fixture
def look():
    return Look()


def photo(db, fp=None, kind=0, size=(1000, 1000), taken=None):
    if not db.one("SELECT 1 FROM folders"):
        db.x("INSERT INTO folders(id, path) VALUES(1, 'x')")
    n = (db.one("SELECT MAX(id) FROM photos")[0] or 0) + 1
    return db.x("INSERT INTO photos(folder_id, path, fp, kind, width, height, taken_at, faces_done) "
                "VALUES(1,?,?,?,?,?,?,1)", (f"p{n}", fp or f"fp{n}", kind, *size, taken or 1e9 + n)).lastrowid


def add(db, vec, person=None, by=None, at=None, when=None, box=(.1, .1, .3, .3), score=.9, yaw=None):
    """One face, on a photo of its own unless ``at`` says which. ``when``: (from, to) in a video."""
    if at is None:
        at = photo(db, kind=int(when is not None))
    fid = db.insert_face(at, DetectedFace(box, score, vec, FaceAttrs(yaw=yaw)),
                         when=None if when is None else (when[0], *when))
    db.x("UPDATE faces SET person_id=?, assigned_by=? WHERE id=?", (person, by or ("auto" if person else None), fid))
    return fid


def group(db, vecs, name=None, by="auto"):
    pid = db.create_person(name)
    ids = [add(db, v, pid, by) for v in vecs]
    db.cleanup_people()
    return pid, ids


def pairs(db):
    return [tuple(r) for r in db.q("SELECT a, b FROM not_same ORDER BY a, b")]


def person_of(db, fid):
    return db.one("SELECT person_id FROM faces WHERE id=?", (fid,))[0]


def owners(db, ids):
    return {person_of(db, f) for f in ids}


def together(db):
    """Pairs of "not the same" faces that are in one person all the same."""
    return db.q("SELECT n.a, n.b FROM not_same n JOIN faces x ON x.id=n.a JOIN faces y ON y.id=n.b "
                "WHERE x.person_id=y.person_id")


@pytest.fixture
def two(db, look):
    """Anna and Berta, sisters: unnamed groups of 12 faces each that a looser level puts together."""
    a = look.who()
    b = look.who(.62, a)
    (anna, fa), (berta, fb) = group(db, look.faces(a, 12)), group(db, look.faces(b, 12))
    return anna, fa, berta, fb


# ---- "these two are not the same person" --------------------------------------------------------------------------
def test_an_answer_is_kept_as_pairs_of_faces(db, two):
    anna, fa, berta, fb = two
    db.say_not_same(berta, anna)
    got = pairs(db)
    assert len(got) == 64 and all(x < y and x in fa and y in fb for x, y in got)
    assert len({x for x, _ in got}) == len({y for _, y in got}) == 8
    db.say_not_same(anna, berta)
    assert pairs(db) == got  # the same answer again changes nothing


def test_an_answer_about_someone_who_is_gone(db, two):
    anna, _, berta, _ = two
    db.ungroup_person(berta)
    for a, b in ((anna, berta), (berta, anna), (anna, 999)):
        with pytest.raises(PersonGone):
            db.say_not_same(a, b)
    with pytest.raises(ValueError):
        db.say_not_same(anna, anna)
    assert not pairs(db)


def test_the_faces_that_speak_for_a_person(db, look):
    a, b = look.who(), look.who()
    pid = db.create_person("Anna")
    by_user = [add(db, v, pid, "user") for v in look.faces(a, 3)]
    film = [add(db, v, pid, when=(0, 5000), score=.99) for v in look.faces(a, 3)]
    burst = photo(db)
    same_photo = [add(db, v, pid, at=burst, score=.99) for v in look.faces(a, 4, .9)]
    clear = [add(db, v, pid, score=.95) for v in look.faces(a, 6)]
    wrong = [add(db, v, pid, score=.99) for v in look.faces(b, 2)]
    nobody = add(db, a, pid)
    db.x("UPDATE faces SET ignored=1 WHERE id=?", (nobody,))
    other, _ = group(db, look.faces(b, 1), "Berta")
    db.say_not_same(pid, other)
    chosen = {x for x, _ in pairs(db)}
    assert len(chosen) == 8 and set(by_user) <= chosen
    assert not chosen & {*film, *wrong, nobody} and len(chosen & set(same_photo)) == 1
    assert len(chosen & set(clear)) == 4


def test_someone_only_in_videos_or_without_embeddings_can_be_told_apart_too(db, look):
    a = db.create_person("Anna")
    film = [add(db, v, a, when=(0, 5000)) for v in look.faces(look.who(), 2)]
    b, fb = group(db, look.faces(look.who(), 2), "Berta")
    db.x("UPDATE faces SET embedding=NULL WHERE person_id=?", (b,))
    db.say_not_same(a, b)
    assert pairs(db) == [(x, y) for x in film for y in fb]


def test_pairs_go_with_a_merge_but_not_the_ones_with_others(db, two, look):
    anna, fa, berta, fb = two
    carla, fc = group(db, look.faces(look.who(), 3))
    db.say_not_same(anna, berta)
    db.say_not_same(berta, carla)
    db.merge_people([anna], berta)
    assert {(x in fa or x in fb, y in fc) for x, y in pairs(db)} == {(True, True)} and len(pairs(db)) == 24
    assert not together(db)
    db.merge_people([carla], berta)
    assert not pairs(db)


def test_moving_a_face_takes_its_answers_away(db, two, look):
    anna, fa, berta, fb = two
    carla, _ = group(db, look.faces(look.who(), 3))
    db.say_not_same(anna, berta)
    db.say_not_same(anna, carla)
    x = pairs(db)[0][0]
    of = lambda f: [p for p in pairs(db) if f in p]  # noqa: E731
    n = len(pairs(db))
    db.assign_faces([x], anna)  # "yes, this is her"
    assert len(pairs(db)) == n
    db.assign_faces([x], berta)
    assert not of(x) and len(pairs(db)) == n - 11 and not together(db)
    for change in (db.unassign_faces, db.ignore_faces):
        x = pairs(db)[0][0]
        change([x])
        assert not of(x) and pairs(db)
    db.ungroup_person(anna)
    assert not pairs(db)


def test_an_unsorted_face_keeps_its_answers_when_it_gets_a_person(db, two, look):
    anna, fa, berta, fb = two
    carla, _ = group(db, look.faces(look.who(), 3))
    db.say_not_same(anna, berta)
    x, y = pairs(db)[0]
    db.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE id=?", (x,))  # as a stricter regroup leaves it
    db.assign_faces([x], carla)
    assert (x, y) in pairs(db)
    db.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE id=?", (x,))
    db.assign_faces([x], berta)  # the user says that it is Berta: the answer can't hold any more
    assert not [p for p in pairs(db) if x in p] and not together(db)


def test_two_paired_faces_put_to_one_person_together(db, two, look):
    anna, _, berta, _ = two
    db.say_not_same(anna, berta)
    x, y = pairs(db)[0]
    db.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE id IN (?,?)", (x, y))
    db.assign_faces([x, y], db.create_person("Carla"))
    assert (x, y) not in pairs(db) and not together(db)


@pytest.mark.parametrize("edit", [
    lambda db, a, b, c, f: db.say_not_same(b, c),
    lambda db, a, b, c, f: db.say_not_same(a, b),              # adds nothing but what a second look finds
    lambda db, a, b, c, f: db.merge_people([a], b),
    lambda db, a, b, c, f: db.merge_people([a, c], b),
    lambda db, a, b, c, f: db.assign_faces(f[:5], b),
    lambda db, a, b, c, f: db.assign_faces(f, c),
    lambda db, a, b, c, f: db.unassign_faces(f[:5]),
    lambda db, a, b, c, f: db.ignore_faces(f[:5]),
    lambda db, a, b, c, f: db.ungroup_person(a),
    lambda db, a, b, c, f: db.delete_faces(f[:2]),
    lambda db, a, b, c, f: db.split_person(a, f[:4]),
    lambda db, a, b, c, f: db.split_person(a, f[:4], name="Dora"),
    lambda db, a, b, c, f: db.split_person(a, f[:4], target_id=b),
    lambda db, a, b, c, f: db.unignore_faces([g for g in f if db.one("SELECT ignored FROM faces WHERE id=?", (g,))[0]]),
], ids=["say", "say again", "merge", "merge three", "move", "move all", "take away", "not a face", "ungroup", "delete",
        "split", "split and name", "split to someone", "a face after all"])
def test_undo_brings_back_exactly_what_was_there(db, two, look, edit):
    anna, fa, berta, fb = two
    carla, _ = group(db, look.faces(look.who(), 3), "Carla")
    db.ignore_faces([add(db, look.first)])
    junk = db.one("SELECT id FROM faces WHERE ignored=1")[0]
    db.enable_undo()
    db.say_not_same(anna, berta)
    db.say_not_same(anna, carla)
    before = dump(db)
    with db.undoable("Edit"):
        edit(db, anna, berta, carla, [*fa, junk])
    if dump(db) == before:  # the same answer again
        assert not db.undo_steps()
        return
    assert not together(db)
    assert db.undo_last().status == "done" and dump(db) == before


def test_an_answer_undone_and_given_again(db, two):
    anna, _, berta, _ = two
    db.enable_undo()
    _round_trip(db, lambda: db.say_not_same(anna, berta))
    with db.undoable("Not the same"):
        db.say_not_same(anna, berta)
    assert len(pairs(db)) == 64
    with db.undoable("Merge"):
        db.merge_people([anna], berta)
    assert db.undo_last().status == "done" and len(pairs(db)) == 64
    assert db.undo_last().status == "done" and not pairs(db)


def test_an_undo_whose_faces_are_gone_changes_nothing(db, two):
    anna, _, berta, _ = two
    db.enable_undo()
    db.say_not_same(anna, berta)
    x, _ = pairs(db)[0]
    with db.undoable("Take away"):
        db.unassign_faces([x])
    other = Database()
    other.delete_photos([other.one("SELECT photo_id FROM faces WHERE id=?", (x,))[0]])
    other.close()
    before = dump(db)
    assert db.undo_last().status == "refused" and dump(db) == before


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("edit", [
    lambda db, a, b, c, x: db.assign_faces([x], c),
    lambda db, a, b, c, x: db.unassign_faces([x]),
    lambda db, a, b, c, x: db.merge_people([a], b),
], ids=["move", "take away", "merge"])
def test_an_undo_without_the_other_end_of_an_answer(db, two, look, edit, batched):
    """A face the step didn't touch is gone since (its photo was read again). Only the pairs with it stay away."""
    anna, _, berta, _ = two
    carla, _ = group(db, look.faces(look.who(), 3))
    db.enable_undo()
    db.say_not_same(anna, berta)
    x, y = pairs(db)[0]
    before = pairs(db)
    with db.undoable("Edit"):
        edit(db, anna, berta, carla, x)
    other = Database()
    other.delete_photos([other.one("SELECT photo_id FROM faces WHERE id=?", (y,))[0]])
    other.close()
    assert db._undo(db.undo_steps()[0][0], "Edit", batched).status == "done"
    assert person_of(db, x) == anna and pairs(db) == [p for p in before if y not in p]
    assert not together(db) and not db.q("PRAGMA foreign_key_check")


def test_an_undo_minds_only_the_answers_of_its_own_faces(db, two, look):
    """Whatever is wrong with an answer elsewhere, an undo that has nothing to do with it goes through."""
    anna, fa, berta, fb = two
    carla, fc = group(db, look.faces(look.who(), 3), by="user")
    db.conn.executemany("INSERT INTO not_same VALUES(?,?)", [(fc[0], fc[1]), (fa[0], fa[1])])
    db.enable_undo()
    with db.undoable("Favorite"):
        db.set_favorite([1])
    assert db.undo_last().status == "done" and person_of(db, fa[0]) == anna
    with db.undoable("Take away"):
        db.unassign_faces([fb[0]])
    assert db.undo_last().status == "done" and person_of(db, fb[0]) == berta and person_of(db, fa[0]) == anna


def test_an_undo_and_what_grouping_did_since(db, look):
    """The answer kept a face out of Anna. It went with the face it was about, grouping put the other one in, and now
    the undo brings the first face and the answer back."""
    a = look.who()
    anna, fa = group(db, look.faces(a, 6, .9), "Anna")
    other = add(db, look.faces(a, 1, .9)[0])
    db.x("INSERT INTO not_same VALUES(?,?)", (fa[0], other))
    db.enable_undo()
    with db.undoable("Take away"):
        db.unassign_faces([fa[0]])
    clustering.cluster(db)
    assert person_of(db, other) == anna
    assert db.undo_last().status == "done"
    assert person_of(db, fa[0]) == anna and person_of(db, other) is None and pairs(db) == [(fa[0], other)]


def test_a_face_added_since_with_an_answer_isnt_undone_away(db, two, look):
    """The new face got an answer after the step: taking the face away again would lose it."""
    anna, _, berta, _ = two
    db.enable_undo()
    with db.undoable("Tag a face"):
        new = db.insert_face(1, DetectedFace((.5, .5, .1, .1), 0, look.first, FaceAttrs()), manual=True)
    db.x("INSERT INTO not_same VALUES(1,?)", (new,))
    assert db.undo_last().reason == undo.REASON_ADDED


# ---- faces that are replaced ---------------------------------------------------------------------------------------
def test_a_photo_analyzed_again_keeps_the_answers(db, tmp_path, look):
    _photos(tmp_path / "pics", 1)
    db.add_folder(str(tmp_path / "pics"))
    scanner.sync_files(db, lambda *a: None, lambda: False)
    a, b, c = (look.who() for _ in range(3))
    boxes = [((.1, .1, .2, .2), a), ((.6, .1, .2, .2), b), ((.1, .6, .2, .2), c)]
    _analyze(db, boxes)
    old = [r[0] for r in db.q("SELECT id FROM faces ORDER BY id")]
    people = [db.create_person(n) for n in "ABC"]
    for f, p in zip(old, people):
        db.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?", (p, f))
    elsewhere = add(db, look.who(), db.create_person("D"))
    db.say_not_same(people[0], people[1])                    # both ends are in this photo
    db.say_not_same(people[0], db.one("SELECT id FROM people WHERE name='D'")[0])
    _analyze(db, boxes[::-1])                                # found in another order: the new ids are too
    new = [db.one("SELECT id FROM faces WHERE person_id=?", (p,))[0] for p in people]
    assert not set(new) & set(old) and new == sorted(new, reverse=True)
    assert sorted(pairs(db)) == sorted([(new[1], new[0]), (elsewhere, new[0])])


def test_a_video_read_again_keeps_the_answers(db, look):
    a, b, c, d = (look.who() for _ in range(4))
    pid = photo(db, kind=1)
    with db.transaction():
        old = scanner._replace_appearances(db, pid, [app(0, 9000, v) for v in (a, b, c)])
    people = [db.create_person(n) for n in "ABC"]
    for f, p in zip(old, people):
        db.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?", (p, f))
    dora, (elsewhere,) = group(db, [d], "D")
    db.say_not_same(people[0], people[1])
    db.say_not_same(people[1], dora)
    db.say_not_same(people[2], dora)
    with db.transaction():
        new = scanner._replace_appearances(db, pid, [app(0, 9000, b), app(5000, 9000, a)])  # C was cut out
    assert pairs(db) == sorted([(new[0], new[1]), (elsewhere, new[0])]) and not together(db)


def test_two_old_faces_in_one_new_one_never_contradict_it(db, look):
    v = look.who()
    pid = photo(db, kind=1)
    with db.transaction():
        one, two_ = scanner._replace_appearances(db, pid, [app(0, 2000, v), app(30_000, 40_000, v)])
    (a, _), (b, fb), (c, fc) = (group(db, look.faces(look.who(), 1), n) for n in "ABC")
    db.assign_faces([one], a)
    db.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?", (b, two_))
    db.conn.executemany("INSERT INTO not_same VALUES(?,?)", [(one, two_), (two_, fc[0])])
    db.x("INSERT INTO not_same VALUES(?,?)", (two_, db.one("SELECT id FROM faces WHERE person_id=? AND photo_id<>?",
                                                          (a, pid))[0]))
    with db.transaction():
        new, = scanner._replace_appearances(db, pid, [app(0, 2000, v)])
    assert person_of(db, new) == a and not pairs(db)  # C isn't B, which says nothing about A


@pytest.mark.parametrize("first", ["the same person", "someone else", "not a face"])
def test_the_second_of_two_old_faces_in_one(db, look, first):
    """A video has two faces that look alike, and only one is left when it is read again. The answer about the second
    goes on with it when both were one person, not when the first was someone else's or no face."""
    v = look.who()
    pid = photo(db, kind=1)
    with db.transaction():
        one, two_ = scanner._replace_appearances(db, pid, [app(0, 2000, v), app(30_000, 40_000, v)])
    (a, _), (b, _), (c, fc) = (group(db, look.faces(look.who(), 1), n) for n in "ABC")
    db.assign_faces([one], b if first == "the same person" else a)
    if first == "not a face":
        db.ignore_faces([one])
    db.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?", (None if first == "not a face" else b, two_))
    db.x("INSERT INTO not_same VALUES(?,?)", (two_, fc[0]))
    with db.transaction():
        new, = scanner._replace_appearances(db, pid, [app(0, 2000, v)])
    assert pairs(db) == ([(fc[0], new)] if first == "the same person" else [])


@pytest.fixture
def twins(db, look):
    """Two identical photos, the second about to go, and two others in the library."""
    keep, gone = photo(db, "same"), photo(db, "same")
    (a, _), (b, fb), (c, fc) = (group(db, look.faces(look.who(), 1), n) for n in "ABC")
    boxes = [(.1, .1, .2, .2), (.6, .1, .2, .2)]

    def remove():
        with db.transaction():
            move_work(db, gone, keep, IDENTICAL)
            db.delete_photos([gone])
        db.cleanup_people()
        assert not together(db)
    return keep, gone, (a, b, c), (fb[0], fc[0]), boxes, look.first, remove


def test_a_removed_duplicate_hands_its_answers_on(db, twins):
    keep, gone, (a, b, c), (fb, fc), boxes, v, remove = twins
    k = [add(db, v, at=keep, box=x) for x in boxes]          # not grouped yet
    o = [add(db, v, p, at=gone, box=x) for p, x in zip((a, b), boxes)]
    db.conn.executemany("INSERT INTO not_same VALUES(?,?)", [(o[0], o[1]), (fc, o[0])])
    remove()
    assert pairs(db) == sorted([(k[0], k[1]), (fc, k[0])]) if k[0] < fc else [(fc, k[0]), (k[0], k[1])]


def test_a_face_the_kept_photo_lacks_moves_with_its_answers(db, twins):
    keep, gone, (a, _, _), (fb, _), boxes, v, remove = twins
    o = add(db, v, a, at=gone, box=boxes[0])
    db.x("INSERT INTO not_same VALUES(?,?)", (fb, o))
    remove()
    assert pairs(db) == [(fb, o)] and db.one("SELECT photo_id FROM faces WHERE id=?", (o,))[0] == keep


def test_two_faces_that_become_one_have_no_answer_between_them(db, twins):
    keep, gone, (a, b, _), _, boxes, v, remove = twins
    k, o = add(db, v, a, at=keep, box=boxes[0]), add(db, v, b, at=gone, box=boxes[0])
    db.x("INSERT INTO not_same VALUES(?,?)", (k, o))
    remove()
    assert not pairs(db) and person_of(db, k) == a


def test_a_guess_gives_way_to_the_answer_of_its_twin(db, twins):
    """RulZ put the kept photo's face to B; of its twin the user said that it isn't B."""
    keep, gone, (a, b, _), (fb, _), boxes, v, remove = twins
    k, o = add(db, v, b, at=keep, box=boxes[0]), add(db, v, a, at=gone, box=boxes[0])
    db.x("INSERT INTO not_same VALUES(?,?)", (fb, o))
    remove()
    assert person_of(db, k) is None and pairs(db) == [(min(fb, k), max(fb, k))]


def test_the_users_own_word_about_a_face_counts_more_than_an_answer(db, twins):
    keep, gone, (a, b, c), (fb, fc), boxes, v, remove = twins
    k1 = add(db, v, b, "user", at=keep, box=boxes[0])         # "this is B", also where RulZ thought A
    o1 = add(db, v, a, at=gone, box=boxes[0])
    k2 = add(db, v, a, at=keep, box=boxes[1])                 # RulZ thought A, of the twin the user said B
    o2 = add(db, v, b, "user", at=gone, box=boxes[1])
    db.conn.executemany("INSERT INTO not_same VALUES(?,?)", [(fb, o1), (fc, o1), (fb, k2), (fc, k2)])
    assert (o2, k1) and not remove()
    assert owners(db, [k1, k2]) == {b} and not pairs(db)


def test_the_name_of_a_removed_twin_ends_the_answer_against_it(db, twins, look):
    """RulZ lost whose face the kept one is (a stricter regroup), but it still has its answer: not A. The user said of
    its twin that it is A. It is as if they had said so of the kept face itself."""
    keep, gone, (a, b, _), (_, fc), boxes, v, remove = twins
    k = add(db, v, at=keep, box=boxes[0])
    add(db, v, a, "user", at=gone, box=boxes[0])
    named, guess = add(db, look.first, a, "user"), add(db, look.first, a)
    db.conn.executemany("INSERT INTO not_same VALUES(?,?)", [(k, named), (k, guess), (fc, k)])
    remove()
    assert owners(db, [k, named, guess]) == {a} and pairs(db) == [(fc, k)]


@pytest.mark.parametrize("kept_is_junk", [True, False])
def test_no_answer_is_about_a_face_that_is_none(db, twins, kept_is_junk):
    """One of the twins has an answer and no person, the other is "not a face"."""
    keep, gone, _, (fb, _), boxes, v, remove = twins
    k, o = add(db, v, at=keep, box=boxes[0]), add(db, v, at=gone, box=boxes[0])
    db.ignore_faces([k if kept_is_junk else o])
    db.x("INSERT INTO not_same VALUES(?,?)", (fb, o if kept_is_junk else k))
    remove()
    assert not pairs(db) and db.one("SELECT ignored FROM faces WHERE id=?", (k,))[0]


def test_an_answer_about_whom_the_twin_is_not(db, twins):
    """The user said that the kept face isn't A. What was said about A, where RulZ put its twin, isn't about it."""
    keep, gone, (a, _, _), (fb, _), boxes, v, remove = twins
    k, o = add(db, v, a, at=keep, box=boxes[0]), add(db, v, a, at=gone, box=boxes[0])
    db.unassign_faces([k])
    db.x("INSERT INTO not_same VALUES(?,?)", (fb, o))
    remove()
    assert person_of(db, k) is None and not pairs(db)


def test_deleting_a_photo_leaves_no_dangling_answers(db, two):
    anna, _, berta, _ = two
    db.say_not_same(anna, berta)
    x = pairs(db)[0][0]
    db.delete_photos([db.one("SELECT photo_id FROM faces WHERE id=?", (x,))[0]])
    assert len(pairs(db)) == 56 and not db.q("PRAGMA foreign_key_check")


# ---- grouping ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", [.25, .30, .40, .50])
def test_an_answer_survives_a_regroup_at_any_level(db, two, level):
    anna, fa, berta, fb = two
    clustering.regroup(db, .25)
    assert len(owners(db, fa + fb)) == 1, "without the answer the loose level puts them together"
    db.ungroup_person(person_of(db, fa[0]))
    db.x("UPDATE faces SET assigned_by=NULL")
    for ids in (fa, fb):
        p = db.create_person()
        db.conn.executemany("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?", [(p, f) for f in ids])
    db.say_not_same(person_of(db, fa[0]), person_of(db, fb[0]))
    n = pairs(db)
    for t in (level, .25, .5, .3):
        clustering.regroup(db, t)
        assert not together(db) and pairs(db) == n
        assert not (owners(db, fa) & owners(db, fb)) - {None}, t  # not only the paired faces are kept apart
        if t <= .3:
            assert len(owners(db, fa) - {None}) == len(owners(db, fb) - {None}) == 1
            assert sum(person_of(db, f) is None for f in fa + fb) <= 2


def test_an_answer_about_a_named_person_survives_a_looser_regroup(db, two):
    """The unnamed group is made anew. None of its faces may flow to the named one, not only the paired ones."""
    anna, fa, berta, fb = two
    db.rename_person(anna, "Anna")
    db.say_not_same(anna, berta)
    clustering.regroup(db, .25)
    assert owners(db, fa) == {anna} and anna not in owners(db, fb) and not together(db)
    assert len(owners(db, fb) - {None}) == 1 and sum(person_of(db, f) is None for f in fb) <= 1


def test_a_face_never_goes_to_a_person_it_is_paired_with(db, look):
    a = look.who()
    anna, fa = group(db, look.faces(a, 3, .9), "Anna")
    x, y = (add(db, v) for v in look.faces(a, 2, .9))
    db.x("INSERT INTO not_same VALUES(?,?)", (fa[0], x))
    clustering.cluster(db)
    assert person_of(db, y) == anna and person_of(db, x) is None
    assert x not in dict(clustering.suggestions(db, anna))


def test_of_two_paired_faces_the_better_match_goes(db, look):
    a = look.who()
    anna, _ = group(db, look.faces(a, 5, .9), "Anna")
    worse, better = add(db, look.faces(a, 1, .8)[0]), add(db, look.faces(a, 1, .97)[0])
    db.x("INSERT INTO not_same VALUES(?,?)", (worse, better))
    clustering.cluster(db)
    assert person_of(db, better) == anna and person_of(db, worse) is None


def test_a_pair_in_a_chain_of_look_alikes_divides_it(db, look):
    """Two people and a few faces between them, which link them. One answer about one face of each."""
    a, b = look.who(), look.who()
    fa, fb = ([add(db, v) for v in look.faces(w, 30)] for w in (a, b))
    between = [add(db, v) for v in look.faces(unit(a + b), 3, .9)]
    db.x("INSERT INTO not_same VALUES(?,?)", (fa[3], fb[7]))
    clustering.cluster(db, .35)
    assert not together(db) and not (owners(db, fa) & owners(db, fb)) - {None}
    assert len(owners(db, fa)) == len(owners(db, fb)) == 1 and between


def test_grouping_is_the_same_every_time(data_dir, tmp_path, look):
    got = []
    vecs = [v for w in (look.who(.6), look.who(.6), look.who(.6)) for v in look.faces(w, 40)]
    for n in range(2):
        d = Database(tmp_path / f"{n}.db")
        ids = [add(d, v) for v in vecs]
        d.conn.executemany("INSERT INTO not_same VALUES(?,?)",
                           [(ids[a], ids[b]) for a, b in ((0, 50), (2, 90), (60, 99))])
        clustering.cluster(d, .2)
        assert not together(d)
        got.append([person_of(d, f) for f in ids])
        d.close()
    assert got[0] == got[1] and len(set(got[0]) - {None}) == 3


def test_an_answer_given_while_grouping_computes(db, look, monkeypatch):
    """The user answers on the window's connection after the pass read everything."""
    a = look.who()
    b = look.who(.62, a)
    anna, fa = group(db, look.faces(a, 4, .9), "Anna")
    x = add(db, look.faces(a, 1, .9)[0])
    ids = [[add(db, v, by="auto") for v in look.faces(w, 10)] for w in (look.who(to=a), b)]
    db.x("UPDATE faces SET assigned_by=NULL WHERE person_id IS NULL")
    ui, real, asked = Database(), db.rejected_pairs, []

    def read_then_the_user_answers():
        out = real()
        if not asked:
            asked.append(1)
            ui.conn.executemany("INSERT INTO not_same VALUES(?,?)", [(fa[0], x), (ids[1][0], ids[1][1])])
        return out
    monkeypatch.setattr(db, "rejected_pairs", read_then_the_user_answers)
    clustering.cluster(db)
    ui.close()
    assert asked and person_of(db, x) is None and not together(db)
    assert len(owners(db, ids[0])) == 1 and None not in owners(db, ids[0])  # the other group is made all the same
    assert len(owners(db, ids[1]) - {None}) >= 1                            # and so is what the answer leaves of this


def _old_pass(db, t_assign, candidates, known_where, enough):
    """clustering._cluster_pass of 2.8.0, word for word but for its comments."""
    t_link = t_assign + 0.05
    cand_ids, _, cand = db.embeddings(candidates)
    if len(cand_ids) == 0:
        return 0, 0
    fresh = {r[0] for r in db.q("SELECT id FROM faces WHERE person_id IS NULL AND assigned_by IS NULL")}
    rejected = db.rejected_pairs()
    assignments = {}
    known_ids, known_pids, known = db.embeddings(known_where)
    if len(known_ids):
        order = np.argsort(known_pids, kind="stable")
        known_pids, known = known_pids[order], known[order]
        people, starts = np.unique(known_pids, return_index=True)
        centroids = np.add.reduceat(known, starts, axis=0)
        centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-6)
        col_of = {int(p): j for j, p in enumerate(people)}
        rejected_cols = {}
        for fid, pid in rejected:
            if pid in col_of:
                rejected_cols.setdefault(fid, []).append(col_of[pid])
        step = clustering._rows_per_block(len(known))
        for lo in range(0, len(cand_ids), step):
            block = cand[lo:lo + step]
            cent_sim = block @ centroids.T
            best_single = np.maximum.reduceat(block @ known.T, starts, axis=1)
            score = np.maximum(cent_sim, best_single - 0.08)
            for i in range(len(block)):
                fid = int(cand_ids[lo + i])
                s = score[i].copy()
                for j in rejected_cols.get(fid, ()):
                    s[j] = -1
                j = int(np.argmax(s))
                if s[j] < t_assign:
                    continue
                if len(s) > 1:
                    second = np.partition(s, -2)[-2]
                    if s[j] - second < 0.04:
                        continue
                assignments[fid] = int(people[j])
    rest = [i for i, fid in enumerate(cand_ids) if int(fid) not in assignments and int(fid) in fresh]
    new_groups = []
    if rest:
        sub = cand[rest]
        label = clustering._components(sub, t_link)
        order = np.argsort(label, kind="stable")
        bounds = np.flatnonzero(np.diff(label[order])) + 1
        for members in np.split(order, bounds):
            if enough is clustering._two_faces and len(members) < 2:
                continue
            vecs = sub[members]
            cen = vecs.sum(0)
            cen /= max(float(np.linalg.norm(cen)), 1e-6)
            g = [int(cand_ids[rest[m]]) for m in members[vecs @ cen >= t_assign]]
            if enough(db, g):
                new_groups.append(g)
    with db.transaction():
        n_assigned = db.conn.executemany("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?",
                                         [(pid, fid) for fid, pid in assignments.items()]).rowcount
        for g in new_groups:
            pid = db.create_person()
            n_assigned += db.conn.executemany("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?",
                                              [(pid, fid) for fid in g]).rowcount
    return max(n_assigned, 0), len(new_groups)


@pytest.mark.parametrize("seed", range(6))
def test_without_an_answer_grouping_is_what_it_was(data_dir, tmp_path, monkeypatch, seed):
    """Also with answers about faces that are nowhere near each other's groups."""
    results = []
    for old in (True, False):
        look = Look(seed)
        d = Database(tmp_path / f"{old}.db")
        who = [look.who(.55) for _ in range(9)]
        for n, w in enumerate(who):
            pid = d.create_person(f"N{n}") if n < 4 else None
            for k, v in enumerate(look.faces(w, int(look.rng.integers(2, 25)), look.rng.uniform(.65, .85))):
                film = (0, 20_000) if look.rng.random() < .25 else None
                known = pid if k < 4 else None
                add(d, v, known, None if known is None else ("user" if k < 2 else "auto"), when=film)
        for v in unit(look.rng.normal(size=(60, 128))):
            add(d, v)
        d.reject_faces([5, 30, 31], 1)
        with monkeypatch.context() as m:
            if old:
                m.setattr(clustering, "_cluster_pass", lambda *a: _old_pass(*a[:5]))
            r = [clustering.cluster(d, .38), clustering.regroup(d, .33), clustering.regroup(d, .45)]
        results.append((r, [tuple(x) for x in d.q("SELECT id, person_id, assigned_by FROM faces ORDER BY id")]))
        d.close()
    assert results[0] == results[1] and results[0][0][0]["assigned"]


def test_an_answer_and_its_undo_unsettle_the_grouping(db, two):
    anna, _, berta, _ = two
    db.enable_undo()
    clustering.cluster(db)
    settled = db.get_setting(clustering._SETTLED)
    # A library without answers keeps the state it had in 2.8.0: it isn't grouped again after the update.
    h = hashlib.blake2b(repr((1, db.match_threshold())).encode(), digest_size=16)
    for sql in ("SELECT id, photo_id, person_id, assigned_by, ignored, score FROM faces ORDER BY id",
                "SELECT face_id, person_id FROM rejections ORDER BY face_id, person_id",
                "SELECT id, fp FROM photos WHERE kind=1 ORDER BY id"):
        rows = [tuple(r) for r in db.q(sql)]
        if rows:
            h.update(repr(rows).encode())
    assert settled == h.hexdigest() == clustering._state(db, db.match_threshold())
    with db.undoable("Not the same"):
        db.say_not_same(anna, berta)
    answered = clustering._state(db, db.match_threshold())
    assert answered != settled
    db.undo_last()
    assert clustering._state(db, db.match_threshold()) == settled


@pytest.mark.parametrize("seed", range(3))
def test_whatever_the_user_does_answers_hold(db, seed):
    """Random edits, regroups at random levels and undos: nobody ever has two faces that were told apart."""
    look, rnd = Look(seed), np.random.default_rng(seed)
    for _ in range(7):
        w = look.who(rnd.choice([0, .5, .7]))
        [add(db, v, when=(0, 9000) if rnd.random() < .1 else None) for v in look.faces(w, int(rnd.integers(3, 12)))]
    clustering.cluster(db)
    db.enable_undo()
    told = undone = 0
    for n in range(60):
        people = [p.id for p in db.people()]
        if len(people) < 2:
            break  # all merged into one
        a, b = (int(p) for p in rnd.permutation(people)[:2])
        some = [r[0] for r in db.q("SELECT id FROM faces WHERE person_id=? ORDER BY id LIMIT 3", (a,))]
        before = dump(db)
        with db.undoable("Edit"):
            [lambda: db.say_not_same(a, b), lambda: db.say_not_same(b, a), lambda: db.assign_faces(some, b),
             lambda: db.unassign_faces(some[:1]), lambda: db.merge_people([a], b),
             lambda: db.rename_person(a, f"N{a}")][rnd.choice(6, p=[.3, .3, .1, .1, .05, .15])]()
        assert not together(db)
        if n % 3 == 0 and dump(db) != before:
            assert db.undo_last().status == "done" and dump(db) == before
            undone += 1
        if n % 4 == 0:
            db.clear_undo_history()  # as the app does
            kept = pairs(db)
            clustering.regroup(db, float(rnd.choice([.25, .3, .4, .5])))
            assert pairs(db) == kept and not together(db)
            told += len(kept)
    assert told and undone


def test_a_long_chain_is_divided_without_a_full_matrix(monkeypatch, look):
    """More faces than are worked through at once: the rest goes with the face it looks most like."""
    monkeypatch.setattr(clustering, "TREE_FACES", 300)
    a = look.who()
    b = look.who(.6, a)
    vecs = np.stack(look.faces(a, 500) + look.faces(b, 500))
    parts = clustering._divide(vecs, np.array([[3, 700], [900, 10]]), .30, .35)
    side = {int(i): n for n, p in enumerate(parts) for i in p}
    assert side[3] != side[700] and side[900] != side[10] and sorted(side) == list(range(1000))
    big = sorted(parts, key=len)[-2:]
    assert all(len(p) > 450 and max((p < 500).mean(), (p >= 500).mean()) > .97 for p in big)


# ---- merge suggestions ---------------------------------------------------------------------------------------------
def test_merge_suggestions(db, look):
    a, b, c = look.who(), look.who(), look.who()
    a1, fa1 = group(db, look.faces(a, 10), "Anna")
    a2, fa2 = group(db, look.faces(a, 4), "Anne")
    b1, _ = group(db, look.faces(b, 9))
    b2, _ = group(db, look.faces(b, 9))
    c1, _ = group(db, look.faces(c, 9))
    c2, _ = group(db, look.faces(c, 9))
    db.set_hidden(c2, True)
    got = clustering.merge_suggestions(db)
    assert [{s.a, s.b} for s in got] == [{b1, b2}, {a1, a2}] and got[0].score > got[1].score > .5
    assert [s.together for s in got] == [0, 0]
    assert len(clustering.merge_suggestions(db, limit=1)) == 1
    db.say_not_same(b1, b2)
    assert [{s.a, s.b} for s in clustering.merge_suggestions(db)] == [{a1, a2}]
    db.merge_people([a2], a1)
    assert not clustering.merge_suggestions(db)


def test_people_seen_together_are_not_suggested(db, look):
    ps, faces = [], []
    a, b = look.who(), look.who()
    for w in (a, a, b, b):
        p, f = group(db, look.faces(w, 9))
        ps.append(p), faces.append(f)
    where = lambda f: db.one("SELECT photo_id FROM faces WHERE id=?", (f,))[0]  # noqa: E731
    move = lambda f, g: db.x("UPDATE faces SET photo_id=? WHERE id=?", (where(g), f))  # noqa: E731
    first = {s.a for s in clustering.merge_suggestions(db)[:1]}
    k = 0 if first == {ps[0]} else 2                     # the best pair ...
    move(faces[k][0], faces[k + 1][0])                   # ... is in one photo together: it comes last
    got = clustering.merge_suggestions(db)
    assert [s.together for s in got] == [0, 1] and got[1].score > got[0].score and got[1].a == ps[k]
    move(faces[k][1], faces[k + 1][1])
    db.x("UPDATE photos SET fp='copy' WHERE id IN (?,?)", (where(faces[k][0]), where(faces[k][1])))
    assert [s.together for s in clustering.merge_suggestions(db)] == [0, 1]  # a copy of that photo says nothing new
    db.x("UPDATE photos SET fp=NULL WHERE fp='copy'")    # two different photos (not known to be the same)
    assert [s.a for s in clustering.merge_suggestions(db)] == [ps[2 - k]]


def test_seen_at_the_same_time_in_a_video(db, look):
    a = look.who()
    (p, _), (q, _) = group(db, look.faces(a, 9)), group(db, look.faces(a, 9))
    film = photo(db, kind=1)
    x, y = look.faces(a, 2)
    add(db, x, p, at=film, when=(0, 5000))
    f = add(db, y, q, at=film, when=(6000, 9000))
    assert len(clustering.merge_suggestions(db)) == 1  # one after the other: it can be one person
    db.x("UPDATE faces SET from_ms=5000 WHERE id=?", (f,))
    assert not clustering.merge_suggestions(db)


def test_people_only_in_videos_are_suggested_too(db, look):
    a = look.who()
    p, _ = group(db, look.faces(a, 5), "Anna")
    q = db.create_person()
    for v in look.faces(a, 5):
        add(db, v, q, when=(0, 5000))
    assert [(s.a, s.b) for s in clustering.merge_suggestions(db)] == [(p, q)]


# ---- faces that look least like a person --------------------------------------------------------------------------
def test_wrong_faces_come_last(db, look):
    a, b = look.who(), look.who(.4)
    anna, right = group(db, look.faces(a, 20))
    wrong = [add(db, v, anna) for v in look.faces(b, 5)]
    soft = add(db, look.faces(a, 1)[0], anna)
    db.x("UPDATE faces SET embedding=NULL WHERE id=?", (soft,))
    got = clustering.likeness(db, anna)
    assert set(got) == set(right + wrong) and set(sorted(got, key=got.get)[:5]) == set(wrong)
    assert clustering.likeness(db, 999) == {}


def test_likeness_goes_by_the_confirmed_faces(db, look):
    """Most of the group is someone else, but the user confirmed five: those say who it is."""
    a, b = look.who(), look.who()
    anna = db.create_person("Anna")
    sure = [add(db, v, anna, "user") for v in look.faces(a, 5)]
    wrong = [add(db, v, anna) for v in look.faces(b, 30)]
    film = add(db, look.faces(a, 1)[0], anna, when=(0, 1000))
    got = clustering.likeness(db, anna)
    assert min(got[f] for f in [*sure, film]) > max(got[f] for f in wrong)


def test_a_face_never_counts_for_itself(db, look):
    a, b = look.who(), look.who()
    anna = db.create_person("Anna")
    [add(db, v, anna, "user") for v in look.faces(a, 5)]
    odd = add(db, look.faces(b, 1)[0], anna, "user")
    vecs = {r[0]: np.frombuffer(r[1], np.float32) for r in db.q("SELECT id, embedding FROM faces")}
    rest = unit(sum(v for f, v in vecs.items() if f != odd))
    assert clustering.likeness(db, anna)[odd] == pytest.approx(float(vecs[odd] @ rest), abs=1e-5)
    alone, (f,) = group(db, look.faces(a, 1))
    assert clustering.likeness(db, alone) == {}  # there is nothing to compare it with


def test_unclear_faces_dont_say_what_someone_looks_like(db, look):
    a, b = look.who(), look.who()
    anna, clear = group(db, look.faces(a, 6))
    turned = [add(db, v, anna, yaw=.9) for v in look.faces(b, 10)]
    small = [add(db, v, anna, box=(.1, .1, .02, .02)) for v in look.faces(b, 10)]
    got = clustering.likeness(db, anna)
    assert min(got[f] for f in clear) > max(got[f] for f in turned + small)


# ---- splitting a person --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("alike", [0.0, .5, .65])
def test_two_people_in_one_come_apart(db, look, alike):
    a = look.who()
    b = look.who(alike, a)
    pid, ids = group(db, look.faces(a, 40) + look.faces(b, 15))
    bridge = add(db, unit(a + b), pid)
    bare = add(db, a, pid)
    db.x("UPDATE faces SET embedding=NULL WHERE id=?", (bare,))
    view = clustering.split_person_clusters(db, pid)
    assert [set(c) - {bridge} for c in view.clusters] == [set(ids[:40]), set(ids[40:])]
    assert bare in view.unsure and sorted([*sum(view.clusters, []), *view.unsure]) == sorted([*ids, bridge, bare])
    assert 0 <= view.step < view.steps and clustering.split_person_clusters(db, pid) == view


def test_coarser_and_finer(db, look):
    pid, ids = group(db, look.faces(look.who(), 30) + look.faces(look.who(), 20))
    steps = clustering.split_person_clusters(db, pid).steps
    views = [clustering.split_person_clusters(db, pid, s) for s in range(steps)]
    assert [v.step for v in views] == list(range(steps)) and steps > 1
    for v, finer in zip(views, views[1:]):
        assert v != finer and [len(c) for c in v.clusters] == sorted(map(len, v.clusters), reverse=True)
        assert all(any(set(c) <= set(big) for big in v.clusters) for c in finer.clusters)  # finer only divides
    assert clustering.split_person_clusters(db, pid, 99).step == steps - 1
    assert clustering.split_person_clusters(db, pid, -1).step == 0


def test_someone_who_is_one_person(db, look):
    pid, ids = group(db, look.faces(look.who(), 3, .95))
    view = clustering.split_person_clusters(db, pid)
    assert [sorted(c) for c in view.clusters] == [ids] and not view.unsure and view.step == 0
    empty = db.create_person("Nobody")
    assert clustering.split_person_clusters(db, empty) == clustering.SplitView([], [], 0, 1)


def test_the_same_person_split_after_faces_changed(db, look):
    pid, ids = group(db, look.faces(look.who(), 9) + look.faces(look.who(), 6))
    assert len(clustering.split_person_clusters(db, pid).clusters) == 2
    db.split_person(pid, ids[9:])
    assert [sorted(c) for c in clustering.split_person_clusters(db, pid, 0).clusters] == [ids[:9]]


def test_split_moves_faces_to_a_new_person(db, look):
    a, b = look.who(), look.who(.6)
    pid, ids = group(db, look.faces(a, 12) + look.faces(b, 8))
    db.set_cover(pid, ids[15])
    new = db.split_person(pid, ids[12:], name="  Berta ")
    assert owners(db, ids[:12]) == {pid} and owners(db, ids[12:]) == {new} and db.person(new).name == "Berta"
    assert {r[0] for r in db.q("SELECT assigned_by FROM faces WHERE person_id=?", (new,))} == {"user"}
    assert {(f, pid) for f in ids[12:]} == db.rejected_pairs()
    assert len(pairs(db)) == 64 and not together(db)
    assert db.person(pid).cover_face_id in ids[:12] and db.person(new).cover_face_id in ids[12:]
    clustering.regroup(db, .2)  # the rest isn't dissolved, and doesn't flow to the new one
    assert owners(db, ids[:12]) == {pid} and owners(db, ids[12:]) == {new}


def test_split_to_someone_who_is_there(db, two):
    anna, fa, berta, fb = two
    assert db.split_person(anna, fa[:3], target_id=berta) == berta
    assert owners(db, fa[:3] + fb) == {berta} and pairs(db) and not together(db)


def test_a_split_that_makes_no_sense_changes_nothing(db, two):
    anna, fa, berta, fb = two
    before = dump(db)
    for faces, target, error in ((fa, None, ValueError), ([], None, ValueError), (fb, None, ValueError),
                                 (fa[:3], anna, ValueError), (fa[:3], 999, PersonGone)):
        with pytest.raises(error):
            db.split_person(anna, faces, target_id=target)
    with pytest.raises(PersonGone):
        db.split_person(999, fa[:3])
    assert dump(db) == before
    new = db.split_person(anna, [*fa[:3], fb[0], 999, fa[0]])  # only the ones that are still theirs
    assert owners(db, fa[:3]) == {new} and person_of(db, fb[0]) == berta


# ---- unsorted faces ------------------------------------------------------------------------------------------------
def test_unsorted_faces(db, look):
    a, b = look.who(), look.who()
    many, few = [add(db, v) for v in look.faces(a, 9, .85)], [add(db, v) for v in look.faces(b, 4, .85)]
    alone = [add(db, v, score=s) for v, s in zip(unit(look.rng.normal(size=(3, 128))), (.85, .99, .9))]
    bare = add(db, a)
    db.x("UPDATE faces SET embedding=NULL, score=.1 WHERE id=?", (bare,))
    film, small = add(db, a, when=(0, 1000)), add(db, a, box=(.1, .1, .039, .3))
    unknown = add(db, look.faces(b, 1, .85)[0], box=(.1, .1, .001, .001))
    db.x("UPDATE photos SET width=NULL WHERE id=(SELECT photo_id FROM faces WHERE id=?)", (unknown,))
    group(db, look.faces(a, 3))
    db.ignore_faces([add(db, a)])
    got = clustering.unsorted_faces(db)
    assert [set(b) for b in got.batches] == [set(many), {*few, unknown}]
    assert got.singles == [alone[1], alone[2], alone[0], bare]
    assert db.unsorted_count() == 18
    assert film in clustering.unsorted_faces(db, videos=True).batches[0] and db.unsorted_count(videos=True) == 19
    assert small in clustering.unsorted_faces(db, small=True).batches[0] and db.unsorted_count(small=True) == 19
    assert db.unsorted_count(True, True) == 20
    assert clustering.unsorted_faces(db) == got


def test_a_chain_of_strangers_is_no_batch(db, look):
    """Each looks like the next one, the first not like the last: everything in a batch looks like one face of it."""
    steps = np.linspace(0, np.pi / 2, 12)
    a, b = look.who(), look.who()
    ids = [add(db, unit(np.cos(s) * a + np.sin(s) * b)) for s in steps]
    b2 = look.rng.normal(size=(200, 128))
    [add(db, v) for v in unit(b2 + 2.0 * unit(b2.sum(0)))]
    vec = {r[0]: np.frombuffer(r[1], np.float32) for r in db.q("SELECT id, embedding FROM faces")}
    got = clustering.unsorted_faces(db)
    assert sorted(sum(got.batches, got.singles)) == sorted(vec) and set(ids) <= set(vec)
    for batch in got.batches:
        sims = [float(vec[batch[0]] @ vec[f]) for f in batch]
        assert min(sims) >= config.UNSORTED_LEVEL - 1e-5 and sims == sorted(sims, reverse=True)
    assert [len(x) for x in got.batches] == sorted(map(len, got.batches), reverse=True)


def test_unsorted_faces_can_be_stopped(db, look):
    [add(db, v) for v in look.faces(look.who(), 5)]
    with pytest.raises(clustering.Cancelled):
        clustering.unsorted_faces(db, should_stop=lambda: True)


def test_an_empty_library(db):
    assert clustering.unsorted_faces(db) == clustering.Unsorted([], [])
    assert db.unsorted_count() == 0 and db.ignored_faces() == [] and clustering.merge_suggestions(db) == []


def test_not_a_face_after_all(db, two):
    anna, fa, _, _ = two
    db.enable_undo()
    db.ignore_faces(fa[:3])
    assert [f.id for f in db.ignored_faces()] == fa[2::-1]  # the newest photo first
    before = dump(db)
    with db.undoable("These are faces"):
        db.unignore_faces([*fa[:2], fa[5], 999])
    rows = [tuple(db.one("SELECT person_id, assigned_by, ignored FROM faces WHERE id=?", (f,))) for f in fa[:2]]
    assert rows == [(None, None, 0)] * 2 and person_of(db, fa[5]) == anna  # that one was a face all along
    assert [f.id for f in db.ignored_faces()] == [fa[2]]
    clustering.cluster(db)
    assert owners(db, fa[:2]) == {anna}
    db.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE id IN (?,?)", tuple(fa[:2]))
    assert db.undo_last().status == "done" and dump(db) == before


# ---- the library file ----------------------------------------------------------------------------------------------
def _schema_280():
    """2.9.0 only added this table with its index."""
    s = re.sub(r"--[^\n]*\n(--[^\n]*\n)*CREATE TABLE IF NOT EXISTS not_same\(.*?\n\)[^;]*;\n"
               r"CREATE INDEX IF NOT EXISTS ix_not_same_b[^;]*;\n", "", db_mod.SCHEMA, flags=re.S)
    assert "not_same" not in s and s != db_mod.SCHEMA
    return s


def test_a_library_of_2_8_0_opens(data_dir, look):
    path = config.db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(path))
    c.executescript(_schema_280() + db_mod.AFTER_MIGRATIONS)
    c.close()
    d = Database()
    (a, _), (b, _) = group(d, look.faces(look.who(), 3)), group(d, look.faces(look.who(), 3))
    assert d.upgrade_ids() == "current" and d.enable_undo()
    d.say_not_same(a, b)
    assert len(pairs(d)) == 9
    d.close()


def test_the_id_upgrade_keeps_the_answers(data_dir, look):
    old = _schema_280().replace(" AUTOINCREMENT", "")
    path = config.db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(path))
    c.executescript(old)
    c.close()
    d = Database()
    (a, _), (b, _) = group(d, look.faces(look.who(), 3)), group(d, look.faces(look.who(), 3))
    d.say_not_same(a, b)
    n = pairs(d)
    d.x("PRAGMA foreign_keys=OFF")
    d.x("INSERT INTO not_same VALUES(700, 800)")  # a face that is gone: no new one may take its place
    d.x("PRAGMA foreign_keys=ON")
    assert d.upgrade_ids() == "done" and pairs(d) == [*n, (700, 800)]
    assert add(d, look.first) > 800
    d.close()


def test_backup_and_restore_keep_the_answers(db, two, tmp_path, monkeypatch):
    anna, _, berta, _ = two
    db.say_not_same(anna, berta)
    n = pairs(db)
    dest = tmp_path / "backups"
    dest.mkdir()
    made = backup.create(dest)
    monkeypatch.setenv("RULZ_DATA_DIR", str(tmp_path / "other"))
    config.data_dir()
    backup.stage_restore(made.path)
    assert backup.finish_restore().status == "done"
    d = Database()
    assert pairs(d) == n and d.one("PRAGMA integrity_check")[0] == "ok"
    d.close()
