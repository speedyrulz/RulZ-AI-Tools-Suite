"""Removing duplicate photos and moving the user's work to the kept one (rulz/duplicates.py)."""
import os
import sqlite3

import pytest

from rulz import config, duplicates, recycle
from rulz.duplicates import ALIKE, IDENTICAL, find, remove_duplicates
from test_duplicates_find import SAME, add_face as _face, lib  # noqa: F401 - a fixture
from test_transfer import _id, _sync


def _f(db, fid):
    r = db.one("SELECT photo_id, person_id, assigned_by, ignored FROM faces WHERE id=?", (fid,))
    return None if r is None else tuple(r)


def _thumb(pid):
    p = config.thumb_path(pid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"t")
    return p


# ---- removing ----------------------------------------------------------------------------------------------------
def test_removing_identical_photos(db, lib, fake_bin):
    a, b, c = (lib.add(f"{n}.jpg", SAME) for n in "abc")
    thumbs = [_thumb(i) for i in (a, b, c)]
    (lib.folder / "b.xmp").write_text("the user's")
    face = _face(db, b, (.1, .1, .2, .2))
    seen = []
    res = remove_duplicates(db, [lib.req(b, a), lib.req(c, a)], lambda *x: seen.append(x))
    assert (res.removed, res.skipped, res.freed, res.stopped) == (2, 0, 2 * len(SAME), False) and not res.problems
    assert res.deleted_photos == [b, c] and res.deleted_faces == [face]
    assert res.summary() == "2 photos moved to the Recycle Bin"
    assert lib.ids() == {a} and sorted(os.listdir(lib.folder)) == ["a.jpg", "b.xmp"]  # a sidecar is never touched
    assert [(fake_bin.folder / n).read_bytes() for n in fake_bin.files()] == [SAME, SAME]
    assert [t.exists() for t in thumbs] == [True, False, False] and not config.face_crop_path(face).exists()
    assert not db.one("SELECT 1 FROM recycle_guards")
    assert seen[0] == (0, 2, "Removing duplicates… 1 of 2") and seen[-1][:2] == (2, 2)


def test_a_batch_that_contradicts_itself_is_refused(db, lib, fake_bin):
    a, b, c = (lib.add(f"{n}.jpg", SAME) for n in "abc")
    for reqs in ([lib.req(b, a), lib.req(a, c)], [lib.req(b, a), lib.req(b, c)], [lib.req(a, a)],
                 [lib.req(b, a, "other")]):
        res = remove_duplicates(db, reqs)
        assert res.skipped == len(reqs) and not res.removed and "Nothing was removed" in res.problems[0][1]
    assert lib.ids() == {a, b, c} and not fake_bin.asked


def test_without_the_recycle_bin_nothing_is_removed(db, lib, monkeypatch, fake_bin):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    monkeypatch.setattr(recycle, "_load_com", lambda: False)
    res = remove_duplicates(db, [lib.req(b, a)])
    assert recycle.NO_BIN in res.problems[0][1] and not fake_bin.asked and lib.ids() == {a, b}


@pytest.mark.parametrize("what", ["keeper gone", "keeper changed", "photo changed", "photo gone", "other bytes",
                                  "row gone", "keeper row gone", "row moved", "keeper row moved", "keeper unread",
                                  "keeper error", "one file", "linked folder", "scanned anew", "keeper scanned anew",
                                  "not duplicates"])
def test_anything_unsure_is_skipped(db, lib, fake_bin, monkeypatch, what):
    """A pair that can't be removed, and one after it that can."""
    data = b"a" * 70000 + b"b" + b"a" * 70000  # the fingerprint only reads the start and the end
    a, b = lib.add("a.jpg", data), lib.add("b.jpg", data.replace(b"b", b"c") if what == "other bytes" else data)
    c, d = lib.add("c.jpg", SAME), lib.add("d.jpg", SAME)
    reqs = [lib.req(b, a), lib.req(d, c)]
    pa, pb = lib.path(a), lib.path(b)
    if what == "keeper gone":
        os.unlink(pa)
    elif what == "keeper changed":
        os.utime(pa, (5, 5))
    elif what == "photo changed":
        os.utime(pb, (5, 5))
    elif what == "photo gone":
        os.unlink(pb)
    elif what == "other bytes":
        assert db.one("SELECT COUNT(DISTINCT fp) FROM photos WHERE id IN (?,?)", (a, b))[0] == 1
    elif what in ("row gone", "keeper row gone"):
        db.delete_photos([b if what == "row gone" else a])
    elif what in ("row moved", "keeper row moved"):
        db.x("UPDATE photos SET path=? WHERE id=?", (str(lib.folder / "z.jpg"), b if what == "row moved" else a))
    elif what == "keeper unread":
        db.x("UPDATE photos SET faces_done=0 WHERE id=?", (a,))
    elif what == "keeper error":
        db.x("UPDATE photos SET error='bad' WHERE id=?", (a,))
    elif what == "one file":
        os.unlink(pb)
        os.link(pa, pb)
    elif what in ("scanned anew", "keeper scanned anew"):  # the user saw another version of it
        os.utime(pb if what == "scanned anew" else pa, (5, 5))
        _sync(db)
    elif what == "not duplicates":
        duplicates.dismiss(db, [a, b])
    else:  # as if another photo's folder were a junction to b's
        pe = lib.path(lib.add("e.jpg", data))
        real = recycle._same
        monkeypatch.setattr(recycle, "_same", lambda x, y: {x, y} == {pb, pe} or real(x, y))
    before = [os.path.exists(p) for p in (pa, pb)]
    res = remove_duplicates(db, reqs)
    assert (res.removed, res.skipped, res.stopped) == (1, 1, False) and res.deleted_photos == [d]
    assert len(res.problems) == 1 and res.problems[0][0] == pb and res.problems[0][1]
    assert [os.path.exists(p) for p in (pa, pb)] == before and len(fake_bin.asked) == 1


def test_look_alikes_arent_compared_byte_for_byte(db, lib):
    a, b = lib.add("a.jpg"), lib.add("b.jpg")
    assert remove_duplicates(db, [lib.req(b, a, ALIKE)]).removed == 1


def test_the_photo_to_keep_cant_be_deleted_while_its_copy_goes(db, lib, fake_bin):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    tried = []

    def delete_keeper(path):
        try:
            os.unlink(lib.path(a))
            tried.append("deleted")
        except PermissionError:
            tried.append("refused")

    fake_bin.before = delete_keeper
    res = remove_duplicates(db, [lib.req(b, a)])
    if tried == ["refused"]:  # Windows
        assert res.removed == 1 and os.path.exists(lib.path(a))
    else:
        assert res.stopped and (lib.folder / "b.jpg").exists()


def test_a_keeper_that_changes_while_its_copy_goes_gives_the_copy_back(db, lib, fake_bin):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)

    def edit(path):
        with open(lib.path(a), "ab") as f:
            f.write(b"edited")

    fake_bin.before = edit
    res = remove_duplicates(db, [lib.req(b, a)])
    assert res.stopped and not res.removed and "just changed" in res.problems[0][1]
    assert (lib.folder / "b.jpg").read_bytes() == SAME and lib.ids() == {a, b}


def test_the_job_stops_when_a_photo_isnt_recycled(db, lib, fake_bin):
    a, b, c, d = (lib.add(f"{n}.jpg", SAME) for n in "abcd")
    fake_bin.mode = lambda p: "permanent" if p.endswith("c.jpg") else "ok"
    res = remove_duplicates(db, [lib.req(b, a), lib.req(c, a), lib.req(d, a)])
    assert (res.removed, res.skipped, res.stopped) == (1, 2, True) and len(fake_bin.asked) == 2
    assert lib.ids() == {a, c, d} and (lib.folder / "c.jpg").read_bytes() == SAME
    assert res.summary() == "1 photo moved to the Recycle Bin · 2 skipped · stopped early"


def test_a_locked_photo_doesnt_stop_the_job(db, lib, fake_bin):
    a, b, c = (lib.add(f"{n}.jpg", SAME) for n in "abc")
    fake_bin.mode = lambda p: "locked" if p.endswith("b.jpg") else "ok"
    res = remove_duplicates(db, [lib.req(b, a), lib.req(c, a)])
    assert (res.removed, res.skipped, res.stopped) == (1, 1, False) and lib.ids() == {a, b}


def test_a_failing_library_stops_the_job(db, lib, fake_bin, monkeypatch):
    a, b, c = (lib.add(f"{n}.jpg", SAME) for n in "abc")

    def busy(*_):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(recycle, "_guarded", busy)
    res = remove_duplicates(db, [lib.req(b, a), lib.req(c, a)])
    assert res.stopped and res.skipped == 2 and "database is locked" in res.problems[0][1] and lib.ids() == {a, b, c}


def test_cancel_stops_between_photos_and_while_comparing(db, lib):
    a, b, c = (lib.add(f"{n}.jpg", SAME) for n in "abc")
    gone = lib.folder / "b.jpg"
    res = remove_duplicates(db, [lib.req(b, a), lib.req(c, a)], should_stop=lambda: not gone.exists())
    assert (res.removed, res.skipped, res.stopped) == (1, 1, True) and not res.problems
    answers = iter([False, True])
    res = remove_duplicates(db, [lib.req(c, a)], should_stop=lambda: next(answers))
    assert (res.removed, res.skipped, res.stopped) == (0, 1, True) and lib.ids() == {a, c} and not res.problems
    assert sorted(os.listdir(lib.folder)) == ["a.jpg", "c.jpg"] and not db.one("SELECT 1 FROM recycle_guards")


@pytest.mark.parametrize("what", ["not duplicates", "a name"])
def test_an_answer_given_while_the_photo_goes_gives_it_back(db, lib, fake_bin, what):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    mom, bob = db.create_person("Mom"), db.create_person("Bob")
    k, o = _face(db, a, BOX, mom, "user"), _face(db, b, BOX, mom, "user")
    fake_bin.before = lambda p: duplicates.dismiss(db, [a, b]) if what == "not duplicates" else \
        db.assign_faces([k], bob)
    res = remove_duplicates(db, [lib.req(b, a)])
    assert res.stopped and not res.removed and (lib.folder / "b.jpg").read_bytes() == SAME and lib.ids() == {a, b}
    assert (duplicates.DISMISSED if what == "not duplicates" else duplicates.CONFLICT) in res.problems[0][1]
    assert _f(db, o) == (b, mom, "user", 0)


@pytest.mark.parametrize("kind", [IDENTICAL, ALIKE])
@pytest.mark.parametrize("which", ["photo", "keeper"])
def test_other_content_with_the_same_size_and_date_is_seen(db, lib, fake_bin, which, kind):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME if kind == IDENTICAL else b"o" * len(SAME))
    path = lib.folder / ("b.jpg" if which == "photo" else "a.jpg")
    st = os.stat(path)
    path.write_bytes(b"n" * st.st_size)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    res = remove_duplicates(db, [lib.req(b, a, kind)])
    assert (res.removed, res.skipped, res.stopped) == (0, 1, False) and not fake_bin.asked and lib.ids() == {a, b}
    assert res.problems[0][1].endswith(duplicates.SCAN_FIRST) and ("photo to keep" in res.problems[0][1]) == \
        (which == "keeper")


def _held(db, lib, pid):
    """RulZ couldn't give this photo its name back yet."""
    db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id, keeper_id, state, at) VALUES(?,?,?,?,0,0)",
         (str(lib.folder / f".rulz-guard-{pid}.jpg"), lib.path(pid), pid, None))


@pytest.mark.parametrize("when", ["before the job", "during the job"])
@pytest.mark.parametrize("which", ["photo", "keeper"])
def test_a_held_photo_is_left_alone(db, lib, fake_bin, monkeypatch, which, when):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    c, d = lib.add("c.jpg", b"c" * 99), lib.add("d.jpg", b"c" * 99)
    monkeypatch.setattr(recycle, "recover_guards", lambda db: set())  # it can't be sorted out now
    if when == "before the job":
        _held(db, lib, b if which == "photo" else a)
    else:
        fake_bin.after = lambda p: _held(db, lib, b if which == "photo" else a) if p.endswith("d.jpg") else None
    res = remove_duplicates(db, [lib.req(d, c), lib.req(b, a)])
    assert (res.removed, res.skipped, res.stopped) == (1, 1, False) and lib.ids() == {a, b, c}
    assert len(fake_bin.asked) == 1 and res.problems[0][0] == lib.path(b) and duplicates.HELD in res.problems[0][1]
    assert ("photo to keep" in res.problems[0][1]) == (which == "keeper")


@pytest.mark.parametrize("what", ["before the job", "tidying up"])
def test_a_busy_library_doesnt_hide_what_was_removed(db, lib, monkeypatch, fake_bin, what):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)

    def busy(*_):
        raise sqlite3.OperationalError("database is locked")

    if what == "tidying up":
        monkeypatch.setattr(db, "cleanup_people", busy)
        res = remove_duplicates(db, [lib.req(b, a)])
        assert (res.removed, res.deleted_photos, res.stopped, res.problems) == (1, [b], False, []) and lib.ids() == {a}
    else:
        monkeypatch.setattr(recycle, "recover_guards", busy)
        res = remove_duplicates(db, [lib.req(b, a)])
        assert (res.removed, res.skipped, res.stopped) == (0, 1, True) and not fake_bin.asked
        assert "Nothing was removed" in res.problems[0][1] and "busy" in res.problems[0][1] and lib.ids() == {a, b}


# ---- the user's work moves ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", [IDENTICAL, ALIKE])
def test_favourites_and_albums_always_move(db, lib, kind):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    one, two = db.create_album("One"), db.create_album("Two")
    db.add_to_album(one, [a, b])
    db.add_to_album(two, [b])
    db.x("UPDATE album_photos SET added_at=photo_id * 10")
    db.x("UPDATE albums SET cover_photo_id=?", (b,))
    db.set_favorite([b])
    assert remove_duplicates(db, [lib.req(b, a, kind)]).removed == 1
    assert db.one("SELECT favorite FROM photos WHERE id=?", (a,))[0] == 1
    assert [tuple(r) for r in db.q("SELECT album_id, photo_id, added_at FROM album_photos ORDER BY 1")] == \
        [(one, a, a * 10), (two, a, b * 10)]
    assert [r[0] for r in db.q("SELECT cover_photo_id FROM albums")] == [a, a]


def test_a_favourite_that_is_kept_stays_one(db, lib):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    db.set_favorite([a])
    remove_duplicates(db, [lib.req(b, a)])
    assert db.one("SELECT favorite FROM photos WHERE id=?", (a,))[0] == 1


BOX, NEAR, OFF = (.1, .1, .3, .3), (.102, .1, .3, .3), (.2, .1, .3, .3)  # overlap with BOX: 1, 0.99, 0.5
ELSEWHERE = (.6, .6, .2, .2)


@pytest.fixture
def pair(db, lib):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    mom, bob = db.create_person("Mom"), db.create_person("Bob")

    def remove(kind=IDENTICAL):
        assert remove_duplicates(db, [lib.req(b, a, kind)]).removed == 1

    return a, b, mom, bob, remove


def _rejected(db, fid):
    return {r[0] for r in db.q("SELECT person_id FROM rejections WHERE face_id=?", (fid,))}


def _cover(db, person):
    return db.one("SELECT cover_face_id FROM people WHERE id=?", (person,))[0]


def test_a_name_the_user_gave_moves_to_the_same_face(db, pair):
    a, b, mom, bob, remove = pair
    k = _face(db, a, BOX, bob, "auto")
    o = _face(db, b, NEAR, mom, "user")
    db.reject_faces([k], bob)
    db.x("UPDATE people SET cover_face_id=? WHERE id=?", (o, mom))
    remove()
    assert _f(db, k) == (a, mom, "user", 0) and _f(db, o) is None and _rejected(db, k) == {bob}
    assert _cover(db, mom) == k


# What the user can have said about one face: who it is, that it is nobody's face, or only who it isn't.
SAID = {"Mom": lambda db, f, mom, bob: db.assign_faces([f], mom),
        "Bob": lambda db, f, mom, bob: db.assign_faces([f], bob),
        "not a face": lambda db, f, mom, bob: db.ignore_faces([f]),
        "not Mom": lambda db, f, mom, bob: db.reject_faces([f], mom),
        "taken from Mom": lambda db, f, mom, bob: (db.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?",
                                                        (mom, f)), db.unassign_faces([f])),
        "nothing": lambda *_: None}
DISAGREE = [{"Mom", "Bob"}, {"Mom", "not a face"}, {"Bob", "not a face"}, {"Mom", "not Mom"}, {"Mom", "taken from Mom"}]


@pytest.mark.parametrize("kind", [IDENTICAL, ALIKE])
@pytest.mark.parametrize("kept", SAID)
@pytest.mark.parametrize("other", SAID)
def test_two_answers_about_one_face(db, pair, lib, fake_bin, kept, other, kind):
    """Both hold afterwards, or the photo stays. The same for "look-alikes" that turn out to be identical files."""
    a, b, mom, bob, _ = pair
    k, o = _face(db, a, BOX), _face(db, b, NEAR)
    SAID[kept](db, k, mom, bob)
    SAID[other](db, o, mom, bob)
    before = [_f(db, f) + (_rejected(db, f),) for f in (k, o)]
    res = remove_duplicates(db, [lib.req(b, a, kind)])
    if {kept, other} in DISAGREE:
        assert (res.removed, res.skipped, res.stopped) == (0, 1, False) and not fake_bin.asked
        assert res.problems == [(lib.path(b), duplicates.CONFLICT)]
        assert [_f(db, f) + (_rejected(db, f),) for f in (k, o)] == before
        assert sorted(os.listdir(lib.folder)) == ["a.jpg", "b.jpg"]
        return
    assert res.removed == 1 and _f(db, o) is None
    said = {kept, other}
    _, person, by, ignored = _f(db, k)
    assert person == (mom if "Mom" in said else bob if "Bob" in said else None)
    assert ignored == int("not a face" in said) and (person is None or by == "user")
    assert _rejected(db, k) == ({mom} if said & {"not Mom", "taken from Mom"} else set())


def test_a_guess_never_replaces_a_guess(db, pair):
    a, b, mom, bob, remove = pair
    k = _face(db, a, BOX, bob, "auto")
    _face(db, b, BOX, mom, "auto")
    remove()
    assert _f(db, k) == (a, bob, "auto", 0)


def test_not_a_face_moves(db, pair):
    a, b, mom, bob, remove = pair
    k = _face(db, a, BOX, bob, "auto")
    _face(db, b, BOX, None, "user", ignored=1)
    remove()
    assert _f(db, k) == (a, None, "user", 1)


def test_not_this_person_wins_over_a_guess_but_not_over_another_name(db, pair):
    a, b, mom, bob, remove = pair
    k1, k2, k3 = (_face(db, a, box, bob, "auto") for box in (BOX, ELSEWHERE, (.6, .1, .2, .2)))
    o1, o2, _ = (_face(db, b, box, bob, "auto") for box in (BOX, ELSEWHERE, (.6, .1, .2, .2)))
    db.x("UPDATE people SET cover_face_id=? WHERE id=?", (k1, bob))
    db.unassign_faces([o1])                                  # "not Bob"
    db.reject_faces([o2], mom)
    remove()
    assert _f(db, k1) == (a, None, "user", 0) and _rejected(db, k1) == {bob}
    assert _f(db, k2) == (a, bob, "auto", 0) and _rejected(db, k2) == {mom}
    assert _f(db, k3) == (a, bob, "auto", 0) and _cover(db, bob) in (k2, k3)


def test_a_profile_photo_moves_only_to_a_face_of_that_person(db, pair):
    a, b, mom, bob, remove = pair
    other = _face(db, a, ELSEWHERE, mom, "auto")
    k = _face(db, a, BOX, bob, "user")
    o = _face(db, b, BOX, mom, "auto")
    db.x("UPDATE people SET cover_face_id=? WHERE id=?", (o, mom))
    remove()
    assert _cover(db, mom) == other and _f(db, k) == (a, bob, "user", 0)


def test_faces_are_matched_one_to_one_best_first(db, pair):
    a, b, mom, bob, remove = pair
    k1, k2 = _face(db, a, (.11, .1, .3, .3)), _face(db, a, BOX)
    _face(db, b, BOX, mom, "user")
    _face(db, b, (.112, .1, .3, .3), bob, "user")
    remove()
    assert _f(db, k2)[1] == mom and _f(db, k1)[1] == bob


def test_drawn_faces_without_a_match_move_with_their_crop(db, pair):
    a, b, mom, bob, remove = pair
    _face(db, a, BOX, bob, "user")
    drawn = _face(db, b, OFF, mom, "user", manual=1)
    auto = _face(db, b, ELSEWHERE)
    db.x("UPDATE people SET cover_face_id=? WHERE id=?", (drawn, mom))
    db.reject_faces([drawn], bob)
    remove()
    assert _f(db, drawn) == (a, mom, "user", 0) and config.face_crop_path(drawn).exists()
    assert _rejected(db, drawn) == {bob} and _cover(db, mom) == drawn
    assert _f(db, auto) is None and not config.face_crop_path(auto).exists()


def test_a_named_face_the_kept_photo_lacks_isnt_lost(db, pair):
    a, b, mom, bob, remove = pair
    sue = db.create_person("Sue")
    _face(db, a, (.6, .6, .2, .2), bob, "user")
    _face(db, a, (.1, .6, .2, .2), sue, "auto")
    only = _face(db, b, BOX, mom, "user")                  # the kept photo has no Mom
    there = _face(db, b, (.6, .1, .2, .2), bob, "user")    # the user named a Bob there already
    guess = _face(db, b, (.35, .6, .2, .2), sue, "user")   # RulZ only guesses that it has Sue
    remove()
    assert _f(db, only) == (a, mom, "user", 0) and _f(db, there) is None and _f(db, guess) == (a, sue, "user", 0)


def test_other_answers_about_faces_the_kept_photo_lacks_move_too(db, pair):
    a, b, mom, bob, remove = pair
    _face(db, a, ELSEWHERE)
    none, refused, plain = (_face(db, b, box) for box in (BOX, (.6, .1, .2, .2), (.1, .6, .2, .2)))
    db.ignore_faces([none])
    db.reject_faces([refused], mom)
    remove()
    assert _f(db, none) == (a, None, "user", 1) and _f(db, refused) == (a, None, None, 0)
    assert _rejected(db, refused) == {mom} and config.face_crop_path(refused).exists() and _f(db, plain) is None


def _fp(db, pid):
    return db.one("SELECT fp FROM photos WHERE id=?", (pid,))[0]


def test_look_alikes_move_no_faces(db, pair, lib):
    _, _, mom, bob, _ = pair
    a, b = lib.add("c.jpg"), lib.add("d.jpg")
    k = _face(db, a, BOX)
    o, drawn = _face(db, b, BOX, mom, "user"), _face(db, b, OFF, bob, "user", manual=1)
    db.ai_save_tags([(b, _fp(db, b), ["dog"], "m")])
    db.reject_faces([k], mom)                              # no disagreement: the faces aren't compared
    assert remove_duplicates(db, [lib.req(b, a, ALIKE)]).removed == 1
    assert _f(db, k) == (a, None, None, 0) and _f(db, o) is None and _f(db, drawn) is None
    assert not db.one("SELECT 1 FROM ai_tags") and db.person(mom) is not None


def test_look_alikes_with_the_same_fingerprint_but_other_bytes_stay_look_alikes(db, lib):
    data = b"a" * 70000 + b"b" + b"a" * 70000  # the fingerprint only reads the start and the end
    a, b = lib.add("a.jpg", data), lib.add("b.jpg", data.replace(b"b", b"c"))
    assert _fp(db, a) == _fp(db, b)
    k, o = _face(db, a, BOX), _face(db, b, BOX, db.create_person("Mom"), "user")
    assert remove_duplicates(db, [lib.req(b, a, ALIKE)]).removed == 1
    assert _f(db, k) == (a, None, None, 0) and _f(db, o) is None


def test_ai_results_fill_gaps_only(db, pair):
    a, b, *_, remove = pair
    fp = _fp(db, a)
    cat, dog, old = (db.ai_search_id(t, create=True) for t in ("cat", "dog", "old"))
    db.ai_save_tags([(b, fp, ["beach"], "m1")])
    db.ai_save_answers(cat, [(b, fp, True, "m1"), (a, fp, False, "m1")])
    db.ai_save_answers(dog, [(b, fp, True, "m1")])
    db.x("INSERT INTO ai_answers(search_id, photo_id, found, fp) VALUES(?,?,1,'before an edit')", (old, b))
    remove()
    assert tuple(db.one("SELECT photo_id, fp, model FROM ai_tags")) == (a, fp, "m1")
    assert db.ai_found(cat) == set() and db.ai_found(dog) == {a}
    assert not db.one("SELECT 1 FROM ai_answers WHERE search_id=?", (old,))


@pytest.mark.parametrize("kept_fp, want", [(None, "old"), ("before an edit", "new")])
def test_ai_tags_of_the_kept_photo_stay_unless_outdated(db, pair, kept_fp, want):
    a, b, *_, remove = pair
    fp = _fp(db, a)
    db.x("INSERT INTO ai_tags(photo_id, fp, tags) VALUES(?,?,'old')", (a, kept_fp or fp))
    db.x("INSERT INTO ai_tags(photo_id, fp, tags) VALUES(?,?,'new')", (b, fp))
    remove()
    assert tuple(db.one("SELECT tags, fp FROM ai_tags WHERE photo_id=?", (a,))) == (want, fp)


def test_not_duplicates_answers_move_to_the_identical_photo(db, lib):
    a, b, c = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME), lib.add("c.jpg")
    duplicates.dismiss(db, [b, c])
    remove_duplicates(db, [lib.req(b, a)])
    assert [tuple(r) for r in db.q("SELECT a, b FROM dup_dismissed")] == [(a, c)] and not find(db).alike


def test_unnamed_people_left_empty_are_tidied_up(db, pair):
    a, b, mom, bob, remove = pair
    nobody = db.create_person(None)
    _face(db, b, BOX, nobody, "auto")
    remove()
    assert db.person(nobody) is None and db.person(mom) is not None


def test_a_scan_afterwards_finds_nothing_to_do(db, lib):
    a, b = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    remove_duplicates(db, [lib.req(b, a)])
    _sync(db)
    assert lib.ids() == {a} and _id(db, lib.folder / "a.jpg") == a


def test_delete_photos_inside_a_transaction_that_fails_keeps_the_files(db, lib):
    a = lib.add("a.jpg")
    fid, thumb = _face(db, a, BOX), _thumb(a)
    with pytest.raises(RuntimeError):
        with db.transaction():
            assert db.delete_photos([a]) == ([a], [fid])
            assert thumb.exists()
            raise RuntimeError
    assert lib.ids() == {a} and thumb.exists() and config.face_crop_path(fid).exists()
    with db.transaction():
        db.delete_photos([a])
    assert not thumb.exists() and not config.face_crop_path(fid).exists()
