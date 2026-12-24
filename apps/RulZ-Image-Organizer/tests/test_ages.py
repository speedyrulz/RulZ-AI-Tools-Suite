"""Birthdays and ages (2.10.0): how old someone is from dates of which only a part can be known, merges that never
lose a birthday, and searches by age."""
from datetime import date

import pytest

from rulz import dates, search
from rulz.dates import Age, age, age_text
from rulz.db import BirthdaysDiffer, Database, Photo, PersonGone
from test_dates_search import _face, _find, _lib, _person, _tag, _ts


# ---- ages --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("born, when, want, text", [
    ("1990-05-14", "1993-05-13", Age(2, 2), "2"), ("1990-05-14", "1993-05-14T00:00:00", Age(3, 3), "3"),
    ("1990-05-14", "1993-05", Age(2, 3), "2 or 3"), ("1990-05-14", "1993", Age(2, 3), "2 or 3"),
    ("1990-05", "1993-05-31", Age(3, 3), "3"), ("1990-05", "1993-05-30", Age(2, 3), "2 or 3"),
    ("1990-05", "1993-06-01", Age(3, 3), "3"), ("1990", "1993", Age(2, 3), "2 or 3"),
    ("1990", "1993-12-31", Age(3, 3), "3"), ("1990", "1990", Age(0, 0), "under 1"),
    ("1990", "1991", Age(0, 1), "0 or 1"),
    ("1990-05-14", "1990-05-14", Age(0, 0, (0, 0)), "newborn"),
    ("1990-05-14", "1990-06-13", Age(0, 0, (0, 0)), "newborn"),
    ("1990-05-14", "1990-06-14", Age(0, 0, (1, 1)), "1 month"),
    ("1990-05-14", "1991-01-20", Age(0, 0, (8, 8)), "8 months"),
    ("1990-05-14", "1991-01", Age(0, 0, (7, 8)), "7 or 8 months"), ("1990-05", "1990-05", Age(0, 0, (0, 0)), "newborn"),
    ("1990-05", "1990-06", Age(0, 0, (0, 1)), "under 2 months"),
    ("1990-05-14", "1992-05-13", Age(1, 1, (23, 23)), "23 months"),
    ("1990-05-14", "1992-05-14", Age(2, 2), "2"), ("1990-05-14", "1992-05", Age(1, 2), "1 or 2"),
    ("1990-05-14", "1991", Age(0, 1), "0 or 1"), ("1990-05-14", "1990", Age(0, 0), "under 1"),
    ("1990-05-14", "1990-05-13", None, None), ("1990-05-14", "1990-04", None, None), ("1990", "1989", None, None),
    ("1992-02-29", "1993-02-28", Age(0, 0, (11, 11)), "11 months"),
    ("1992-02-29", "1993-03-01", Age(1, 1, (12, 12)), "12 months"),
    ("1992-02-29", "1996-02-28", Age(3, 3), "3"), ("1992-02-29", "1996-02-29", Age(4, 4), "4"),
    ("1850", "1950", Age(99, 100), "99 or 100")])
def test_age(born, when, want, text):
    assert age(born, when) == want and age_text(want) == text


def test_the_age_on_a_photo_needs_a_real_date():
    def photo(taken_at=0.0, **kw):
        return Photo(1, "x", taken_at, 0, 0, 0, False, 0, **kw)

    ts = _ts(1993, 5, 14)
    assert dates.photo_age("1990-05-14", photo(ts, dated=True)) == Age(3, 3)
    assert dates.photo_age("1990-05-14", photo(ts)) is None is dates.photo_age(None, photo(ts, dated=True))
    # A year is never read back from taken_at.
    assert dates.photo_age("1990-05-14", photo(ts, date_user="1995", dated=True)) == Age(4, 5)


def test_birthdays_that_fit_together():
    assert dates.birthdays([None, "1990", "1990-05-14", "1990-05", "1990"]) == ["1990-05-14"]
    assert dates.birthdays(["1990-05", "1990-06-01", "1990"]) == ["1990-05", "1990-06-01"]
    assert dates.birthdays([]) == []


def test_the_search_and_the_ages_agree(db):
    """photos_at_age, before_born and age() say the same about every kind of date and birthday."""
    who = _person(db, "Emma")
    given = ["1989", "1990", "1990-04", "1990-05", "1990-05-13", "1990-05-14", "1990-06", "1992", "1992-02-28",
             "1992-02-29", "1992-03", "1993-03-01", "1993", "1994-05-14T00:00:00", "1994-05-13T23:59:59", "1994-12-31"]
    ids = _lib(db, [None] * len(given) + [(1994, 5, 13, 23, 59), (1994, 5, 14, 0, 0), (1990, 5, 13, 23, 59)])
    for i, d in zip(ids, given):
        db.set_dates([i], d)
    db.x("UPDATE photos SET date_file=taken_at, date_fp=fp WHERE date_user IS NULL")
    for i in ids:
        _face(db, i, who)
    photos = {i: db.photo(i) for i in ids}
    for born in ("1990", "1990-05", "1990-05-14", "1992-02-29", "1992-02"):
        db.set_born(who, born)
        ages = {i: dates.photo_age(born, p) for i, p in photos.items()}
        assert set(db.before_born(who)) == {i for i, a in ages.items() if a is None}, born
        for low, high in ((0, 0), (0, 2), (1, 1), (2, 2), (3, 4), (4, 4), (0, 130)):
            assert db.photos_at_age([who], low, high) == {
                i for i, a in ages.items() if a and a.low <= high and a.high >= low}, (born, low, high)


# ---- birthdays ---------------------------------------------------------------------------------------------------
def test_set_born(db):
    emma, nobody = _person(db, "Emma"), db.create_person()
    _face(db, _lib(db, [None])[0], emma)  # (the People page doesn't show anyone without a face)
    db.set_born(emma, "1990-05")
    assert db.person(emma).born == "1990-05" and {p.id: p.born for p in db.people(True)}.get(emma) == "1990-05"
    assert db.birthdays() == {emma: "1990-05"}
    for bad in ("1990-13", "", "2999", "1799", "1990-05-14T10:00:00"):
        with pytest.raises(ValueError):
            db.set_born(emma, bad)
    with pytest.raises(ValueError):
        db.set_born(nobody, "1990")
    with pytest.raises(PersonGone):
        db.set_born(999, "1990")
    assert db.person(emma).born == "1990-05" and db.person(nobody).born is None
    db.rename_person(emma, "Emma Lee")
    assert db.person(emma).born == "1990-05"
    db.set_born(emma, None)
    assert db.person(emma).born is None


@pytest.mark.parametrize("name", [None, "", "  "])
def test_taking_the_name_away_takes_the_birthday(db, name):
    emma = _person(db, "Emma")
    db.enable_undo()
    with db.undoable("Birthday"):
        db.set_born(emma, "1990")
    with db.undoable("Rename"):
        db.rename_person(emma, name)
    assert (db.person(emma).name, db.person(emma).born) == (None, None)
    assert db.undo_last().status == "done" and (db.person(emma).name, db.person(emma).born) == ("Emma", "1990")
    assert db.undo_last().status == "done" and db.person(emma).born is None


def test_an_older_rulz_that_takes_a_name_leaves_no_birthday(db):
    emma = _person(db, "Emma")
    db.set_born(emma, "1990")
    db.x("UPDATE people SET name=NULL WHERE id=?", (emma,))
    Database().close()
    assert db.person(emma).born is None


@pytest.fixture
def two(db):
    a, b, c = _person(db, "Emma"), _person(db, "Em"), db.create_person()
    photos = _lib(db, [(1993, 6, 1)] * 3)
    for i, p in zip(photos, (a, b, c)):
        _face(db, i, p)
    return a, b, c


@pytest.mark.parametrize("target, source, want", [
    ("1990", "1990-05-14", "1990-05-14"), ("1990-05-14", "1990", "1990-05-14"), (None, "1990", "1990"),
    ("1990", None, "1990"), (None, None, None), ("1990", "1990", "1990")])
def test_merging_birthdays_that_fit(db, two, target, source, want):
    a, b, c = two
    db.set_born(a, target), db.set_born(b, source)
    db.enable_undo()
    with db.undoable("Merge"):
        db.merge_people([b, c], a)
    assert db.person(a).born == want and db.person(b) is None and db.person(a).face_count == 3
    assert db.undo_last().status == "done"
    assert (db.person(a).born, db.person(b).born) == (target, source)


def test_merging_different_birthdays_asks(db, two):
    a, b, c = two
    db.set_born(a, "1990-05"), db.set_born(b, "1991")
    before = [[tuple(r) for r in db.q(f"SELECT * FROM {t}")] for t in ("people", "faces", "rejections")]
    with pytest.raises(BirthdaysDiffer) as e:
        db.merge_people([b, c], a)
    assert e.value.choices == ["1990-05", "1991"]
    with pytest.raises(ValueError):
        db.merge_people([b, c], a, born="nonsense")
    assert [[tuple(r) for r in db.q(f"SELECT * FROM {t}")] for t in ("people", "faces", "rejections")] == before
    db.merge_people([c], a)  # nobody else's birthday
    assert db.person(a).born == "1990-05"
    db.merge_people([b], a, born="1991")
    assert db.person(a).born == "1991" and db.person(b) is None


def test_no_birthday_is_an_answer_too(db, two):
    a, b, _ = two
    db.set_born(a, "1990"), db.set_born(b, "1991")
    db.merge_people([b], a, born=None)
    assert db.person(a).born is None


def test_an_unnamed_target_gets_no_birthday(db, two):
    a, b, c = two
    db.set_born(a, "1990"), db.set_born(b, "1991")
    db.merge_people([a, b], c)
    assert (db.person(c).name, db.person(c).born) == (None, None)


# ---- searches ----------------------------------------------------------------------------------------------------
@pytest.fixture
def lib(db):
    """Emma (1990-05-14) at 2, 3, 5 and 30; Emma Lee (2010) at 3; Max, without a birthday; an undated photo of Emma."""
    ids = _lib(db, [(1992, 7, 1), (1993, 7, 1), (1995, 7, 1), (2020, 7, 1), (2013, 12, 31), (1993, 7, 2), (1993, 7, 3)])
    db.x("UPDATE photos SET date_file=taken_at, date_fp=fp WHERE id<>?", (ids[-1],))
    emma, lee, max_ = _person(db, "Emma"), _person(db, "Emma Lee"), _person(db, "Max")
    db.set_born(emma, "1990-05-14"), db.set_born(lee, "2010")
    p = dict(zip(("two", "three", "five", "thirty", "lee", "max", "undated"), ids))
    for n in ("two", "three", "five", "thirty", "undated"):
        _face(db, p[n], emma, "happy" if n == "two" else "neutral")
    _face(db, p["three"], max_, "happy")
    _face(db, p["lee"], lee, "happy"), _face(db, p["max"], max_)
    return p


@pytest.mark.parametrize("text, want", [
    ("Emma age 3", "three"), ("emma AGED 3", "three"), ("Emma age 0-2", "two"), ("Emma aged 3 to 5", "three five"),
    ("Emma ages 5–3", "three five"), ("Emma at age 3", "three"), ("Emma, age 3", "three"), ("age 3 Emma", "three"),
    ("Emma smiling age 3", ""), ("Emma smiling age 2", "two"), ("smiling age 3", "lee"), ("age 3", "three lee"),
    ("Emma Lee age 3", "lee"), ("Emma age 3 1993", "three"), ("Emma age 3 1994", ""), ("Emma age 3, 1993", "three"),
    ("Emma age 3 july", "three"), ("Emma age 130", ""), ("Emma age 3 videos", ""), ("Emma, Max, age 3", "three"),
    ("Em age 3", "three lee")])
def test_searches(db, lib, text, want):
    r = _find(db, text)
    assert r.photo_ids == {lib[n] for n in want.split()} and not r.problem
    assert want or r.hint


def test_two_people_of_one_name_each_have_their_own_age(db, lib):
    other = _person(db, "Emma")
    db.set_born(other, "2017")
    _face(db, lib["thirty"], other)
    assert _find(db, "Emma age 3").photo_ids == {lib["three"], lib["thirty"]}


def test_without_a_birthday_the_hint_says_so(db, lib):
    r = _find(db, "Max age 3")
    assert r.photo_ids == set() and "“Max” has no birthday" in r.hint
    db.x("UPDATE people SET born=NULL")
    r = _find(db, "age 3")
    assert r.photo_ids == set() and "Nobody has a birthday" in r.hint


def test_no_age_is_lost_where_nothing_matches_a_face(db, lib):
    db.set_favorite([lib["three"], lib["max"]], True)
    assert _find(db, "favourites age 3").photo_ids == {lib["three"]}
    _tag(db, lib["three"], ["beach"]), _tag(db, lib["five"], ["beach"])
    assert _find(db, "beach age 3").photo_ids == {lib["three"]}


def test_what_is_no_age(db, lib):
    for text in ("Emma age 131", "Emma age", "Emma age 1993a", "stage 3"):
        assert search._take_ages(text, {"emma"}) == (text, [])
    _tag(db, lib["max"], ["age 3"])
    assert _find(db, '"age 3"').photo_ids == {lib["max"]}  # in quotes: the tag
    band = _person(db, "Age 3")
    _face(db, lib["five"], band)
    assert _find(db, "age 3").photo_ids == {lib["five"]}
    crew = _person(db, "Age 3 Crew")
    _face(db, lib["max"], crew)
    assert _find(db, "Age 3 Crew").photo_ids == _find(db, "Age 3 Crew smiling").photo_ids | {lib["max"]}


def test_a_saved_look_for_search_wins(db, lib, monkeypatch):
    monkeypatch.setattr(Database, "ai_search_id", lambda self, text: 1 if text == "kids age 3" else None)
    monkeypatch.setattr(search, "_ai_photos", lambda _db, text: {lib["max"]} if text == "kids age 3" else None)
    assert _find(db, "kids age 3").photo_ids == {lib["max"]}
    assert _find(db, "Emma age 3").photo_ids == {lib["three"]}


def test_ignored_faces_do_not_count(db, lib):
    db.x("UPDATE faces SET ignored=1")
    assert _find(db, "Emma age 3").photo_ids == set() and db.before_born(1) == []


def test_before_born(db, lib):
    emma = next(p.id for p in db.people(True) if p.name == "Emma")
    db.set_born(emma, "1993-07-02")
    assert db.before_born(emma) == [lib["three"], lib["two"]]  # newest first, the undated one isn't said
    db.set_born(emma, None)
    assert db.before_born(emma) == [] == db.before_born(999)


def test_ages_of_many_people(db):
    """More people than fit in one query."""
    photo, = _lib(db, [(1993, 7, 1)])
    db.x("UPDATE photos SET date_file=taken_at, date_fp=fp")
    ids = [_person(db, f"P{i}") for i in range(1201)]
    db.x("UPDATE people SET born='1990'")
    _face(db, photo, ids[-1])
    assert db.photos_at_age(ids, 3, 3) == {photo} and _find(db, "age 3", today=date(2026, 1, 1)).photo_ids == {photo}
