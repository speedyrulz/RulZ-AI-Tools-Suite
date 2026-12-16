"""The order of meanings (person, place, AI tag, expression, year, joining word): a small model of the written rules,
made apart from rulz/search.py, against search() over many groups and library set-ups."""
import itertools
from datetime import datetime

import pytest

from rulz import places, search
from rulz.db import Database
from test_places import FAR, NICE, PARIS_FR, _face, _library, _person, _tag

YEARS = {1: 2019, 2: 2020, 3: 2019, 4: 2019, 5: 2019, 6: 2018}
GROUPS = ["Nice", "Nice 2019", "smiling Nice", "in Nice", "Nice smiling 2019", "Nice Paris", "Paris in Nice",
          "Paris", "Mom Nice", "Mom in Nice", "Mom smiling Paris 2019", "smiling 2019", "Mom"]


@pytest.fixture(autouse=True)
def _fresh_places():
    places.reset()
    yield
    places.reset()


def build(tmp_path, n, pers, tag_text, nice_on):
    """Photos 1,2 from Nice (a library without photos from Nice when ``nice_on`` is false), 3 and 5 from Paris, 4 and 6
    from nowhere. Mom is in 1 (happy), 2 (neutral) and 3 (happy); the person in 4 (happy) and 5 (neutral); the AI tag,
    when there is one, is on photo 6."""
    db = Database(tmp_path / f"lib{n}.db")
    _library(db, [NICE if nice_on else None, NICE if nice_on else None, PARIS_FR, FAR, PARIS_FR, FAR])
    for pid, year in YEARS.items():
        db.x("UPDATE photos SET taken_at=? WHERE id=?", (datetime(year, 6, 5).timestamp(), pid))
    mom = _person(db, "Mom")
    _face(db, 1, mom, "happy")
    _face(db, 2, mom, "neutral")
    _face(db, 3, mom, "happy")
    if pers:
        p = _person(db, pers)
        _face(db, 4, p, "happy")
        _face(db, 5, p, "neutral")
    if tag_text:
        _tag(db, 6, [tag_text])
    return db


def model(group, pers, tag_on, nice_on):
    """(photo ids, a person-taken-for-a-place note is expected). Written from the order in search.py's docstring:
    quoted; full name; date; favourites/albums; a person with the whole word; places; AI tag/Look for; part of a name.
    A group that is exactly one place name is the place before an AI tag; a longer group that is an AI tag as a whole
    stays that; person or place is decided for each place name."""
    toks = group.lower().split()
    year = next((int(t) for t in toks if t.isdigit()), None)
    smiling = "smiling" in toks
    words = [t for t in toks if not t.isdigit() and t not in ("smiling", "in")]
    ai_text = " ".join(t for t in toks if not t.isdigit())
    people = {"mom": "mom"}
    if pers:
        people["pers"] = pers.lower()
    faces = {1: [("mom", "happy")], 2: [("mom", "neutral")], 3: [("mom", "happy")],
             4: [("pers", "happy")] if pers else [], 5: [("pers", "neutral")] if pers else [], 6: []}
    place_of = {1: "nice" if nice_on else None, 2: "nice" if nice_on else None, 3: "paris", 4: None, 5: "paris", 6: None}
    has_photos = {"nice": nice_on, "paris": True}
    every = set(range(1, 7))
    in_year = {i for i in every if year is None or YEARS[i] == year}
    ai = {6} if tag_on else None

    def person_photos(who, expr=smiling):
        return {i for i in every if any(w == who and (not expr or e == "happy") for w, e in faces[i])}

    def with_phrase(phrase):
        """People whose name has these words, in a row."""
        return [k for k, nm in people.items() if f" {phrase} " in f" {nm} "]

    def any_smile():
        return {i for i in every if any(e == "happy" for _, e in faces[i])}

    # 1. someone's full name, with nothing else but a year
    if not smiling and " ".join(words) in people.values() and "in" not in toks:
        who = next(k for k, nm in people.items() if nm == " ".join(words))
        note = has_photos.get(" ".join(words), False)
        return person_photos(who, False) & in_year, note
    if not words:  # only an expression and a year
        return (any_smile() if smiling else every) & in_year, False
    places_in_group = [w for w in words if has_photos.get(w)]
    if not places_in_group:  # no place involved: an AI tag for the whole group, then a person, as it always was
        if ai is not None and ai_text == ai_text and tag_on:
            return ai & in_year, False
        whole = with_phrase(" ".join(words))
        if whole:
            return set.union(*(person_photos(k) for k in whole)) & in_year, False
        singles = [with_phrase(w) for w in words]
        if len(words) > 1 and all(singles):
            out = set(in_year)
            for ks in singles:
                out &= set.union(*(person_photos(k) for k in ks))
            return out, False
        return set(), False
    exactly_one_place = len(toks) - (1 if year else 0) == 1 and len(places_in_group) == 1
    if not exactly_one_place:
        whole = with_phrase(" ".join(words))
        if whole:
            return set.union(*(person_photos(k) for k in whole)) & in_year, bool(places_in_group)
        if tag_on:
            return ai & in_year, False
    out = set(in_year)
    note = False
    used_person = False
    for w in words:
        who = with_phrase(w)
        if has_photos.get(w) and not who:
            ph = {i for i in every if place_of[i] == w}
            out &= ph & (any_smile() if smiling and len(words) == len(places_in_group) else every)
        elif who:
            note = note or bool(has_photos.get(w))
            used_person = True
            out &= set.union(*(person_photos(k) for k in who))
        else:  # a word nobody knows
            return set(), False
    return out, note and used_person


CONFIGS = list(itertools.product([None, "Nice", "Nice Smith"], [False, True], [True, False]))


def test_the_order_of_meanings_matches_the_written_rules(tmp_path):
    bad, unclear, n = [], [], 0
    for group in GROUPS:
        for pers, tag_on, nice_on in CONFIGS:
            n += 1
            tag_text = " ".join(t for t in group.lower().split() if not t.isdigit()) if tag_on else None
            db = build(tmp_path, n, pers, tag_text, nice_on)
            places.reset()
            got = search.search(db, group, today=__import__("datetime").date(2026, 12, 14))
            want_ids, want_note = model(group, pers, tag_on, nice_on)
            have = got.photo_ids if got.photo_ids is not None else set(range(1, 7))
            if have != want_ids or bool(got.note) != want_note:
                bad.append((group, pers, tag_on, nice_on, sorted(have), sorted(want_ids), got.note, want_note))
            db.conn.close()
    assert not bad, "\n".join(map(str, bad[:12])) + f"\n{len(bad)} of {n}"
