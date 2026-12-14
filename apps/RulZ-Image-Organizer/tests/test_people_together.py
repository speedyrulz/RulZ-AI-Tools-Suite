"""People together: who shares the most photos with a person (db.companions)."""
import pytest


def _photos(db, n):
    db.x("INSERT OR IGNORE INTO folders(id, path) VALUES(1, 'x')")
    return [db.x("INSERT INTO photos(folder_id, path, fp, taken_at, faces_done) VALUES(1,?,?,?,1)",
                 (f"x\\{i}.jpg", f"fp{i}", 1.6e9 + i)).lastrowid for i in range(n)]


def _person(db, name, hidden=False):
    return db.x("INSERT INTO people(name, hidden, created_at) VALUES(?,?,0)", (name, int(hidden))).lastrowid


def _face(db, photo, person, ignored=False):
    return db.x("INSERT INTO faces(photo_id, person_id, ignored, attrs_done, body_done, score) VALUES(?,?,?,1,1,0.9)",
                (photo, person, int(ignored))).lastrowid


def _together(db, person):
    return [(c.name, c.shared) for c in db.companions(person)]


def test_counts_the_photos_two_people_share_highest_first(db):
    p = _photos(db, 6)
    mom, dad, kid, gran = (_person(db, n) for n in ("Mom", "Dad", "Kid", "Gran"))
    for i in range(6):
        _face(db, p[i], mom)
    for i in range(4):
        _face(db, p[i], dad)
    for i in range(2):
        _face(db, p[i], kid)
    _face(db, p[5], gran)
    assert _together(db, mom) == [("Dad", 4), ("Kid", 2), ("Gran", 1)]
    assert _together(db, dad) == [("Mom", 4), ("Kid", 2)]
    assert _together(db, gran) == [("Mom", 1)]


def test_a_tie_is_sorted_by_name(db):
    p = _photos(db, 2)
    mom, zed, amy = _person(db, "Mom"), _person(db, "zed"), _person(db, "Amy")
    for person in (mom, zed, amy):
        _face(db, p[0], person)
    assert _together(db, mom) == [("Amy", 1), ("zed", 1)]


def test_a_photo_counts_once_however_many_faces_each_has(db):
    p = _photos(db, 2)
    mom, dad = _person(db, "Mom"), _person(db, "Dad")
    _face(db, p[0], mom)
    _face(db, p[0], mom)  # two faces grouped as Mom in one photo
    _face(db, p[0], dad)
    _face(db, p[0], dad)
    _face(db, p[1], mom)
    assert _together(db, mom) == [("Dad", 1)] and _together(db, dad) == [("Mom", 1)]


def test_ignored_faces_count_for_no_one(db):
    p = _photos(db, 3)
    mom, dad = _person(db, "Mom"), _person(db, "Dad")
    _face(db, p[0], mom)
    _face(db, p[0], dad, ignored=True)       # "not a face": Dad is not really in it
    _face(db, p[1], mom, ignored=True)       # Mom is not in this one
    _face(db, p[1], dad)
    _face(db, p[2], mom)
    _face(db, p[2], dad)
    assert _together(db, mom) == [("Dad", 1)] and _together(db, dad) == [("Mom", 1)]


def test_unnamed_and_hidden_people_are_left_out(db):
    p = _photos(db, 3)
    mom, dad = _person(db, "Mom"), _person(db, "Dad")
    stranger, shy = _person(db, None), _person(db, "Shy", hidden=True)
    for person in (mom, dad, stranger, shy):
        _face(db, p[0], person)
        _face(db, p[1], person)
    assert _together(db, mom) == [("Dad", 2)]
    assert _together(db, stranger) == [("Dad", 2), ("Mom", 2)]  # the one asked about may be anyone


def test_faces_that_belong_to_no_one_are_not_companions(db):
    p = _photos(db, 1)
    mom = _person(db, "Mom")
    _face(db, p[0], mom)
    _face(db, p[0], None)
    assert _together(db, mom) == []


def test_a_person_alone_in_every_photo_has_none(db):
    p = _photos(db, 2)
    mom = _person(db, "Mom")
    _face(db, p[0], mom)
    _face(db, p[1], mom)
    assert db.companions(mom) == [] and db.companions(999) == []


def test_at_most_twelve_and_the_cover_face_comes_along(db):
    p = _photos(db, 20)
    mom = _person(db, "Mom")
    for i in range(20):
        _face(db, p[i], mom)
    others = []
    for i in range(15):
        who = _person(db, f"P{i:02d}")
        others.append(who)
        for k in range(i + 1):  # P14 shares 15 photos, P00 shares 1
            _face(db, p[k], who)
    fid = _face(db, p[0], others[14])
    db.set_cover(others[14], fid)
    got = db.companions(mom)
    assert len(got) == 12 and [c.name for c in got][:3] == ["P14", "P13", "P12"] and got[0].shared == 15
    assert got[-1].name == "P03" and got[0].cover_face_id == fid
    assert len(db.companions(mom, limit=3)) == 3


def test_merging_people_merges_their_counts(db):
    p = _photos(db, 3)
    mom, dad, dad2 = _person(db, "Mom"), _person(db, "Dad"), _person(db, None)
    _face(db, p[0], mom)
    _face(db, p[0], dad)
    _face(db, p[1], mom)
    _face(db, p[1], dad2)
    db.merge_people([dad2], dad)
    assert _together(db, mom) == [("Dad", 2)]


def test_one_query_that_reads_indexes_only_for_the_other_faces(db):
    """At 50,000 photos this must not scan the faces table: the person's photos come from
    ix_faces_person_ignored_photo and the other faces from ix_faces_photo_ignored_person, without face rows."""
    plan = " ".join(r[3] for r in db.q("""
        EXPLAIN QUERY PLAN
        SELECT p.id, p.name, p.cover_face_id, COUNT(DISTINCT f2.photo_id) AS shared
        FROM faces f1
        JOIN faces f2 ON f2.photo_id=f1.photo_id AND f2.ignored=0 AND f2.person_id IS NOT NULL
                      AND f2.person_id<>f1.person_id
        JOIN people p ON p.id=f2.person_id
        WHERE f1.person_id=? AND f1.ignored=0 AND p.name IS NOT NULL AND p.hidden=0
        GROUP BY p.id ORDER BY shared DESC, p.name COLLATE NOCASE, p.id LIMIT ?""", (1, 12)))
    assert "ix_faces_person_ignored_photo" in plan and "ix_faces_photo_ignored_person" in plan
    assert "SCAN f1" not in plan and "SCAN f2" not in plan
    from rulz import db as dbmod
    import inspect

    assert "p.hidden=0" in inspect.getsource(dbmod.Database.companions)  # the plan above is the real query


def test_fast_enough_on_a_big_library(db):
    """5,000 photos with 3 faces each: the answer is right, and comes from one statement."""
    db.x("INSERT INTO folders(id, path) VALUES(1, 'x')")
    people = [_person(db, f"P{i}") for i in range(30)]
    with db.transaction():
        db.conn.executemany("INSERT INTO photos(id, folder_id, path, fp, faces_done) VALUES(?,1,?,?,1)",
                            [(i + 1, f"x\\{i}.jpg", str(i)) for i in range(5000)])
        rows = []
        for i in range(5000):
            for k in (0, 1 + i % 29, 1 + (i * 7) % 29):
                rows.append((i + 1, people[k] if k != 0 else people[0]))
        db.conn.executemany("INSERT INTO faces(photo_id, person_id, attrs_done, body_done, score) VALUES(?,?,1,1,0.9)",
                            rows)
    statements = []
    db.conn.set_trace_callback(lambda sql: statements.append(sql) if "FROM faces f1" in sql else None)
    got = db.companions(people[0])
    db.conn.set_trace_callback(None)
    assert len(statements) == 1 and len(got) == 12
    assert [c.shared for c in got] == sorted((c.shared for c in got), reverse=True)
    assert sum(1 for _ in db.q("SELECT 1 FROM faces WHERE person_id=?", (people[0],))) == 5000
