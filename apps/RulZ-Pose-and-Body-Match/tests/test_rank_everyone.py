"""Ranking everyone in a picture, not only its main person (docs/library.md sections 10 and 11).

`_slow_ranking` is the rule written as simply as possible: score_pair for every person, then sort
and pick. The random libraries at the end compare the real thing with it.
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pytest
import test_baseline_0_3_7 as baseline_test
from scoring_equivalence import Diffs, compare_scores

from posematch.contract import (
    CONF_THRESHOLD,
    JOINT_INDEX,
    NUM_JOINTS,
    ScoreWeights,
    facing_camera_person,
    mirror_joints3d,
    person_from_dict,
    person_from_joints3d,
)
from posematch.engine.fake import fake_person
from posematch.library import add_sources, connect, load_reference_set, rank_library, rank_references
from posematch.library import rank as rank_module
from posematch.library.rank import MIN_OTHER_SIZE, LastComparison, RankedEntry, RankResult
from posematch.library.thumbs import thumb_name, thumbs_dir
from posematch.library.scan import scan_library
from posematch.library.store import get_library_id, save_analysis
from posematch.library.view import (
    FACING_GROUPS,
    ViewFilters,
    facing_counts,
    facing_group,
    visible_entries,
)
from posematch.scoring import facing_of, score_pair

ENGINE = "e"
SIZE = (640, 480)
BIG = (10.0, 20.0, 110.0, 420.0)  # 400 high


def _library(tmp_path, files, name="lib", sizes=None):
    """A data folder with a library "L" of one dummy file per item of `files` ({name: people}, in
    any order), saved as analysed."""
    data, folder = tmp_path / name / "data", tmp_path / name / "refs"
    folder.mkdir(parents=True)
    add_sources(data, "L", [folder])
    conn = connect(data)
    try:
        for part in (list(files)[1::2], list(files)[::2]):  # two scans: ids are not in key order
            for file in part:
                (folder / f"{file}.png").write_bytes(b"x")
            scan_library(conn, get_library_id(conn, "L"))
        rows = [tuple(r) for r in conn.execute("SELECT id, path FROM files ORDER BY id DESC")]
        for file_id, path in rows:
            people, st = files[Path(path).stem], os.stat(path)
            width, height = (sizes or {}).get(Path(path).stem, SIZE)
            save_analysis(
                conn, file_id, ENGINE, True, size=st.st_size, mtime_ns=st.st_mtime_ns,
                status="ok" if people else "no_person", error=None, width=width, height=height,
                analyse_s=0.0, people=people,
            )
    finally:
        conn.close()
    return data


def _load(data):
    return load_reference_set(data, "L", ENGINE, True)


def _in(person, box):
    return dataclasses.replace(person, bbox=box)


def _nobody():
    """A person of whom too little is seen to compare."""
    return _in(person_from_joints3d(facing_camera_person().joints3d, np.zeros(NUM_JOINTS, np.float32)), BIG)


def _who(entries):
    return [(Path(e.path).stem, e.person) for e in entries]


def _dict(result):
    out = result.to_dict()
    del out["scoring_seconds"]
    return out


def _sql(data, sql, *args):
    conn = connect(data)
    try:
        conn.execute(sql, args)
    finally:
        conn.close()


# -- off: as before ------------------------------------------------------------------------------


@pytest.mark.parametrize("weights,mirror", [
    (ScoreWeights(), True), (ScoreWeights(0.5, 0.5, "product"), False),
])
def test_off_is_the_ranking_of_a_library_that_has_only_the_main_people(tmp_path, weights, mirror):
    rng = random.Random(1)
    files = {f"r{i:02d}": [_random_person(rng) for _ in range(1 + i % 4)] for i in range(20)}
    files["r07"][0] = _nobody()
    all_of_them, main = _load(_library(tmp_path, files)), _load(
        _library(tmp_path, {k: v[:1] for k, v in files.items()}, "main"))
    n = main.main_people
    assert (all_of_them.scored, all_of_them.main_people, len(main.rows)) == (n, n, 20)
    assert len(all_of_them.rows) > n
    for name in ("ref_joints", "ref_conf"):
        whole, part = getattr(all_of_them, name), getattr(main, name)
        assert whole.dtype == part.dtype and whole[:n].tobytes() == part.tobytes()
    assert [Path(r.path).stem for r in all_of_them.rows[:n]] == sorted(files)

    query = _random_person(rng)
    got = rank_references(all_of_them, query, weights=weights, allow_mirror=mirror)
    want = rank_references(main, query, weights=weights, allow_mirror=mirror)
    assert got.people is got.ranked and got.scored == 20
    a, b = _dict(got), _dict(want)
    for result in (a, b):  # the folders differ, and so does the number of people saved
        for entry in (*result["ranked"], *(e for g in result["groups"].values() for e in g)):
            entry["path"] = entry["key"] = Path(entry["path"]).stem
            if "people_in_reference" in entry:
                saved = len(files[entry["key"]]) if result is a else 1
                assert entry.pop("people_in_reference") == saved
    assert a == b


def test_off_is_the_baseline_also_when_every_picture_has_more_people(tmp_path):
    baseline = json.loads(baseline_test.FIXTURE.read_text(encoding="utf-8"))
    query = person_from_dict(baseline["query"])
    data = baseline_test._build(tmp_path, [person_from_dict(p) for p in baseline["people"]])
    before = {run: baseline_test._run(tmp_path, data, query, *run) for run in baseline_test.RUNS}
    # the input itself as second person everywhere: a perfect match, if anybody looked at it
    _sql(
        data,
        "INSERT INTO people SELECT file_id, engine_id, 1, ?, ?, joints2d, x0, y0, x1, y1, det_score "
        "FROM people WHERE idx = 0",
        query.joints3d.astype("<f4").tobytes(), query.conf.astype("<f4").tobytes(),
    )
    for run in baseline_test.RUNS:
        after = baseline_test._run(tmp_path, data, query, *run)
        assert after == before[run]
        assert after["groups"] == baseline["runs"]["|".join(map(str, run))]["groups"]
    refset = load_reference_set(data, "L", baseline_test.ENGINE_ID, True)
    everyone = rank_references(refset, query, everyone=True)
    assert len(everyone.ranked) == 60 and all(e.total > 99.99 for e in everyone.ranked)


# -- on ------------------------------------------------------------------------------------------


def test_a_match_that_is_the_second_person_is_found_only_when_on(tmp_path):
    query = fake_person(40, raised_arm=True)
    files = {f"r{i}": [fake_person(180 - 20 * i), fake_person(-150)] for i in range(5)}
    files["r3"][1] = _in(query, (1.0, 2.0, 61.0, 142.0))
    refset = _load(_library(tmp_path, files, sizes={"r3": (300, 200)}))
    off, on = rank_references(refset, query), rank_references(refset, query, everyone=True)
    assert all(e.total < 95 and e.person == 0 for e in off.ranked)
    best = on.ranked[0]
    assert (Path(best.path).stem, best.person) == ("r3", 1) and best.total == pytest.approx(100)
    assert best.box == (1.0, 2.0, 61.0, 142.0) and best.image_size == (300, 200)
    assert on.ranked[1].image_size == SIZE
    assert best.people_in_reference == 2 and best.reference_yaw_deg == pytest.approx(40, abs=0.1)
    assert len(on.people) == 10 and len(on.ranked) == on.scored == on.members == 5
    assert on.settings == off.settings and "people" not in on.to_dict()


def test_each_person_has_their_own_mirrored_state_and_in_frame_values(tmp_path):
    query = fake_person(35, raised_arm=True)
    joints, conf = mirror_joints3d(query.joints3d, query.conf)
    mirrored = _in(person_from_joints3d(joints, conf), BIG)
    legless = _in(fake_person(35, raised_arm=True, hide_legs=True), BIG)
    refset = _load(_library(tmp_path, {"a": [_in(query, BIG), mirrored, legless]}))
    got = {e.person: e for e in rank_references(refset, query, everyone=True).people}
    assert [got[i].mirrored for i in range(3)] == [False, True, False]
    assert [got[i].legs_in_frame for i in range(3)] == [True, True, False]
    assert got[0].reference_yaw_deg == pytest.approx(-got[1].reference_yaw_deg, abs=1e-3)
    assert got[2].limbs_compared < got[0].limbs_compared == got[1].limbs_compared
    assert {e.people_in_reference for e in got.values()} == {3}


def test_equal_totals_are_in_key_order_and_then_by_prominence(tmp_path):
    same, other = _in(fake_person(20), BIG), _in(fake_person(170, raised_arm=True), BIG)
    files = {"c": [same, same], "a": [other, same, same], "b": [same, other, same]}
    result = rank_references(_load(_library(tmp_path, files)), fake_person(0), everyone=True)
    assert len({e.total for e in result.people}) == 2
    assert _who(result.people) == [
        ("a", 1), ("a", 2), ("b", 0), ("b", 2), ("c", 0), ("c", 1), ("a", 0), ("b", 1)]
    assert _who(result.ranked) == [("a", 1), ("b", 0), ("c", 0)]
    assert all(e is next(p for p in result.people if p.path == e.path) for e in result.ranked)


def test_a_file_is_not_comparable_only_when_nobody_in_it_is(tmp_path):
    person = _in(fake_person(10), BIG)
    files = {
        "main_not": [_nobody(), person, _in(fake_person(90), BIG)],
        "one_not": [person, _nobody(), person],
        "nobody": [_nobody(), _nobody(), _nobody()],
        "empty": [],
    }
    refset = _load(_library(tmp_path, files))
    off, on = rank_references(refset, person), rank_references(refset, person, everyone=True)

    def unseen(result):
        return [Path(e.path).stem for e in result.groups["not_enough_body"]]

    assert unseen(off) == ["main_not", "nobody"] and _who(off.ranked) == [("one_not", 0)]
    assert unseen(on) == ["nobody"]  # once
    assert _who(on.people) == [("main_not", 1), ("one_not", 0), ("one_not", 2), ("main_not", 2)]
    assert _who(on.ranked) == [("main_not", 1), ("one_not", 0)]
    assert [Path(e.path).stem for e in on.groups["no_person"]] == ["empty"]
    assert on.scored == off.scored == 3 and on.members == 4
    assert refset.groups["not_enough_body"] == []


def test_nobody_can_be_compared_at_all(tmp_path):
    refset = _load(_library(tmp_path, {"a": [_nobody()] * 3, "b": [_nobody()]}))
    result = rank_references(refset, fake_person(0), everyone=True)
    assert result.people == result.ranked == [] and len(result.groups["not_enough_body"]) == 2
    assert facing_counts(result.people, ViewFilters()) == dict.fromkeys(FACING_GROUPS, 0)
    empty = _load(_library(tmp_path, {"none": []}, "empty"))
    assert rank_references(empty, fake_person(0), everyone=True).people == [] and empty.scored == 0


# -- people that are much smaller, and unusable boxes ----------------------------------------------


def test_much_smaller_people_are_left_out(tmp_path):
    assert MIN_OTHER_SIZE == 0.25
    inf = float("inf")
    person = fake_person(0)
    boxes = {
        "sizes": [BIG, (0, 0, 9, 100), (0, 0, 9, 99.9), (0, 0, 9, 800), (0, 0, 900, 50), (0, 0, 80, 60)],
        "odd_other": [BIG, (0, 5, 9, 5), (0, 9, 9, 5), (0, 0, 9, inf), (0, -inf, 9, 1), (inf, 0, inf, 1)],
        "odd_main": [(0, 5, 9, 5), (0, 0, 9, 1)],
        "odd_main_2": [(0, -inf, 9, inf), (0, 0, 9, 1)],
    }
    refset = _load(_library(tmp_path, {k: [_in(person, b) for b in v] for k, v in boxes.items()}))
    result = rank_references(refset, person, everyone=True)
    kept = {name: [p for n, p in _who(result.people) if n == name] for name in boxes}
    assert kept == {
        "sizes": [0, 1, 3, 4], "odd_other": [0, 1, 2, 3, 4, 5], "odd_main": [0, 1], "odd_main_2": [0, 1]}
    assert refset.scored == 4 and refset.main_people == 4 and len(refset.rows) == 14
    box = {name: [e.box for e in result.people if Path(e.path).stem == name] for name in boxes}
    assert box == {
        "sizes": [BIG, (0, 0, 9, 100), (0, 0, 9, 800), (0, 0, 900, 50)], "odd_other": [BIG] + [None] * 5,
        "odd_main": [None, (0, 0, 9, 1)], "odd_main_2": [None, (0, 0, 9, 1)]}
    for e in result.people:
        assert e.people_in_reference == len(boxes[Path(e.path).stem])  # also those left out


def test_rows_say_which_file_they_belong_to(tmp_path):
    p = _in(fake_person(0), BIG)
    refset = _load(_library(tmp_path, {"b": [p, p], "a": [p], "c": [p, p, _in(p, (0, 0, 9, 9)), p]}))
    assert [(Path(r.path).stem, r.person) for r in refset.rows] == [
        ("a", 0), ("b", 0), ("c", 0), ("b", 1), ("c", 1), ("c", 3)]
    assert refset.file_of.tolist() == [0, 1, 2, 1, 2, 2] and refset.main_people == 3
    for i, row in enumerate(refset.rows):
        assert row.file_id == refset.rows[refset.file_of[i]].file_id
    with pytest.raises(ValueError):
        refset.file_of[0] = 1
    with pytest.raises(ValueError):
        refset.places.boxes[0] = 1


def test_every_person_has_the_thumbnail_of_their_file(tmp_path):
    p = _in(fake_person(0), BIG)
    data = _library(tmp_path, {"b": [p, p], "a": [p, p], "c": [p, p]})
    for row in _load(data).rows[:2]:  # a and b
        st = os.stat(row.path)
        thumbs_dir(data).mkdir(exist_ok=True)
        (thumbs_dir(data) / thumb_name(row.key, st.st_size, st.st_mtime_ns)).write_bytes(b"x")
    people = rank_references(_load(data), p, everyone=True).people
    names = {(Path(e.path).stem, e.person): e.thumbnail for e in people}
    assert names["a", 0] and names["b", 0] and names["a", 0] != names["b", 0]
    assert names["a", 1] == names["a", 0] and names["b", 1] == names["b", 0] and names["c", 1] is None


def test_a_picture_without_a_saved_size_has_none(tmp_path):
    data = _library(tmp_path, {"a": [_in(fake_person(0), BIG)], "b": [_in(fake_person(0), BIG)]})
    _sql(
        data,
        "UPDATE analyses SET width = NULL WHERE file_id = (SELECT id FROM files WHERE path LIKE '%a.png')",
    )
    assert [(e.box, e.image_size) for e in rank_references(_load(data), fake_person(0)).ranked] == [
        (BIG, None), (BIG, SIZE)]


# -- damage --------------------------------------------------------------------------------------


@pytest.mark.parametrize("column", ["joints3d", "conf"])
@pytest.mark.parametrize("damage", ["substr({0}, 5)", "7", "'text'"])
def test_a_damaged_other_person_is_left_out_and_a_damaged_main_one_is_an_error(tmp_path, column, damage):
    p = _in(fake_person(0), BIG)
    data = _library(tmp_path, {"a": [p, p], "b": [p, p, p]})
    want = _dict(rank_references(_load(data), p))
    change = f"UPDATE people SET {column} = {damage.format(column)} WHERE idx = ?"
    _sql(data, change, 1)
    refset = _load(data)
    assert _dict(rank_references(refset, p)) == want
    assert _who(rank_references(refset, p, everyone=True).people) == [("a", 0), ("b", 0), ("b", 2)]
    _sql(data, change, 0)
    with pytest.raises(ValueError, match="the saved person of file . is damaged"):
        _load(data)


# -- the last comparison ---------------------------------------------------------------------------


def test_switching_compares_again_and_a_slider_move_does_not(tmp_path, monkeypatch):
    rng = random.Random(5)
    refset = _load(_library(tmp_path, {f"r{i}": [_random_person(rng) for _ in range(3)] for i in range(6)}))
    query, last, calls = _random_person(rng), LastComparison(), []
    real = rank_module.compare_batch
    monkeypatch.setattr(
        rank_module, "compare_batch", lambda *a, **k: (calls.append(len(a[1])), real(*a, **k))[1])
    wanted = []
    for everyone in (False, True, False, True):
        wanted.append(len(refset.rows) if everyone else 6)
        for weights in (ScoreWeights(), ScoreWeights(1.0, 0.1), ScoreWeights(0.3, 1.0, "product")):
            got = rank_references(refset, query, weights=weights, last=last, everyone=everyone)
            assert calls == wanted
            fresh = rank_references(refset, query, weights=weights, everyone=everyone)
            del calls[len(wanted):]
            assert _dict(got) == _dict(fresh) and got.people == fresh.people


def test_a_library_with_one_person_per_file_is_not_compared_again(tmp_path):
    refset = _load(_library(tmp_path, {"a": [_in(fake_person(0), BIG)], "b": [_in(fake_person(50), BIG)]}))
    query, last = fake_person(10), LastComparison()
    off = rank_references(refset, query, last=last)
    kept = last._last
    on = rank_references(refset, query, last=last, everyone=True)
    assert last._last is kept and _dict(on) == _dict(off) and on.people is on.ranked


# -- the view --------------------------------------------------------------------------------------


def test_a_filter_that_only_the_second_person_passes_shows_the_file(tmp_path):
    front, side = _in(fake_person(0), BIG), _in(fake_person(90), BIG)
    files = {"a": [front, side], "b": [front, front], "c": [_in(fake_person(0, hide_legs=True), BIG), side]}
    result = rank_references(_load(_library(tmp_path, files)), front, everyone=True)
    assert _who(result.ranked) == [("a", 0), ("b", 0), ("c", 0)]
    profile = ViewFilters(facings={"profile"})
    assert _who(visible_entries(result.people, profile, 10)) == [("a", 1), ("c", 1)]
    assert _who(visible_entries(result.people, profile, 1)) == [("a", 1)]
    assert _who(visible_entries(result.people, ViewFilters(legs_in_frame=True), 10)) == [
        ("a", 0), ("b", 0), ("c", 1)]
    assert visible_entries(result.ranked, profile, 10) == []  # why the filters look at people
    assert _who(visible_entries(result.people, ViewFilters(), 2)) == [("a", 0), ("b", 0)]
    assert visible_entries(result.people, ViewFilters(), 0) == []
    # a file whose people face two ways counts for both
    assert facing_counts(result.people, ViewFilters()) == {
        "front": 3, "three_quarter": 0, "profile": 2, "back": 0}
    assert facing_counts(result.people, ViewFilters(legs_in_frame=True, facings={"back"})) == {
        "front": 2, "three_quarter": 0, "profile": 2, "back": 0}


# -- the types -------------------------------------------------------------------------------------


def test_an_entry_made_by_hand_keeps_what_it_is_given(tmp_path):
    entry = RankedEntry("p", "k", 1.0, 1.0, 1.0, 0.0, False, 10, False, None, None, 1, None)
    assert (entry.person, entry.box, entry.image_size, entry.row) == (0, None, None, -1)
    entry = dataclasses.replace(entry, person=2, box=BIG, image_size=(3, 4))
    assert (entry.person, entry.box, entry.image_size) == (2, BIG, (3, 4))
    result = RankResult("L", "e", {}, 1, 1, 0.0, ranked=[entry])
    assert result.people is result.ranked
    assert not {"person", "box", "image_size", "row"} & set(result.to_dict()["ranked"][0])
    refset = _load(_library(tmp_path, {"a": [_in(fake_person(0), BIG)]}))
    ranked = rank_references(refset, fake_person(0)).ranked[0]
    assert dataclasses.asdict(ranked)["box"] == BIG and dataclasses.replace(ranked) == ranked


def test_the_window_host_passes_everyone_on(tmp_path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from posematch.ui.engine_host import EngineHost

    app = QApplication.instance() or QApplication(["posematch-tests"])
    p, query = _in(fake_person(120), BIG), fake_person(0)
    refset = _load(_library(tmp_path, {"a": [p, _in(query, BIG)], "b": [p]}))
    host, got = EngineHost(tmp_path / "data", "fake", "cpu"), []
    host.ranked.connect(lambda token, result: got.append(result))
    try:
        for token, more in enumerate(({}, {"everyone": True}, {"everyone": False})):
            host.score(token, refset, query, ScoreWeights(), True, **more)
            end = time.monotonic() + 20
            while len(got) <= token and time.monotonic() < end:
                app.processEvents()
                time.sleep(0.005)
    finally:
        host.shutdown(10)
    assert [len(r.people) for r in got] == [2, 3, 2]
    assert _who(got[1].ranked) == [("a", 1), ("b", 0)]


# -- random libraries against the rule written simply ------------------------------------------------


def _random_person(rng: random.Random):
    joints = facing_camera_person().joints3d.astype(np.float64)
    joints += np.array([[rng.gauss(0, 0.1) for _ in range(3)] for _ in range(NUM_JOINTS)])
    a = np.radians(rng.uniform(-180, 180))
    joints = joints @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]).T
    conf = np.array([rng.uniform(0.35, 1.0) for _ in range(NUM_JOINTS)], dtype=np.float32)
    for _ in range(rng.choice([0, 0, 1, 3, 12])):
        conf[rng.randrange(NUM_JOINTS)] = 0.0
    width = rng.choice([55, 55, 300])
    top, height = rng.uniform(0, 50), rng.choice([400, 300, 90, 40]) * rng.uniform(0.9, 1.1)
    box = (5.0, top, 5.0 + width, rng.choice([top + height] * 9 + [top, float("inf")]))
    return _in(person_from_joints3d(joints.astype(np.float32), conf), box)


def _longer_side(person):
    width, height = person.bbox[2] - person.bbox[0], person.bbox[3] - person.bbox[1]
    return max(width, height) if 0 < height < float("inf") else None  # every width is usable here


def _slow_ranking(files, query, weights, mirror, everyone):
    """[(file, idx, person, PairScore)] of everyone that can be compared, best first."""
    found = []
    for file in sorted(files):
        for idx, person in enumerate(files[file]):
            if idx > 0:
                if not everyone:
                    break
                mine, main = _longer_side(person), _longer_side(files[file][0])
                if mine is not None and main is not None and mine < 0.25 * main:
                    continue
            score = score_pair(query, person, weights, mirror, has_joint_conf=True)
            if score.status == "ok":
                found.append((file, idx, person, score))
    return sorted(found, key=lambda f: (-f[3].total, f[0], f[1]))


def _slow_view(found, filters, top_n):
    """[(file, idx)] of the best person of each file that passes the filters."""
    shown = []
    for file, idx, person, score in found:
        facing = facing_of(person, has_joint_conf=True)

        def seen(*parts):
            return all(person.conf[JOINT_INDEX[f"{side}_{part}"]] >= CONF_THRESHOLD
                       for side in ("left", "right") for part in parts)

        if (
            score.total >= filters.min_score
            and (not filters.arms_in_frame or seen("shoulder", "elbow", "wrist"))
            and (not filters.legs_in_frame or seen("hip", "knee", "ankle"))
            and score.limbs_compared >= filters.min_limbs
            and (not filters.facings or (facing and facing_group(facing.yaw_deg) in filters.facings))
            and file not in [f for f, _ in shown]
        ):
            shown.append((file, idx))
    return shown[:top_n]


@pytest.mark.parametrize("seed", range(40))
def test_a_random_library_is_ranked_as_the_simple_rule_does(tmp_path, seed):
    rng = random.Random(seed)
    pool = [_random_person(rng) for _ in range(12)]  # drawn from more than once: equal totals
    files = {}
    for i in range(rng.randint(1, 14)):
        people = [rng.choice(pool) if rng.random() < 0.5 else _random_person(rng)
                  for _ in range(rng.choice([1, 1, 2, 3, 5]))]
        files[f"f{rng.randrange(10**6):06d}{i}"] = people
    sizes = {name: (1000 + i, 2000 + i) for i, name in enumerate(files)}  # not in key order
    refset = _load(_library(tmp_path, files, sizes=sizes))
    last, diffs = LastComparison(), Diffs()
    for everyone in (True, False):
        for query in (rng.choice(pool), _random_person(rng)):
            mirror = rng.random() < 0.5
            for weights in (ScoreWeights(), ScoreWeights(rng.random() + 0.1, rng.random(), "product")):
                result = rank_references(
                    refset, query, weights=weights, allow_mirror=mirror, last=last, everyone=everyone)
                want = _slow_ranking(files, query, weights, mirror, everyone)
                assert _who(result.people) == [(f, i) for f, i, _, _ in want]
                for e, (file, idx, person, score) in zip(result.people, want):
                    assert (e.mirrored, e.limbs_compared, e.facing_uncertain) == (
                        score.mirrored, score.limbs_compared, score.facing_uncertain)
                    compare_scores(e, score, weights.combine, diffs, f"{file} {idx}")
                    assert refset.rows[e.row].person == idx and refset.rows[e.row].path == e.path
                    assert e.box == (person.bbox if _longer_side(person) else None)
                    assert e.image_size == sizes[file] and e.people_in_reference == len(files[file])
                assert _who(result.ranked) == _slow_view(want, ViewFilters(), 10**6)
                compared = {f for f, _, _, _ in want}
                assert [Path(g.path).stem for g in result.groups["not_enough_body"]] == [
                    f for f in sorted(files) if f not in compared]
                assert result.scored == len(files)
                for _ in range(4):
                    filters = ViewFilters(
                        min_score=rng.choice([0, 30, 60]), arms_in_frame=rng.random() < 0.3,
                        legs_in_frame=rng.random() < 0.3, min_limbs=rng.choice([0, 0, 6, 9]),
                        facings=frozenset(g for g in FACING_GROUPS if rng.random() < 0.3),
                    )
                    top = rng.choice([1, 3, 100])
                    shown = visible_entries(result.people, filters, top)
                    assert _who(shown) == _slow_view(want, filters, top)
                    counts = facing_counts(result.people, filters)
                    assert list(counts) == list(FACING_GROUPS)
                    for group in FACING_GROUPS:
                        alone = dataclasses.replace(filters, facings=frozenset({group}))
                        assert counts[group] == len(visible_entries(result.people, alone, 10**6))
    diffs.check()


def test_the_command_lines_ranking_knows_only_the_main_people(tmp_path):
    p, query = _in(fake_person(120), BIG), fake_person(0)
    data = _library(tmp_path, {"a": [p, _in(query, BIG)]})
    result = rank_library(data, "L", ENGINE, True, query)
    assert _who(result.people) == [("a", 0)] and result.ranked[0].people_in_reference == 2
