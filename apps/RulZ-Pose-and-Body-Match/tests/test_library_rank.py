"""Ranking a library against an input image (docs/library.md, section 10)."""

from __future__ import annotations

import dataclasses
import json
import os
import sqlite3

import numpy as np
import pytest
from scoring_equivalence import Diffs, compare_pair, compare_scores

from posematch.__main__ import main
from posematch.contract import ScoreWeights, validate_person
from posematch.engine import registry
from posematch.engine.fake import FakeEngine, fake_person, make_fake_image
from posematch.library import (
    LibraryError,
    LibraryNotFound,
    LibraryVersionError,
    NoLibraryData,
    add_sources,
    analyse_input,
    connect,
    connect_readonly,
    index_library,
    load_people,
    rank_library,
)
from posematch.library.store import save_analysis
from posematch.engine.runner import InProcessRunner
from posematch.scoring import facing_of, score_many, score_pair

ENGINE = FakeEngine()
ENGINE_ID = ENGINE.engine_id


def _query(path, engine=None, person=0):
    engine = engine or FakeEngine()
    runner = InProcessRunner(engine, "cpu")
    try:
        return analyse_input(runner, path).people[person]
    finally:
        runner.close()


def _yaw_library(tmp_path, yaws=(-120, -60, -20, 0, 35, 90, 150), name="L", engine=None):
    data, folder = tmp_path / "data", tmp_path / "refs"
    for i, y in enumerate(yaws):
        make_fake_image(folder / f"r{i}.png", y, raised_arm=(i % 3 == 0))
    add_sources(data, name, [folder])
    index_library(data, name, engine or FakeEngine(), "cpu")
    return data, folder


def _tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def _count_rows(data):
    conn = sqlite3.connect(data / "library.sqlite")
    try:
        return {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("libraries", "sources", "files", "source_files", "analyses", "people")
        }
    finally:
        conn.close()


# --------------------------------------------------------------------------------------------
# 1 and 9: the order is the scorer's
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("allow_mirror", [True, False])
def test_ranked_order_and_totals_equal_score_pair(tmp_path, allow_mirror):
    data, folder = _yaw_library(tmp_path)
    query = _query(make_fake_image(tmp_path / "q.png", 40, raised_arm=True))
    weights = ScoreWeights(0.7, 0.3, "product")
    result = rank_library(
        data, "L", ENGINE_ID, True, query, weights=weights, allow_mirror=allow_mirror
    )
    conn = connect(data)
    try:
        fid = {r["path"]: r["id"] for r in conn.execute("SELECT id, path FROM files")}
        expected = []
        for path, i in fid.items():
            ref = load_people(conn, i, ENGINE_ID)[0]
            s = score_pair(query, ref, weights, allow_mirror, has_joint_conf=True)
            assert s.status == "ok"
            expected.append((s.total, os.path.normcase(os.path.abspath(path)), s))
    finally:
        conn.close()
    expected.sort(key=lambda t: (-t[0], t[1]))
    assert [e.key for e in result.ranked] == [k for _, k, _ in expected]
    diffs = Diffs()
    for e, (_, key, s) in zip(result.ranked, expected):
        assert (e.mirrored, e.limbs_compared, e.facing_uncertain) == (
            s.mirrored, s.limbs_compared, s.facing_uncertain)
        compare_scores(e, s, weights.combine, diffs, key, fields=("total", "pose", "facing"))
    diffs.check()
    assert result.scored == result.members == len(expected)
    assert result.settings["allow_mirror"] is allow_mirror
    assert all(e.thumbnail and os.path.isfile(e.thumbnail) for e in result.ranked)
    assert all(e.reference_facing and e.reference_yaw_deg is not None for e in result.ranked)


def test_ties_are_ordered_by_key(tmp_path):
    data, folder = tmp_path / "data", tmp_path / "refs"
    for name in ("b.png", "a.png", "c.png"):
        make_fake_image(folder / name, 30)  # identical poses, identical totals
    add_sources(data, "L", [folder])
    index_library(data, "L", FakeEngine(), "cpu")
    result = rank_library(data, "L", ENGINE_ID, True, _query(make_fake_image(tmp_path / "q.png", 0)))
    assert len({e.total for e in result.ranked}) == 1
    assert [os.path.basename(e.path) for e in result.ranked] == ["a.png", "b.png", "c.png"]


def test_score_many_equals_a_loop_of_score_pair():
    people = [
        fake_person(y, raised_arm=a, hide_legs=h, raised_right_arm=r)
        for y, a, h, r in [
            (0, False, False, False), (40, True, False, False), (-70, False, True, False),
            (180, False, False, True), (120, True, False, True), (10, False, True, True),
        ]
    ]
    query, refs = people[1], people
    diffs = Diffs()
    for conf in (True, False):
        for mirror in (True, False):
            for w in (ScoreWeights(), ScoreWeights(1.0, 3.0, "product")):
                got = score_many(query, refs, w, mirror, has_joint_conf=conf)
                want = [score_pair(query, r, w, mirror, has_joint_conf=conf) for r in refs]
                assert len(got) == len(want) == len(refs)
                for i, (g, wnt) in enumerate(zip(got, want)):
                    where = f"ref {i} conf={conf} mirror={mirror} {w}"
                    compare_pair(g, wnt, w.combine, diffs, where)
    diffs.check()
    assert score_many(query, []) == []


# --------------------------------------------------------------------------------------------
# 2: groups
# --------------------------------------------------------------------------------------------


class _Flaky(FakeEngine):
    """Raises on images that are 100 pixels wide."""

    def analyse(self, image_rgb, boxes=None):
        if image_rgb.shape[1] == 100:
            raise RuntimeError("boom")
        return super().analyse(image_rgb, boxes)


def _blank_person():
    p = fake_person(0)
    j3 = np.full_like(p.joints3d, np.nan)
    j2 = np.full_like(p.joints2d, np.nan)
    q = dataclasses.replace(p, joints3d=j3, joints2d=j2, conf=np.zeros_like(p.conf))
    validate_person(q)
    return q


def test_every_reference_lands_in_exactly_its_group(tmp_path):
    data, folder = tmp_path / "data", tmp_path / "refs"
    for i, y in enumerate((-60, 0, 60)):
        make_fake_image(folder / f"ok{i}.png", y)
    make_fake_image(folder / "none.png", 0, no_person=True)
    (folder / "bad.png").write_bytes(b"this is text, not a picture")
    make_fake_image(folder / "err.png", 0, size=(100, 150))
    make_fake_image(folder / "thin.png", 0)
    add_sources(data, "L", [folder])
    index_library(data, "L", _Flaky(), "cpu")
    # "thin" becomes a reference with no usable body: build its people row directly
    conn = connect(data)
    try:
        row = conn.execute("SELECT id, path FROM files WHERE path LIKE '%thin.png'").fetchone()
        st = os.stat(row["path"])
        save_analysis(conn, row["id"], ENGINE_ID, True, size=st.st_size, mtime_ns=st.st_mtime_ns,
                      status="ok", error=None, width=96, height=144, analyse_s=0.0,
                      people=[_blank_person()])
    finally:
        conn.close()

    r = rank_library(data, "L", ENGINE_ID, True, _query(make_fake_image(tmp_path / "q.png", 20)))
    names = lambda entries: sorted(os.path.basename(e.path) for e in entries)  # noqa: E731
    assert names(r.ranked) == ["ok0.png", "ok1.png", "ok2.png"]
    assert names(r.groups["no_person"]) == ["none.png"]
    assert names(r.groups["unreadable"]) == ["bad.png"]
    assert names(r.groups["engine_error"]) == ["err.png"]
    assert names(r.groups["not_enough_body"]) == ["thin.png"]
    assert r.groups["missing"] == [] and r.groups["not_analysed"] == []
    assert "boom" in r.groups["engine_error"][0].error and r.groups["unreadable"][0].error
    assert r.members == 7 and r.scored == 4
    everything = [e.path for e in r.ranked] + [e.path for g in r.groups.values() for e in g]
    assert len(everything) == len(set(everything)) == r.members
    assert not r.other_engines
    d = r.to_dict()
    json.dumps(d, allow_nan=False)
    assert set(d["groups"]) == {
        "missing", "not_analysed", "engine_error", "unreadable", "no_person", "not_enough_body"}


# --------------------------------------------------------------------------------------------
# 3: changed and missing files, and nothing is written
# --------------------------------------------------------------------------------------------


def test_changed_and_missing_files_are_grouped_and_nothing_is_written(tmp_path):
    data, folder = _yaw_library(tmp_path, yaws=(-60, 0, 60, 120))
    make_fake_image(folder / "r1.png", 10, size=(120, 160))  # different size
    os.utime(folder / "r1.png", ns=(1_000_000_000, 1_000_000_000))
    os.remove(folder / "r2.png")
    files_before = _tree(tmp_path / "data")
    db_before = (data / "library.sqlite").read_bytes()
    rows_before = _count_rows(data)
    thumbs_before = {p: p.stat().st_mtime_ns for p in (data / "thumbs").iterdir()}

    r = rank_library(data, "L", ENGINE_ID, True, _query(make_fake_image(tmp_path / "q.png", 0)))

    base = lambda g: [os.path.basename(e.path) for e in r.groups[g]]  # noqa: E731
    assert base("not_analysed") == ["r1.png"] and base("missing") == ["r2.png"]
    assert sorted(os.path.basename(e.path) for e in r.ranked) == ["r0.png", "r3.png"]
    assert (data / "library.sqlite").read_bytes() == db_before
    assert _count_rows(data) == rows_before
    extra = set(_tree(tmp_path / "data")) - set(files_before)
    assert extra <= {"library.sqlite-wal", "library.sqlite-shm"}
    assert {p: p.stat().st_mtime_ns for p in (data / "thumbs").iterdir()} == thumbs_before
    # the changed file was neither analysed nor touched
    assert (folder / "r1.png").stat().st_mtime_ns == 1_000_000_000

    conn = connect_readonly(data)
    try:
        conn.execute("SELECT COUNT(*) FROM files").fetchall()
        assert conn.total_changes == 0
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM files")
    finally:
        conn.close()


# --------------------------------------------------------------------------------------------
# 4: engines are not mixed
# --------------------------------------------------------------------------------------------


class _OtherEngine(FakeEngine):
    """Another engine: a different id, and its people are the fake ones turned 70 degrees."""

    engine_id = "fake-other"

    def analyse(self, image_rgb, boxes=None):
        yaw = int(image_rgb[0, 0, 0]) * 2.0 - 180.0 + 70.0
        h, w = image_rgb.shape[:2]
        flags = int(image_rgb[0, 0, 1])
        return [fake_person(yaw, raised_arm=bool(flags & 1), width=w, height=h)]


def test_saved_numbers_of_other_engines_are_not_mixed(tmp_path):
    data, folder = _yaw_library(tmp_path, yaws=(-60, 0, 60))
    index_library(data, "L", _OtherEngine(), "cpu")
    q_path = make_fake_image(tmp_path / "q.png", 0)
    for engine, same in ((FakeEngine(), True), (_OtherEngine(), True)):
        query = _query(q_path, engine)
        r = rank_library(data, "L", engine.engine_id, True, query)
        conn = connect(data)
        try:
            want = {}
            for row in conn.execute("SELECT id, key FROM files"):
                ref = load_people(conn, row["id"], engine.engine_id)[0]
                want[row["key"]] = score_pair(query, ref, has_joint_conf=True)
        finally:
            conn.close()
        assert sorted(e.key for e in r.ranked) == sorted(want)
        diffs = Diffs()
        for e in r.ranked:
            compare_scores(e, want[e.key], ScoreWeights().combine, diffs, e.key, fields=("total",))
        diffs.check()
        assert r.other_engines == sorted({ENGINE_ID, "fake-other"} - {engine.engine_id})
    a = rank_library(data, "L", ENGINE_ID, True, _query(q_path))
    b = rank_library(data, "L", "fake-other", True, _query(q_path, _OtherEngine()))
    assert [e.total for e in a.ranked] != [e.total for e in b.ranked]

    never = rank_library(data, "L", "never-indexed", True, _query(q_path))
    assert never.ranked == [] and never.scored == 0
    assert len(never.groups["not_analysed"]) == never.members == 3
    assert never.other_engines == ["fake-other", ENGINE_ID]


# --------------------------------------------------------------------------------------------
# 5: has_joint_conf reaches scoring
# --------------------------------------------------------------------------------------------


class _ConfOneEngine(FakeEngine):
    """Like the NLF adapter: every confidence 1.0, even for joints that are not seen."""

    def analyse(self, image_rgb, boxes=None):
        out = []
        for p in super().analyse(image_rgb, boxes):
            j3 = np.nan_to_num(p.joints3d, nan=0.0).astype(np.float32)
            j2 = np.nan_to_num(p.joints2d, nan=0.0).astype(np.float32)
            out.append(dataclasses.replace(p, joints3d=j3, joints2d=j2, conf=np.ones_like(p.conf)))
        return out


class _WithConf(_ConfOneEngine):
    engine_id = "with-conf"
    has_joint_conf = True


class _NoConf(_ConfOneEngine):
    engine_id = "no-conf"
    has_joint_conf = False


@pytest.mark.parametrize("cls", [_WithConf, _NoConf])
def test_has_joint_conf_reaches_scoring(tmp_path, cls):
    engine = cls()
    data, _ = _yaw_library(tmp_path, yaws=(180, 160, -170), engine=engine)
    query = _query(make_fake_image(tmp_path / "q.png", 180), engine)
    assert facing_of(query, has_joint_conf=engine.has_joint_conf).uncertain is engine.has_joint_conf
    r = rank_library(data, "L", engine.engine_id, engine.has_joint_conf, query)
    assert len(r.ranked) == 3
    assert all(e.facing_uncertain is engine.has_joint_conf for e in r.ranked)
    assert r.settings["has_joint_conf"] is engine.has_joint_conf


# --------------------------------------------------------------------------------------------
# 6: read-only
# --------------------------------------------------------------------------------------------


def test_no_database_means_an_error_and_nothing_is_created(tmp_path):
    data = tmp_path / "nothing-here"
    query = fake_person(0)
    with pytest.raises(NoLibraryData, match="run library add and index first"):
        rank_library(data, "L", ENGINE_ID, True, query)
    assert not data.exists()
    data.mkdir()
    with pytest.raises(LibraryError):
        rank_library(data, "L", ENGINE_ID, True, query)
    assert list(data.iterdir()) == []


def test_another_version_is_refused_and_left_alone(tmp_path):
    data, _ = _yaw_library(tmp_path, yaws=(0,))
    conn = connect(data)
    conn.execute("UPDATE meta SET value = '7' WHERE key = 'format_version'")
    conn.close()
    before = (data / "library.sqlite").read_bytes()
    with pytest.raises(LibraryVersionError, match="format_version=7"):
        rank_library(data, "L", ENGINE_ID, True, fake_person(0))
    assert (data / "library.sqlite").read_bytes() == before


def test_unknown_library_raises(tmp_path):
    data, _ = _yaw_library(tmp_path, yaws=(0,))
    with pytest.raises(LibraryNotFound):
        rank_library(data, "Other", ENGINE_ID, True, fake_person(0))


def test_a_cleanly_closed_database_without_wal_files_can_be_ranked(tmp_path):
    data, _ = _yaw_library(tmp_path, yaws=(-30, 30))
    for suffix in ("-wal", "-shm"):
        p = data / ("library.sqlite" + suffix)
        if p.exists():
            p.unlink()
    r = rank_library(data, "L", ENGINE_ID, True, _query(make_fake_image(tmp_path / "q.png", 0)))
    assert len(r.ranked) == 2


def test_ranking_works_while_another_connection_is_writing(tmp_path):
    data, _ = _yaw_library(tmp_path, yaws=(-30, 30, 90))
    query = _query(make_fake_image(tmp_path / "q.png", 0))
    writer = connect(data)
    try:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO libraries(name, created_utc) VALUES ('Pending', 'now')")
        writer.execute("DELETE FROM analyses")  # uncommitted: the reader must not see it
        r = rank_library(data, "L", ENGINE_ID, True, query)
        assert len(r.ranked) == 3 and not r.groups["not_analysed"]
        with pytest.raises(LibraryNotFound):
            rank_library(data, "Pending", ENGINE_ID, True, query)
        writer.execute("COMMIT")
        r = rank_library(data, "Pending", ENGINE_ID, True, query)
        assert r.members == 0
        r = rank_library(data, "L", ENGINE_ID, True, query)
        assert r.ranked == [] and len(r.groups["not_analysed"]) == 3
    finally:
        writer.close()


# --------------------------------------------------------------------------------------------
# 7 and 8: the input image and the command line
# --------------------------------------------------------------------------------------------


def _cli(tmp_path, *args):
    return main(["--data-dir", str(tmp_path / "data"), *map(str, args)])


def _cli_library(tmp_path, yaws=(-60, 0, 60, 120)):
    folder = tmp_path / "refs"
    for i, y in enumerate(yaws):
        make_fake_image(folder / f"r{i}.png", y)
    make_fake_image(folder / "none.png", 0, no_person=True)
    assert _cli(tmp_path, "library", "add", "L", folder) == 0
    assert _cli(tmp_path, "index", "L", "--engine", "fake") == 0
    return folder


def test_the_input_person_is_chosen_by_prominence_order(tmp_path):
    runner = InProcessRunner(FakeEngine(), "cpu")
    try:
        found = analyse_input(runner, make_fake_image(tmp_path / "q.png", 0, second_person=True))
    finally:
        runner.close()
    assert len(found.people) == 2 and (found.width, found.height) == (96, 144)
    assert found.people[0].bbox[2] - found.people[0].bbox[0] > found.people[1].bbox[2] - found.people[1].bbox[0]


def test_person_option_picks_the_person(tmp_path, capsys):
    _cli_library(tmp_path)
    q = make_fake_image(tmp_path / "q2.png", 30, second_person=True)
    capsys.readouterr()
    outs = []
    for n in (0, 1):
        assert _cli(tmp_path, "rank", q, "--library", "L", "--engine", "fake", "--person", n,
                    "--json", tmp_path / f"p{n}.json") == 0
        out = capsys.readouterr().out
        assert f"person {n} of 2" in out
        outs.append(json.loads((tmp_path / f"p{n}.json").read_text(encoding="utf-8")))
    assert outs[0]["input"]["person"] == 0 and outs[1]["input"]["person"] == 1
    assert outs[0]["input"]["people_found"] == 2
    # the second person is smaller but has the same pose: same ranking, different person indexes
    assert [e["key"] for e in outs[0]["ranked"]] == [e["key"] for e in outs[1]["ranked"]]
    assert _cli(tmp_path, "rank", q, "--library", "L", "--engine", "fake", "--person", 2) == 2
    assert "2 people" in capsys.readouterr().err


def test_command_line_prints_the_list_and_groups_and_writes_json(tmp_path, capsys):
    _cli_library(tmp_path)
    q = make_fake_image(tmp_path / "q.png", 50)
    capsys.readouterr()
    out_json = tmp_path / "out" / "result.json"
    out_json.parent.mkdir()
    before = _tree(tmp_path / "data")
    assert _cli(tmp_path, "rank", q, "--library", "L", "--engine", "fake", "--top", 2,
                "--json", out_json) == 0
    out = capsys.readouterr().out
    assert out.isascii()
    assert "person 0 of 1" in out and "fake-v1" in out and "library: L (5 files)" in out
    lines = [ln for ln in out.splitlines() if ln[:4].strip().rstrip(".").isdigit()]
    assert len(lines) == 2 and "10/10 limbs" in lines[0] and "pose " in lines[0]
    assert "No person found: 1" in out and "none.png" in out
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["ranked"]) == 4  # --top limits the printing, not the file
    first_two = [os.path.basename(e["path"]) for e in data["ranked"][:2]]
    assert [os.path.basename(ln.split("  ")[2]) for ln in lines] == first_two
    assert [os.path.basename(e["path"]) for e in data["groups"]["no_person"]] == ["none.png"]
    assert data["engine_id"] == "fake-v1" and data["settings"]["combine"] == "average"
    assert data["input"]["facing"]["label"].startswith("three-quarter")
    assert sorted(os.listdir(out_json.parent)) == ["result.json"]  # no temporary file left
    assert set(_tree(tmp_path / "data")) - set(before) <= {
        "library.sqlite-wal", "library.sqlite-shm"}


def test_without_json_nothing_is_written(tmp_path, capsys):
    _cli_library(tmp_path)
    q = make_fake_image(tmp_path / "q.png", 50)
    capsys.readouterr()
    snapshot = _tree(tmp_path)
    assert _cli(tmp_path, "rank", q, "--library", "L", "--engine", "fake") == 0
    assert set(_tree(tmp_path)) - set(snapshot) <= {
        "data\\library.sqlite-wal", "data\\library.sqlite-shm",
        "data/library.sqlite-wal", "data/library.sqlite-shm"}


def test_no_other_engine_hint_when_nothing_was_scored(tmp_path, capsys, monkeypatch):
    _cli_library(tmp_path)
    monkeypatch.setitem(registry.ENGINE_FACTORIES, "other", _OtherEngine)
    q = make_fake_image(tmp_path / "q.png", 50)
    capsys.readouterr()
    assert _cli(tmp_path, "rank", q, "--library", "L", "--engine", "other", "--in-process") == 0
    out = capsys.readouterr().out
    assert "this library was analysed with fake-v1; run index L --engine" in out
    assert "Not analysed yet: run index: 5" in out


class _Counting(FakeEngine):
    loads = 0

    def load(self, device):
        type(self).loads += 1
        super().load(device)


def test_bad_arguments_fail_before_the_model_loads(tmp_path, capsys, monkeypatch):
    _Counting.loads = 0
    monkeypatch.setitem(registry.ENGINE_FACTORIES, "counting", _Counting)
    q = make_fake_image(tmp_path / "q.png", 50)
    # no data yet
    assert _cli(tmp_path, "rank", q, "--library", "L", "--engine", "counting") == 2
    assert "no library data" in capsys.readouterr().err
    assert not (tmp_path / "data").exists()
    _cli_library(tmp_path)
    capsys.readouterr()
    base = ["rank", q, "--library", "L", "--engine", "counting", "--in-process"]
    assert _cli(tmp_path, "rank", q, "--library", "Nope", "--engine", "counting",
                "--in-process") == 2
    assert "no library named" in capsys.readouterr().err
    assert _cli(tmp_path, "rank", q, "--library", "L", "--engine", "nope") == 2
    assert "unknown engine" in capsys.readouterr().err
    for extra in (["--top", "0"], ["--person", "-1"], ["--pose-weight", "-1"],
                  ["--pose-weight", "0", "--facing-weight", "0"], ["--pose-weight", "nan"]):
        assert _cli(tmp_path, *base, *extra) == 2, extra
        capsys.readouterr()
    assert _cli(tmp_path, "rank", tmp_path / "missing.png", "--library", "L",
                "--engine", "counting", "--in-process") == 2
    assert "missing.png" in capsys.readouterr().err
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assert _cli(tmp_path, "rank", bad, "--library", "L", "--engine", "counting",
                "--in-process") == 2
    assert _Counting.loads == 0  # the model was never loaded for any of these


def test_an_input_without_a_person_exits_1(tmp_path, capsys):
    _cli_library(tmp_path)
    q = make_fake_image(tmp_path / "q.png", 0, no_person=True)
    capsys.readouterr()
    assert _cli(tmp_path, "rank", q, "--library", "L", "--engine", "fake") == 1
    assert "no person found in the input image" in capsys.readouterr().err


def test_a_model_that_fails_to_load_exits_1_with_one_line(tmp_path, capsys, monkeypatch):
    class NoLoad(FakeEngine):
        engine_id = "noload-v1"

        def load(self, device):
            raise FileNotFoundError("model file missing: nowhere.onnx")

    monkeypatch.setitem(registry.ENGINE_FACTORIES, "noload", NoLoad)
    _cli_library(tmp_path)
    q = make_fake_image(tmp_path / "q.png", 0)
    capsys.readouterr()
    assert _cli(tmp_path, "rank", q, "--library", "L", "--engine", "noload", "--in-process") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "noload-v1" in err[0] and "nowhere.onnx" in err[0]
    assert "Traceback" not in err[0]


def test_the_engine_is_unloaded_after_an_error(tmp_path, monkeypatch):
    engines = []

    class Tracked(FakeEngine):
        def __init__(self):
            super().__init__()
            engines.append(self)

    monkeypatch.setitem(registry.ENGINE_FACTORIES, "tracked", Tracked)
    _cli_library(tmp_path)
    q = make_fake_image(tmp_path / "q.png", 0, no_person=True)
    assert _cli(tmp_path, "rank", q, "--library", "L", "--engine", "tracked", "--in-process") == 1
    assert engines and engines[-1].loaded is False and engines[-1].analyse_calls == 1


# --------------------------------------------------------------------------------------------
# review fixes: --json name, one read snapshot
# --------------------------------------------------------------------------------------------


def test_json_name_must_end_in_json_and_must_not_be_the_input(tmp_path, capsys, monkeypatch):
    _Counting.loads = 0
    monkeypatch.setitem(registry.ENGINE_FACTORIES, "counting", _Counting)
    _cli_library(tmp_path)
    q = make_fake_image(tmp_path / "q.png", 50)
    capsys.readouterr()
    db = tmp_path / "data" / "library.sqlite"
    before_db, before_q = db.read_bytes(), q.read_bytes()
    base = ["rank", q, "--library", "L", "--engine", "counting", "--in-process"]
    for bad in (db, tmp_path / "x.sqlite", tmp_path / "x.jpg", q, tmp_path / "x.json.txt"):
        assert _cli(tmp_path, *base, "--json", bad) == 2, bad
        assert ".json" in capsys.readouterr().err
    assert _Counting.loads == 0  # refused before the model was loaded
    assert db.read_bytes() == before_db and q.read_bytes() == before_q
    out = tmp_path / "UPPER.JSON"
    assert _cli(tmp_path, *base, "--json", out) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["library"] == "L"
    # the input image itself, even when it were named like a json file
    same = tmp_path / "same.json"
    same.write_bytes(q.read_bytes())
    assert _cli(tmp_path, "rank", same, "--library", "L", "--engine", "counting",
                "--in-process", "--json", same) == 2
    assert "input image itself" in capsys.readouterr().err


def test_rank_reads_one_snapshot_even_if_another_process_commits_midway(tmp_path, monkeypatch):
    from posematch.library import rank as rank_module

    data, folder = _yaw_library(tmp_path, yaws=(-60, 0, 60))
    q = _query(make_fake_image(tmp_path / "q.png", 10))
    plain = rank_library(data, "L", ENGINE_ID, True, q)
    assert plain.scored == 3
    victim = plain.ranked[0].path

    class Wrapped:
        """Proxies the read-only connection; right after the members query another, normal
        connection deletes the victim's people and analysis and commits."""

        def __init__(self, inner):
            self._inner = inner
            self.done = False

        def execute(self, sql, *args):
            cur = self._inner.execute(sql, *args)
            if not self.done and "SELECT DISTINCT f.id" in sql:
                self.done = True
                other = connect(data)
                try:
                    other.execute(
                        "DELETE FROM analyses WHERE file_id = (SELECT id FROM files WHERE path = ?)",
                        (victim,),
                    )
                finally:
                    other.close()
                assert self.done
            return cur

        def __getattr__(self, name):
            return getattr(self._inner, name)

    real = rank_module.connect_readonly
    monkeypatch.setattr(rank_module, "connect_readonly", lambda d: Wrapped(real(d)))
    snap = rank_library(data, "L", ENGINE_ID, True, q)
    assert [e.path for e in snap.ranked] == [e.path for e in plain.ranked]  # as before the commit
    monkeypatch.setattr(rank_module, "connect_readonly", real)
    after = rank_library(data, "L", ENGINE_ID, True, q)
    assert victim in [g.path for g in after.groups["not_analysed"]]  # the commit did happen


def test_rank_library_leaves_the_database_byte_identical(tmp_path):
    data, _ = _yaw_library(tmp_path, yaws=(-60, 0, 60))
    q = _query(make_fake_image(tmp_path / "q.png", 10))
    conn = sqlite3.connect(data / "library.sqlite")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    before = (data / "library.sqlite").read_bytes()
    rank_library(data, "L", ENGINE_ID, True, q)
    assert (data / "library.sqlite").read_bytes() == before


# --------------------------------------------------------------------------------------------
# The batch scorer: plain types, and a library with nothing to score
# --------------------------------------------------------------------------------------------


def test_every_ranked_field_is_a_plain_python_type(tmp_path):
    data, _ = _yaw_library(tmp_path)
    query = _query(make_fake_image(tmp_path / "q.png", 40, raised_arm=True))
    plain = (float, bool, int, str, type(None))  # exact types: np.float64 is a float subclass
    for mirror in (True, False):
        r = rank_library(data, "L", ENGINE_ID, True, query, allow_mirror=mirror)
        assert len(r.ranked) == 7
        for e in r.ranked:
            for name in (f.name for f in dataclasses.fields(e)):
                value = getattr(e, name)
                if name in ("box", "image_size"):  # tuples of plain numbers
                    assert type(value) is tuple
                    assert {type(v) for v in value} == {float if name == "box" else int}
                else:
                    assert type(value) in plain, (name, type(value))
            assert type(e.total) is float and type(e.pose) is float
            assert type(e.mirrored) is bool and type(e.facing_uncertain) is bool
            assert type(e.limbs_compared) is int and type(e.reference_yaw_deg) is float
        assert type(r.scoring_seconds) is float
        json.dumps(r.to_dict(), allow_nan=False)


def test_a_library_with_nothing_to_score_gives_an_empty_ranking(tmp_path):
    data, folder = tmp_path / "data", tmp_path / "refs"
    make_fake_image(folder / "none.png", 0, no_person=True)
    (folder / "bad.png").write_bytes(b"this is text, not a picture")
    make_fake_image(folder / "err.png", 0, size=(100, 150))
    add_sources(data, "L", [folder])
    index_library(data, "L", _Flaky(), "cpu")
    r = rank_library(data, "L", ENGINE_ID, True, _query(make_fake_image(tmp_path / "q.png", 0)))
    assert r.ranked == [] and r.scored == 0 and r.members == 3
    names = lambda g: [os.path.basename(e.path) for e in r.groups[g]]  # noqa: E731
    assert names("no_person") == ["none.png"]
    assert names("unreadable") == ["bad.png"]
    assert names("engine_error") == ["err.png"]
    assert names("not_enough_body") == [] and names("missing") == []
    d = r.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["ranked"] == [] and len(d["groups"]) == 6


# --------------------------------------------------------------------------------------------
# load_reference_set / rank_references: the same answer as rank_library, scored many times
# --------------------------------------------------------------------------------------------


def _every_group_library(tmp_path):
    """A library in which every group has at least one file, and another engine has numbers."""
    data, folder = tmp_path / "data", tmp_path / "refs"
    for i, y in enumerate((-60, 0, 60, 120)):
        make_fake_image(folder / f"ok{i}.png", y, raised_arm=(i % 2 == 0))
    make_fake_image(folder / "none.png", 0, no_person=True)
    (folder / "bad.png").write_bytes(b"this is text, not a picture")
    make_fake_image(folder / "err.png", 0, size=(100, 150))
    make_fake_image(folder / "thin.png", 0)
    make_fake_image(folder / "gone.png", 30)
    make_fake_image(folder / "changed.png", 45)
    add_sources(data, "L", [folder])
    index_library(data, "L", _Flaky(), "cpu")
    index_library(data, "L", _OtherEngine(), "cpu")
    conn = connect(data)
    try:
        row = conn.execute("SELECT id FROM files WHERE path LIKE '%thin.png'").fetchone()
        st = os.stat(folder / "thin.png")
        save_analysis(conn, row["id"], ENGINE_ID, True, size=st.st_size, mtime_ns=st.st_mtime_ns,
                      status="ok", error=None, width=96, height=144, analyse_s=0.0,
                      people=[_blank_person()])
    finally:
        conn.close()
    os.remove(folder / "gone.png")
    make_fake_image(folder / "changed.png", 45, size=(120, 160))
    os.utime(folder / "changed.png", ns=(1_000_000_000, 1_000_000_000))
    return data, folder


def _as_dict(result):
    d = result.to_dict()
    d.pop("scoring_seconds")
    return d


def test_rank_library_equals_rank_references_of_a_loaded_set(tmp_path):
    from posematch.library import load_reference_set, rank_references
    from posematch.library.rank import GROUP_ORDER

    data, _ = _every_group_library(tmp_path)
    query = _query(make_fake_image(tmp_path / "q.png", 25, raised_arm=True))
    for weights, mirror in ((ScoreWeights(), True), (ScoreWeights(0.4, 1.6, "average"), False)):
        direct = rank_library(data, "L", ENGINE_ID, True, query, weights=weights, allow_mirror=mirror)
        refset = load_reference_set(data, "L", ENGINE_ID, True)
        split = rank_references(refset, query, weights=weights, allow_mirror=mirror)
        assert _as_dict(direct) == _as_dict(split)
        assert [e.file_id for e in direct.ranked] == [e.file_id for e in split.ranked]
    assert all(direct.groups[g] for g in GROUP_ORDER), "every group should be populated"
    assert direct.other_engines == ["fake-other"] and direct.scored == 4 + 1
    assert direct.members == 10
    # file_id is the files row, and does not appear in the JSON output
    conn = connect(data)
    try:
        ids = {r["key"]: r["id"] for r in conn.execute("SELECT id, key FROM files")}
    finally:
        conn.close()
    assert all(e.file_id == ids[e.key] for e in direct.ranked)
    assert all("file_id" not in e for e in direct.to_dict()["ranked"])
    assert refset.scored == 5 and refset.members == 10 and not refset.groups["not_enough_body"]


def test_rank_references_twice_with_other_weights_leaves_the_set_unchanged(tmp_path):
    from posematch.library import load_reference_set, rank_references

    data, _ = _every_group_library(tmp_path)
    query = _query(make_fake_image(tmp_path / "q.png", -35))
    refset = load_reference_set(data, "L", ENGINE_ID, True)

    def snapshot():
        return (
            {g: [(e.path, e.key, e.error) for e in v] for g, v in refset.groups.items()},
            refset.ref_joints.tobytes(), refset.ref_conf.tobytes(), refset.rows,
            refset.other_engines, refset.members,
        )

    before = snapshot()
    w1, w2 = ScoreWeights(1.0, 0.0, "product"), ScoreWeights(0.2, 2.0, "average")
    a1 = rank_references(refset, query, weights=w1)
    a2 = rank_references(refset, query, weights=w2, allow_mirror=False)
    assert snapshot() == before
    assert not refset.ref_joints.flags.writeable and not refset.ref_conf.flags.writeable
    assert _as_dict(a1) == _as_dict(rank_library(data, "L", ENGINE_ID, True, query, weights=w1))
    assert _as_dict(a2) == _as_dict(
        rank_library(data, "L", ENGINE_ID, True, query, weights=w2, allow_mirror=False))
    assert [e.key for e in a1.ranked] != [e.key for e in a2.ranked] or any(
        x.total != y.total for x, y in zip(a1.ranked, a2.ranked))
    # the "not enough body" entry of one call is not left in the set for the next one
    assert [g.key for g in a1.groups["not_enough_body"]] == [g.key for g in a2.groups["not_enough_body"]]
    assert refset.groups["not_enough_body"] == []
    a3 = rank_references(refset, query, weights=w1)
    assert _as_dict(a3) == _as_dict(a1)


def test_a_set_loaded_in_one_thread_scores_in_another(tmp_path):
    import threading

    from posematch.library import load_reference_set, rank_references

    data, _ = _yaw_library(tmp_path)
    query = _query(make_fake_image(tmp_path / "q.png", 40))
    box: dict[str, object] = {}

    def load():
        box["set"] = load_reference_set(data, "L", ENGINE_ID, True)

    def score():
        try:
            box["results"] = [rank_references(box["set"], query) for _ in range(3)]
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    for target in (load, score):
        t = threading.Thread(target=target)
        t.start()
        t.join(60)
        assert not t.is_alive()
    assert "error" not in box
    want = _as_dict(rank_library(data, "L", ENGINE_ID, True, query))
    assert all(_as_dict(r) == want for r in box["results"])
