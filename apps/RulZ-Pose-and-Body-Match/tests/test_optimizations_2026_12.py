"""Optimization audit of 2026-12: the engine, the library and the scoring do no work twice and keep
nothing they no longer need. Every answer stays the same as before."""

from __future__ import annotations

import gc
import sqlite3
import time
import types
import weakref

import numpy as np
import pytest
from PIL import Image

from posematch.contract import ScoreWeights
from posematch.engine import rtmw3d
from posematch.engine.errors import EngineAnalyseError
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.imageio import load_image
from posematch.library import add_sources, index_library, list_libraries, load_reference_set, rank_references
from posematch.library import rank as rank_module
from posematch.library.index import IndexSummary, _plan
from posematch.library.rank import LastComparison
from posematch.library.scan import scan_library
from posematch.library.store import connect, get_library_id, library_members, person_from_row
from posematch.scoring import stack_people
from test_worker import image, make, rec, wait_for  # noqa: F401 - fixtures

ENGINE = "fake-v1"


def _library(tmp_path, n=6, name="L", folder="refs"):
    for i in range(n):
        make_fake_image(tmp_path / folder / f"r{i}.png", i * 25 - 60, second_person=bool(i % 2))
    data = tmp_path / "data"
    add_sources(data, name, [tmp_path / folder])
    index_library(data, name, FakeEngine())
    return data


# -- the worker ----------------------------------------------------------------------------------


def test_the_worker_frees_the_image_of_a_failed_analysis(make, image):  # noqa: F811
    worker = make("t-kept-images")
    for _ in range(4):
        with pytest.raises(EngineAnalyseError) as failed:
            worker.analyse_file(image)
        assert failed.value.message == "kept=0"


def test_the_idle_time_changes_while_the_worker_runs(make, image):  # noqa: F811
    worker = make("t-rec", idle_unload_s=600)
    worker.analyse_file(image)
    proc = worker._child.proc
    worker.set_idle_unload(300)
    assert worker.is_loaded and worker._child.proc is proc  # nothing restarted
    worker.set_idle_unload(0.2)
    wait_for(lambda: not worker.is_loaded, 15, "the idle unload")


def test_an_idle_time_can_be_switched_on_and_off(make, image):  # noqa: F811
    worker = make("t-rec")  # as the command line: no idle timer
    worker.analyse_file(image)
    worker.set_idle_unload(0.2)
    wait_for(lambda: not worker.is_loaded, 15, "the idle unload")
    worker.set_idle_unload(None)
    worker.analyse_file(image)
    time.sleep(1.5)
    assert worker.is_loaded


# -- reading images ------------------------------------------------------------------------------


def test_an_rgb_image_is_not_converted_again(tmp_path, monkeypatch):
    path = tmp_path / "a.png"
    pixels = np.random.default_rng(1).integers(0, 255, (20, 30, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    monkeypatch.setattr(Image.Image, "convert", lambda *a, **k: pytest.fail("a needless full copy"))
    assert np.array_equal(load_image(path), pixels)


def _detector_input(monkeypatch, img, preprocess):
    engine = rtmw3d.Rtmw3dEngine()
    given = []

    def inference(padded):
        given.append(padded)
        return np.zeros((1, 0, 5), np.float32), np.zeros((1, 0), np.int64)

    monkeypatch.setattr(
        engine, "_det", types.SimpleNamespace(preprocess=preprocess, inference=inference), raising=False)
    assert engine._detect(img) == []
    return given[0]


def test_the_detector_gets_bgr_without_a_full_size_copy(monkeypatch):
    img = np.random.default_rng(2).integers(0, 255, (120, 80, 3), dtype=np.uint8)
    seen = []

    def preprocess(image):
        seen.append(image)
        return image[::2, ::2], 0.5

    got = _detector_input(monkeypatch, img, preprocess)
    assert np.shares_memory(seen[0], img)
    assert np.array_equal(got, img[::2, ::2, ::-1]) and got.flags.c_contiguous


@pytest.mark.parametrize("size", [(2000, 1500), (640, 640), (90, 1700), (300, 200)])
def test_the_detector_input_is_what_rtmlib_makes_of_a_bgr_image(monkeypatch, size):
    yolox = pytest.importorskip("rtmlib.tools.object_detection.yolox")
    det = types.SimpleNamespace(model_input_size=(640, 640))
    img = np.random.default_rng(3).integers(0, 255, (*size, 3), dtype=np.uint8)

    def preprocess(image):
        return yolox.YOLOX.preprocess(det, image)

    before, _ratio = preprocess(np.ascontiguousarray(img[:, :, ::-1]))
    assert np.array_equal(_detector_input(monkeypatch, img, preprocess), before)


# -- the library ---------------------------------------------------------------------------------


def test_a_scan_that_finds_nothing_new_writes_nothing(tmp_path):
    data = _library(tmp_path)
    conn = connect(data)
    try:
        lid = get_library_id(conn, "L")
        before = conn.total_changes
        result = scan_library(conn, lid)
        assert conn.total_changes == before
        assert result.fresh_file_ids == {m["id"] for m in library_members(conn, lid)}
        # one file changed, one gone, one new: only those rows
        make_fake_image(tmp_path / "refs" / "r0.png", 170)
        (tmp_path / "refs" / "r1.png").unlink()
        make_fake_image(tmp_path / "refs" / "new.png", 5)
        before = conn.total_changes
        scan_library(conn, lid)
        assert conn.total_changes - before == 4  # r0 updated, r1 left, new.png added and joined
        names = [m["path"].replace("\\", "/").rsplit("/", 1)[1] for m in library_members(conn, lid)]
        assert names == ["new.png", "r0.png", "r2.png", "r3.png", "r4.png", "r5.png"]
        # a row that says something else than the disk is put right
        conn.execute("UPDATE files SET path = 'x', size = 1, mtime_ns = NULL")
        scan_library(conn, lid)
        assert all(m["path"] != "x" and m["size"] > 1 and m["mtime_ns"] for m in library_members(conn, lid))
    finally:
        conn.close()


def test_the_member_count_is_the_number_of_different_files(tmp_path):
    data = _library(tmp_path)
    add_sources(data, "L", [tmp_path / "refs" / "r0.png"])  # a second source with a file of the first
    index_library(data, "L", FakeEngine())
    add_sources(data, "Empty", [tmp_path / "refs"])
    assert {i.name: i.members for i in list_libraries(data)} == {"L": 6, "Empty": 0}


def test_the_plan_reads_only_the_librarys_own_analyses(tmp_path):
    data = _library(tmp_path)
    _library(tmp_path, 2, "Small", "small")
    conn = connect(data)
    read = []

    def row(cursor, values):
        r = sqlite3.Row(cursor, values)
        if "status" in r.keys():
            read.append(r)
        return r

    try:
        lid = get_library_id(conn, "Small")
        scan = scan_library(conn, lid)
        conn.row_factory = row
        summary = IndexSummary()
        assert _plan(conn, lid, ENGINE, scan, summary) == []
        assert (summary.members, summary.already_valid, len(read)) == (2, 2, 2)
    finally:
        conn.close()


def test_the_reference_arrays_are_those_of_the_saved_people(tmp_path):
    data = _library(tmp_path)
    refset = load_reference_set(data, "L", ENGINE, True)
    conn = connect(data)
    try:
        people = [
            person_from_row(conn.execute(
                "SELECT * FROM people WHERE file_id = ? AND engine_id = ? AND idx = ?",
                (r.file_id, ENGINE, r.person),
            ).fetchone()) for r in refset.rows
        ]
    finally:
        conn.close()
    assert [r.person for r in refset.rows] == [0] * 6 + [1] * 3  # the main people first
    assert len(people) == 9
    for got, wanted in zip((refset.ref_joints, refset.ref_conf), stack_people(people)):
        assert got.dtype == wanted.dtype and got.shape == wanted.shape and got.tobytes() == wanted.tobytes()


@pytest.mark.parametrize("column", ["joints3d", "conf"])
def test_damaged_saved_people_are_an_error_also_when_the_lengths_add_up(tmp_path, column):
    data = _library(tmp_path, 4)
    conn = connect(data)
    try:
        ids = [r[0] for r in conn.execute("SELECT file_id FROM people WHERE idx = 0 ORDER BY file_id")]
        conn.execute(f"UPDATE people SET {column} = substr({column}, 5) WHERE idx = 0 AND file_id = ?", ids[:1])
        conn.execute(
            f"UPDATE people SET {column} = CAST({column} || x'00000000' AS BLOB) WHERE idx = 0 AND file_id = ?",
            ids[1:2])
        sizes = [r[0] for r in conn.execute(f"SELECT length({column}) FROM people WHERE idx = 0 ORDER BY file_id")]
        assert sizes[0] < sizes[2] < sizes[1] and sum(sizes) == 4 * sizes[2]
    finally:
        conn.close()
    with pytest.raises(ValueError, match="damaged"):
        load_reference_set(data, "L", ENGINE, True)


# -- scoring again with other weights ------------------------------------------------------------


def _query(tmp_path, yaw=30, **kw):
    return FakeEngineOutput(tmp_path / f"q{yaw}.png", yaw, **kw).person


class FakeEngineOutput:
    def __init__(self, path, yaw, **kw):
        engine = FakeEngine()
        engine.load("cpu")
        self.person = engine.analyse(load_image(make_fake_image(path, yaw, **kw)))[0]


def _dict(result):
    d = result.to_dict()
    d.pop("scoring_seconds")
    return d


def test_other_weights_reuse_the_comparison_and_give_the_same_ranking(tmp_path, monkeypatch):
    data = _library(tmp_path)
    refset = load_reference_set(data, "L", ENGINE, True)
    query, other = _query(tmp_path, 30, raised_arm=True), _query(tmp_path, -80)
    calls = []
    real = rank_module.compare_batch
    monkeypatch.setattr(rank_module, "compare_batch", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    last = LastComparison()
    weights = [ScoreWeights(p, f, c) for p, f in ((0.5, 0.5), (1.0, 0.0), (0.0, 1.0), (0.2, 1.7))
               for c in ("average", "product")]
    for i, (q, mirror) in enumerate(((query, True), (query, False), (other, False), (query, True)), start=1):
        for w in weights:
            got = _dict(rank_references(refset, q, weights=w, allow_mirror=mirror, last=last))
            count = len(calls)
            assert count == i  # once per query and mirror setting, not once per weight
            assert got == _dict(rank_references(refset, q, weights=w, allow_mirror=mirror))
            del calls[count:]
    again = load_reference_set(data, "L", ENGINE, True)  # another set: compared anew
    rank_references(again, query, last=last)
    assert len(calls) == 5
    with pytest.raises(ValueError):
        rank_references(refset, query, weights=ScoreWeights(-1.0, 1.0), last=last)


def test_the_last_comparison_goes_with_its_set(tmp_path):
    data = _library(tmp_path, 3)
    refset = load_reference_set(data, "L", ENGINE, True)
    last = LastComparison()
    query = _query(tmp_path)
    rank_references(refset, query, last=last)
    compared = weakref.ref(last._last[3])
    gone = weakref.ref(refset)
    del refset
    gc.collect()
    assert gone() is None and compared() is None and last._last is None


def test_an_empty_library_can_be_ranked_again_and_again(tmp_path):
    make_fake_image(tmp_path / "refs" / "nobody.png", 0, no_person=True)
    add_sources(tmp_path / "data", "L", [tmp_path / "refs"])
    index_library(tmp_path / "data", "L", FakeEngine())
    refset = load_reference_set(tmp_path / "data", "L", ENGINE, True)
    assert refset.ref_joints.shape == (0, 17, 3) and refset.ref_conf.shape == (0, 17)
    last, query = LastComparison(), _query(tmp_path)
    for w in (ScoreWeights(), ScoreWeights(1.0, 0.2)):
        result = rank_references(refset, query, weights=w, last=last)
        assert result.ranked == [] and len(result.groups["no_person"]) == 1
