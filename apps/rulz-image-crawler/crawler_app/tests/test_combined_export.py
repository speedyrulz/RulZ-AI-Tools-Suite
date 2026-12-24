"""1.20.0 feature 3: one training dataset from several searches. Each picture is in it once (the largest copy), the
searches' folders stay byte for byte, and dataset-sources.json says where each picture came from. A fake model, runs
written by hand."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from image_detection import ModelServerDown
from PIL import Image
from review_support import RED, png, tree_bytes, wait_until
from test_dataset_export import ExportFake, client
from test_library import old_run, sha
from test_multi_tags import _v1_run
from test_neardup import encode, photo

import crawler_app.dataset_export as de
from crawler_app import library
from crawler_app.library import Picture, group_copies, removed_elsewhere
from crawler_app.neardup import Fingerprint, fingerprint
from crawler_app.storage import RunStorage

BIG = encode(photo(1), quality=95)  # 1200x900
SMALL = encode(photo(1).resize((600, 450)), quality=70)  # the same picture, resized and re-compressed
TWO, THREE, FOUR = (encode(photo(n, (400, 300))) for n in (2, 3, 4))
FLAT = png(RED)  # has no usable fingerprint


# ---- helpers ---------------------------------------------------------------------------------------------


def search(tmp_path: Path, name: str, pictures: dict[str, bytes], removed=(), dhash=True, **extra) -> Path:
    folder = old_run(tmp_path, name, pictures, dhash=dhash, **extra)
    if removed:
        (folder / "removed.json").write_text(
            json.dumps({"version": 1, "removed": {f: {"at": "2026-12-24T10:00:00"} for f in removed}}), encoding="utf-8")
    return folder


def start(c, runs, target, **body):
    return c.post("/api/export-datasets", json={"runs": list(runs), "target": str(target), **body})


def estimate(c, runs, **body) -> dict:
    r = c.post("/api/export-datasets/estimate", json={"runs": list(runs), **body})
    assert r.status_code == 200, r.text
    return r.json()


def finish(c, export_id, timeout=30.0) -> dict:
    def ended():
        job = c.get(f"/api/export/{export_id}").json()
        return job if job["status"] not in ("preparing", "running") else None

    return wait_until(ended, timeout, "the end of the export")


def export(c, runs, target, **body) -> dict:
    r = start(c, runs, target, **body)
    assert r.status_code == 200, r.text
    return finish(c, r.json()["id"])


def pictures_in(target: Path) -> dict[str, bytes]:
    """The pictures of a dataset, each of which must have its caption."""
    out = {p.name: p.read_bytes() for p in target.iterdir() if p.suffix not in (".txt", ".json")}
    assert {Path(n).stem for n in out} == {p.stem for p in target.glob("*.txt")}
    return out


def record(target: Path) -> dict:
    return json.loads((target / de.RECORD_FILE).read_text(encoding="utf-8"))


def slow_prints(monkeypatch) -> SimpleNamespace:
    """Holds every fingerprint being made until `go` is set."""
    held = SimpleNamespace(go=threading.Event(), started=threading.Event())

    async def make_print(data, gate, make=fingerprint):
        held.started.set()
        while not held.go.is_set():
            await asyncio.sleep(0.01)
        return make(data)

    monkeypatch.setattr(de, "make_print", make_print)
    return held


# ---- which pictures are the same -------------------------------------------------------------------------


def _p(run, file, content, area=None, bits=0x0F0F0F0F0F0F0F0F) -> Picture:
    return Picture(run, file, content, None if area is None else Fingerprint(bits, 4 * area, 3 * area))


def test_the_largest_copy_is_kept_whatever_the_order_and_the_first_of_equal_ones():
    small, big, middle = _p("a", "s", "1", 10), _p("b", "b", "2", 30), _p("c", "m", "3", 20)
    other = _p("a", "o", "4", 5, 0x00FF00FF00FF00FF)
    assert group_copies([small, other, big, middle]) == {1: [], 2: [0, 3]}
    assert group_copies([big, middle, small, other]) == {0: [1, 2], 3: []}
    assert group_copies([_p("a", "x", "1", 10), _p("b", "y", "2", 10)]) == {0: [1]}
    # without a fingerprint only the very same content is a copy; no content known either: never one
    assert group_copies([_p("a", "x", "1"), _p("b", "y", "1"), _p("b", "z", "2")]) == {0: [1], 2: []}
    assert group_copies([_p("a", "x", ""), _p("b", "y", "")]) == {0: [], 1: []}
    assert group_copies([]) == {}


def test_a_removed_picture_counts_only_when_another_search_keeps_it():
    kept = [_p("a", "big", "1", 30), _p("b", "small", "2", 10), _p("c", "flat", "3")]
    groups = group_copies(kept)
    assert groups == {0: [1], 2: []}
    assert removed_elsewhere(kept, groups, [_p("d", "x", "9", 20)]) == {0}  # a copy by its look
    assert removed_elsewhere(kept, groups, [_p("d", "x", "3")]) == {2}  # by its content
    assert removed_elsewhere(kept, groups, [_p("d", "x", "", 20, 0x00FF00FF00FF00FF), _p("d", "y", "")]) == set()
    # search a itself keeps a larger copy of what was removed from it: only a repeat was taken out there
    assert removed_elsewhere(kept, groups, [_p("a", "x", "2", 10)]) == set()


# ---- a whole export --------------------------------------------------------------------------------------


@pytest.mark.parametrize("order", [("one", "two"), ("two", "one")])
@pytest.mark.parametrize("dhash", [True, False], ids=["fingerprints", "older searches"])
def test_repeats_appear_once_the_largest_and_the_searches_stay_as_they_are(tmp_path, order, dhash):
    search(tmp_path, "one", {"a.jpg": SMALL, "same.jpg": TWO, "flat.png": FLAT}, dhash=dhash)
    search(tmp_path, "two", {"b.jpg": BIG, "copy.jpg": TWO, "own.jpg": THREE, "red.png": FLAT}, dhash=dhash)
    before = tree_bytes(tmp_path / "out")
    svc = ExportFake()
    with client(tmp_path, svc) as c:
        guess = estimate(c, order)
        r = start(c, order, tmp_path / "set", trigger="ohwx")
        first = r.json()
        assert r.status_code == 200 and (first["status"], first["run"], first["runs"]) == ("preparing", "", list(order))
        job = finish(c, first["id"])
        after = estimate(c, order)
    assert job["status"] == "done", job
    assert (job["total"], job["done"], job["written"], job["duplicates"], job["left_out"]) == (4, 4, 4, 3, 3)
    assert job["message"].endswith("0 failed. 3 repeats left out.")
    assert sorted(pictures_in(tmp_path / "set").values()) == sorted([BIG, TWO, THREE, FLAT])
    assert (tmp_path / "set" / "b.txt").read_text(encoding="utf-8") == "ohwx, A caption of b."
    assert not (tmp_path / "set" / de.RECORD_FILE).exists()  # only when asked for
    assert tree_bytes(tmp_path / "out") == before
    exact = {"total": 4, "duplicates": 3, "removed_elsewhere": 0, "estimate_s": de.estimate_seconds(4, False)}
    unknown = 1 if dhash else 5  # contents; no search stores that the flat one has no usable fingerprint
    assert guess == (exact if dhash else {**exact, "total": 5, "duplicates": 2,
                                          "estimate_s": de.estimate_seconds(5, False)}) | {"unchecked": unknown}
    assert after == exact | {"unchecked": 0}  # what the export worked out is known from now on
    assert (job["prepared"], job["to_prepare"]) == (unknown, unknown)
    assert job["estimate_s"] == exact["estimate_s"]


def test_names_of_different_searches_never_clash(tmp_path):
    search(tmp_path, "one", {"a.jpg": TWO, "b.jpg": BIG})
    search(tmp_path, "two", {"a.jpg": THREE, "A.png": encode(photo(5), "PNG"), "a_2.jpg": FOUR})
    with client(tmp_path, ExportFake()) as c:
        job = export(c, ["one", "two"], tmp_path / "set", record_sources=True)
    got = pictures_in(tmp_path / "set")
    assert job["written"] == 5 and len({Path(n).stem.lower() for n in got}) == 5
    by_file = {p["file"]: (p["search"], p["source_file"]) for p in record(tmp_path / "set")["pictures"]}
    for name, data in got.items():  # each name in the record is that very picture
        run, file = by_file[name]
        assert (tmp_path / "out" / run / file).read_bytes() == data


def test_searches_of_every_age_and_kind_go_together(tmp_path):
    folder, _ = _v1_run(tmp_path / "out")
    both = {i: {"match": True, "confidence": 0.9, "evidence": "", "passed": True} for i in ("red_shape", "blue_shape")}
    one = {**both, "blue_shape": {"match": False, "confidence": 0.9, "evidence": "", "passed": False}}
    several = search(tmp_path, "several", {"big.jpg": BIG, "hid.jpg": SMALL, "x.jpg": THREE}, big={"tags": both},
                     hid={"tags": both, "replaced_by": "big.jpg"}, x={"tags": one, "confidence": 0.1})
    doc = json.loads((several / "matches.json").read_text(encoding="utf-8"))
    doc.update(format=2, mode="any", tags=[
        {"id": i, "rubric": "r", "threshold": 0.7, "prompt": f"the {i}"} for i in ("red_shape", "blue_shape")])
    (several / "matches.json").write_text(json.dumps(doc), encoding="utf-8")
    with client(tmp_path, ExportFake()) as c:
        job = export(c, [folder.name, "several"], tmp_path / "set", record_sources=True)
    assert job["status"] == "done"
    rec = record(tmp_path / "set")
    assert [s["folder"] for s in rec["searches"]] == [folder.name, "several"]
    assert rec["searches"][1]["descriptions"] == [{"id": "red_shape", "prompt": "the red_shape"},
                                                  {"id": "blue_shape", "prompt": "the blue_shape"}]
    ours = {p["source_file"]: p for p in rec["pictures"] if p["search"] == "several"}
    assert set(ours) == {"big.jpg", "x.jpg"}  # the hidden copy is no part of it, a low confidence is
    assert ours["big.jpg"]["descriptions"] == ["red_shape", "blue_shape"] and ours["x.jpg"]["descriptions"] == ["red_shape"]
    kept = {i.file for i in de.select_items(RunStorage.load(folder), 0.0, None)}
    assert {p["source_file"] for p in rec["pictures"] + rec["left_out"] if p["search"] == folder.name} == kept


def test_there_is_no_confidence_to_choose(tmp_path):
    assert "min_confidence" not in de.CombinedStartIn.model_fields
    assert "min_confidence" not in de.CombinedEstimateIn.model_fields


# ---- removed pictures ------------------------------------------------------------------------------------


@pytest.mark.parametrize("dhash", [True, False], ids=["fingerprints", "older searches"])
def test_removed_pictures_stay_out_and_one_kept_elsewhere_is_counted_or_left_out(tmp_path, dhash):
    # taken out of "one": a picture "two" has larger, one it has the same, and one nobody else has
    search(tmp_path, "one", {"a.jpg": SMALL, "same.png": FLAT, "gone.jpg": TWO, "keep.jpg": THREE},
           removed=["a.jpg", "same.png", "gone.jpg"], dhash=dhash)
    search(tmp_path, "two", {"b.jpg": BIG, "flat.png": FLAT, "copy.jpg": THREE}, dhash=dhash)
    before = tree_bytes(tmp_path / "out")
    with client(tmp_path, ExportFake()) as c:
        kept = export(c, ["one", "two"], tmp_path / "kept")
        out = export(c, ["one", "two"], tmp_path / "out of it", leave_out_removed=True, record_sources=True)
        assert estimate(c, ["one", "two"]) == {
            "total": 3, "duplicates": 1, "removed_elsewhere": 2, "unchecked": 0, "estimate_s": 9}
        assert estimate(c, ["one", "two"], leave_out_removed=True, crop_square=True) == {
            "total": 1, "duplicates": 1, "removed_elsewhere": 2, "unchecked": 0, "estimate_s": 4}
    assert sorted(pictures_in(tmp_path / "kept").values()) == sorted([BIG, FLAT, THREE])  # TWO is nowhere
    assert (kept["removed_elsewhere"], kept["leave_out_removed"], kept["left_out"]) == (2, False, 1)
    assert "2 pictures you removed from one of these searches are still kept in another." in kept["message"]
    assert list(pictures_in(tmp_path / "out of it").values()) == [THREE]
    assert (out["removed_elsewhere"], out["leave_out_removed"], out["left_out"]) == (2, True, 3)
    assert "2 pictures you removed from one of these searches were left out." in out["message"]
    assert [(x["search"], x["source_file"], x["reason"]) for x in record(tmp_path / "out of it")["left_out"]] == [
        ("two", "copy.jpg", "duplicate"), ("two", "b.jpg", "removed"), ("two", "flat.png", "removed")]
    assert tree_bytes(tmp_path / "out") == before


def test_a_smaller_copy_hidden_behind_a_removed_picture_counts_as_removed_with_it(tmp_path):
    search(tmp_path, "one", {"large.jpg": BIG, "hid.png": FLAT, "x.jpg": THREE}, removed=["large.jpg"],
           hid={"replaced_by": "large.jpg"})
    search(tmp_path, "two", {"flat.png": FLAT, "y.jpg": FOUR})
    with client(tmp_path, ExportFake()) as c:
        assert estimate(c, ["one", "two"], leave_out_removed=True)["removed_elsewhere"] == 1
        export(c, ["one", "two"], tmp_path / "set", leave_out_removed=True)
    assert sorted(pictures_in(tmp_path / "set").values()) == sorted([THREE, FOUR])


def test_nothing_left_after_leaving_out_makes_no_folder(tmp_path):
    search(tmp_path, "one", {"a.jpg": TWO}, removed=["a.jpg"])
    search(tmp_path, "two", {"b.jpg": TWO})
    with client(tmp_path, ExportFake()) as c:
        job = export(c, ["one", "two"], tmp_path / "set", leave_out_removed=True, record_sources=True)
        assert job["status"] == "failed" and "nothing to export" in job["message"]
        assert (job["total"], job["written"], job["left_out"]) == (0, 0, 1)
        # and with nothing kept anywhere it does not even start
        (tmp_path / "out" / "two" / "removed.json").write_text('{"version": 1, "removed": {"b.jpg": {}}}')
        assert start(c, ["one", "two"], tmp_path / "set").status_code == 422
        assert estimate(c, ["one", "two"])["total"] == 0
    assert not (tmp_path / "set").exists()


@pytest.mark.parametrize("raw", ['{"version": 1, "removed"', '{"version": 2, "removed": {}}'], ids=["damaged", "newer"])
def test_a_list_of_removed_pictures_that_cannot_be_used_refuses_the_export(tmp_path, raw):
    search(tmp_path, "one", {"a.jpg": TWO})
    folder = search(tmp_path, "two", {"b.jpg": THREE})
    (folder / "removed.json").write_text(raw, encoding="utf-8")
    before = tree_bytes(tmp_path)
    with client(tmp_path, ExportFake()) as c:
        problem = c.get("/api/history/two").json()["removed_problem"]
        for r in (start(c, ["one", "two"], tmp_path / "set"),
                  c.post("/api/export-datasets/estimate", json={"runs": ["one", "two"]})):
            assert (r.status_code, r.json()["detail"]) == (409, f"two: {problem}")
        assert c.get("/api/export-running").json() == {"export": None}
    assert tree_bytes(tmp_path) == before and not (tmp_path / "set").exists()


# ---- refusals --------------------------------------------------------------------------------------------


def test_which_searches_are_refused(tmp_path):
    search(tmp_path, "one", {"a.jpg": TWO})
    search(tmp_path, "two", {"b.jpg": THREE})
    broken = tmp_path / "out" / "broken"
    broken.mkdir()
    (broken / "matches.json").write_text("{", encoding="utf-8")
    (tmp_path / "out" / "empty").mkdir()
    cases = [([], 422), (["one"], 422), (["one", "one"], 422), (["one", "nope"], 404), (["one", "empty"], 404),
             (["one", "../one"], 404), (["one", ".."], 404), (["one", "C:\\two"], 404), (["one", "\ud83d"], 404),
             (["one", "x" * 5000], 404), (["one", "broken"], 500), (["one"] * 201, 422), ([1, 2], 422), ("one", 422)]
    with client(tmp_path, ExportFake()) as c:
        for runs, status in cases:
            for path, more in (("", {"target": str(tmp_path / "set")}), ("/estimate", {})):
                r = c.post(f"/api/export-datasets{path}", content=json.dumps({"runs": runs, **more}),
                           headers={"content-type": "application/json"})  # (httpx cannot send half an emoji itself)
                assert r.status_code == status, (runs, path, r.text)
        assert start(c, ["one", "nope"], tmp_path / "set").json()["detail"].startswith("nope: ")
        assert start(c, ["one", "one"], tmp_path / "set").json()["detail"] == "Pick at least two different searches."
        for bad in ({"leave_out_removed": "yes"}, {"record_sources": 1}, {"min_side": -1}, {"resize_long_edge": 3}):
            assert start(c, ["one", "two"], tmp_path / "set", **bad).status_code == 422, bad
    assert not (tmp_path / "set").exists()


def test_one_search_under_two_names_is_one(tmp_path, monkeypatch):
    search(tmp_path, "one", {"a.jpg": TWO})
    search(tmp_path, "two", {"b.jpg": THREE})
    out = tmp_path / "out"
    try:  # on Windows "ONE" is the folder one; a link gives a second name to it anywhere
        if not (out / "ONE").exists():
            (out / "ONE").symlink_to(out / "one", target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks here")
    assert [st.folder.name for st in de.load_runs(out, ["ONE", "two", "one"], [])] == ["one", "two"]
    with client(tmp_path, ExportFake()) as c:
        assert start(c, ["one", "ONE"], tmp_path / "set").status_code == 422
        job = export(c, ["one", "ONE", "two"], tmp_path / "set")
        assert job["runs"] == ["one", "two"] and (job["written"], job["duplicates"]) == (2, 0)
    # and by the path's letters alone, as Windows compares them
    monkeypatch.setattr(os.path, "normcase", lambda p: os.fspath(p).lower())
    assert de._folder_key(out / "Two") == de._folder_key(out / "tWO")


def test_a_search_that_is_still_going_is_refused(tmp_path):
    search(tmp_path, "one", {"a.jpg": TWO})
    two = search(tmp_path, "two", {"b.jpg": THREE})
    run = SimpleNamespace(id="r1", storage=SimpleNamespace(folder=two), finished=False)
    with client(tmp_path, ExportFake()) as c:
        c.app.state.manager.runs["r1"] = run
        try:
            for r in (start(c, ["one", "two"], tmp_path / "set"),
                      c.post("/api/export-datasets/estimate", json={"runs": ["one", "two"]})):
                assert r.status_code == 409 and r.json()["detail"].startswith("two is still running")
            run.finished = True
            assert export(c, ["one", "two"], tmp_path / "set")["status"] == "done"
        finally:
            del c.app.state.manager.runs["r1"]


def test_only_this_pc_and_this_page_may_start_one(tmp_path):
    search(tmp_path, "one", {"a.jpg": TWO})
    search(tmp_path, "two", {"b.jpg": THREE})
    body = {"runs": ["one", "two"], "target": str(tmp_path / "set")}
    with client(tmp_path, ExportFake(), host="203.0.113.5") as c:
        assert start(c, ["one", "two"], tmp_path / "set").status_code == 403
    with client(tmp_path, ExportFake()) as c:
        for headers in ({"x-forwarded-for": "1.2.3.4"}, {"origin": "http://evil.example"}, {"host": "evil.example"}):
            assert c.post("/api/export-datasets", json=body, headers=headers).status_code == 403, headers
        for headers in ({"origin": "http://evil.example"}, {"host": "evil.example"}):
            r = c.post("/api/export-datasets/estimate", json={"runs": ["one", "two"]}, headers=headers)
            assert r.status_code == 403, headers
    assert not (tmp_path / "set").exists()


def test_which_target_folders_are_refused(tmp_path):
    search(tmp_path, "one", {"a.jpg": TWO})
    search(tmp_path, "two", {"b.jpg": THREE})
    full = tmp_path / "full"
    full.mkdir()
    (full / "mine.txt").write_text("mine")
    with client(tmp_path, ExportFake()) as c:
        r = start(c, ["one", "two"], full)
        assert (r.status_code, r.json()["detail"]) == (409, "Pick an empty folder.")
        for bad in (tmp_path / "out" / "one", tmp_path / "out" / "new", tmp_path / "no" / "parent", "relative", ""):
            assert start(c, ["one", "two"], bad).status_code == 422, bad
        assert c.get("/api/export-running").json() == {"export": None}
    assert [p.name for p in full.iterdir()] == ["mine.txt"] and not (tmp_path / "out" / "new").exists()


# ---- preparing -------------------------------------------------------------------------------------------


def test_while_preparing_nothing_is_made_a_second_export_waits_and_cancel_leaves_no_trace(tmp_path, monkeypatch):
    search(tmp_path, "one", {"a.jpg": SMALL}, dhash=False)
    search(tmp_path, "two", {"b.jpg": BIG}, dhash=False)
    before = tree_bytes(tmp_path / "out")
    held = slow_prints(monkeypatch)
    svc = ExportFake()
    with client(tmp_path, svc) as c:
        r = start(c, ["one", "two"], tmp_path / "set", record_sources=True)  # answers though nothing can be decoded yet
        job = r.json()
        assert r.status_code == 200 and job["status"] == "preparing"
        assert held.started.wait(10)
        job = c.get(f"/api/export/{job['id']}").json()
        assert (job["status"], job["total"], job["prepared"], job["to_prepare"]) == ("preparing", 0, 0, 2)
        assert job["message"] == "Looking for repeats: 0 of 2 older pictures"
        assert c.get("/api/export-running").json()["export"]["id"] == job["id"]
        assert start(c, ["one", "two"], tmp_path / "other").status_code == 409
        assert c.post("/api/history/one/export-dataset", json={"target": str(tmp_path / "other")}).status_code == 409
        assert not (tmp_path / "set").exists() and svc.started == 0
        cancelling = c.post(f"/api/export/{job['id']}/cancel").json()
        assert cancelling["status"] == "preparing" and cancelling["message"].startswith("Cancelling")
        held.go.set()
        job = finish(c, job["id"])
        assert (job["status"], job["message"]) == ("cancelled", "Cancelled. Nothing was written.")
        assert (job["total"], job["written"], svc.started) == (0, 0, 0)
        assert not (tmp_path / "set").exists() and not (tmp_path / "other").exists()
        assert export(c, ["one", "two"], tmp_path / "set")["written"] == 1  # and the next one may start
    assert tree_bytes(tmp_path / "out") == before


def test_a_target_filled_while_preparing_is_left_alone(tmp_path, monkeypatch):
    search(tmp_path, "one", {"a.jpg": SMALL}, dhash=False)
    search(tmp_path, "two", {"b.jpg": THREE}, dhash=False)
    held = slow_prints(monkeypatch)
    with client(tmp_path, ExportFake()) as c:
        job = start(c, ["one", "two"], tmp_path / "set", record_sources=True).json()
        assert held.started.wait(10)
        (tmp_path / "set").mkdir()
        (tmp_path / "set" / "mine.txt").write_text("mine")
        held.go.set()
        job = finish(c, job["id"])
    assert (job["status"], job["message"]) == ("failed", "Pick an empty folder. Nothing was written.")
    assert [p.name for p in (tmp_path / "set").iterdir()] == ["mine.txt"]


def test_the_app_stopping_while_preparing_makes_no_folder(tmp_path, monkeypatch):
    search(tmp_path, "one", {"a.jpg": SMALL}, dhash=False)
    search(tmp_path, "two", {"b.jpg": THREE}, dhash=False)
    held = slow_prints(monkeypatch)
    with client(tmp_path, ExportFake()) as c:
        start(c, ["one", "two"], tmp_path / "set", record_sources=True)
        assert held.started.wait(10)
    assert not (tmp_path / "set").exists()


def test_fingerprints_that_cannot_be_kept_are_said_and_stop_nothing(tmp_path, monkeypatch):
    search(tmp_path, "one", {"a.jpg": SMALL}, dhash=False)
    search(tmp_path, "two", {"b.jpg": BIG}, dhash=False)
    monkeypatch.setattr(library, "keep_prints", lambda path, made: "fingerprints.json could not be written: disk full")
    with client(tmp_path, ExportFake()) as c:
        job = export(c, ["one", "two"], tmp_path / "set")
    assert (job["status"], job["written"], job["duplicates"]) == ("done", 1, 1)
    assert "the next export does it again: fingerprints.json could not be written: disk full." in job["message"]


# ---- the record ------------------------------------------------------------------------------------------


def test_the_record_says_where_every_picture_came_from_and_why_others_are_not_there(tmp_path):
    search(tmp_path, "one", {"small.jpg": SMALL, "tiny.png": png(RED, (40, 30)), "no.jpg": TWO, "bad.jpg": b"junk"})
    search(tmp_path, "two", {"big.jpg": BIG, "no again.jpg": TWO})
    svc = ExportFake()
    svc.captions = {"no": ""}  # the model says nothing about it
    with client(tmp_path, svc) as c:
        job = export(c, ["one", "two"], tmp_path / "set", record_sources=True, min_side=100)
        left = c.get(f"/api/export/{job['id']}/left-out").json()
        assert c.get(left["pictures"][0]["link"]).status_code == 200
        again = c.get(next(x["link"] for x in left["pictures"] if x["source_file"] == "no again.jpg"))
        assert c.get("/api/export/nope/left-out").status_code == 404
    assert again.content == TWO
    assert job["status"] == "done" and job["skipped"] == {"small": 1, "refused": 1, "failed": 1}
    rec = record(tmp_path / "set")
    time.strptime(rec.pop("created"), "%Y-%m-%dT%H:%M:%S")
    info = {"start_url": "http://x/", "started": "2026-11-01T10:00:00", "descriptions": [{"id": "red_shape", "prompt": ""}]}
    assert rec == {
        "version": 1, "status": "done", "duplicates_left_out": 2,
        "searches": [{"folder": "one", **info}, {"folder": "two", **info}],
        "pictures": [{
            "file": "big.jpg", "caption_file": "big.txt", "search": "two", "source_file": "big.jpg",
            "url": "http://x/big.jpg", "page": "http://x/", "sha256": sha(BIG), "confidence": 0.9, "width": 10,
            "height": 10, "descriptions": ["red_shape"]}],
        "left_out": [
            {"search": "one", "source_file": "tiny.png", "reason": "small", "kept_as": None},
            {"search": "one", "source_file": "no.jpg", "reason": "refused", "kept_as": None},
            {"search": "one", "source_file": "bad.jpg", "reason": "failed", "kept_as": None},
            {"search": "two", "source_file": "no again.jpg", "reason": "duplicate",
             "kept_as": {"search": "one", "source_file": "no.jpg", "file": None}},
            {"search": "one", "source_file": "small.jpg", "reason": "duplicate",
             "kept_as": {"search": "two", "source_file": "big.jpg", "file": "big.jpg"}}],
    }
    assert left["total"] == job["left_out"] == 5
    for row in left["pictures"]:  # the page's list is the record's, with links
        assert row.pop("link") == f"/api/history/{row['search']}/files/{row['source_file'].replace(' ', '%20')}"
        if row["kept_as"]:
            assert row["kept_as"].pop("link").startswith("/api/history/")
    assert left["pictures"] == rec["left_out"]


def test_a_cancelled_export_has_a_record_of_what_it_wrote(tmp_path):
    search(tmp_path, "one", {f"p{n}.jpg": encode(photo(n, (400, 300))) for n in range(10, 14)})
    search(tmp_path, "two", {"copy.jpg": encode(photo(10, (400, 300))), "q.jpg": THREE})
    svc = ExportFake()
    svc.release.clear()
    with client(tmp_path, svc) as c:
        job = start(c, ["one", "two"], tmp_path / "set", record_sources=True).json()
        wait_until(lambda: svc.started == de.EXPORT_PARALLEL)
        assert c.get(f"/api/export/{job['id']}").json()["status"] == "running"
        c.post(f"/api/export/{job['id']}/cancel")
        svc.release.set()
        job = finish(c, job["id"])
    assert job["status"] == "cancelled" and job["written"] == 2 and job["message"].startswith("Cancelled. 2 written")
    rec = record(tmp_path / "set")
    assert rec["status"] == "cancelled" and {p["file"] for p in rec["pictures"]} == set(pictures_in(tmp_path / "set"))
    reasons = [x["reason"] for x in rec["left_out"]]
    assert reasons == ["not_reached"] * 3 + ["duplicate"] and job["left_out"] == 4


def test_a_failed_export_has_one_too(tmp_path):
    search(tmp_path, "one", {"a.jpg": TWO})
    search(tmp_path, "two", {"b.jpg": THREE})
    svc = ExportFake()
    svc.caption_error = ModelServerDown("down")
    with client(tmp_path, svc) as c:
        job = export(c, ["one", "two"], tmp_path / "set", record_sources=True)
    assert job["status"] == "failed" and "model server is down" in job["message"]
    rec = record(tmp_path / "set")
    assert (rec["status"], rec["pictures"], [x["reason"] for x in rec["left_out"]]) == (
        "failed", [], ["not_reached", "not_reached"])


def test_the_app_stopping_waits_for_the_write_in_progress_and_the_record_has_it(tmp_path, monkeypatch):
    search(tmp_path, "one", {"a.jpg": TWO})
    search(tmp_path, "two", {"b.jpg": THREE})
    started, release = threading.Event(), threading.Event()
    real = de.write_pair

    def slow_write(*args):
        started.set()
        release.wait(10)
        real(*args)

    monkeypatch.setattr(de, "write_pair", slow_write)
    with client(tmp_path, ExportFake()) as c:
        start(c, ["one", "two"], tmp_path / "set", record_sources=True)
        assert started.wait(10)
        threading.Timer(0.3, release.set).start()
    rec = record(tmp_path / "set")
    assert rec["status"] == "cancelled" and {p["file"] for p in rec["pictures"]} == set(pictures_in(tmp_path / "set"))
    assert len(rec["pictures"]) + len(rec["left_out"]) == 2 and rec["pictures"]


@pytest.mark.parametrize("how", ["taken", "disk"])
def test_a_record_that_cannot_be_written_keeps_the_pictures_and_never_replaces_a_file(tmp_path, monkeypatch, how):
    search(tmp_path, "one", {"a.jpg": TWO})
    search(tmp_path, "two", {"b.jpg": THREE})
    path = tmp_path / "set" / de.RECORD_FILE
    real = de._write_new

    def write_new(p, data):
        if p == path:
            if how == "disk":
                raise OSError(28, "No space left on device")
            path.write_text("somebody else's")  # made by another program meanwhile
        real(p, data)

    monkeypatch.setattr(de, "_write_new", write_new)
    with client(tmp_path, ExportFake()) as c:
        job = export(c, ["one", "two"], tmp_path / "set", record_sources=True)
    assert job["status"] == "done" and job["written"] == 2
    assert f"{de.RECORD_FILE} " + ("could not be written: No space" if how == "disk" else "was not written") in job["message"]
    if how == "taken":
        assert path.read_text() == "somebody else's"
        path.unlink()
    assert not path.exists() and len(pictures_in(tmp_path / "set")) == 2


def test_odd_values_in_a_matches_json_do_not_spoil_the_record(tmp_path):
    odd = {"url": ["x"], "page": None, "width": float("nan"), "height": "9", "confidence": float("inf")}
    search(tmp_path, "one", {"a.jpg": TWO}, a=odd)
    search(tmp_path, "two", {"b.jpg": THREE})
    with client(tmp_path, ExportFake()) as c:
        export(c, ["one", "two"], tmp_path / "set", record_sources=True)
    text = (tmp_path / "set" / de.RECORD_FILE).read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    p = json.loads(text)["pictures"][0]
    assert [p[k] for k in ("url", "page", "width", "height", "confidence")] == ["", "", None, None, None]


# ---- one search, as before -------------------------------------------------------------------------------


def test_an_export_of_one_search_keeps_its_repeats_and_writes_a_record_only_when_asked(tmp_path):
    folder = search(tmp_path, "one", {"big.jpg": BIG, "small.jpg": SMALL}, dhash=False)
    before = tree_bytes(folder)
    with client(tmp_path, ExportFake()) as c:
        r = c.post("/api/history/one/export-dataset", json={"target": str(tmp_path / "a")}).json()
        assert set(r) == {"id", "total", "estimate_s"} and r["total"] == 2
        job = finish(c, r["id"])
        assert (job["run"], job["runs"], job["written"], job["duplicates"]) == ("one", ["one"], 2, 0)
        assert job["message"] == "2 written, 0 too small, 0 without a caption, 0 failed."
        r = c.post("/api/history/one/export-dataset", json={"target": str(tmp_path / "b"), "record_sources": True})
        finish(c, r.json()["id"])
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["big.jpg", "big.txt", "small.jpg", "small.txt"]
    rec = record(tmp_path / "b")
    assert {p["file"] for p in rec["pictures"]} == set(pictures_in(tmp_path / "b")) == {"big.jpg", "small.jpg"}
    assert [s["folder"] for s in rec["searches"]] == ["one"] and rec["left_out"] == []
    assert tree_bytes(folder) == before and not (tmp_path / "fingerprints.json").exists()


def test_saved_export_settings_from_before_load_and_remember_the_record(tmp_path):
    path = tmp_path / "export_settings.json"
    path.write_text(json.dumps({"trigger": "ohwx", "min_side": 512, "resize_long_edge": None, "crop_square": True,
                                "caption_prompt": "Say it.", "target": "D:\\sets"}), encoding="utf-8")
    with client(tmp_path, ExportFake()) as c:
        got = c.get("/api/export-settings").json()
        assert (got["trigger"], got["min_side"], got["target"], got["record_sources"]) == ("ohwx", 512, "D:\\sets", False)
        assert c.post("/api/export-settings", json={"trigger": "x", "record_sources": True}).status_code == 200
        assert c.get("/api/export-settings").json()["record_sources"] is True


def test_the_test_pictures_are_what_the_tests_take_them_for():
    a, b = fingerprint(BIG), fingerprint(SMALL)
    assert group_copies([Picture("a", "a", "1", a), Picture("b", "b", "2", b)]) == {0: [1]}
    assert fingerprint(FLAT) is None and Image.MAX_IMAGE_PIXELS
    others = [Picture("a", str(i), str(i), fingerprint(d)) for i, d in enumerate((BIG, TWO, THREE, FOUR))]
    assert len(group_copies(others)) == 4 and all(p.fp for p in others)


@pytest.mark.parametrize("there", [False, True])
def test_cancel_while_the_folder_is_being_made_keeps_its_word(tmp_path, monkeypatch, there):
    """The answer says that nothing is written: no record, and no folder that was not there before."""
    search(tmp_path, "one", {"a.jpg": SMALL})
    search(tmp_path, "two", {"b.jpg": THREE})
    target = tmp_path / "set"
    if there:
        target.mkdir()
    making, go, real = threading.Event(), threading.Event(), de.prepare_target

    def slow_drive(raw, forbidden):
        made = real(raw, forbidden)
        making.set()
        assert go.wait(10)
        return made

    monkeypatch.setattr(de, "prepare_target", slow_drive)
    svc = ExportFake()
    with client(tmp_path, svc) as c:
        job = start(c, ["one", "two"], target, record_sources=True).json()
        assert making.wait(10)
        assert c.post(f"/api/export/{job['id']}/cancel").json()["message"] == "Cancelling: nothing is written."
        go.set()
        job = finish(c, job["id"])
    assert (job["status"], job["message"], svc.started) == ("cancelled", "Cancelled. Nothing was written.", 0)
    assert target.exists() is there and not (there and list(target.iterdir()))
