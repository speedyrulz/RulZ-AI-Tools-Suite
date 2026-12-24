"""1.12.0 feature 2: review and teach. Near-misses, marks (labels.json), the checklist suggestion, re-check, and the
export in the format image_detection/scripts/eval_labeled.py reads."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
from review_support import (
    BLUE, BROKEN, GREEN, NEW_RUBRIC, PURPLE, RED, TAG, TEAL, YELLOW, ModelError, ModelServerDown, PicFake, make_client,
    photos, png, run_folder, settings, sha_of, tree_bytes, wait_final, write_pic,
)

import crawler_app.review as review_mod
from crawler_app.fetcher import check_image_bytes
from crawler_app.review import (
    CAPPED_MESSAGE, LabelStore, NearMissStore, is_near_miss, read_near_misses, wrong_examples,
)
from crawler_app.runs import Run, RunOptions
from crawler_app.server import _FOLDER_RE
from crawler_app.storage import RunStorage

SCAN = dict(red=RED, green=GREEN, teal=TEAL, yellow=YELLOW, blue=BLUE, bad=BROKEN)


def _r(match, conf):
    return {"t": {"match": match, "confidence": conf, "evidence": ""}}


# ---- the near-miss rule ---------------------------------------------------------------------------


def test_the_near_miss_rule_has_its_edge_at_a_no_with_confidence_0_8():
    assert is_near_miss(_r(False, 0.8))  # P(yes) = 0.2 exactly
    assert not is_near_miss(_r(False, 0.81))
    assert is_near_miss(_r(False, 0.5)) and is_near_miss(_r(False, 0.0))
    assert is_near_miss(_r(True, 0.5))  # a yes under its threshold (the caller only asks for images not saved)
    assert is_near_miss(_r(True, 0.2)) and not is_near_miss(_r(True, 0.19))
    # several descriptions: one is enough
    assert is_near_miss({**_r(False, 0.95), "u": {"match": False, "confidence": 0.7, "evidence": ""}})
    assert not is_near_miss({**_r(False, 0.95), "u": {"match": False, "confidence": 0.9, "evidence": ""}})


def test_a_folder_scan_keeps_near_misses_as_references_and_never_a_saved_match_or_an_error(tmp_path):
    src = photos(tmp_path, **SCAN)
    run = run_folder(tmp_path, PicFake(), src)
    folder = run.storage.folder
    assert sorted(m["file"].split("_")[0] for m in run.matches) == ["red"]
    near, capped = read_near_misses(folder)
    assert capped is False
    # green (no, 0.8) and yellow (yes, 0.5 < 0.7) are near; teal (no, 0.81), blue and the broken one are not
    assert sorted(Path(n["source_path"]).stem for n in near) == ["green", "yellow"]
    for n in near:
        assert n["source_path"] == str(src / f"{Path(n['source_path']).stem}.png") and "file" not in n
        color = GREEN if n["sha256"] == sha_of(GREEN) else YELLOW
        assert n["sha256"] == sha_of(color) and n["size"] == len(png(color))
        assert set(n["tags"]["red_shape"]) >= {"match", "confidence", "evidence", "passed"}
        assert n["key"] == f"nm:{n['sha256']}"
    # a reference, not a copy: _review holds nothing but the list
    assert [p.name for p in (folder / "_review").iterdir()] == ["near_misses.json"]
    assert run.stats["near_misses"] == 2 and run.stats["errors"] == 1
    # never in matches.json
    doc = json.loads((folder / "matches.json").read_text(encoding="utf-8"))
    assert len(doc["matches"]) == 1 and "near_misses" not in json.dumps(doc["matches"])
    assert doc["stats"]["near_misses"] == 2 and "near_misses_capped" not in doc
    assert not list(folder.rglob("*.part"))  # written atomically: no half-written file left


def test_a_website_run_copies_its_near_misses_into_review(tmp_path, site_url, fake_service):
    from test_pipeline import _opts, _with_run

    run = asyncio.run(_with_run(tmp_path, fake_service, _opts(site_url, max_pages=1)))
    folder = run.storage.folder
    near, _ = read_near_misses(folder)
    assert len(near) == 1  # the green square: yes at 0.75, under this run's 0.8
    [n] = near
    assert n["file"].startswith("green-square_") and "source_path" not in n
    copy = folder / "_review" / n["file"]
    assert copy.is_file() and copy.stat().st_size == n["size"]
    assert n["url"].endswith("/img/green-square.png") and n["page"].startswith("http")
    assert not (folder / n["file"]).exists()  # not among the matches
    assert run.stats["near_misses"] == 1


def test_near_misses_stop_at_the_cap_and_the_run_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(review_mod, "MAX_NEAR_MISSES", 1)
    src = photos(tmp_path, red=RED, green=GREEN, yellow=YELLOW, purple=PURPLE)
    run = run_folder(tmp_path, PicFake(), src)
    folder = run.storage.folder
    near, capped = read_near_misses(folder)
    assert len(near) == 1 and capped is True
    assert [m["file"].split("_")[0] for m in run.matches] == ["red"]  # nothing saved is removed
    assert run.stats["near_misses"] == 1
    assert list(run.errors).count(CAPPED_MESSAGE) == 1  # said once, in Problems
    assert json.loads((folder / "matches.json").read_text(encoding="utf-8"))["near_misses_capped"] is True
    assert CAPPED_MESSAGE == "Near-miss limit reached (1,000 pictures or 2 GB); no more are kept for review."


def test_near_miss_copies_stop_at_the_byte_cap(tmp_path, monkeypatch):
    a = check_image_bytes("http://x/a.png", "http://x/", png(GREEN, (300, 200)), 10**7)
    b = check_image_bytes("http://x/b.png", "http://x/", png(YELLOW, (300, 200)), 10**7)
    monkeypatch.setattr(review_mod, "MAX_NEAR_MISS_BYTES", len(a.data) + len(b.data) - 1)
    store = NearMissStore(tmp_path / "run", copy_files=True)
    (tmp_path / "run").mkdir()
    tags = {"t": {"match": False, "confidence": 0.5, "evidence": "", "passed": False}}
    assert store.add(a, tags) == "added"
    assert store.add(b, tags) == "capped" and store.capped
    assert [p.name for p in (tmp_path / "run" / "_review").iterdir()] == [f"a_{a.sha256[:10]}.png"]
    assert store.flush() is True and store.flush() is False  # written once, then clean
    near, capped = read_near_misses(tmp_path / "run")
    assert [n["file"] for n in near] == [f"a_{a.sha256[:10]}.png"] and capped is True


def test_a_damaged_near_miss_list_reads_as_none(tmp_path):
    (tmp_path / "_review").mkdir()
    (tmp_path / "_review" / "near_misses.json").write_text("{not json", encoding="utf-8")
    assert read_near_misses(tmp_path) == ([], False)
    (tmp_path / "_review" / "near_misses.json").write_text(json.dumps({"near_misses": [{"sha256": "../x"}, 5]}), encoding="utf-8")
    assert read_near_misses(tmp_path) == ([], False)


# ---- labels ---------------------------------------------------------------------------------------


def _review_setup(tmp_path, svc=None, **scan):
    """A finished folder scan under tmp_path/out; (client, run name, the run's match and near-miss keys)."""
    run = run_folder(tmp_path, svc or PicFake(), photos(tmp_path, **(scan or SCAN)))
    near, _ = read_near_misses(run.storage.folder)
    keys = {Path(n["source_path"]).stem: n["key"] for n in near}
    keys.update({m["file"].split("_")[0]: m["file"] for m in run.matches})
    return run.storage.folder.name, keys


def test_marks_are_saved_toggled_and_cleared_in_labels_json(tmp_path):
    name, keys = _review_setup(tmp_path)
    svc = PicFake()
    with make_client(tmp_path, svc) as c:
        r = c.get(f"/api/history/{name}/review").json()
        assert r["labels"] == {}
        assert sorted(n["tags"]["red_shape"]["evidence"] for n in r["near_misses"]) == ["greenish", "yellow maybe"]
        assert r["capped_message"] == CAPPED_MESSAGE and r["near_misses_capped"] is False

        def mark(key, value, tag="red_shape"):
            return c.post(f"/api/history/{name}/labels", json={"tag_id": tag, "key": key, "value": value})

        assert mark(keys["red"], False).json() == {
            "tag_id": "red_shape", "marks": {keys["red"]: False},
            "stats": {"right": 0, "wrong": 1, "removed": 0, "ready": False, "current": None, "suggested": None}}
        assert mark(keys["yellow"], True).status_code == 200
        labels = json.loads((tmp_path / "out" / name / "labels.json").read_text(encoding="utf-8"))
        assert labels == {"version": 1, "labels": {"red_shape": {keys["red"]: False, keys["yellow"]: True}}}
        assert mark(keys["red"], True).json()["marks"][keys["red"]] is True  # changed
        assert mark(keys["red"], None).json()["marks"] == {keys["yellow"]: True}  # cleared
        assert c.get(f"/api/history/{name}/review").json()["labels"] == {"red_shape": {keys["yellow"]: True}}
        assert mark(keys["yellow"], None).status_code == 200
        labels = json.loads((tmp_path / "out" / name / "labels.json").read_text(encoding="utf-8"))
        assert labels["labels"] == {}  # an emptied description leaves no entry
        assert not list((tmp_path / "out" / name).glob("*.part"))


def test_a_mark_for_a_made_up_key_or_description_is_refused_and_writes_nothing(tmp_path):
    name, keys = _review_setup(tmp_path)
    with make_client(tmp_path, PicFake()) as c:
        for bad in ("../../outside.png", "..\\..\\x", "C:\\Windows\\win.ini", "nm:" + "0" * 64, "labels.json", "../matches.json"):
            r = c.post(f"/api/history/{name}/labels", json={"tag_id": "red_shape", "key": bad, "value": True})
            assert r.status_code == 422, bad
        r = c.post(f"/api/history/{name}/labels", json={"tag_id": "nope", "key": keys["red"], "value": True})
        assert r.status_code == 422
        r = c.post(f"/api/history/{name}/labels", json={"tag_id": "red_shape", "key": keys["red"], "value": "yes"})
        assert r.status_code == 422
        body = {"tag_id": "t", "key": "k", "value": True}
        assert c.post("/api/history/..%2Fx/labels", json=body).status_code in (404, 405, 422)
        assert c.post("/api/history/2026-01-01_0000_nope/labels", json=body).status_code == 404
    assert not (tmp_path / "out" / name / "labels.json").exists()


def test_a_format_1_run_takes_marks_and_its_matches_json_is_never_touched(tmp_path):
    from test_multi_tags import _v1_run

    out = tmp_path / "out"
    folder, raw = _v1_run(out)
    before = tree_bytes(folder)
    with make_client(tmp_path, PicFake()) as c:
        past = c.get(f"/api/history/{folder.name}").json()
        file = past["matches"][0]["file"]
        assert c.get(f"/api/history/{folder.name}/review").json()["near_misses"] == []
        r = c.post(f"/api/history/{folder.name}/labels", json={"tag_id": "red_shape", "key": file, "value": False})
        assert r.status_code == 200
        z = c.get(f"/api/history/{folder.name}/zip", params={"min_confidence": 0.0})
        with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
            assert "labels.json" not in zf.namelist() and json.loads(zf.read("matches.json")) == json.loads(raw)
        assert [i["id"] for i in c.get("/api/history").json()] == [folder.name]
    after = tree_bytes(folder)
    assert (folder / "matches.json").read_bytes() == raw
    assert set(after) - set(before) == {"labels.json"} and all(after[k] == before[k] for k in before)


def test_a_damaged_labels_file_is_moved_aside_and_a_newer_one_is_refused(tmp_path):
    store = LabelStore()
    (tmp_path / "labels.json").write_text("garbage", encoding="utf-8")
    assert store.read(tmp_path) == {}
    assert store.set(tmp_path, "t", "k", True) == {"k": True}
    assert len(list(tmp_path.glob("labels.json.bad-*"))) == 1  # kept, not overwritten
    (tmp_path / "labels.json").write_text(json.dumps({"version": 2, "labels": {"t": {"k": True}}}), encoding="utf-8")
    with pytest.raises(review_mod.LabelError) as e:
        store.set(tmp_path, "t", "k", False)
    assert e.value.status == 409
    assert json.loads((tmp_path / "labels.json").read_text(encoding="utf-8"))["version"] == 2


# ---- suggest a tighter checklist ------------------------------------------------------------------


def test_the_model_gets_the_checklist_and_the_evidence_of_what_was_marked_wrong(tmp_path):
    name, keys = _review_setup(tmp_path)
    svc = PicFake()
    with make_client(tmp_path, svc) as c:
        def mark(key, value):
            assert c.post(f"/api/history/{name}/labels", json={"tag_id": "red_shape", "key": key, "value": value}).status_code == 200

        r = c.post(f"/api/history/{name}/suggest", json={"tag_id": "red_shape"})
        assert r.status_code == 400 and "marked wrong" in r.json()["detail"]  # nothing marked yet
        mark(keys["red"], True)  # a right one is no example
        mark(keys["green"], False)  # a near-miss marked Wrong was rightly rejected: no example
        r = c.post(f"/api/history/{name}/suggest", json={"tag_id": "red_shape"})
        assert r.status_code == 400
        mark(keys["red"], False)  # a match marked Wrong: wrongly kept
        mark(keys["yellow"], True)  # a near-miss marked Right: missed
        r = c.post(f"/api/history/{name}/suggest", json={"tag_id": "red_shape"})
        assert r.status_code == 200
        assert r.json() == {"rubric": NEW_RUBRIC, "examples": 2, "false_positives": 1, "missed": 1}
        [(rubric, wrong, tag_text)] = svc.refine_calls
        assert rubric == TAG["rubric"] and tag_text == "red shapes"
        assert sorted(wrong) == [("false_positive", "red thing"), ("missed", "yellow maybe")]
        # the page may send the checklist as edited
        r = c.post(f"/api/history/{name}/suggest", json={"tag_id": "red_shape", "rubric": "SUBJECT: mine."})
        assert r.status_code == 200 and svc.refine_calls[-1][0] == "SUBJECT: mine."
        assert c.post(f"/api/history/{name}/suggest", json={"tag_id": "nope"}).status_code == 422
        # a model that is down gives the same answer the rubric endpoint gives
        svc.down = True
        assert c.post(f"/api/history/{name}/suggest", json={"tag_id": "red_shape"}).status_code == 503
        svc.down = False
        svc.refine_error = ModelError("model output unusable")
        assert c.post(f"/api/history/{name}/suggest", json={"tag_id": "red_shape"}).status_code == 502


def test_the_examples_for_a_suggestion_are_capped_in_number_and_size():
    meta = {"tags": [{"id": "t", "rubric": "r", "threshold": 0.7, "prompt": ""}]}
    matches = [{"file": f"f{i}.png", "tags": {"t": {"match": True, "confidence": 0.7 + i / 1000, "evidence": "e" * 300, "passed": True}}}
               for i in range(120)]
    marks = {"t": {m["file"]: False for m in matches}}
    out = wrong_examples("t", marks, meta, matches, [])
    assert len(out) <= 50
    assert all(len(text) <= 120 for _, text, _ in out)
    assert sum(len(text) for _, text, _ in out) <= 4000
    assert out[0][2] >= out[-1][2]  # the most confident mistakes first
    assert wrong_examples("t", {"t": {}}, meta, matches, []) == []


# ---- re-check -------------------------------------------------------------------------------------


def _source_run(tmp_path):
    """A finished search made by hand: a match, a smaller copy of it hidden behind it, a near-miss kept as a copy,
    one kept as a reference to an original, and one whose original is gone."""
    out = tmp_path / "out"
    folder = out / "2026-12-13_1000_example-com_red-shape"
    folder.mkdir(parents=True)
    orig = tmp_path / "originals"
    items = {}
    for name, color, size in (("red", RED, (200, 150)), ("red-small", RED, (160, 120)), ("yellow", YELLOW, (200, 150)),
                              ("green", GREEN, (200, 150))):
        items[name] = check_image_bytes(f"https://example.com/{name}.png", "https://example.com/p", png(color, size), 10**7)
    for name in ("red", "red-small"):
        (folder / f"{name}_{items[name].sha256[:10]}.png").write_bytes(items[name].data)
    matches = []
    for name, extra in (("red", {}), ("red-small", {"replaced_by": f"red_{items['red'].sha256[:10]}.png"})):
        img = items[name]
        matches.append({"file": f"{name}_{img.sha256[:10]}.png", "url": img.url, "page": img.page, "confidence": 0.95,
                        "evidence": "red thing", "sha256": img.sha256, "width": img.width, "height": img.height,
                        "original": False, "tags": {"red_shape": {"match": True, "confidence": 0.95, "evidence": "red thing", "passed": True}},
                        **extra})
    tags = {"red_shape": {"match": True, "confidence": 0.5, "evidence": "yellow maybe", "passed": False}}
    near_copy = NearMissStore(folder, copy_files=True)
    near_copy.add(items["yellow"], tags)
    near_copy.flush()  # writes _review/yellow_<sha>.png and a near_misses.json holding it
    # one list with that copy, a reference whose original exists, and a reference whose original is gone
    ref_store = NearMissStore(folder, copy_files=False)
    write_pic(orig, "green", GREEN)
    ref_img = check_image_bytes(str(orig / "green.png"), str(orig), png(GREEN), 10**7)
    ref_store.add(ref_img, {"red_shape": {"match": False, "confidence": 0.8, "evidence": "greenish", "passed": False}})
    gone = check_image_bytes(str(orig / "gone.png"), str(orig), png(PURPLE), 10**7)
    ref_store.add(gone, {"red_shape": {"match": True, "confidence": 0.6, "evidence": "purple maybe", "passed": False}})
    doc = {"version": 1, "capped": False, "near_misses": list(near_copy.entries) + ref_store.entries}
    (folder / "_review" / "near_misses.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    meta = {"format": 2, "source": "web", "start_url": "https://example.com/", "mode": "any",
            "scan_root": str(orig),  # the folder the referenced originals were read from
            "tags": [{"id": "red_shape", "rubric": TAG["rubric"], "threshold": 0.7, "prompt": "red shapes"}],
            "tag": {"id": "red_shape", "rubric": TAG["rubric"]}, "threshold": 0.7, "near_duplicates": "off",
            "options": {"min_megapixels": 0.0}, "started": "2026-12-13T10:00:00", "finished": "2026-12-13T10:05:00",
            "status": "done", "stats": {"matches": 1}, "message": "", "matches": matches}
    (folder / "matches.json").write_bytes(json.dumps(meta, indent=2).encode("utf-8"))
    return folder, items, orig


def test_a_recheck_judges_the_files_on_disk_into_a_new_folder_and_leaves_the_old_run_alone(tmp_path):
    folder, items, orig = _source_run(tmp_path)
    before = tree_bytes(folder)
    svc = PicFake()
    new_tag = {"id": "red_shape", "rubric": NEW_RUBRIC, "threshold": 0.7, "prompt": "red shapes"}
    with make_client(tmp_path, svc) as c:
        r = c.post(f"/api/history/{folder.name}/recheck", json={"tags": [new_tag]})
        assert r.status_code == 200, r.text
        run = wait_final(c, r.json()["run_id"])
        assert run["status"] == "done"
        new_name = Path(run["folder"]).name
        assert _FOLDER_RE.fullmatch(new_name) and new_name.endswith("_recheck_red-shape") and new_name != folder.name
        # judged: both matches (the hidden copy too), the near-miss copy, the referenced original; the gone one is an error
        assert sorted(svc.seen) == sorted([items["red"].sha256, items["red-small"].sha256, items["yellow"].sha256,
                                           items["green"].sha256])
        assert run["stats"]["images_found"] == 5 and run["stats"]["fetch_errors"] == 1
        assert any("gone.png" in e for e in run["errors"])
        hist = {i["id"]: i for i in c.get("/api/history").json()}
        assert hist[new_name]["source"] == "recheck" and hist[new_name]["start_url"] == folder.name
        assert hist[new_name]["status"] == "done"  # opens from Past searches
        past = c.get(f"/api/history/{new_name}").json()
        assert past["tags"][0]["rubric"] == NEW_RUBRIC
        # the new checklist is what was judged, the old run's urls kept for provenance
        assert sorted(m["url"] for m in past["matches"]) == ["https://example.com/red-small.png", "https://example.com/red.png"]
        near, _ = read_near_misses(Path(run["folder"]))
        assert sorted(n["sha256"] for n in near) == sorted([items["yellow"].sha256, items["green"].sha256])
        assert all("file" in n for n in near)  # copies: the new run does not depend on the old files
    assert tree_bytes(folder) == before  # the old run is byte-identical


def test_a_recheck_refuses_a_name_that_is_not_a_run_folder(tmp_path):
    _source_run(tmp_path)
    new_tag = {"id": "red_shape", "rubric": NEW_RUBRIC, "threshold": 0.7}
    with make_client(tmp_path, PicFake()) as c:
        for bad in ("..%2F..%2Fetc", "....", "..", "no-such-run", "a%5Cb"):
            r = c.post(f"/api/history/{bad}/recheck", json={"tags": [new_tag]})
            assert r.status_code in (404, 405, 422), bad
        assert c.post("/api/history/x/recheck", json={"tags": []}).status_code == 422
    # and a Run given such a name on its own fails instead of reading outside the output folder
    for bad in ("..", "../out", "..\\out", "a/b", str(tmp_path), "missing"):
        opts = RunOptions(url="", folder=None, recheck_from=bad, tags=[dict(TAG, threshold=0.7)])
        run = Run("t1", opts, settings(tmp_path), PicFake(), browser=None)

        async def go():
            run.start()
            await asyncio.wait_for(run.wait(), 30)

        asyncio.run(go())
        assert run.status == "failed" and "no such search" in run.message, bad
        assert run.storage is None  # no folder was made


def test_the_same_recheck_cannot_run_twice_at_once(tmp_path):
    folder, _, _ = _source_run(tmp_path)
    svc = PicFake()
    tag = {"id": "red_shape", "rubric": NEW_RUBRIC, "threshold": 0.7}
    with make_client(tmp_path, svc) as c:
        svc.gate = asyncio.Event()  # the first one waits on the model
        first = c.post(f"/api/history/{folder.name}/recheck", json={"tags": [tag]})
        assert first.status_code == 200
        second = c.post(f"/api/history/{folder.name}/recheck", json={"tags": [tag]})
        assert second.status_code == 409 and "already running" in second.json()["detail"]
        c.post(f"/api/runs/{first.json()['run_id']}/cancel")


def test_a_recheck_can_change_the_mode_and_a_threshold(tmp_path):
    folder, _, _ = _source_run(tmp_path)
    svc = PicFake()
    tags = [{"id": "red_shape", "rubric": NEW_RUBRIC, "threshold": 0.99, "prompt": ""},
            {"id": "second_look", "rubric": NEW_RUBRIC}]
    with make_client(tmp_path, svc) as c:
        r = c.post(f"/api/history/{folder.name}/recheck", json={"tags": tags, "mode": "all", "near_duplicates": "strict"})
        run = wait_final(c, r.json()["run_id"])
        assert run["options"]["mode"] == "all" and run["options"]["near_duplicates"] == "strict"
        assert [t["threshold"] for t in run["options"]["tags"]] == [0.99, 0.7]  # 0.7: that run's own default
        assert run["options"]["recheck_from"] == folder.name


# ---- export ---------------------------------------------------------------------------------------


def _load_eval_labeled():
    path = Path(__file__).resolve().parents[2] / "image_detection" / "scripts" / "eval_labeled.py"
    spec = importlib.util.spec_from_file_location("eval_labeled_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_export_is_what_eval_labeled_reads(tmp_path, monkeypatch, capsys):
    name, keys = _review_setup(tmp_path)
    with make_client(tmp_path, PicFake()) as c:
        for key, value in ((keys["red"], True), (keys["green"], False), (keys["yellow"], True)):
            c.post(f"/api/history/{name}/labels", json={"tag_id": "red_shape", "key": key, "value": value})
        assert c.get(f"/api/history/{name}/labels-export", params={"tag": "nope"}).status_code == 422
        r = c.get(f"/api/history/{name}/labels-export", params={"tag": "red_shape"})
        assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
        assert f"{name}_red_shape_labels.zip" in r.headers["content-disposition"]
        exp = tmp_path / "export"
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            zf.extractall(exp)
            names = set(zf.namelist())
    spec = json.loads((exp / "labels.json").read_text(encoding="utf-8"))
    assert spec["tags"] == {"red_shape": TAG["rubric"]} and spec["thresholds"] == {"red_shape": 0.7}
    # only the marked pictures; positives list the description, a Wrong mark is a negative
    assert sorted(len(v) for v in spec["images"].values()) == [0, 1, 1]
    assert names == {"labels.json", *spec["images"]}
    assert all((exp / n).is_file() for n in spec["images"])
    # run the script's own loader and scoring on it, with its model client replaced
    mod = _load_eval_labeled()

    class Resp:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    class Client:  # the model says yes to everything
        def __init__(self, *a, **kw):
            pass

        def post(self, path, json):
            assert path == "/classify" and json["tags"] == [{"id": "red_shape", "rubric": TAG["rubric"]}]
            return Resp({"results": {i["id"]: {"status": "ok", "tags": {"red_shape": {"match": True, "confidence": 0.9, "evidence": ""}}}
                                     for i in json["images"]}})

    monkeypatch.setattr(mod.httpx, "Client", Client)
    monkeypatch.setattr(sys, "argv", ["eval_labeled", "--dir", str(exp)])
    assert mod.main() == 0
    row = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("red_shape"))
    assert row.split()[2:6] == ["2", "1", "0", "0"]  # TP FP FN TN: red and yellow right, green wrongly said yes


def test_an_export_with_nothing_marked_is_refused(tmp_path):
    name, keys = _review_setup(tmp_path)
    with make_client(tmp_path, PicFake()) as c:
        r = c.get(f"/api/history/{name}/labels-export", params={"tag": "red_shape"})
        assert r.status_code == 400 and "marked" in r.json()["detail"]


def test_a_near_miss_picture_is_served_only_from_the_list(tmp_path):
    name, keys = _review_setup(tmp_path)
    sha = keys["green"].removeprefix("nm:")
    with make_client(tmp_path, PicFake()) as c:
        r = c.get(f"/api/history/{name}/near-miss/{sha}")
        assert r.status_code == 200 and r.content == png(GREEN)
        for bad in ("0" * 64, "../matches.json", "labels", sha.upper()):
            assert c.get(f"/api/history/{name}/near-miss/{bad}").status_code == 404
        (tmp_path / "photos" / "green.png").unlink()  # an original that is gone
        assert c.get(f"/api/history/{name}/near-miss/{sha}").status_code == 404


# ---- a near-miss list is not trusted to point anywhere on the machine (review fix 1) --------------------


def _tamper(folder, stem, new_path):
    """Point the near-miss that was made from `stem` at another file, as an edited near_misses.json could."""
    path = folder / "_review" / "near_misses.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    for n in doc["near_misses"]:
        if Path(n.get("source_path", "")).stem == stem:
            n["source_path"] = str(new_path)
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_a_reference_outside_the_scanned_folder_is_neither_served_nor_exported_nor_rechecked(tmp_path):
    svc = PicFake()
    name, keys = _review_setup(tmp_path, svc)
    folder = tmp_path / "out" / name
    secret = tmp_path / "elsewhere" / "secret.png"
    write_pic(secret.parent, "secret", PURPLE)
    _tamper(folder, "green", secret)
    _tamper(folder, "yellow", tmp_path / "photos" / ".." / ".." / "elsewhere" / "secret.png")  # a dotted way out
    sha = keys["green"].removeprefix("nm:")
    svc.seen.clear()
    with make_client(tmp_path, svc) as c:
        assert c.get(f"/api/history/{name}/near-miss/{sha}").status_code == 404
        assert c.get(f"/api/history/{name}/near-miss/{keys['yellow'].removeprefix('nm:')}").status_code == 404
        for k in ("green", "yellow"):
            c.post(f"/api/history/{name}/labels", json={"tag_id": "red_shape", "key": keys[k], "value": True})
        c.post(f"/api/history/{name}/labels", json={"tag_id": "red_shape", "key": keys["red"], "value": True})
        r = c.get(f"/api/history/{name}/labels-export", params={"tag": "red_shape"})
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            assert sorted(zf.namelist()) == sorted(["labels.json", *json.loads(zf.read("labels.json"))["images"]])
            assert len(zf.namelist()) == 2  # labels.json and the one match; neither near-miss
        tag = {"id": "red_shape", "rubric": NEW_RUBRIC, "threshold": 0.7}
        run = wait_final(c, c.post(f"/api/history/{name}/recheck", json={"tags": [tag]}).json()["run_id"])
    assert run["status"] == "done"
    assert sha_of(PURPLE) not in svc.seen  # the file outside was never read
    assert run["stats"]["fetch_errors"] == 2 and run["stats"]["images_found"] == 3


def test_a_reference_is_refused_when_the_run_recorded_no_scan_folder(tmp_path):
    name, keys = _review_setup(tmp_path)
    folder = tmp_path / "out" / name
    meta = json.loads((folder / "matches.json").read_text(encoding="utf-8"))
    assert meta["scan_root"] == str((tmp_path / "photos").resolve())
    del meta["scan_root"]
    (folder / "matches.json").write_text(json.dumps(meta), encoding="utf-8")
    with make_client(tmp_path, PicFake()) as c:
        assert c.get(f"/api/history/{name}/near-miss/{keys['green'].removeprefix('nm:')}").status_code == 404


def test_a_symlink_that_leaves_the_folder_is_not_followed(tmp_path):
    name, keys = _review_setup(tmp_path)
    folder = tmp_path / "out" / name
    secret = write_pic(tmp_path / "elsewhere", "secret", PURPLE)
    link = tmp_path / "photos" / "link.png"
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("this account may not make symlinks")
    _tamper(folder, "green", link)
    # and a symlink inside a website run's _review/ that leaves it
    (folder / "_review").mkdir(exist_ok=True)
    with make_client(tmp_path, PicFake()) as c:
        assert c.get(f"/api/history/{name}/near-miss/{keys['green'].removeprefix('nm:')}").status_code == 404
    from crawler_app.review import contained

    assert contained(link, tmp_path / "photos") is None
    assert contained(tmp_path / "photos" / "red.png", tmp_path / "photos") is not None
    assert contained(tmp_path / "photos", tmp_path / "photos") is None  # the folder itself is no picture


def test_a_match_file_name_that_leaves_the_run_folder_is_skipped_by_recheck_and_export(tmp_path):
    folder, items, orig = _source_run(tmp_path)
    outside = write_pic(tmp_path / "elsewhere", "secret", PURPLE)
    doc = json.loads((folder / "matches.json").read_text(encoding="utf-8"))
    doc["matches"][0]["file"] = "..\\..\\elsewhere\\secret.png"  # not a plain name
    (folder / "matches.json").write_text(json.dumps(doc), encoding="utf-8")
    from crawler_app.review import recheck_items

    paths = [str(i["path"]) for i in recheck_items(folder)]
    assert str(outside) not in paths and not any("elsewhere" in p for p in paths)


# ---- second round: no stand-in path, and every route that serves a run file checks containment -------------


def test_a_rejected_entry_gets_no_path_at_all_so_a_planted_link_is_never_read(tmp_path):
    from crawler_app.review import recheck_items

    folder, items, orig = _source_run(tmp_path)
    secret = write_pic(tmp_path / "elsewhere", "secret", PURPLE)
    # a link under the name an earlier version used as a stand-in path, if links can be made here
    (folder / "_review").mkdir(exist_ok=True)
    try:
        (folder / "_review" / "(outside this search)").symlink_to(secret)
    except OSError:
        pass
    _tamper(folder, "green", secret)  # the referenced original now points outside the recorded scan folder
    got = recheck_items(folder)
    assert [i["path"] is None for i in got].count(True) == 1  # exactly the tampered one: no path, nothing to read
    assert all(i["path"] is None or "(outside" not in str(i["path"]) for i in got)
    svc = PicFake()
    with make_client(tmp_path, svc) as c:
        tag = {"id": "red_shape", "rubric": NEW_RUBRIC, "threshold": 0.7}
        run = wait_final(c, c.post(f"/api/history/{folder.name}/recheck", json={"tags": [tag]}).json()["run_id"])
    assert sha_of(PURPLE) not in svc.seen
    # two red matches and the yellow copy were judged; the tampered one and the missing original are errors
    assert run["stats"]["fetch_errors"] == 2 and run["stats"]["images_found"] == 5
    assert any("not inside this search" in e for e in run["errors"])


def test_every_route_that_serves_a_run_file_refuses_one_that_resolves_outside_the_run(tmp_path, monkeypatch):
    import os

    name, keys = _review_setup(tmp_path)
    folder = tmp_path / "out" / name
    match = next(p for p in folder.iterdir() if p.name.startswith("red_"))
    secret = write_pic(tmp_path / "elsewhere", "secret", PURPLE)
    real_realpath = os.path.realpath

    def planted(p, *a, **kw):  # as if that match file were a link to the secret
        return real_realpath(secret if Path(p) == match else p, *a, **kw)

    with make_client(tmp_path, PicFake()) as c:
        assert c.get(f"/api/history/{name}/files/{match.name}").status_code == 200
        z = c.get(f"/api/history/{name}/zip", params={"min_confidence": 0.0})
        with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
            assert match.name in zf.namelist()
        c.post(f"/api/history/{name}/labels", json={"tag_id": "red_shape", "key": match.name, "value": True})
        monkeypatch.setattr(os.path, "realpath", planted)
        assert c.get(f"/api/history/{name}/files/{match.name}").status_code == 404
        z = c.get(f"/api/history/{name}/zip", params={"min_confidence": 0.0})
        with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
            assert match.name not in zf.namelist() and "matches.json" in zf.namelist()
        r = c.get(f"/api/history/{name}/labels-export", params={"tag": "red_shape"})
        assert r.status_code == 400  # the one marked picture is outside the run: left out, so nothing to export
        monkeypatch.undo()


def test_a_live_run_does_not_serve_a_file_that_resolves_outside_its_folder(tmp_path, monkeypatch):
    import os

    svc = PicFake()
    src = photos(tmp_path, red=RED)
    secret = write_pic(tmp_path / "elsewhere", "secret", PURPLE)
    real_realpath = os.path.realpath
    with make_client(tmp_path, svc) as c:
        run = wait_final(c, c.post("/api/runs", json={"folder": str(src), "tag": TAG, "threshold": 0.7}).json()["run_id"], 30)
        file = c.get(f"/api/runs/{run['id']}").json()["matches"][0]["file"]
        assert c.get(f"/api/runs/{run['id']}/files/{file}").status_code == 200
        monkeypatch.setattr(os.path, "realpath", lambda p, *a, **k: real_realpath(secret if Path(p).name == file else p, *a, **k))
        assert c.get(f"/api/runs/{run['id']}/files/{file}").status_code == 404
        monkeypatch.undo()


def test_a_review_folder_that_is_itself_a_link_elsewhere_is_refused(tmp_path, monkeypatch):
    """<run>/_review resolving outside the run (a planted link) must not make its files servable."""
    import os

    run = tmp_path / "run"
    (run / "_review").mkdir(parents=True)
    (run / "_review" / "nm_a.jpg").write_bytes(b"x")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "nm_a.jpg").write_bytes(b"secret")
    real_realpath = os.path.realpath
    review_dir = str(run / "_review")

    def planted(p, *a, **kw):
        sp = str(p)
        if sp == review_dir or sp.startswith(review_dir + os.sep):
            sp = str(outside) + sp[len(review_dir):]
        return real_realpath(sp, *a, **kw)

    assert review_mod.near_miss_path(run, {"file": "nm_a.jpg"}) is not None  # normal case accepted
    monkeypatch.setattr(os.path, "realpath", planted)
    assert review_mod.near_miss_path(run, {"file": "nm_a.jpg"}) is None
