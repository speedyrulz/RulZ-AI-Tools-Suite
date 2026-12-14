"""1.11.0 feature 1: several descriptions per search (Any / All), matches.json format 2, reading format 1,
zips with one subfolder per description, and the request rules."""

from __future__ import annotations

import asyncio
import io
import json
import time
import zipfile
from datetime import datetime

from conftest import _dominant, _shape
from fastapi.testclient import TestClient

from crawler_app.config import AppSettings
from crawler_app.fetcher import check_image_bytes
from crawler_app.runs import Run, RunOptions
from crawler_app.server import _FOLDER_RE, create_app
from crawler_app.storage import RunStorage, make_run_dir, run_dir_tag
from crawler_app.urls import slug

LOCAL = "http://127.0.0.1:8000"
RED = {"id": "red_shape", "rubric": "red"}
LARGE = {"id": "large_picture", "rubric": "large"}


class TagFake:
    """Decides per description, from its rubric: "red" = a red shape (yes 0.95, else a confident no 0.9),
    "large" = at least 1 MP (yes 0.85, else no 0.97), "green" = green (yes 0.75). Records the number of
    descriptions in every call."""

    def __init__(self):
        self.tags_per_call: list[int] = []
        self.gate: asyncio.Event | None = None

    async def health(self):
        return {"model": "fake", "server": "up", "slots_free": 2, "stats": {}}

    async def expand_tag(self, text):
        return {"id": "red_shape", "rubric": "red"}

    async def classify(self, images, tags, threshold=None):
        self.tags_per_call.append(len(tags))
        if self.gate is not None:
            await self.gate.wait()
        out = {}
        for img in images:
            (r, g, b), (w, h) = _dominant(img.data)
            res = {}
            for t in tags:
                if t.rubric == "red":
                    yes = r > 150 and g < 90 and b < 90
                    res[t.id] = {"match": yes, "confidence": 0.95 if yes else 0.9, "evidence": "red" if yes else "not red"}
                elif t.rubric == "large":
                    yes = w * h >= 1_000_000
                    res[t.id] = {"match": yes, "confidence": 0.85 if yes else 0.97, "evidence": "big" if yes else "small"}
                else:
                    yes = g > 90 and r < 90 and b < 90
                    res[t.id] = {"match": yes, "confidence": 0.75 if yes else 0.9, "evidence": "green" if yes else "not green"}
            out[img.id] = {"status": "ok", "cached": False, "tags": res}
        return out


def _photos(tmp_path):
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "a-red-small.jpg", "circle", "red")  # red, not large
    _shape(src / "b-red-large.jpg", "square", (230, 0, 0), (1200, 900))  # red and large
    _shape(src / "c-blue-large.jpg", "square", "blue", (1300, 900))  # large only
    _shape(src / "d-blue-small.jpg", "circle", "blue")  # neither
    return src


def _run(tmp_path, svc, src, **kw) -> Run:
    opts = RunOptions(url="", folder=str(src), **kw)
    run = Run("m1", opts, AppSettings(output_dir=tmp_path / "out"), svc, browser=None)

    async def go():
        run.start()
        await asyncio.wait_for(run.wait(), 30)

    asyncio.run(go())
    assert run.status == "done", run.message
    return run


def _by_name(run):
    return {m["file"].rsplit("_", 1)[0]: m for m in run.matches}


def test_any_mode_saves_an_image_one_description_passed_and_scores_it_by_the_best(tmp_path):
    svc = TagFake()
    run = _run(tmp_path, svc, _photos(tmp_path), tags=[RED, LARGE], threshold=0.8)
    got = _by_name(run)
    assert sorted(got) == ["a-red-small", "b-red-large", "c-blue-large"]
    both = got["b-red-large"]
    assert both["tags"]["red_shape"] == {"match": True, "confidence": 0.95, "evidence": "red", "passed": True}
    assert both["tags"]["large_picture"]["passed"] is True
    assert both["confidence"] == 0.95 and both["evidence"] == "red"  # the passing tag with the highest confidence
    small = got["a-red-small"]
    assert small["tags"]["large_picture"] == {"match": False, "confidence": 0.97, "evidence": "small", "passed": False}
    assert small["confidence"] == 0.95
    assert got["c-blue-large"]["confidence"] == 0.85 and got["c-blue-large"]["evidence"] == "big"
    # One description per model call: 4 images x 2 descriptions.
    assert svc.tags_per_call == [1] * 8
    assert run.stats["classified"] == 4 and run.stats["matches"] == 3


def test_all_mode_needs_every_description_and_scores_by_the_weakest(tmp_path):
    run = _run(tmp_path, TagFake(), _photos(tmp_path), tags=[RED, LARGE], threshold=0.8, mode="all")
    got = _by_name(run)
    assert list(got) == ["b-red-large"]
    assert got["b-red-large"]["confidence"] == 0.85 and got["b-red-large"]["evidence"] == "big"
    assert run.stats["classified"] == 4 and run.stats["matches"] == 1


def test_a_confident_no_never_counts_whatever_the_threshold(tmp_path):
    # A "no" at 0.97 is above every threshold here; it is still a no.
    run = _run(tmp_path, TagFake(), _photos(tmp_path), tags=[{**LARGE, "threshold": 0.0}], threshold=0.0)
    assert sorted(_by_name(run)) == ["b-red-large", "c-blue-large"]


def test_each_description_has_its_own_threshold(tmp_path):
    tags = [{**RED, "threshold": 0.99}, {**LARGE, "threshold": 0.8}]
    run = _run(tmp_path, TagFake(), _photos(tmp_path), tags=tags, threshold=0.5)
    got = _by_name(run)
    assert sorted(got) == ["b-red-large", "c-blue-large"]  # red at 0.95 is under its 0.99
    assert got["b-red-large"]["tags"]["red_shape"]["passed"] is False
    assert got["b-red-large"]["confidence"] == 0.85


def test_an_error_in_one_description_makes_the_image_one_error(tmp_path):
    svc = TagFake()
    real = svc.classify

    async def classify(images, tags, threshold=None):
        if tags[0].id == "large_picture":
            return {i.id: {"status": "error", "cached": False, "message": "model said nonsense"} for i in images}
        return await real(images, tags, threshold)

    svc.classify = classify
    run = _run(tmp_path, svc, _photos(tmp_path), tags=[RED, LARGE], threshold=0.8)
    assert run.matches == [] and run.stats["errors"] == 4 and run.stats["classified"] == 0


def test_matches_json_format_2_and_the_history_summary(tmp_path):
    src = _photos(tmp_path)
    run = _run(tmp_path, TagFake(), src, tags=[{**RED, "prompt": "red shapes"}, LARGE], threshold=0.8, mode="any")
    doc = json.loads((run.storage.folder / "matches.json").read_text(encoding="utf-8"))
    assert doc["format"] == 2 and doc["mode"] == "any"
    assert doc["tags"] == [
        {"id": "red_shape", "rubric": "red", "threshold": 0.8, "prompt": "red shapes"},
        {"id": "large_picture", "rubric": "large", "threshold": 0.8, "prompt": ""},
    ]
    assert doc["tag"] == {"id": "red_shape", "rubric": "red"} and doc["threshold"] == 0.8  # for older readers
    assert all(set(m["tags"]) == {"red_shape", "large_picture"} for m in doc["matches"])
    assert run.storage.folder.name.endswith("_red-shape-and-1")
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=TagFake(), browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        [item] = c.get("/api/history").json()
        assert item["tag"] == "red_shape" and item["tags"] == ["red_shape", "large_picture"]
        assert item["prompts"] == ["red shapes", ""] and item["mode"] == "any" and item["matches"] == 3
        past = c.get(f"/api/history/{item['id']}").json()
        assert [t["id"] for t in past["tags"]] == ["red_shape", "large_picture"] and len(past["matches"]) == 3


# ---- format 1 (1.10.0 and older) -------------------------------------------------------------------


def _jpeg(color, size=(200, 150)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def _v1_run(out):
    """A run folder exactly as 1.10.0 wrote it."""
    folder = out / "2026-12-01_1200_example-com_red-shape"
    folder.mkdir(parents=True)
    matches = []
    for i, c in enumerate(("red", "blue", "green")):
        data = _jpeg(c)
        img = check_image_bytes(f"https://example.com/{c}.jpg", "https://example.com/", data, 10**7)
        name = f"{c}_{img.sha256[:10]}.jpg"
        (folder / name).write_bytes(data)
        matches.append({"file": name, "url": img.url, "page": img.page, "confidence": round(0.7 + i * 0.1, 4),
                        "evidence": c, "sha256": img.sha256, "width": 200, "height": 150, "original": False})
    doc = {
        "source": "web", "start_url": "https://example.com/", "tag": {"id": "red_shape", "rubric": "red"},
        "threshold": 0.7,
        "options": {"url": "https://example.com/", "tag_id": "red_shape", "rubric": "red", "threshold": 0.7,
                    "max_pages": 10, "max_depth": 3, "max_images": 300, "respect_robots": False,
                    "stay_in_path": False, "page_delay_s": 1.0, "prefer_originals": True, "min_megapixels": 0.0,
                    "folder": None, "recursive": True, "scheme_guessed": False, "follow_include": [],
                    "follow_exclude": []},
        "started": "2026-12-01T12:00:00", "status": "done",
        "stats": {"matches": 3}, "message": "", "finished": "2026-12-01T12:05:00",
        "matches": matches,
    }
    raw = json.dumps(doc, indent=2).encode("utf-8")
    (folder / "matches.json").write_bytes(raw)
    return folder, raw


def test_a_format_1_run_lists_opens_and_zips_exactly_as_before(tmp_path):
    out = tmp_path / "out"
    folder, raw = _v1_run(out)
    app = create_app(AppSettings(output_dir=out), service=TagFake(), browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        [item] = c.get("/api/history").json()
        assert item["tag"] == "red_shape" and item["tags"] == ["red_shape"] and item["matches"] == 3
        assert item["threshold"] == 0.7 and item["mode"] == "any"
        past = c.get(f"/api/history/{folder.name}").json()
        assert past["tags"] == [{"id": "red_shape", "rubric": "red", "threshold": 0.7, "prompt": ""}]
        assert past["mode"] == "any" and len(past["matches"]) == 3
        green = next(m for m in past["matches"] if m["evidence"] == "green")
        assert green["tags"] == {"red_shape": {"match": True, "confidence": 0.9, "evidence": "green", "passed": True}}
        # The zip: flat, by the top-level confidence, with matches.json as it is on disk.
        z = c.get(f"/api/history/{folder.name}/zip", params={"min_confidence": 0.8})
        with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
            assert sorted(n.split("_")[0] for n in zf.namelist()) == ["blue", "green", "matches.json"]
            assert json.loads(zf.read("matches.json")) == json.loads(raw)
        z = c.get(f"/api/history/{folder.name}/zip", params={"min_confidence": 0.0, "tag": "red_shape"})
        with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
            assert len(zf.namelist()) == 4 and not any("/" in n for n in zf.namelist())
        assert c.get(f"/api/history/{folder.name}/zip", params={"tag": "nope"}).status_code == 422
        for m in past["matches"]:
            assert c.get(f"/api/history/{folder.name}/files/{m['file']}").status_code == 200
    assert (folder / "matches.json").read_bytes() == raw  # reading never rewrites it


# ---- zip subfolders ------------------------------------------------------------------------------


def _multi_storage(out, tag_ids, mode="any"):
    folder = out / f"2026-12-13_1200_x_{run_dir_tag(tag_ids)}"
    folder.mkdir(parents=True)
    st = RunStorage(folder, {"format": 2, "status": "done", "started": "2026-12-13T12:00:00", "mode": mode,
                             "tags": [{"id": t, "rubric": t, "threshold": 0.5, "prompt": ""} for t in tag_ids],
                             "tag": {"id": tag_ids[0], "rubric": tag_ids[0]}, "threshold": 0.5})
    return st


def _res(passed, conf=0.9):
    return {"match": passed, "confidence": conf, "evidence": "", "passed": passed}


def test_zip_has_one_subfolder_per_description_and_a_tag_filter(tmp_path):
    st = _multi_storage(tmp_path / "out", ["red_shape", "con"])
    img = lambda c: check_image_bytes(f"http://x/{c}.jpg", "http://x/", _jpeg(c), 10**7)  # noqa: E731
    both = st.save_match(img("red"), 0.9, "", {"red_shape": _res(True, 0.9), "con": _res(True, 0.6)})[0]
    only_con = st.save_match(img("blue"), 0.8, "", {"red_shape": _res(False), "con": _res(True, 0.8)})[0]
    hidden = st.save_match(img("green"), 0.9, "", {"red_shape": _res(True), "con": _res(True)})[0]
    st.entries[-1] = {**hidden, "replaced_by": both["file"]}
    st.write_manifest()

    def names(**kw):
        with zipfile.ZipFile(io.BytesIO(b"".join(st.iter_zip(**kw)))) as zf:
            return sorted(zf.namelist())

    assert names(min_confidence=0.0) == sorted([
        f"red_shape/{both['file']}", f"tag-con/{both['file']}", f"tag-con/{only_con['file']}", "matches.json"])
    # min_confidence applies to each description's own confidence
    assert names(min_confidence=0.7) == sorted([f"red_shape/{both['file']}", f"tag-con/{only_con['file']}", "matches.json"])
    assert names(min_confidence=0.0, tag="con") == sorted([f"tag-con/{both['file']}", f"tag-con/{only_con['file']}", "matches.json"])
    assert hidden["file"] not in " ".join(names(min_confidence=0.0))

    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=TagFake(), browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        z = c.get(f"/api/history/{st.folder.name}/zip", params={"tag": "red_shape"})
        assert z.status_code == 200 and "red_shape" in z.headers["content-disposition"]
        with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
            assert sorted(zf.namelist()) == sorted([f"red_shape/{both['file']}", "matches.json"])
        assert c.get(f"/api/history/{st.folder.name}/zip", params={"tag": "blue"}).status_code == 422
        # review item 6: a tag name with a trailing line break is refused, not matched
        assert c.get(f"/api/history/{st.folder.name}/zip", params={"tag": "con\n"}).status_code == 422
        [item] = c.get("/api/history").json()
        assert item["matches"] == 2  # the hidden one is not counted


def test_all_mode_zip_without_a_tag_uses_the_entry_confidence_like_the_page(tmp_path):
    """Review item 7: in an All-mode run the page's "All" view filters by each match's own (top-level,
    weakest) confidence, so the zip without `tag` does the same, then files it under every description."""
    st = _multi_storage(tmp_path / "out", ["red_shape", "con"], mode="all")
    img = lambda c: check_image_bytes(f"http://x/{c}.jpg", "http://x/", _jpeg(c), 10**7)  # noqa: E731
    strong = st.save_match(img("red"), 0.8, "", {"red_shape": _res(True, 0.9), "con": _res(True, 0.8)})[0]
    weak = st.save_match(img("blue"), 0.6, "", {"red_shape": _res(True, 0.95), "con": _res(True, 0.6)})[0]
    st.write_manifest()

    def names(**kw):
        with zipfile.ZipFile(io.BytesIO(b"".join(st.iter_zip(**kw)))) as zf:
            return sorted(zf.namelist())

    # 0.7: "weak" is out (0.6 overall) although its red_shape confidence (0.95) would pass on its own
    assert names(min_confidence=0.7) == sorted([f"red_shape/{strong['file']}", f"tag-con/{strong['file']}", "matches.json"])
    assert len(names(min_confidence=0.5)) == 5
    # with a tag chosen, that description's own confidence counts, as the page's chip does
    assert names(min_confidence=0.9, tag="red_shape") == sorted(
        [f"red_shape/{strong['file']}", f"red_shape/{weak['file']}", "matches.json"])


def test_tag_names_must_match_in_full():
    """Review item 6: TAG_ID_RE ends in $, which also matches before a trailing line break."""
    from crawler_app.server import TagIn, _attachment

    import pydantic
    import pytest

    with pytest.raises(pydantic.ValidationError):
        TagIn(id="red\n", rubric="red")
    assert TagIn(id="red", rubric="red").id == "red"
    header = _attachment("run_red\r\nX-Evil: 1.zip")
    assert "\r" not in header and "\n" not in header


def test_a_folder_named_for_eight_descriptions_opens_from_history(tmp_path):
    out = tmp_path / "out"
    ids = ["a" * 64] + [f"t{i}" for i in range(7)]
    folder = make_run_dir(out, "https://www.example.com/", run_dir_tag(ids), datetime(2026, 12, 13, 12, 0))
    assert folder.name == f"2026-12-13_1200_example-com_{'a' * 22}-and-7"
    assert _FOLDER_RE.fullmatch(folder.name) and slug(run_dir_tag(ids), 30) == run_dir_tag(ids)
    assert make_run_dir(out, "https://x.com/", run_dir_tag(["red_shape"]), datetime(2026, 12, 13)).name.endswith("_red-shape")
    st = RunStorage(folder, {"format": 2, "status": "done", "started": "2026-12-13T12:00:00",
                             "tags": [{"id": i, "rubric": "r", "threshold": 0.7, "prompt": ""} for i in ids],
                             "tag": {"id": ids[0], "rubric": "r"}, "threshold": 0.7, "mode": "all"})
    st.write_manifest()
    app = create_app(AppSettings(output_dir=out), service=TagFake(), browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        [item] = c.get("/api/history").json()
        assert item["id"] == folder.name and len(item["tags"]) == 8 and item["mode"] == "all"
        assert c.get(f"/api/history/{folder.name}").status_code == 200


# ---- the request -------------------------------------------------------------------------------


def _wait(app, run_id):
    run = app.state.manager.get(run_id)
    for _ in range(300):
        if run.finished:
            return run
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_request_rules_for_descriptions(tmp_path):
    src = _photos(tmp_path)
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=TagFake(), browser=object())
    base = {"folder": str(src), "threshold": 0.8, "near_duplicates": "off"}
    tag = lambda i: {"id": f"t{i}", "rubric": "red"}  # noqa: E731
    with TestClient(app, base_url=LOCAL) as c:
        assert c.post("/api/runs", json={**base, "tags": []}).status_code == 422
        assert c.post("/api/runs", json={**base, "tags": [tag(i) for i in range(9)]}).status_code == 422
        dup = c.post("/api/runs", json={**base, "tags": [tag(1), tag(1)]})
        assert dup.status_code == 422 and "own tag name" in dup.text
        assert c.post("/api/runs", json={**base, "tag": tag(1), "tags": [tag(2)]}).status_code == 422  # not both
        assert c.post("/api/runs", json=base).status_code == 422  # neither
        assert c.post("/api/runs", json={**base, "tags": [tag(1)], "mode": "most"}).status_code == 422
        assert c.post("/api/runs", json={**base, "tags": [tag(1)], "near_duplicates": "some"}).status_code == 422
        assert c.post("/api/runs", json={**base, "tags": [{**tag(1), "threshold": 1.5}]}).status_code == 422
        assert c.post("/api/runs", json={**base, "tags": [{**tag(1), "prompt": "p" * 301}]}).status_code == 422

        # Eight is fine; each without its own threshold gets the run's.
        r = c.post("/api/runs", json={**base, "tags": [tag(i) for i in range(8)], "mode": "all"})
        assert r.status_code == 200
        snap = c.get(f"/api/runs/{r.json()['run_id']}").json()
        assert [t["threshold"] for t in snap["options"]["tags"]] == [0.8] * 8 and snap["options"]["mode"] == "all"
        _wait(app, r.json()["run_id"])

        # The old one-description request still works, and the snapshot has both shapes.
        r = c.post("/api/runs", json={**base, "tag": RED})
        assert r.status_code == 200
        snap = c.get(f"/api/runs/{r.json()['run_id']}").json()
        o = snap["options"]
        assert o["tag_id"] == "red_shape" and o["rubric"] == "red" and o["threshold"] == 0.8
        assert o["tags"] == [{"id": "red_shape", "rubric": "red", "threshold": 0.8, "prompt": ""}]
        assert o["mode"] == "any" and o["near_duplicates"] == "off"
        listed = c.get("/api/runs").json()
        assert listed[-1]["tag"] == "red_shape" and listed[-1]["tags"] == ["red_shape"]
        _wait(app, r.json()["run_id"])


def test_api_default_near_duplicates_is_strict(tmp_path):
    src = _photos(tmp_path)
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=TagFake(), browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        r = c.post("/api/runs", json={"folder": str(src), "tag": RED})
        assert c.get(f"/api/runs/{r.json()['run_id']}").json()["options"]["near_duplicates"] == "strict"
        _wait(app, r.json()["run_id"])


def test_duplicate_run_check_compares_the_set_of_descriptions_and_the_mode(tmp_path):
    src = _photos(tmp_path)
    svc = TagFake()
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=svc, browser=object())
    base = {"folder": str(src), "near_duplicates": "off"}
    with TestClient(app, base_url=LOCAL) as c:
        svc.gate = asyncio.Event()  # classify waits until it is set (on the app's loop, below)
        first = c.post("/api/runs", json={**base, "tags": [RED, LARGE]})
        assert first.status_code == 200
        # Same descriptions in another order, same mode: the same search.
        again = c.post("/api/runs", json={**base, "tags": [LARGE, RED]})
        assert again.status_code == 409
        # Other mode, other set, other rubric: different searches.
        ids = [first.json()["run_id"]]
        for body in ({**base, "tags": [RED, LARGE], "mode": "all"}, {**base, "tags": [RED]},
                     {**base, "tags": [RED, {**LARGE, "rubric": "large and sharp"}]}):
            r = c.post("/api/runs", json=body)
            assert r.status_code == 200, body
            ids.append(r.json()["run_id"])
        # The old single field is the same search as a one-element list.
        assert c.post("/api/runs", json={**base, "tag": RED}).status_code == 409

        async def release():
            svc.gate.set()

        c.portal.call(release)
        for i in ids:
            _wait(app, i)
