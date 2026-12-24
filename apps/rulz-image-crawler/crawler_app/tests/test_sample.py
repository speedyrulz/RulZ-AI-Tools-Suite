"""1.21.0 feature 6: "Test on 20 pictures": an ordinary search that stops after 20, shows every answer and saves
nothing."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from image_detection import DetectionService
from image_detection.config import Settings
from image_detection.llm import LlamaClient
from PIL import Image
from review_support import (
    BLUE, BROKEN, GREEN, LOCAL, RED, TAG, YELLOW, PicFake, make_client, photos, png, settings, sha_of, tree_bytes,
    wait_final, wait_until, write_pic,
)
from test_audit_2026_12b_runs import SITE, Web, _cand, _pages, _until
from test_neardup import encode, photo
from test_signin import HERE, _crawl, _save_signin, _settings, _Site, site_port  # noqa: F401 - site_port: a fixture
from test_thumbs import ICC

import crawler_app.runs as runs_mod
from crawler_app.crawler import ImageCandidate
from crawler_app.library import prints_path
from crawler_app.runs import ENGINE_DOWN_MESSAGE, SAMPLE_SIZE, ByteBudget, Run, RunManager, RunOptions
from crawler_app.server import create_app
from crawler_app.thumbs import SAMPLE_EDGE, sample_thumb

DESC = {"id": "red_shape", "rubric": TAG["rubric"], "prompt": "red shapes"}


def many(folder, n, color=RED):
    """A folder with n different pictures of one colour."""
    for i in range(n):
        write_pic(folder, f"p{i:03}", color, (200 + i, 150))
    return folder


def everything(folder) -> dict:
    """The files of a folder with their bytes, and its subfolders: an empty new one would show too."""
    return {**tree_bytes(folder), **{str(p.relative_to(folder)) + "/": b"" for p in folder.rglob("*") if p.is_dir()}}


def sample(tmp_path, src=None, web=None, svc=None, during=None, status="done", budget=None, app=None, **kw) -> Run:
    """One test, run to its end, of a folder or of the site of _pages. Always: nothing on disk, the byte budget full."""
    where = {"url": SITE, "page_delay_s": 0.0} if src is None else {"url": "", "folder": str(src)}
    run = Run("s1", RunOptions(**{**where, "tags": [dict(TAG, threshold=0.7)], "sample": True, **kw}),
              settings(tmp_path, **(app or {})), svc or PicFake(), web)
    if budget:
        run._budget = ByteBudget(budget)
    out = tmp_path / "out"
    before = everything(out) if out.exists() else None
    run.events = []

    async def go():
        q = run.subscribe()
        run.start()
        if during is not None:
            await asyncio.wait_for(during(run), 20)
        await asyncio.wait_for(run.wait(), 20)
        while not q.empty():
            run.events.append(q.get_nowait())

    asyncio.run(go())
    assert run.status == status, run.message
    assert run.storage is None and run.review is None and run.snapshot()["folder"] is None
    assert (everything(out) if out.exists() else None) == before and not prints_path(run.s).exists()
    assert run._budget.free == run._budget.total and not run._budget._waiters
    return run


def cards(run) -> list[dict]:
    return run.snapshot()["samples"]


# ---- what is shown ---------------------------------------------------------------------------------------------


def test_every_answer_is_shown_yes_or_no_and_nothing_is_saved(tmp_path):
    src = photos(tmp_path, a_red=RED, b_green=GREEN, c_yellow=YELLOW, d_blue=BLUE)
    before = everything(src)
    run = sample(tmp_path, src)
    got = cards(run)
    assert [c["n"] for c in got] == [1, 2, 3, 4]  # as found
    assert [c["sha256"] for c in got] == [sha_of(c) for c in (RED, GREEN, YELLOW, BLUE)]
    assert got[0] == {
        "n": 1, "sha256": sha_of(RED), "url": str(src / "a_red.png"), "page": str(src), "width": 200, "height": 150,
        "error": "", "thumb": True,
        "tags": {"red_shape": {"match": True, "confidence": 0.95, "evidence": "red thing", "passed": True}},
    }
    assert [c["tags"]["red_shape"]["passed"] for c in got] == [True, False, False, False]
    assert got[2]["tags"]["red_shape"] == {"match": True, "confidence": 0.5, "evidence": "yellow maybe", "passed": False}
    assert sorted((e["item"] for e in run.events if e["type"] == "sample"), key=lambda i: i["n"]) == got
    assert not [e for e in run.events if e["type"] in ("match", "folder")]
    assert run.stats["classified"] == 4 and run.stats["matches"] == 0 and run.message == "" and everything(src) == before
    assert not (tmp_path / "out").exists()  # not even made


def test_saved_and_seen_before_make_no_difference_to_a_test(tmp_path):
    opts = RunOptions(url=SITE, sample=True, skip_saved=True, skip_seen_from="x")
    assert opts.skip_saved is False and opts.skip_seen_from is None
    src = photos(tmp_path, red=RED, blue=BLUE)
    real = Run("r1", RunOptions(url="", folder=str(src), tags=[dict(TAG, threshold=0.7)]), settings(tmp_path), PicFake(),
               None)

    async def go():
        real.start()
        await asyncio.wait_for(real.wait(), 20)

    asyncio.run(go())
    assert real.stats["matches"] == 1
    # the helper checks: the output folder as it was, and no fingerprints.json
    for near in ("off", "strict"):
        run = sample(tmp_path, src, skip_saved=True, skip_seen_from=real.storage.folder.name, near_duplicates=near)
        assert len(cards(run)) == 2 and run.stats["already_saved"] == run.stats["seen_before"] == 0


def test_a_skipped_picture_and_a_failed_one_have_a_card_too(tmp_path, monkeypatch):
    monkeypatch.setattr(runs_mod, "SAMPLE_SIZE", 4)

    class Skips(PicFake):
        async def classify(self, images, tags, threshold=None):
            if images[0].id == sha_of(YELLOW):
                return {images[0].id: {"status": "skipped", "cached": False, "message": "short edge"}}
            return await super().classify(images, tags, threshold)

    src = photos(tmp_path, a=RED, b=YELLOW, c=BROKEN, d=BLUE, e=GREEN)
    got = cards(sample(tmp_path, src, svc=Skips()))
    assert [(c["n"], c["error"]) for c in got] == [(1, ""), (2, "too small to check"), (3, "model said nonsense"), (4, "")]
    assert got[1]["tags"] == got[2]["tags"] == {} and all(c["thumb"] for c in got)


def test_a_failed_picture_that_a_copy_puts_right_keeps_its_place_and_gets_its_answer(tmp_path):
    class Once(PicFake):
        async def classify(self, images, tags, threshold=None):
            out = await super().classify(images, tags, threshold)
            if len(self.seen) == 1:
                await asyncio.sleep(0.3)  # the copy comes in meanwhile
                return {images[0].id: {"status": "error", "message": "hiccup"}}
            return out

    src = tmp_path / "photos"
    for name in ("a", "b"):
        write_pic(src, name, RED)
    run = sample(tmp_path, src, svc=Once())
    [card] = cards(run)
    assert card["n"] == 1 and card["error"] == "" and card["tags"]["red_shape"]["passed"]
    assert [e["item"]["error"] for e in run.events if e["type"] == "sample"] == ["hiccup", ""]


def test_a_copy_that_comes_after_the_failure_takes_no_second_place(tmp_path, monkeypatch):
    monkeypatch.setattr(runs_mod, "SAMPLE_SIZE", 2)
    monkeypatch.setattr(runs_mod, "READ_AHEAD", 1)
    src = tmp_path / "photos"
    for name, color in (("a", BROKEN), ("b", BROKEN), ("c", BLUE), ("d", RED)):
        write_pic(src, name, color)
    real = runs_mod._read_local_image

    def slow(path, root, most):
        time.sleep(0.2)  # the first one has failed before its copy is read
        return real(path, root, most)

    monkeypatch.setattr(runs_mod, "_read_local_image", slow)
    svc = PicFake()
    run = sample(tmp_path, src, svc=svc)
    assert svc.seen == [sha_of(BROKEN), sha_of(BROKEN), sha_of(BLUE)]
    assert [(c["n"], c["sha256"]) for c in cards(run)] == [(1, sha_of(BROKEN)), (2, sha_of(BLUE))]


@pytest.mark.parametrize("fail", [lambda data: None, lambda data: (_ for _ in ()).throw(MemoryError())])
def test_no_small_copy_gives_a_card_without_a_picture(tmp_path, monkeypatch, fail):
    monkeypatch.setattr(runs_mod, "sample_thumb", fail)
    run = sample(tmp_path, photos(tmp_path, red=RED))
    [card] = cards(run)
    assert card["thumb"] is False and card["tags"]["red_shape"]["passed"] and run.thumbs == {}


def test_an_inline_picture_has_no_address_on_its_card(tmp_path, monkeypatch):
    url = "data:image/png;base64," + base64.b64encode(png(RED)).decode()
    _pages(monkeypatch, [ImageCandidate(url, SITE)])
    [card] = cards(sample(tmp_path, web=Web({})))
    assert card["url"] == "" and card["page"] == SITE and card["tags"]["red_shape"]["passed"]


# ---- 20 means 20 -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("near", ["off", "strict"])
@pytest.mark.parametrize("n", [SAMPLE_SIZE - 1, SAMPLE_SIZE, SAMPLE_SIZE + 15])
def test_a_folder_test_stops_at_twenty_or_shows_what_there_is(tmp_path, n, near):
    svc = PicFake()
    run = sample(tmp_path, many(tmp_path / "pics", n), svc=svc, near_duplicates=near)
    want = min(n, 20)
    assert [c["n"] for c in cards(run)] == list(range(1, want + 1)) and len(svc.seen) == want
    assert run.stats["images_found"] == want  # the files read ahead are not counted


def test_an_empty_folder_and_a_lower_max_images(tmp_path):
    (tmp_path / "none").mkdir()
    run = sample(tmp_path, tmp_path / "none")
    assert run.message == "No images found in that folder." and cards(run) == []
    assert len(cards(sample(tmp_path, many(tmp_path / "pics", 9), max_images=5))) == 5


@pytest.mark.parametrize("budget", [None, 1])
@pytest.mark.parametrize("near", ["off", "strict"])
def test_the_cap_holds_with_many_workers_and_no_more_pages_are_read(tmp_path, monkeypatch, near, budget):
    names = [f"{i}.png" for i in range(60)]
    _pages(monkeypatch, *([_cand(n) for n in names[i:i + 30]] for i in (0, 30)), [])
    read = []
    real = runs_mod.load_page

    async def load_page(context, url, *a, **kw):
        read.append(url)
        return await real(context, url, *a, **kw)

    monkeypatch.setattr(runs_mod, "load_page", load_page)
    web = Web({SITE + n: png(RED if i % 2 else BLUE, (200 + i, 150)) for i, n in enumerate(names)})
    svc = PicFake()
    began = time.monotonic()
    # 30 s between pages: the test does not sit it out once it has its pictures
    run = sample(tmp_path, web=web, svc=svc, near_duplicates=near, budget=budget, app={"fetch_concurrency": 12},
                 page_delay_s=30.0)
    assert time.monotonic() - began < 15
    assert [c["n"] for c in cards(run)] == list(range(1, 21)) and len(svc.seen) == len(set(svc.seen)) == 20
    assert read == [SITE] and run.message == ""


def test_a_site_that_asks_to_wait_does_not_hold_up_a_full_test(tmp_path, monkeypatch):
    slow = "https://slow.example/x.png"
    names = [f"{i}.png" for i in range(20)]
    _pages(monkeypatch, [ImageCandidate(slow, SITE), *(_cand(n) for n in names)])
    web = Web({slow: 429, **{SITE + n: png(RED, (200 + i, 150)) for i, n in enumerate(names)}})  # 429: 60 s
    run = sample(tmp_path, web=web)
    assert len(cards(run)) == 20 and any("asked us to slow down" in e for e in run.errors)


def test_a_website_that_runs_out_first(tmp_path, monkeypatch):
    _pages(monkeypatch, [_cand("a.png"), _cand("gone.png")], [_cand("b.png")])
    run = sample(tmp_path, web=Web({SITE + "a.png": png(RED), SITE + "b.png": png(BLUE)}))
    assert [c["url"] for c in cards(run)] == [SITE + "a.png", SITE + "b.png"]
    assert run.stats["fetch_errors"] == 1  # it never got a place: under Problems, no card
    _pages(monkeypatch, [])
    assert cards(sample(tmp_path, web=Web({}))) == []


def test_near_duplicates_and_small_pictures_take_no_place(tmp_path, monkeypatch):
    monkeypatch.setattr(runs_mod, "SAMPLE_SIZE", 3)
    src = tmp_path / "pics"
    src.mkdir()
    for i in range(6):
        big = photo(i)
        (src / f"{i}a.jpg").write_bytes(encode(big))
        (src / f"{i}b.jpg").write_bytes(encode(big.resize((600, 450))))
        write_pic(src, f"{i}c", RED, (40, 40 + i))
    svc = PicFake()
    run = sample(tmp_path, src, svc=svc, near_duplicates="strict")
    assert [Path(c["url"]).name for c in cards(run)] == ["0a.jpg", "1a.jpg", "2a.jpg"] and len(svc.seen) == 3
    assert run.stats["near_duplicates"] == 2 and run.stats["skipped"] == 2


# ---- cancel, pause, a model that is down -----------------------------------------------------------------------


@pytest.mark.parametrize("web", [False, True])
def test_cancel_keeps_the_answers_there_are(tmp_path, monkeypatch, web):
    names = [f"{i}.png" for i in range(40)]
    _pages(monkeypatch, [_cand(n) for n in names])
    site = Web({SITE + n: png(RED, (200 + i, 150)) for i, n in enumerate(names)}) if web else None
    svc = PicFake()

    async def during(run):
        await _until(lambda: len(run.samples) >= 3)
        svc.gate = asyncio.Event()
        await asyncio.sleep(0.1)  # the queue fills up behind the pictures that wait for the model
        run.cancel()

    real = svc.classify

    async def slow(*a, **kw):
        await asyncio.sleep(0.02)
        return await real(*a, **kw)

    svc.classify = slow
    run = sample(tmp_path, None if web else many(tmp_path / "pics", 40), site, svc, during, "cancelled")
    assert 3 <= len(cards(run)) <= 20 and all(c["tags"] for c in cards(run)) and run.message == "Cancelled."


def test_cancel_at_any_moment_gives_every_share_back(tmp_path, monkeypatch):
    """Of a search too: a Cancel can land on a picture that waits in the queue, or in a task that has not begun."""
    names = [f"{i}.png" for i in range(30)]
    _pages(monkeypatch, [_cand(n) for n in names])
    files = {SITE + n: png(RED, (200 + i, 150)) for i, n in enumerate(names)}

    async def one(run, when):
        run.start()
        await asyncio.sleep(0)
        await when(run)
        run.cancel()
        await asyncio.wait_for(run.wait(), 20)
        assert run.finished and run._budget.free == run._budget.total and not run._budget._waiters

    def at(n):
        async def when(run):
            await _until(lambda: run.stats["images_fetched"] >= n % 25)
            for _ in range(n // 25):
                await asyncio.sleep(0)
        return when

    for sampling in (True, False):
        for n in range(75):
            svc = PicFake()
            run = Run("c1", RunOptions(url=SITE, tags=[dict(TAG, threshold=0.7)], sample=sampling),
                      settings(tmp_path, fetch_concurrency=8, classify_in_flight=2), svc, Web(files))

            async def go():
                svc.gate = asyncio.Event()
                if n % 2:
                    svc.gate.set()
                await one(run, at(n if n % 2 else n // 25 * 25 + n % 6))

            asyncio.run(go())


def test_pause_and_resume_in_the_middle(tmp_path):
    svc = PicFake()

    async def during(run):
        svc.gate = asyncio.Event()
        await _until(lambda: svc.seen or run.stats["images_fetched"] >= 4)
        run.pause()
        svc.gate.set()
        await asyncio.sleep(0.3)
        assert run.status == "paused" and len(run.samples) < 20
        run.resume()

    assert len(cards(sample(tmp_path, many(tmp_path / "pics", 30), svc=svc, during=during))) == 20


def test_the_model_going_down_pauses_a_test_and_resume_goes_on(tmp_path):
    svc = PicFake()
    svc.down = True

    async def during(run):
        await _until(lambda: run.status == "paused")
        assert run.message == ENGINE_DOWN_MESSAGE and not run.samples
        svc.down = False
        run.resume()

    run = sample(tmp_path, many(tmp_path / "pics", 25), svc=svc, during=during)
    assert len(cards(run)) == 20 and not any(c["error"] for c in cards(run))


# ---- the engine's cache ----------------------------------------------------------------------------------------


def test_the_search_after_a_test_asks_the_model_nothing_for_those_pictures(tmp_path):
    asked = []

    def llama(request):
        if request.url.path == "/props":
            return httpx.Response(200, json={"model_path": "C:/models/Test-Q8_0.gguf"})
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(200, json={"status": "ok"})
        ids = json.loads(request.content)["response_format"]["json_schema"]["schema"]["properties"]["results"]["required"]
        asked.append(ids)
        found = {t: {"match": True, "confidence": 0.9, "evidence": "yes"} for t in ids}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"results": found})},
                                                      "finish_reason": "stop"}]})

    src = many(tmp_path / "pics", 23)

    def service():
        s = Settings(cache_path=tmp_path / "cache.sqlite3", llama_url="http://llama")
        client = LlamaClient(s, httpx.AsyncClient(transport=httpx.MockTransport(llama)))
        return DetectionService(s, llama=client)

    async def go(sampling):
        svc = service()
        run = Run("e1", RunOptions(url="", folder=str(src), tags=[dict(TAG, threshold=0.7)], sample=sampling),
                  settings(tmp_path), svc, None)
        run.start()
        await asyncio.wait_for(run.wait(), 30)
        assert run.status == "done" and svc.decode_gate.free == svc.decode_gate.total
        await svc.aclose()
        return run

    test = asyncio.run(go(True))
    assert len(asked) == len(cards(test)) == len(test.thumbs) == 20 and not (tmp_path / "out").exists()
    asked.clear()
    search = asyncio.run(go(False))
    assert len(asked) == 3 and search.stats["cached"] == 20 and search.stats["matches"] == 23


# ---- the app ---------------------------------------------------------------------------------------------------


def _body(src, **kw):
    return {"folder": str(src), "tag": DESC, "threshold": 0.7, **kw}


def test_the_routes_and_that_a_test_is_kept_nowhere(tmp_path):
    src = photos(tmp_path, a_red=RED, b_blue=BLUE)
    with make_client(tmp_path, PicFake()) as c:
        r = c.post("/api/test", json=_body(src, skip_saved=True))
        assert r.status_code == 200 and list(r.json()) == ["run_id"]
        rid = r.json()["run_id"]
        run = wait_final(c, rid)
        assert run["status"] == "done" and run["options"]["sample"] is True and run["options"]["skip_saved"] is False
        assert run["folder"] is None and run["matches"] == [] and [s["n"] for s in run["samples"]] == [1, 2]
        [row] = c.get("/api/runs").json()
        assert row["id"] == rid and row["sample"] is True and row["matches"] == 0
        # the event stream of a finished test: the snapshot has all of it
        text = c.get(f"/api/runs/{rid}/events").text
        assert text.startswith("event: snapshot") and sha_of(BLUE) in text

        pic = c.get(f"/api/runs/{rid}/samples/{sha_of(RED)}")
        assert pic.status_code == 200 and pic.headers["content-type"] == "image/jpeg"
        assert pic.headers["cache-control"] == "no-store"
        assert Image.open(io.BytesIO(pic.content)).size == (200, 150)
        for bad in ("0" * 64, "..%2f..%2fqueue.json", "a_red.png"):
            assert c.get(f"/api/runs/{rid}/samples/{bad}").status_code == 404
        assert c.get(f"/api/runs/nope/samples/{sha_of(RED)}").status_code == 404
        assert c.get(f"/api/runs/{rid}/zip").status_code == 409
        assert c.get(f"/api/runs/{rid}/files/a_red.png").status_code == 404

        # not in the queue, the history, or among what can be run again
        assert c.get("/api/queue").json()["items"] == [] and c.get("/api/history").json() == []
        assert not (tmp_path / "queue.json").exists() and not (tmp_path / "checklists.json").exists()
        assert not list((tmp_path / "out").rglob("*")) and not (tmp_path / "fingerprints.json").exists()

        # the search itself after it, which is no test whatever it is sent
        real = wait_final(c, c.post("/api/runs", json=_body(src, sample=True)).json()["run_id"])
        assert real["options"]["sample"] is False and real["samples"] == [] and real["folder"]
        assert real["stats"]["matches"] == 1
        [item] = c.get("/api/history").json()
        doc = json.loads((tmp_path / "out" / item["id"] / "matches.json").read_text("utf-8"))
        assert doc["options"]["sample"] is False and "samples" not in doc
        # one damaged or edited by hand to say it was a test starts a search too
        doc["options"]["sample"] = True
        (tmp_path / "out" / item["id"] / "matches.json").write_text(json.dumps(doc), "utf-8")
        again = c.post(f"/api/history/{item['id']}/rerun-new")
        assert wait_final(c, again.json()["run_id"])["options"]["sample"] is False
        c.post("/api/queue/pause")
        c.post("/api/queue", json=_body(src, sample=True))
        assert "sample" not in json.loads((tmp_path / "queue.json").read_text("utf-8"))["items"][0]["request"]


def test_a_test_and_a_search_of_one_place_are_two_things_and_the_queue_waits_for_both(tmp_path):
    svc = PicFake()
    src = photos(tmp_path, red=RED)
    with make_client(tmp_path, svc) as c:
        svc.gate = asyncio.Event()
        test = c.post("/api/test", json=_body(src)).json()["run_id"]
        again = c.post("/api/test", json=_body(src))
        assert again.status_code == 409 and again.json()["detail"] == "This test is already running."
        real = c.post("/api/runs", json=_body(src))
        assert real.status_code == 200
        assert c.post("/api/runs", json=_body(src)).json()["detail"] == "This search is already running."
        assert c.get("/_rulz/status").json()["busy"] is True
        assert c.post(f"/api/runs/{real.json()['run_id']}/cancel").json() == {"status": "cancelled"}
        c.post("/api/queue", json=_body(src))
        time.sleep(0.4)
        assert [i["state"] for i in c.get("/api/queue").json()["items"]] == ["waiting"]  # for the test
        c.portal.call(svc.gate.set)
        wait_final(c, test)
        wait_until(lambda: [i["state"] for i in c.get("/api/queue").json()["items"]] == ["done"], what="the queue goes on")


def test_a_bad_request_a_missing_folder_and_a_model_that_is_down(tmp_path):
    svc = PicFake()
    with make_client(tmp_path, svc) as c:
        assert c.post("/api/test", json={"tag": DESC}).status_code == 422
        assert c.post("/api/test", json=_body(tmp_path / "nowhere")).status_code == 422
        svc.down = True
        assert c.post("/api/test", json=_body(photos(tmp_path, red=RED))).status_code == 503
        assert c.get("/api/runs").json() == []


def test_only_the_last_finished_test_is_kept_and_none_pushes_a_search_out(tmp_path):
    src = photos(tmp_path, red=RED)

    async def go():
        mgr = RunManager(settings(tmp_path), PicFake(), None)

        async def one(sampling):
            run = mgr.create(RunOptions(url="", folder=str(src), tags=[dict(TAG, threshold=0.7)], sample=sampling))
            await asyncio.wait_for(run.wait(), 20)
            return run.id

        searches = [await one(False) for _ in range(mgr.KEEP_FINISHED)]
        tests = [await one(True) for _ in range(4)]
        mgr._prune()
        assert list(mgr.runs) == searches + tests[-1:]
        newest = await one(False)
        mgr._prune()
        assert list(mgr.runs) == searches[1:] + tests[-1:] + [newest]

    asyncio.run(go())


def test_a_foreign_host_or_page_gets_nothing(tmp_path):
    src = photos(tmp_path, red=RED)
    with make_client(tmp_path, PicFake()) as c:
        rid = c.post("/api/test", json=_body(src)).json()["run_id"]
        wait_final(c, rid)
        pic = f"/api/runs/{rid}/samples/{sha_of(RED)}"
        assert c.get(pic).status_code == 200
        assert c.get(pic, headers={"host": "evil.example"}).status_code == 403
        assert c.post("/api/test", json=_body(src), headers={"host": "evil.example"}).status_code == 403
        assert c.post("/api/test", json=_body(src), headers={"origin": "https://evil.example"}).status_code == 403
        assert len(c.get("/api/runs").json()) == 1


# ---- with a saved sign-in --------------------------------------------------------------------------------------


def test_a_test_with_a_sign_in_is_this_pc_only(tmp_path, fake_service):
    s = _settings(tmp_path)
    _save_signin(s.sessions_dir, "http://localhost/")
    app = create_app(s, service=fake_service, browser=object(), allowed_hosts=["*"])
    body = {"url": "http://localhost/", "tags": [DESC], "use_signin": True}
    with TestClient(app, base_url=LOCAL) as far:  # client address "testclient": not this PC
        for kw, c in [
            ({}, far),
            ({"headers": {"x-forwarded-for": "10.0.0.5"}}, TestClient(app, base_url=LOCAL, client=HERE)),
            ({}, TestClient(app, base_url="http://phone.lan:8000", client=HERE)),
        ]:
            assert c.post("/api/test", json=body, **kw).status_code == 403
        assert far.get("/api/runs").json() == []


def test_a_signed_in_test_asks_for_nothing_risky(tmp_path, fake_service, site_port):  # noqa: F811
    url = f"http://localhost:{site_port}/"
    _save_signin(tmp_path / "sessions", url)
    _Site.hits.clear()
    run = asyncio.run(_crawl(tmp_path, fake_service, url, use_signin=True, sample=True))
    assert run.status == "done" and run.storage is None, run.message
    assert sorted(c["url"].rsplit("/", 1)[-1] for c in cards(run)) == ["red1.jpg", "red3.jpg"]
    assert not [h for h in _Site.hits if h.startswith(("/logout", "/account", "/settings"))]
    assert not run.s.output_dir.exists() or not list(run.s.output_dir.iterdir())


def test_a_real_page_through_the_app(tmp_path, fake_service, site_url):
    with TestClient(create_app(settings(tmp_path), service=fake_service), base_url=LOCAL) as c:
        rid = c.post("/api/test", json={"url": site_url, "tag": DESC, "page_delay_s": 0,
                                         "near_duplicates": "off"}).json()["run_id"]
        run = wait_final(c, rid, 60)
        assert run["status"] == "done" and run["stats"]["pages_crawled"] == 3, run["message"]
        assert len(run["samples"]) == run["stats"]["images_fetched"] == 11
        passed = {s["url"].rsplit("/", 1)[-1]: s["tags"]["red_shape"]["passed"] for s in run["samples"] if s["tags"]}
        assert passed["blue-square.jpg"] is False and passed["bg-red-circle.jpg"] is True
        assert all(s["page"].startswith(site_url) for s in run["samples"])
        assert not list((tmp_path / "out").rglob("*"))


# ---- the small copies ------------------------------------------------------------------------------------------


def _open(data):
    return Image.open(io.BytesIO(data))


def _save(im, fmt, **kw):
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "GIF"])
def test_a_small_copy_of_any_kind(fmt):
    got = _open(sample_thumb(_save(Image.new("RGB", (3000, 1500), "red"), fmt)))
    assert got.format == "JPEG" and got.size == (SAMPLE_EDGE, 200) and got.convert("RGB").getpixel((5, 5))[0] > 240
    small = _open(sample_thumb(_save(Image.new("RGB", (120, 90), "red"), fmt)))
    assert small.size == (120, 90)  # never made larger


def test_a_small_copy_is_upright_without_metadata_and_keeps_its_colours():
    im = Image.new("RGB", (1200, 800), "blue")
    im.paste("red", (0, 0, 600, 800))  # stored left half: the top once it is turned
    exif = Image.Exif()
    exif[0x0112], exif[0x010F] = 6, "Camera"
    got = _open(sample_thumb(_save(im, "JPEG", exif=exif, icc_profile=ICC, comment=b"private")))
    assert got.size == (267, 400) and got.info["icc_profile"] == ICC and not got.getexif() and "comment" not in got.info
    assert got.getpixel((130, 40))[0] > 200 and got.getpixel((130, 360))[2] > 200


def test_see_through_parts_are_white_and_odd_kinds_are_read():
    clear = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
    clear.paste((255, 0, 0, 255), (0, 0, 300, 600))
    for fmt in ("PNG", "WEBP"):
        got = _open(sample_thumb(_save(clear, fmt)))
        assert got.getpixel((350, 200)) == (255, 255, 255) and got.getpixel((50, 200))[0] > 240
    grey = _open(sample_thumb(_save(Image.new("I;16", (500, 500), 128 * 256), "PNG")))
    assert abs(grey.getpixel((9, 9)) - 128) < 3  # not clipped to white
    assert _open(sample_thumb(_save(Image.new("CMYK", (500, 500), (0, 255, 255, 0)), "JPEG"))).mode == "RGB"


def test_damaged_exif_does_not_cost_the_small_copy():
    got = _open(sample_thumb(_save(Image.new("RGB", (900, 600), "red"), "JPEG", exif=b"Exif\0\0garbage!!")))
    assert got.size == (400, 267)


def test_no_small_copy_of_a_damaged_file():
    whole = _save(photo(1), "PNG")
    assert sample_thumb(b"") is None and sample_thumb(b"not a picture") is None and sample_thumb(whole[:5000]) is None
