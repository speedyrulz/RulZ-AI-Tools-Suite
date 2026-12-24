"""Optimization audit of 2026-12: work that was done over and over, and memory that was kept for nothing. Each test
counts the work (never the time) and checks that the result is what it was."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random

import pytest
from playwright.async_api import async_playwright
from review_support import GREEN, RED, TAG, YELLOW, PicFake, make_client, photos, run_folder, wait_final
from test_audit_2026_12b_server import Api, _past, _review_of, web  # noqa: F401 - web is a fixture
from test_robustness import _html, _jpeg, _serve

from crawler_app import review, server, storage
from crawler_app.config import AppSettings
from crawler_app.crawler import EXTRACT_JS
from crawler_app.fetcher import FetchedImage
from crawler_app.neardup import Fingerprint, near
from crawler_app.runs import Run, RunOptions
from crawler_app.seen import load_seen
from crawler_app.signin import SigninManager
from crawler_app.storage import RunStorage


# ---- saving matches --------------------------------------------------------------------------------------------------


def _saves(count: int):
    """(picture, fingerprint, tags) of `count` made-up matches, many of them copies of each other at other sizes."""
    rnd = random.Random(7)
    bases = [rnd.getrandbits(64) for _ in range(12)]
    for n in range(count):
        side = rnd.choice([200, 400, 800])
        h = rnd.choice(bases) ^ (1 << rnd.randrange(64))
        sha = hashlib.sha256(b"%d" % n).hexdigest()
        img = FetchedImage(f"https://e.com/{n}.png", "https://e.com/", b"%d" % n, "png", "image/png", sha, side, side)
        tags = {t: {"match": True, "confidence": 0.9, "passed": rnd.random() < 0.8, "evidence": ""} for t in ("a", "b")}
        yield img, (Fingerprint(h, side, side) if n % 9 else None), tags


def _storage(root) -> RunStorage:
    root.mkdir(exist_ok=True)
    return RunStorage(root, {"start_url": "https://e.com/", "mode": "any",
                             "tags": [dict(TAG, id=t, threshold=0.7) for t in ("a", "b")]})


def test_saving_compares_with_each_fingerprint_without_reading_it_again(tmp_path, monkeypatch):
    read = []
    real = Fingerprint.from_json.__func__
    monkeypatch.setattr(Fingerprint, "from_json", classmethod(lambda cls, d: (read.append(1), real(cls, d))[1]))
    st = _storage(tmp_path)
    for img, fp, tags in _saves(120):
        st.save_match(img, 0.9, "", tags, None, fp, 6)
    assert read == []  # was one for every visible match at every save
    hidden = [e for e in st.entries if e.get("replaced_by")]
    assert hidden and st.visible == len(st.entries) - len(hidden)
    # no two visible copies where the larger one passed all that the smaller one did
    shown = [e for e in st.entries if not e.get("replaced_by") and e.get("dhash")]
    passed = lambda e: {t for t, r in e["tags"].items() if r["passed"]}  # noqa: E731
    prints = {e["file"]: real(Fingerprint, e["dhash"]) for e in shown}
    assert not [(a["file"], b["file"]) for a in shown for b in shown
                if a["width"] < b["width"] and passed(a) <= passed(b) and near(prints[a["file"]], prints[b["file"]], 6)]


def test_a_search_read_back_from_disk_hides_the_same_copies(tmp_path):
    straight, back = _storage(tmp_path / "one"), _storage(tmp_path / "two")
    for n, (img, fp, tags) in enumerate(_saves(80)):
        if n == 40:
            back.flush()
            back = RunStorage.load(back.folder)
        a = straight.save_match(img, 0.9, "", tags, None, fp, 6)
        b = back.save_match(img, 0.9, "", tags, None, fp, 6)
        assert [e["file"] for e in a[1]] == [e["file"] for e in b[1]] and a[0]["file"] == b[0]["file"]
    assert [e.get("replaced_by") for e in straight.entries] == [e.get("replaced_by") for e in back.entries]


# ---- a run ---------------------------------------------------------------------------------------------------------


def test_a_finished_run_keeps_its_results_and_not_its_work_lists(tmp_path):
    run = run_folder(tmp_path, PicFake(), photos(tmp_path, a=RED, b=GREEN, c=YELLOW))
    assert run.stats["matches"] == 1 and run.snapshot()["matches"]
    assert not (run._seen_hashes or run._prior_urls or run._prior_sha or run._unfinished or run._guess_of)
    assert not run.seen.urls and not run.seen.sha256
    urls, shas = load_seen(run.storage.folder)  # "new images only" still knows all three
    assert len(shas) == 3


def _site_run(tmp_path, routes, fake, **kw) -> Run:
    """A finished crawl of `routes`."""
    site, port = _serve(routes)
    root = f"http://127.0.0.1:{port}"

    async def go():
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                opts = RunOptions(url=root + "/", tags=[dict(TAG, threshold=0.7)], max_pages=20, page_delay_s=0,
                                  respect_robots=False, **kw)
                run = Run("t1", opts, AppSettings(output_dir=tmp_path / "out", max_scroll_steps=1), fake, browser)
                run.start()
                await asyncio.wait_for(run.wait(), 90)
                return run
            finally:
                await browser.close()

    try:
        return asyncio.run(go())
    finally:
        site.shutdown()


@pytest.mark.parametrize("move", ["location.replace(to)", "history.pushState(0, '', to); document.body.append(img)"])
def test_a_view_opened_by_the_script_of_a_page_already_read_is_kept(tmp_path, move):
    """Skipping a redirect to a page already read, without waiting for its scripts, would lose this picture."""
    script = ("<script>const to = document.cookie.split('to=')[1], img = new Image(); img.src = '/a.jpg';"
              f"if (to) setTimeout(() => {{ {move} }}, 150)</script>")
    routes = {"/": _html('<a href="/p1">x</a>' + script), "/view": _html('<img src="/a.jpg">'),
              "/p1": (302, {"Location": "/", "Set-Cookie": "to=/view"}, b""),
              "/a.jpg": (200, {"Content-Type": "image/jpeg"}, _jpeg("red"))}
    run = _site_run(tmp_path, routes, PicFake())
    assert run.status == "done" and run.stats["images_found"] == 1


def test_a_page_hands_over_each_background_and_link_once():
    big = "data:image/png;base64," + "A" * 5000
    body = (f"<style>i {{ background-image: url({big}) }}</style>" + "<i></i>" * 50
            + '<a href="/a">1</a><a href="/b">2</a><a href="/a">3</a><b style="background-image:url(/z.png)"></b>')

    async def go():
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                page = await browser.new_page()
                await page.set_content(f"<base href='http://e.com/'>{body}")
                return await page.evaluate(EXTRACT_JS)
            finally:
                await browser.close()

    raw = asyncio.run(go())
    assert len(raw["bgs"]) == 2 and big in raw["bgs"][0] and "z.png" in raw["bgs"][1]
    assert [u.rsplit("/", 1)[1] for u in raw["links"]] == ["a", "b"]  # in the page's order


# ---- the sign-in window --------------------------------------------------------------------------------------------


def test_the_sign_in_driver_ends_with_the_sign_in(tmp_path):
    async def headless(pw):
        return await pw.chromium.launch()

    async def go():
        mgr = SigninManager(tmp_path / "sessions", headless)
        for _ in range(2):  # and the next sign-in starts a new one
            await mgr.start("http://127.0.0.1:9/")
            assert mgr._pw is not None
            await mgr.cancel()
            assert mgr._pw is None
        await mgr.aclose()

    asyncio.run(go())


# ---- the server ----------------------------------------------------------------------------------------------------


@pytest.fixture
def past(tmp_path):
    """(client, name, folder) of a finished search with one match and two near-misses."""
    svc = PicFake()
    with make_client(tmp_path, svc) as c:
        src = photos(tmp_path, a=RED, b=GREEN, c=YELLOW)
        run = c.post("/api/runs", json={"folder": str(src), "tags": [dict(TAG, threshold=0.7)]}).json()["run_id"]
        done = wait_final(c, run)
        name = c.get("/api/history").json()[0]["id"]
        yield c, name, tmp_path / "out" / name, done


def test_near_misses_are_read_once_until_the_file_changes(past, monkeypatch):
    c, name, folder, _ = past
    reads, real = [], server.read_near_misses
    monkeypatch.setattr(server, "read_near_misses", lambda f: (reads.append(1), real(f))[1])
    near_misses = c.get(f"/api/history/{name}/review").json()["near_misses"]
    assert len(near_misses) == 2
    for n in near_misses:
        assert c.get(f"/api/history/{name}/near-miss/{n['sha256']}").status_code == 200
    assert c.get(f"/api/history/{name}/near-miss/{'0' * 64}").status_code == 404
    assert len(reads) == 1
    path = folder / review.REVIEW_DIR / review.NEAR_MISSES_FILE
    doc = json.loads(path.read_text(encoding="utf-8"))
    key = next(k for k, v in doc.items() if isinstance(v, list) and len(v) == 2)
    gone = doc[key].pop()
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert len(c.get(f"/api/history/{name}/review").json()["near_misses"]) == 1
    assert c.get(f"/api/history/{name}/near-miss/{gone['sha256']}").status_code == 404
    path.unlink()
    assert c.get(f"/api/history/{name}/review").json()["near_misses"] == []


def test_a_big_answer_is_not_copied_value_by_value_on_the_event_loop(past, monkeypatch):
    import fastapi.routing

    c, name, folder, done = past
    copied, real = [], fastapi.routing.serialize_response

    async def counted(**kw):
        copied.append(1)
        return await real(**kw)

    monkeypatch.setattr(fastapi.routing, "serialize_response", counted)
    doc = c.get(f"/api/history/{name}").json()
    assert doc["id"] == name and doc["folder"] == str(folder) and len(doc["matches"]) == 1
    assert c.get(f"/api/runs/{done['id']}").json()["matches"] == doc["matches"]
    assert set(c.get(f"/api/history/{name}/review").json()) == {
        "near_misses", "near_misses_capped", "capped_message", "labels", "stats"}
    assert copied == []


def test_the_export_estimate_and_the_marks_export_look_up_only_what_they_need(past, monkeypatch):
    c, name, folder, _ = past
    looked, file_path, contained = [], RunStorage.file_path, review.contained
    monkeypatch.setattr(RunStorage, "file_path", lambda *a: (looked.append(1), file_path(*a))[1])
    monkeypatch.setattr(review, "contained", lambda *a: (looked.append(1), contained(*a))[1])
    assert c.post("/api/export/estimate", json={"run": name}).json()["total"] == 1
    assert c.post("/api/export/estimate", json={"run": name, "min_confidence": 0.99}).json()["total"] == 0
    assert c.post("/api/export/estimate", json={"run": name, "tag": "nope"}).status_code == 422
    assert looked == []
    st = RunStorage.load(folder)
    near_misses, _ = review.read_near_misses(folder)
    marks = {TAG["id"]: {near_misses[0]["key"]: True}}
    spec, files = review.export_labels(folder, st.meta, TAG["id"], marks, st.entries, near_misses)
    assert len(files) == 1 and list(spec["images"].values()) == [[TAG["id"]]]
    assert len(looked) <= 1  # the marked one's, not every picture's


# ---- the shared file helpers ---------------------------------------------------------------------------------------


def test_a_file_held_by_a_reader_is_tried_again_and_a_damaged_one_never_replaces_another(tmp_path, monkeypatch):
    tmp, target = tmp_path / "x.part", tmp_path / "x"
    tmp.write_text("new")
    real, fail = storage.os.replace, [PermissionError(), PermissionError()]

    def held(a, b):
        if fail:
            raise fail.pop()
        return real(a, b)

    monkeypatch.setattr(storage.os, "replace", held)
    monkeypatch.setattr(storage.time, "sleep", lambda s: None)
    storage.replace_retrying(tmp, target)
    assert target.read_text() == "new"
    fail += [PermissionError()] * 50
    tmp.write_text("newer")
    with pytest.raises(PermissionError):
        storage.replace_retrying(tmp, target)
    assert target.read_text() == "new" and tmp.exists()
    fail.clear()
    aside = []
    for n in range(3):
        target.write_text(str(n))
        aside.append(storage.move_aside(target))
    assert len(set(aside)) == 3 and [p.read_text() for p in aside] == ["0", "1", "2"]


# ---- the page ------------------------------------------------------------------------------------------------------


def test_the_review_is_not_built_again_when_nothing_changed(web):  # noqa: F811
    api = Api(web)
    _past(api, "one", "two")
    api.answers["POST /api/history/one/labels"] = {"labels": {"a.png": True}}
    web.goto("http://crawler.test/")
    _review_of(web, 0, "One")
    web.click("#rvMatches .mark-right")
    web.wait_for_selector('#rvMatches .mark-right[aria-pressed="true"]')
    web.evaluate("document.querySelector('#rvMatches .card').dataset.mine = '1'")
    web.click("#tabMatches")
    web.click("#tabReview")
    assert web.locator('#rvMatches .card[data-mine="1"] .mark-right[aria-pressed="true"]').count() == 1
    _review_of(web, 1, "Two")  # another search is drawn
    assert web.locator('#rvMatches .card[data-mine="1"]').count() == 0
    _review_of(web, 0, "One")
    assert web.locator("#rvMatches .card").count() == 1


def test_a_mark_that_failed_is_taken_off_a_card_drawn_meanwhile(web):  # noqa: F811
    api = Api(web)
    _past(api, "one")
    doc = api.answers["GET /api/history/one"]
    doc["tags"] = [dict(doc["tags"][0], id=t, prompt=t) for t in ("red", "blue")]
    doc["matches"][0]["tags"]["blue"] = doc["matches"][0]["tags"]["red"]
    api.answers["GET /api/history/one/review"]["labels"] = {}
    api.answers["POST /api/history/one/labels"] = ["hold"]
    web.goto("http://crawler.test/")
    _review_of(web, 0, "One")
    web.click("#rvMatches .mark-wrong")
    route = api.held("POST /api/history/one/labels")
    web.locator("#reviewChips button").nth(1).click()
    web.locator("#reviewChips button").nth(0).click()
    pressed = web.locator('#rvMatches .mark-wrong[aria-pressed="true"]')
    assert pressed.count() == 1
    api.reply(route, (500, {"detail": "disk"}))
    web.wait_for_selector("#reviewError:not(.hidden)")
    assert pressed.count() == 0


@pytest.mark.parametrize("button, box", [("browseBtn", "folderPath"), ("exBrowse", "exTarget")])
def test_both_browse_buttons_fill_their_own_box(web, button, box):  # noqa: F811
    api = Api(web)
    api.answers["POST /api/pick-folder"] = {"folder": "D:\\pics"}
    web.goto("http://crawler.test/")
    web.evaluate("id => document.getElementById(id).click()", button)
    web.wait_for_function("id => document.getElementById(id).value === 'D:\\\\pics'", arg=box)
    web.wait_for_function("id => !document.getElementById(id).disabled", arg=button)
