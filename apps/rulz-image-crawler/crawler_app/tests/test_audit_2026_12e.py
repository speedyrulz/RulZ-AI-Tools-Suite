"""Audit 2026-12 (fifth round): how a page that grows is read, a Chromium that does not start or stops, and the zip of a
search. Each test failed in 1.22.0."""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import zipfile
from collections import Counter

import playwright.async_api
import pytest
from fastapi.testclient import TestClient
from playwright.async_api import async_playwright
from review_support import LOCAL, RED, TAG, PicFake, make_client, photos, run_folder, settings, wait_final, wait_until
from test_load_more import SPACER, Site, _img, look

import crawler_app.crawler as crawler_mod
from crawler_app.crawler import Collected, LoadMore, load_page
from crawler_app.runs import BROWSER_DOWN_MESSAGE, BROWSER_STOPPED_MESSAGE, RunManager, RunOptions
from crawler_app.server import create_app

SEARCH = {"tags": [dict(TAG, threshold=0.7)], "max_pages": 1, "page_delay_s": 0.0}


# ---- Press Load more: reading what a page shows ----------------------------------------------------------------------

# Pages that have changed how JSON is written: old Prototype.js, one of their own, none at all.
ODD_JSON = ["Array.prototype.toJSON = function () { return '[' + this.length + ']'; }",
            "Object.prototype.toJSON = () => 'x'", "JSON.stringify = () => undefined", "window.JSON = undefined"]


def test_a_look_at_a_page_is_sent_as_one_text_and_says_the_same_as_before():
    """Playwright takes longer the more values there are: 0.4 s for 300 pictures, a few hundredths for one text."""
    body = "".join(
        f'<a href="/full/{n}.jpg?a=&quot;\u00e9\u2028&quot;"><img data-src="/t/{n}.jpg" src="/t/{n}.jpg" alt=x></a>'
        f'<div data-full="/f{n}.jpg" style="background:url(/b{n}.jpg);height:50.3px"></div>' for n in range(9))

    async def go():
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            context = await browser.new_context(service_workers="block")
            page = await context.new_page()
            looks = []
            for odd in ["", *ODD_JSON]:
                await page.goto(site.root + "/")
                await page.evaluate(f"() => {{ {odd} }}")
                looks.append((await page.evaluate(crawler_mod.SNAPSHOT_JS))["raw"])
            pages = [await load_page(context, site.root + f"/{n}", 20, 0, load_more=LoadMore())
                     for n in range(len(ODD_JSON) + 1)]
            await browser.close()
            return looks, pages

    odd_pages = {f"/{n}": f"<script>{odd}</script>{body}" for n, odd in enumerate(["", *ODD_JSON])}
    with Site({"/": body, **odd_pages}) as site:
        (text, *plain), (usual, *others) = asyncio.run(go())
    assert isinstance(text, str) and len(json.loads(text)["imgs"]) == 9
    assert [json.loads(text)] * len(ODD_JSON) == plain
    assert len(usual.images) == 18 and [p.images for p in others] == [
        [type(c)(**{**vars(c), "page": p.url}) for c in usual.images] for p in others]


def test_what_a_page_showed_is_put_together_once_for_each_look(monkeypatch):
    """After each press it was read three times over, and every address of the page worked out anew each time: half the
    time a long gallery took."""
    calls, reads = Counter(), []
    real, normalize = crawler_mod.extract_candidates, crawler_mod.normalize_image_url
    monkeypatch.setattr(crawler_mod, "extract_candidates", lambda *a: reads.append(a) or real(*a))
    monkeypatch.setattr(crawler_mod, "normalize_image_url", lambda *a: calls.update([a]) or normalize(*a))
    # a resized copy and a link: the guesses at a full-size original are put together from both
    imgs = [_img(f"/p{n}-300x200.jpg", link=f"https://s.com/full{n}.jpg", el=n, y=n) for n in range(12)]
    found, answers = Collected(), []
    for n in range(1, 13):
        found.add(look(*imgs[:n], _img(SPACER, el=99)))
        answers.append(found.read("https://s.com/"))
        before = len(reads)
        answers[-1][0].append(None)  # the answer is the caller's own
        assert found.read("https://s.com/")[0] == answers[-1][0][:-1] and len(reads) == before
    assert found.read("https://s.com/", False)[0] != found.read("https://s.com/")[0]  # asked something else
    found.baseline = found.last
    assert len(found.read("https://s.com/")[0]) == 12 + 1 and len(reads) > before  # the baseline is a part of it
    assert max(calls.values()) <= 4, calls.most_common(3)

    monkeypatch.undo()
    want = [tuple(f"https://s.com/{u}.jpg" for u in (f"p{n}", f"full{n}", f"p{n}-300x200")) for n in range(12)]
    assert [[c.urls for c in a[0][:-1]] for a in answers] == [[*want[:n], (SPACER,)] for n in range(1, 13)]


# ---- Chromium does not start -----------------------------------------------------------------------------------------


def _no_chromium(monkeypatch, tmp_path):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "no browsers"))


def _no_playwright(monkeypatch, tmp_path):
    class Gone:
        async def start(self):
            raise FileNotFoundError(2, "No such file or directory", "node.exe")

    monkeypatch.setenv("NO_DRIVER", "1")
    real = playwright.async_api.async_playwright
    monkeypatch.setattr(playwright.async_api, "async_playwright",
                        lambda: Gone() if "NO_DRIVER" in os.environ else real())


@pytest.mark.parametrize("missing", [_no_chromium, _no_playwright])
def test_without_chromium_the_app_starts_and_only_a_website_search_says_so(tmp_path, missing):
    """It ended at the start, although a folder scan and the past searches need no browser; in an app that was open
    already, Start said only "HTTP 500". The next search tries again."""
    src = photos(tmp_path, a=RED)
    with Site({"/": "<img src=/i1.png>"}) as site, pytest.MonkeyPatch.context() as now:
        missing(now, tmp_path)
        with TestClient(create_app(settings(tmp_path), service=PicFake()), base_url=LOCAL) as c:
            scan = c.post("/api/runs", json={"folder": str(src), **SEARCH})
            assert wait_final(c, scan.json()["run_id"])["stats"]["matches"] == 1
            assert [r["matches"] for r in c.get("/api/history").json()] == [1]
            web = {"url": site.root + "/", **SEARCH}
            for path in ("/api/runs", "/api/test"):
                answer = c.post(path, json=web)
                assert (answer.status_code, answer.json()) == (500, {"detail": BROWSER_DOWN_MESSAGE})
            assert c.post("/api/queue", json=web).status_code == 200
            item = wait_until(lambda: next((i for i in c.get("/api/queue").json()["items"] if i["error"]), None))
            assert (item["state"], item["error"]) == ("failed", BROWSER_DOWN_MESSAGE)

            now.undo()  # repaired while the app was open
            again = c.post("/api/runs", json=web)
            assert wait_final(c, again.json()["run_id"])["stats"]["matches"] == 1


# ---- Chromium stops in the middle ------------------------------------------------------------------------------------


@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("moment", ["between two pages", "while the last page loads", "while pictures are downloaded"])
def test_a_search_whose_chromium_stops_says_so_and_is_not_done(tmp_path, moment, sample):
    """It showed Playwright's own words. While the last page or the pictures were loaded, it was "Done", with an error
    for each picture that was still to come."""
    held = {"while the last page loads": ["/last"],
            "while pictures are downloaded": [f"/i{n}.png" for n in range(1, 40)]}
    pages = {"/": '<img src=/i0.png><a href="/last">next</a>', "/last": "x",
             "/many": "".join(f'<a href="/i{n}.png">{n}</a>' for n in range(40))}
    start = "/many" if moment == "while pictures are downloaded" else "/"

    async def go():
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            session = await browser.new_browser_cdp_session()
            processes = (await session.send("SystemInfo.getProcessInfo"))["processInfo"]
            (chromium,) = (p["id"] for p in processes if p["type"] == "browser")
            mgr = RunManager(settings(tmp_path), PicFake(), browser)
            run = mgr.create(RunOptions(url=site.root + start, sample=sample, **{
                **SEARCH, "max_pages": 2, "page_delay_s": 3.0 if moment == "between two pages" else 0.0}))
            async with asyncio.timeout(60):
                while not ((run.stats["matches"] or run.samples) and all(map(site.asked, held.get(moment, [])[:2]))):
                    await asyncio.sleep(0.02)
                os.kill(chromium, getattr(signal, "SIGKILL", signal.SIGTERM))
                await run.wait()
            return run

    with Site(pages, hold=held.get(moment, ())) as site:
        run = asyncio.run(go())
    assert run.status == "failed", (run.status, run.errors)
    assert run.message.startswith(BROWSER_STOPPED_MESSAGE + " "), run.message
    assert ("Start the test again" if sample else '"Run again, new images only"') in run.message
    assert not any("has been closed" in e for e in run.errors)
    if not sample:
        assert len(run.storage.entries) == 1 and json.loads(
            (run.storage.folder / "matches.json").read_text("utf-8"))["status"] == "failed"


# ---- the zip of a search ---------------------------------------------------------------------------------------------


def test_a_picture_with_a_date_before_1980_does_not_cut_off_the_zip(tmp_path):
    """A restored or copied output folder can have such files; a zip cannot hold the date."""
    run = run_folder(tmp_path, PicFake(), photos(tmp_path, a=RED, b=(254, 0, 0)))
    (file,) = {e["file"] for e in run.storage.entries}
    os.utime(run.storage.folder / file, (0, 0))
    with make_client(tmp_path, PicFake()) as c:
        got = c.get(f"/api/history/{run.storage.folder.name}/zip")
    with zipfile.ZipFile(io.BytesIO(got.content)) as z:
        assert z.testzip() is None and sorted(z.namelist()) == sorted([file, "matches.json"])
        assert z.getinfo(file).date_time[0] == 1980
