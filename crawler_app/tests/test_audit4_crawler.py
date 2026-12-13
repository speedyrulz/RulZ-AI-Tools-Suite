"""Fourth audit, crawler and server fixes: typed https is never downgraded, a stale Resume cannot undo a
Pause, vector images do not use the image budget, robots.txt wildcards, a hung page close, scheme flag."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from conftest import _shape
from fastapi.testclient import TestClient
from playwright.async_api import Error as PlaywrightError
from test_fetching import _Context, _Resp
from test_robustness import _crawl_run, _html, _jpeg, _serve

from crawler_app import crawler as crawler_mod
from crawler_app.config import AppSettings
from crawler_app.crawler import PageError, Robots, extract_candidates, load_page
from crawler_app.runs import RunOptions
from crawler_app.server import RunIn, create_app

LOCAL = "http://127.0.0.1:8000"
TAG = {"id": "red_shape", "rubric": "red"}


# ---- B1: only a guessed https:// falls back to http --------------------------------------------------


def test_run_in_knows_whether_the_scheme_was_typed():
    assert RunIn(url="example.com", tag=TAG).scheme_guessed is True
    assert RunIn(url="https://example.com", tag=TAG).scheme_guessed is False
    assert RunIn(url="http://example.com", tag=TAG).scheme_guessed is False
    assert RunIn(url="  example.com  ", tag=TAG).url == "https://example.com/"
    # a client cannot claim it either way
    assert RunIn(url="https://example.com", scheme_guessed=True, tag=TAG).scheme_guessed is False
    assert RunIn(folder="C:/x", tag=TAG).scheme_guessed is False


def _crawl_https_start(tmp_path, fake_service, guessed: bool):
    jpg = {"Content-Type": "image/jpeg"}
    routes = {
        "/index.html": _html('<img src="/img/red.jpg">'),
        "/img/red.jpg": (200, jpg, _jpeg((255, 0, 0))),
    }
    seen: list[tuple[str, str]] = []
    server, port = _serve(routes, seen)  # plain http only: https to it fails at once
    opts = RunOptions(
        url=f"https://127.0.0.1:{port}/index.html", tag_id="red_shape", rubric="red", threshold=0.8,
        page_delay_s=0.0, max_pages=2, max_depth=1, scheme_guessed=guessed,
    )
    try:
        run = asyncio.run(_crawl_run(tmp_path, fake_service, opts))
    finally:
        server.shutdown()
    return run, seen


def test_typed_https_start_page_is_never_retried_over_http(tmp_path, fake_service):
    run, seen = _crawl_https_start(tmp_path, fake_service, guessed=False)
    assert run.stats["pages_failed"] == 1 and run.stats["pages_crawled"] == 0
    assert not any("retrying over http" in e for e in run.errors)
    assert seen == []  # nothing reached the server in clear text


def test_guessed_https_start_page_still_falls_back_to_http(tmp_path, fake_service):
    run, seen = _crawl_https_start(tmp_path, fake_service, guessed=True)
    assert any("retrying over http" in e for e in run.errors)
    assert run.stats["pages_crawled"] == 1 and [m["url"].rsplit("/", 1)[1] for m in run.matches] == ["red.jpg"]


# ---- B2: a Resume whose health check was still running cannot undo a later Pause ---------------------


def test_stale_resume_does_not_undo_a_pause_pressed_during_its_health_check(tmp_path, fake_service):
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "red-a.jpg", "circle", "red")
    hold_classify, hold_health = threading.Event(), threading.Event()
    real_health, real_classify = fake_service.health, fake_service.classify
    health_started = threading.Event()

    async def health():
        if hold_health.is_set():
            health_started.set()
            while hold_health.is_set():
                await asyncio.sleep(0.01)
        return await real_health()

    async def classify(images, tags, threshold=None):
        while not hold_classify.is_set():
            await asyncio.sleep(0.01)
        return await real_classify(images, tags, threshold)

    fake_service.health, fake_service.classify = health, classify
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        rid = c.post("/api/runs", json={"folder": str(src), "tag": TAG, "threshold": 0.8}).json()["run_id"]
        assert c.post(f"/api/runs/{rid}/pause").json()["status"] == "paused"
        hold_health.set()
        answer: dict = {}
        t = threading.Thread(target=lambda: answer.update(c.post(f"/api/runs/{rid}/resume").json()))
        t.start()
        assert health_started.wait(10)
        assert c.post(f"/api/runs/{rid}/pause").json()["status"] == "paused"  # pressed while the health check runs
        hold_health.clear()
        t.join(10)
        run = app.state.manager.runs[rid]
        assert answer["status"] == "paused" and run.status == "paused" and not run._resume.is_set()
        # a plain Resume afterwards still works
        assert c.post(f"/api/runs/{rid}/resume").json()["status"] == "running"
        hold_classify.set()
        deadline = time.monotonic() + 20
        while run.status not in ("done", "failed", "cancelled") and time.monotonic() < deadline:
            time.sleep(0.05)
        assert run.status == "done"


# ---- S2: vector images never become candidates --------------------------------------------------------


def _raw(imgs=(), bgs=(), og=()):
    return {"base": "https://s.com/", "imgs": list(imgs), "bgs": list(bgs), "og": list(og), "links": []}


def test_svg_images_are_not_candidates_but_ico_and_raster_are():
    img = lambda **kw: {"src": None, "current": None, "srcset": None, "dsrc": None, "dsrcset": None, "nw": 0, "nh": 0, "pic": [], "link": None, **kw}  # noqa: E731
    raw = _raw(
        imgs=[
            img(src="/a.svg"),
            img(src="/b.SVG?v=2"),
            img(src="/c.svgz"),
            img(src="data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg'/>"),
            img(src="data:image/SVG+xml;base64,PHN2Zz48L3N2Zz4="),
            img(src="/favicon.ico"),
            img(src="/photo.jpg", link="/big.svg"),
        ],
        bgs=['url("/bg.svg")', 'url("/bg.jpg")'],
        og=["/og.svg", "/og.png"],
    )
    cands, _ = extract_candidates(raw, "https://s.com/")
    urls = [c.url for c in cands]
    assert urls == ["https://s.com/favicon.ico", "https://s.com/photo.jpg", "https://s.com/bg.jpg", "https://s.com/og.png"]
    assert all("big.svg" not in u for c in cands for u in c.urls)


def test_a_picked_svg_gives_way_to_the_raster_copy_the_browser_showed():
    raw = _raw(imgs=[{
        "src": "/shown.png", "current": "/shown.png", "srcset": "/vec.svg 2x", "dsrc": None, "dsrcset": None,
        "nw": 300, "nh": 200, "pic": [], "link": None,
    }])
    cands, _ = extract_candidates(raw, "https://s.com/")
    assert [c.url for c in cands] == ["https://s.com/shown.png"]


def test_svgs_do_not_use_up_max_images(tmp_path, fake_service):
    svgs = "".join(f'<img src="/icons/i{i}.svg">' for i in range(6))
    routes = {
        "/index.html": _html(svgs + '<img src="/img/red.jpg">'),
        "/img/red.jpg": (200, {"Content-Type": "image/jpeg"}, _jpeg((255, 0, 0))),
        **{f"/icons/i{i}.svg": (200, {"Content-Type": "image/svg+xml"}, b"<svg xmlns='http://www.w3.org/2000/svg'/>") for i in range(6)},
    }
    server, port = _serve(routes)
    opts = RunOptions(
        url=f"http://127.0.0.1:{port}/index.html", tag_id="red_shape", rubric="red", threshold=0.8,
        page_delay_s=0.0, max_pages=1, max_depth=0, max_images=2,
    )
    try:
        run = asyncio.run(_crawl_run(tmp_path, fake_service, opts))
    finally:
        server.shutdown()
    assert run.status == "done", run.message
    assert [m["url"].rsplit("/", 1)[1] for m in run.matches] == ["red.jpg"]
    assert run.stats["images_found"] == 1 and run.stats["fetch_errors"] == 0


# ---- S3: robots.txt the way RFC 9309 reads it ---------------------------------------------------------


def _robots(text: str | None, status: int = 200) -> Robots:
    body = (text or "").encode()
    return Robots(_Context(lambda url: _Resp(status, body)), 5)


def _ok(robots: Robots, path: str) -> bool:
    return asyncio.run(robots.allowed("https://s.com" + path))


def test_robots_wildcards_dollar_and_query():
    r = _robots("User-agent: *\nDisallow: /*?replytocom\nDisallow: /*.pdf$\nDisallow: /private*/\n")
    assert not _ok(r, "/post/1?replytocom=5") and not _ok(r, "/x?replytocom")
    assert _ok(r, "/post/1?a=b&replytocom=5")  # the pattern wants "?replytocom" right after the path
    assert _ok(r, "/post/1") and _ok(r, "/post/1?a=b")
    assert not _ok(r, "/files/report.pdf") and _ok(r, "/files/report.pdf?dl=1") and _ok(r, "/files/report.pdf.html")
    assert not _ok(r, "/private/x") and not _ok(r, "/private-area/x") and _ok(r, "/private")


def test_robots_longest_match_wins_and_allow_wins_a_tie():
    r = _robots("User-agent: *\nDisallow: /\nAllow: /public/\n")
    assert _ok(r, "/public/x") and not _ok(r, "/other")
    tie = _robots("User-agent: *\nDisallow: /page\nAllow: /page\n")
    assert _ok(tie, "/page/1")
    longer_disallow = _robots("User-agent: *\nAllow: /a\nDisallow: /a/b\n")
    assert _ok(longer_disallow, "/a/c") and not _ok(longer_disallow, "/a/b/c")


def test_robots_empty_disallow_other_agents_and_missing_file():
    assert _ok(_robots("User-agent: *\nDisallow:\n"), "/anything")
    r = _robots("User-agent: Googlebot\nDisallow: /\n\nUser-agent: *\nDisallow: /x\n")
    assert _ok(r, "/y") and not _ok(r, "/x/1")
    both = _robots("User-agent: Bingbot\nUser-agent: *\nDisallow: /shared\n")
    assert not _ok(both, "/shared")
    assert _ok(_robots(None, status=404), "/anything")  # no robots.txt: everything is allowed
    assert not _ok(_robots(None, status=503), "/anything")  # a server error closes the site


def test_robots_percent_encoding_is_compared_the_way_the_rfc_says():
    r = _robots("User-agent: *\nDisallow: /caf%c3%a9\nDisallow: /~user\n")
    assert not _ok(r, "/caf%C3%A9/menu") and not _ok(r, "/caf\u00e9/menu")
    assert not _ok(r, "/%7Euser/x") and not _ok(r, "/~user/x")
    assert _ok(_robots("User-agent: *\nDisallow: /Private\n"), "/private")  # paths are case-sensitive


def test_robots_crawl_delay_is_still_read():
    r = _robots("User-agent: *\nCrawl-delay: 4\nDisallow: /x\n")
    assert asyncio.run(r.crawl_delay("https://s.com/")) == 4.0


# ---- S11: a hung page.close() cannot hang the run -----------------------------------------------------


def test_a_page_that_never_closes_does_not_hang_load_page(monkeypatch):
    monkeypatch.setattr(crawler_mod, "PAGE_CLOSE_TIMEOUT_S", 0.2)

    class Page:
        async def goto(self, *a, **kw):
            raise PlaywrightError("net::ERR_FAILED")

        async def close(self):
            await asyncio.Event().wait()  # never returns

    class Context:
        async def new_page(self):
            return Page()

    async def go():
        with pytest.raises(PageError, match="load failed"):
            await asyncio.wait_for(load_page(Context(), "https://s.com/", 5, 1), 5)

    start = time.monotonic()
    asyncio.run(go())
    assert time.monotonic() - start < 4


# ---- S3 follow-up: robots.txt patterns cannot make matching backtrack ------------------------------------


def test_robots_hostile_wildcard_pattern_is_matched_fast():
    from crawler_app.crawler import RobotsRules

    rules = RobotsRules("User-agent: *\nDisallow: /" + "a*" * 40 + "b$\n")
    start = time.monotonic()
    assert rules.can_fetch("https://s.com/" + "a" * 5000)  # a regex .*-chain backtracks for minutes here
    assert time.monotonic() - start < 1


def test_robots_wildcard_matcher_agrees_with_a_regex_on_random_patterns():
    import random
    import re

    from crawler_app.crawler import _wild_match

    rng = random.Random(4)
    for _ in range(5000):
        pat = "/" + "".join(rng.choice("ab*") for _ in range(rng.randint(0, 6)))
        anchored = rng.random() < 0.5
        target = "/" + "".join(rng.choice("ab") for _ in range(rng.randint(0, 8)))
        rx = re.compile(".*".join(re.escape(p) for p in pat.split("*")) + (r"\Z" if anchored else ""), re.DOTALL)
        assert _wild_match((pat.split("*"), anchored), target) == bool(rx.match(target)), (pat, anchored, target)


# ---- review follow-ups ----------------------------------------------------------------------------------


def test_robots_specificity_uses_the_normalized_pattern_length():
    from crawler_app.crawler import RobotsRules

    # /%61 and /a are the same rule: equal length, so Allow wins the tie.
    assert RobotsRules("User-agent: *\nDisallow: /%61\nAllow: /a\n").can_fetch("https://s.com/a")


def test_an_svg_as_the_largest_srcset_entry_gives_way_to_a_raster_entry():
    from crawler_app.urls import best_from_srcsets

    assert best_from_srcsets(["https://s.com/p-400.jpg 400w, https://s.com/p.svg 2000w"]) == "https://s.com/p-400.jpg"
    assert best_from_srcsets(["https://s.com/only.svg 2x"]) is None
    # A garbled address in a page's srcset must not throw (it would lose the whole page's images).
    assert best_from_srcsets(["http://[bad/x.jpg 2x, https://s.com/ok.jpg 1x"]) in ("http://[bad/x.jpg", "https://s.com/ok.jpg")


def test_stale_resume_with_a_failed_health_check_reports_no_error(tmp_path, fake_service):
    src = tmp_path / "photos"
    src.mkdir()
    _shape(src / "red-a.jpg", "circle", "red")
    hold_classify, hold_health, started = threading.Event(), threading.Event(), threading.Event()
    real_health, real_classify = fake_service.health, fake_service.classify

    async def health():
        if hold_health.is_set():  # only the Resume's check: it waits, then finds the model down
            started.set()
            while hold_health.is_set():
                await asyncio.sleep(0.01)
            return {**(await real_health()), "server": "down"}
        return await real_health()

    async def classify(images, tags, threshold=None):
        while not hold_classify.is_set():
            await asyncio.sleep(0.01)
        return await real_classify(images, tags, threshold)

    fake_service.health, fake_service.classify = health, classify
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        rid = c.post("/api/runs", json={"folder": str(src), "tag": TAG, "threshold": 0.8}).json()["run_id"]
        assert c.post(f"/api/runs/{rid}/pause").json()["status"] == "paused"
        hold_health.set()
        answer: dict = {}

        def resume():
            r = c.post(f"/api/runs/{rid}/resume")
            answer.update(code=r.status_code, body=r.json())

        t = threading.Thread(target=resume)
        t.start()
        assert started.wait(10)
        c.post(f"/api/runs/{rid}/pause")  # the user's later choice, while the health check runs
        hold_health.clear()
        t.join(10)
        assert answer["code"] == 200 and answer["body"]["status"] == "paused"
        hold_classify.set()
        c.post(f"/api/runs/{rid}/cancel")
