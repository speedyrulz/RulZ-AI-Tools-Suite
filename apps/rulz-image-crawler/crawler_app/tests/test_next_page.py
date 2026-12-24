"""1.18.0 feature 4: Follow Next page links: which link is the next page, and how the crawl follows it."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright
from review_support import PicFake, make_client
from test_audit_2026_12b_server import WEB, Api, _live
from test_originals_found import _load
from test_robustness import _crawl_run, _html, _jpeg, _serve

import crawler_app
from crawler_app import runs as runs_mod
from crawler_app.config import AppSettings
from crawler_app.crawler import PageError, PageResult, next_page_link
from crawler_app.runs import Run, RunOptions
from crawler_app.server import RunIn, run_in_from_meta, run_options

PAGE = "https://e.com/list?page=1"
TAG = {"id": "red_shape", "rubric": "red"}


# ---- which link is the next page -----------------------------------------------------------------------------------


def _a(href, text="", **kw):
    return {"href": href, "rel": "", "text": text, "label": "", "title": "", "cls": "", "widget": False, **kw}


def _next(*links):
    return next_page_link({"nexts": list(links)}, PAGE, PAGE)


P2 = "https://e.com/list?page=2"


@pytest.mark.parametrize("link", [
    _a(P2, rel="next"),
    _a(P2, rel="nofollow next", widget=True),  # rel=next counts wherever it is
    _a(P2, "Next"), _a(P2, "Next \u203a"), _a(P2, "NEXT PAGE \u00bb"), _a(P2, "Older posts ->"),
    _a(P2, "Older Entries"), _a(P2, "\u00ab Older posts"), _a(P2, "\u2190 Older Entries"),
    _a(P2, label="Go to next page"), _a(P2, title="Next"),
    _a(P2, "Load more"), _a(P2, "Load more images"), _a(P2, "Load more photos"), _a(P2, "Load more results"),
    _a(P2, "Show more results"),
    _a(P2, ">"), _a(P2, "\u203a"), _a(P2, "\u00bb"), _a(P2, "\u2192"),
    _a(P2, cls="next page-numbers"), _a(P2, cls="pagination-next"), _a(P2, "2", cls="x next-page"),
], ids=repr)
def test_links_that_are_the_next_page(link):
    assert _next(link) == P2


@pytest.mark.parametrize("link", [
    _a(PAGE + "#", "Next"), _a("javascript:void(0)", "Next"), _a("https://e.com/n.jpg", "Next"),
    _a("https://e.com/n.pdf", rel="next"), _a(P2, "Last \u00bb"), _a(P2, "\u00bb", label="Last page"),
    _a(P2, "\u00bb", cls="last"), _a(P2, "Next chapter of the story"), _a(P2, "About us"), _a(P2, cls="context"),
    _a(P2, "Next", widget=True), _a(P2, ">", widget=True), _a(P2, cls="next", widget=True),
], ids=repr)
def test_links_that_are_not(link):
    assert _next(link) is None


def test_the_surest_sign_wins():
    u = lambda n: f"https://e.com/p{n}"  # noqa: E731
    double, single, cls = _a(u(1), "\u00bb"), _a(u(2), "\u203a"), _a(u(3), cls="next")
    words, rel = _a(u(4), "Next"), _a(u(5), rel="next")
    assert _next(double, single) == u(2)
    assert _next(double, cls, single) == u(2)
    assert _next(double, cls) == u(3)
    assert _next(single, words) == u(4)
    assert _next(words, rel) == u(5)
    # rel=next on an article link: the listing's own Next wins, and without one it still counts
    article = _a(u(6), "Next article", rel="next")
    assert _next(article, words) == u(4) and _next(article, single) == u(6)


@pytest.mark.parametrize("body, expected", [
    ('<link rel="next" href="/two"><a href="/other">Next</a>', "two"),
    ('<a class="next page-numbers" href="/two"></a>', "two"),
    ('<ul><li class="next"><a href="/two">2</a></li></ul>', "two"),
    ('<a href="/two" aria-label="Next page"><svg width="9" height="9"></svg></a>', "two"),
    ('<a href="/two">\n  Older\n  posts </a>', "two"),
    ('<a href="/two">Load more photos</a>', "two"),
    ('<div class="calendar"><a href="/cal">&gt;</a></div><a href="/two">&raquo;</a>', "two"),
    ('<div id="hero-Slider"><a class="next" href="/slide">Next</a></div>', None),
    ('<a class="carousel-control-next" href="/slide">Next</a>', None),
    ('<a href="#">Next</a>', None),
    # classes that describe the page, not a slideshow the link is in
    ('<div class="site has-slider"><a href="/two">Next</a></div>', "two"),
    ('<div class="wrap slider-disabled"><a href="/two">Next</a></div>', "two"),
    ('<div class="slider-theme"><main><a href="/two">Next</a></main></div>', "two"),
], ids=repr)
def test_the_browser_finds_the_next_page(body, expected):
    server, port = _serve({"/index.html": _html(body)})
    try:
        page = _load(f"http://127.0.0.1:{port}/index.html")
    finally:
        server.shutdown()
    assert page.next == (expected and f"http://127.0.0.1:{port}/{expected}")


def test_a_class_on_body_does_not_hide_the_next_link():
    html = b'<!doctype html><body class="has-slider"><a href="/two">Next</a></body>'
    server, port = _serve({"/index.html": (200, {"Content-Type": "text/html"}, html)})
    try:
        assert _load(f"http://127.0.0.1:{port}/index.html").next.endswith("/two")
    finally:
        server.shutdown()


# ---- the crawl, over a made-up site --------------------------------------------------------------------------------


def _crawl(tmp_path, monkeypatch, pages, signed_in=False, fail=(), **kw):
    """Run._crawl over `pages`: {address: (links, next)}. Returns the run and the addresses loaded, in order."""
    loaded: list[str] = []

    async def fake_load_page(context, url, *args, **kwargs):
        loaded.append(url)
        if url in fail:
            raise PageError("HTTP 500")
        links, nxt = pages.get(url, ([], None))
        return PageResult(url, [], list(links), nxt)

    monkeypatch.setattr(runs_mod, "load_page", fake_load_page)
    opts = RunOptions(**{"url": "https://s.test/1", "tag_id": "red_shape", "rubric": "red", "page_delay_s": 0.0,
                         "follow_next": True, **kw})
    run = Run("n1", opts, AppSettings(output_dir=tmp_path / "out"), PicFake(), browser=None)
    run._signed_in = signed_in

    async def go():
        await run._crawl(asyncio.Queue())

    asyncio.run(go())
    return run, loaded


def u(name):
    return f"https://s.test/{name}"


def _listing(n, photos_each=0, links=()):
    """Listing pages 1..n, each with a Next link and `photos_each` photo pages."""
    return {u(i): ([u(f"{i}-{p}") for p in range(photos_each)] + list(links), u(i + 1) if i < n else None)
            for i in range(1, n + 1)}


def test_listing_pages_and_photo_pages_take_turns(tmp_path, monkeypatch):
    run, loaded = _crawl(tmp_path, monkeypatch, _listing(5, 10), max_pages=10, max_depth=1)
    assert loaded == [u(x) for x in ("1", "2", "1-0", "3", "1-1", "4", "1-2", "5", "1-3", "1-4")]
    assert run.stats["next_pages"] == 4 and run.stats["pages_queued"] > 0


def test_off_reads_as_before(tmp_path, monkeypatch):
    run, loaded = _crawl(tmp_path, monkeypatch, _listing(5, 2), follow_next=False, max_pages=10, max_depth=1)
    assert loaded == [u("1"), u("1-0"), u("1-1")] and run.stats["next_pages"] == 0


def test_numbered_pages_already_queued_move_to_the_chain_and_go_past_the_depth(tmp_path, monkeypatch):
    pages = {u(1): ([u(2), u(3), u("photo")], u(2)), u(2): ([u(1), u(3), u(4)], u(3)), u(3): ([u(2), u(4)], u(4)),
             u(4): ([u(3), u(5)], u(5)), u(5): ([], None)}
    run, loaded = _crawl(tmp_path, monkeypatch, pages, max_depth=1, max_pages=20)
    assert loaded == [u(x) for x in (1, 2, "photo", 3, 4, 5)]
    assert run.stats["next_pages"] == 4


def test_a_numbered_page_read_before_the_chain_reaches_it_does_not_end_the_chain(tmp_path, monkeypatch):
    # numbers above the photos: page 4 is read as an ordinary page, one level down, before the chain gets there
    pages = {u(i): ([u(j) for j in range(max(1, i - 4), min(8, i + 4) + 1) if j != i] + [u(f"{i}-{p}") for p in range(3)],
                    u(i + 1) if i < 8 else None) for i in range(1, 9)}
    run, loaded = _crawl(tmp_path, monkeypatch, pages, max_depth=1, max_pages=100)
    assert sorted(loaded) == sorted([*pages, *(u(f"{i}-{p}") for i in range(1, 9) for p in range(3))])


def test_read_pages_that_lead_to_each_other_end(tmp_path, monkeypatch):
    pages = {u(1): ([u(3), u(4), u(2)], u(2)), u(2): ([], u(3)), u(3): ([], u(4)), u(4): ([], u(3))}
    run, loaded = _crawl(tmp_path, monkeypatch, pages, max_depth=1, max_pages=20)
    assert sorted(loaded) == [u(x) for x in (1, 2, 3, 4)]


def test_a_next_link_outside_the_chain_waits_its_turn_at_its_own_depth(tmp_path, monkeypatch):
    # a post's "next post": read after what is already waiting, and as deep as the post it is on
    pages = {u(1): ([u("a"), u("b")], None), u("a"): ([u("a-deeper")], u("a2")), u("a2"): ([u("a2-deeper")], None)}
    run, loaded = _crawl(tmp_path, monkeypatch, pages, max_depth=1, max_pages=20)
    assert loaded == [u(x) for x in (1, "a", "b", "a2")] and run.stats["next_pages"] == 1
    # one this page's own links had just queued deeper keeps the smaller depth
    pages[u("a")] = ([u("a2")], u("a2"))
    run, loaded = _crawl(tmp_path, monkeypatch, pages, max_depth=2, max_pages=20)
    assert loaded == [u(x) for x in (1, "a", "b", "a2", "a2-deeper")] and run.stats["next_pages"] == 1


@pytest.mark.parametrize("back", [1, 2])
def test_a_next_loop_ends(tmp_path, monkeypatch, back):
    pages = {u(1): ([], u(2)), u(2): ([], u(back))}
    run, loaded = _crawl(tmp_path, monkeypatch, pages, max_pages=10, max_depth=0)
    assert loaded == [u(1), u(2)] and run.stats["next_pages"] == 1


@pytest.mark.parametrize("target, options, filtered", [
    ("https://other.test/2", {}, 0),
    ("https://s.test/elsewhere/2", {"stay_in_path": True, "url": "https://s.test/gallery/"}, 0),
    ("https://s.test/page/2", {"follow_include": ["/gallery/"]}, 1),
    ("https://s.test/page/2", {"follow_exclude": ["page"]}, 1),
    ("https://s.test/logout", {"signed_in": True}, 1),
])
def test_a_next_link_the_search_may_not_follow(tmp_path, monkeypatch, target, options, filtered):
    start = options.get("url", u(1))
    pages = {start: ([target, target], target)}  # also an ordinary link: counted once
    run, loaded = _crawl(tmp_path, monkeypatch, pages, **options)
    assert loaded == [start] and run.stats["next_pages"] == 0 and run.stats["links_filtered"] == filtered


def test_a_page_skipped_without_a_load_does_not_use_up_a_turn(tmp_path, monkeypatch):
    class NoX:
        def __init__(self, *args):
            pass

        async def allowed(self, url):
            return url != u("x")

        async def crawl_delay(self, url):
            return 0.0

        async def ask_ahead(self, urls):
            pass

    monkeypatch.setattr(runs_mod, "Robots", NoX)
    # robots rules out x when the ordinary line's turn comes: y is read in that turn, not after the chain's next page
    pages = {u(1): ([u("x"), u("y"), u("z")], u(2)), u(2): ([], u(3))}
    run, loaded = _crawl(tmp_path, monkeypatch, pages, respect_robots=True, max_depth=1)
    assert loaded == [u(x) for x in (1, 2, "y", 3, "z")] and run.stats["pages_blocked"] == 1


def test_a_next_page_that_robots_rules_out_is_not_loaded(tmp_path, monkeypatch):
    class NoTwo:
        def __init__(self, *args):
            pass

        async def allowed(self, url):
            return url != u(2)

        async def crawl_delay(self, url):
            return 0.0

        async def ask_ahead(self, urls):
            pass

    monkeypatch.setattr(runs_mod, "Robots", NoTwo)
    run, loaded = _crawl(tmp_path, monkeypatch, {u(1): ([], u(2))}, respect_robots=True)
    assert loaded == [u(1)] and run.stats["pages_blocked"] == 1


def test_the_http_retry_of_the_start_page_is_still_the_start_of_the_chain(tmp_path, monkeypatch):
    http = "http://s.test/1"
    pages = {http: ([u("p1"), u("p2")], u(2)), u(2): ([], u(3))}
    run, loaded = _crawl(tmp_path, monkeypatch, pages, fail=(u(1),), scheme_guessed=True, max_depth=1)
    assert loaded == [u(1), http, u(2), u("p1"), u(3), u("p2")]


# ---- the crawl, with a real browser --------------------------------------------------------------------------------


def _gallery(n):
    routes = {}
    for i in range(1, n + 1):
        nxt = f'<a href="/p{i + 1}.html">Next</a>' if i < n else '<a href="#">Next</a>'
        routes[f"/p{i}.html"] = _html(f'<img src="/img{i}.jpg">{nxt}')
        routes[f"/img{i}.jpg"] = (200, {"Content-Type": "image/jpeg"}, _jpeg((255 - i * 8, 0, 0)))
    return routes


def _real(tmp_path, fake_service, pages, **kw):
    server, port = _serve(_gallery(pages))
    opts = RunOptions(url=f"http://127.0.0.1:{port}/p1.html", tag_id="red_shape", rubric="red", threshold=0.8,
                      page_delay_s=0.0, max_depth=0, **kw)
    try:
        return asyncio.run(_crawl_run(tmp_path, fake_service, opts))
    finally:
        server.shutdown()


def test_a_next_only_gallery_is_read_fully_at_depth_zero(tmp_path, fake_service):
    run = _real(tmp_path, fake_service, 8, follow_next=True, max_pages=10)
    assert run.status == "done", run.message
    assert run.stats["pages_crawled"] == 8 and run.stats["next_pages"] == 7 and run.stats["matches"] == 8
    doc = json.loads((run.storage.folder / "matches.json").read_text(encoding="utf-8"))
    assert doc["options"]["follow_next"] is True and doc["stats"]["next_pages"] == 7


def test_without_it_only_the_first_page_is_read(tmp_path, fake_service):
    assert _real(tmp_path, fake_service, 4).stats["pages_crawled"] == 1


def test_max_pages_still_applies(tmp_path, fake_service):
    assert _real(tmp_path, fake_service, 4, follow_next=True, max_pages=2).stats["pages_crawled"] == 2


# ---- settings ------------------------------------------------------------------------------------------------------


def test_off_unless_asked_for():
    assert RunOptions(url="https://e.com/").follow_next is False
    body = RunIn(url="https://e.com/", tag=TAG)
    assert body.follow_next is False and run_options(body, None).follow_next is False
    assert run_options(RunIn(url="https://e.com/", tag=TAG, follow_next=True), None).follow_next is True
    # workflow searches (jobs.py) build their own RunOptions and do not set it
    assert "follow_next" not in (Path(crawler_app.__file__).parent / "jobs.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("stored, expected", [({}, False), ({"follow_next": True}, True)])
def test_run_again_uses_what_the_search_was_run_with(stored, expected):
    meta = {"source": "web", "start_url": "https://e.com/", "options": {"url": "https://e.com/", **stored},
            "tags": [{"id": "red_shape", "rubric": "red", "threshold": 0.7}]}
    assert run_in_from_meta(meta).follow_next is expected


def test_a_queued_search_stored_without_it_runs_with_it_off(tmp_path):
    with make_client(tmp_path, PicFake()) as c:
        c.post("/api/queue/pause")
        assert c.post("/api/queue", json={"url": "https://e.com/", "tag": TAG}).status_code == 200
    stored = json.loads((tmp_path / "queue.json").read_text(encoding="utf-8"))
    (item,) = stored["items"]
    assert item["request"]["follow_next"] is False
    del item["request"]["follow_next"]  # as written before 1.18.0
    assert RunIn(**item["request"]).follow_next is False


@pytest.mark.parametrize("options, ticked", [(WEB, False), ({**WEB, "follow_next": False}, False),
                                             ({**WEB, "follow_next": True}, True)])
def test_the_form_shows_and_sends_the_stored_value(options, ticked):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            api = Api(page)
            page.goto("http://crawler.test/")
            assert page.is_checked("#followNext")  # ticked for a new search
            api.answers["GET /api/runs"] = [{"id": "r1", "status": "running"}]
            _live(api, options=options)
            page.reload()
            page.wait_for_function("document.getElementById('url').value !== ''")
            assert page.is_checked("#followNext") is ticked
            _live(api, options=options, status="done")
            api.answers["POST /api/runs"] = {"run_id": "r2"}
            _live(api, "r2", options)
            page.evaluate("document.getElementById('newBtn').click(); document.getElementById('startBtn').click()")
            for _ in range(100):
                if api.sent:
                    break
                page.wait_for_timeout(50)
            assert api.sent[0][1]["follow_next"] is ticked
        finally:
            browser.close()
