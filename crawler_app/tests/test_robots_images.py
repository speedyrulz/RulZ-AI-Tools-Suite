"""Respect robots.txt also covers picture downloads (1.8.0): a picture whose address the robots.txt of its
own site disallows is not downloaded, a blocked guessed original falls back to the page's own picture, and
the user is told once per site."""

from __future__ import annotations

import asyncio
import functools
import http.server
import threading
from collections import deque

import pytest
from conftest import _QuietHandler, _shape
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

from crawler_app.config import AppSettings
from crawler_app.crawler import (
    ImageCandidate, RiskyAddress, Robots, RobotsBlocked, RobotsRules, guarded_get, redirect_target,
)
from crawler_app.runs import Run, RunOptions
from crawler_app.seen import load_seen
from crawler_app.urls import remove_dot_segments, resolve_url, url_origin


@pytest.fixture(scope="module")
def robots_site(tmp_path_factory) -> str:
    root = tmp_path_factory.mktemp("robots-site")
    (root / "img").mkdir()
    (root / "private").mkdir()
    _shape(root / "img" / "red-open.jpg", "circle", "red")
    _shape(root / "img" / "red-thumb.jpg", "circle", (210, 0, 0))
    _shape(root / "private" / "red-closed.jpg", "circle", (230, 10, 10))
    _shape(root / "private" / "red-full.jpg", "circle", (200, 0, 0), (1600, 1200))
    (root / "index.html").write_text(
        """<!doctype html><html><body>
<img src="/img/red-open.jpg">
<img src="/private/red-closed.jpg">
<a href="/private/red-full.jpg"><img src="/img/red-thumb.jpg"></a>
</body></html>"""
    )
    (root / "robots.txt").write_text("User-agent: *\nDisallow: /private/\n")
    handler = functools.partial(_QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/"
    server.shutdown()


async def _run(tmp_path, service, url: str, respect: bool) -> Run:
    opts = RunOptions(
        url=url, tag_id="red_shape", rubric="red", threshold=0.8, page_delay_s=0.0, respect_robots=respect
    )
    settings = AppSettings(output_dir=tmp_path / "out", fetch_concurrency=3, max_scroll_steps=5)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        try:
            run = Run("r1", opts, settings, service, browser)
            run.start()
            await asyncio.wait_for(run.wait(), 60)
            return run
        finally:
            await browser.close()


def _stems(run: Run) -> list[str]:
    return sorted(m["file"].rsplit("_", 1)[0] for m in run.matches)


def test_disallowed_pictures_are_not_downloaded(tmp_path, robots_site, fake_service):
    run = asyncio.run(_run(tmp_path, fake_service, robots_site, respect=True))
    assert run.status == "done", run.message
    # red-closed is disallowed; the guessed original red-full is too, so its thumbnail is used instead
    assert _stems(run) == ["red-open", "red-thumb"]
    assert run.stats["images_blocked"] == 1
    assert run.stats["originals"] == 0
    notes = [e for e in run.errors if "blocked by robots.txt" in e and e.startswith("pictures on ")]
    assert len(notes) == 1  # told once for the site, not once per picture


def test_without_respect_robots_everything_is_downloaded(tmp_path, robots_site, fake_service):
    run = asyncio.run(_run(tmp_path, fake_service, robots_site, respect=False))
    assert run.status == "done", run.message
    assert _stems(run) == ["red-closed", "red-full", "red-open"]
    assert run.stats["images_blocked"] == 0
    assert run.stats["originals"] == 1


class _FakeRobots:
    """Blocks every address containing "/no/"; records which addresses were asked about."""

    def __init__(self):
        self.asked: list[str] = []

    async def allowed(self, url: str) -> bool:
        self.asked.append(url)
        return "/no/" not in url


def _bare_run() -> Run:
    run = Run.__new__(Run)
    run.errors = deque()
    run.id = "x"
    run._subs = set()
    return run


def test_filter_keeps_order_and_counts_kept_guesses():
    run, robots, told = _bare_run(), _FakeRobots(), set()
    cand = ImageCandidate(
        url="https://cdn.example/no/full.jpg",
        page="https://site.example/",
        fallbacks=("https://cdn.example/big.jpg", "https://site.example/img.jpg", "data:image/png;base64,AA=="),
        guesses=2,
    )
    out = asyncio.run(run._robots_filter(robots, cand, told))
    assert out is not None
    assert out.urls == ("https://cdn.example/big.jpg", "https://site.example/img.jpg", "data:image/png;base64,AA==")
    assert out.guesses == 1  # big.jpg is still a guess; the page's own address is next
    assert out.page == cand.page
    assert not any(u.startswith("data:") for u in robots.asked)  # data: pictures are part of the page
    assert told == {"https://cdn.example"} and len(run.errors) == 1


def test_filter_untouched_when_all_allowed_and_none_when_all_blocked():
    run, robots, told = _bare_run(), _FakeRobots(), set()
    ok = ImageCandidate(url="https://a.example/x.jpg", page="https://a.example/")
    assert asyncio.run(run._robots_filter(robots, ok, told)) is ok
    bad = ImageCandidate(url="https://a.example/no/1.jpg", page="https://a.example/", fallbacks=("https://a.example/no/2.jpg",))
    assert asyncio.run(run._robots_filter(robots, bad, told)) is None
    assert len(run.errors) == 1  # second blocked address on the same site: no second note


# ---- 1.14.1: a redirect is checked too, before the new address is asked for -------------------------


@pytest.fixture
def redirect_site(tmp_path):
    """A site whose pictures redirect (/go/... -> elsewhere) and a second one (a CDN) with its own robots.txt. The
    pictures are lazy (data-src), so only the downloads ask for them, never the page in Chromium. Yields the address
    and the list of (port, path) asked for."""
    asked: list[tuple[int, str]] = []
    root, cdn = tmp_path / "site", tmp_path / "cdn"
    for folder in (root / "img", root / "private", cdn / "open", cdn / "closed"):
        folder.mkdir(parents=True)
    _shape(root / "img" / "red-page.jpg", "circle", "red")
    _shape(root / "private" / "red-secret.jpg", "circle", (230, 10, 10))
    _shape(cdn / "open" / "red-cdn.jpg", "circle", (210, 0, 0))
    _shape(cdn / "closed" / "red-no.jpg", "circle", (200, 20, 20))
    (root / "robots.txt").write_text("User-agent: *\nDisallow: /private/\n")
    (cdn / "robots.txt").write_text("User-agent: *\nDisallow: /closed/\n")
    redirects: dict[str, str] = {}

    class Handler(_QuietHandler):
        def do_GET(self):
            asked.append((self.server.server_address[1], self.path))
            if self.path in redirects:
                self.send_response(302)
                self.send_header("Location", redirects[self.path])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            super().do_GET()

    servers = []
    for folder in (root, cdn):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(folder)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
    site_port, cdn_port = (s.server_address[1] for s in servers)
    redirects.update({
        "/go/secret.jpg": "/private/red-secret.jpg",
        "/go/twice.jpg": "/go/no.jpg",
        "/go/no.jpg": f"http://127.0.0.1:{cdn_port}/closed/red-no.jpg",
        "/go/cdn.jpg": f"http://127.0.0.1:{cdn_port}/open/red-cdn.jpg",
    })
    (root / "index.html").write_text(
        """<!doctype html><html><body>
<img data-src="/go/secret.jpg"><img data-src="/go/twice.jpg"><img data-src="/go/cdn.jpg">
<a href="/go/no.jpg"><img data-src="/img/red-page.jpg"></a>
</body></html>"""
    )
    yield f"http://127.0.0.1:{site_port}/", cdn_port, asked
    for server in servers:
        server.shutdown()
        server.server_close()


def test_a_redirect_to_a_disallowed_address_is_not_followed(tmp_path, redirect_site, fake_service):
    url, cdn_port, asked = redirect_site
    run = asyncio.run(_run(tmp_path, fake_service, url, respect=True))
    assert run.status == "done", run.message
    paths = [p for _, p in asked]
    assert "/go/secret.jpg" in paths and "/go/twice.jpg" in paths  # the addresses themselves are allowed
    assert "/private/red-secret.jpg" not in paths and "/closed/red-no.jpg" not in paths
    # an allowed redirect still works, and a blocked original falls back to the page's own copy
    assert "/open/red-cdn.jpg" in paths and "/img/red-page.jpg" in paths
    assert len(run.matches) == 2
    assert run.stats["images_blocked"] == 2 and run.stats["fetch_errors"] == 0 and run.stats["originals"] == 0
    notes = [e for e in run.errors if "blocked by robots.txt" in e]
    assert len(notes) == 2, notes  # one for the site, one for the CDN
    assert asked.count((cdn_port, "/robots.txt")) == 1  # asked once, however many downloads need it
    # not recorded as seen: "only new images" without Respect robots.txt still gets them
    seen, _ = load_seen(run.storage.folder)
    assert not any(u.endswith(("/go/secret.jpg", "/go/twice.jpg")) for u in seen)
    assert any(u.endswith("/go/cdn.jpg") for u in seen)


def test_redirects_are_followed_when_the_option_is_off(tmp_path, redirect_site, fake_service):
    url, _, asked = redirect_site
    run = asyncio.run(_run(tmp_path, fake_service, url, respect=False))
    assert run.status == "done", run.message
    paths = [p for _, p in asked]
    assert "/private/red-secret.jpg" in paths and "/closed/red-no.jpg" in paths
    assert "/robots.txt" not in paths
    assert run.stats["images_blocked"] == 0


class _Resp:
    def __init__(self, status: int, location: str | None = None):
        self.status, self.headers, self.disposed = status, {"location": location} if location else {}, False

    async def dispose(self) -> None:
        self.disposed = True


def test_guarded_get_asks_robots_for_redirects_only_and_the_sign_in_guard_first():
    log: list[str] = []
    answers = {"https://a.example/1": _Resp(302, "/2"), "https://a.example/2": _Resp(302, "/no/3"),
               "https://a.example/risky": _Resp(302, "/no/logout")}

    class Api:
        async def get(self, url, **kw):
            assert kw["max_redirects"] == 0
            log.append(f"get {url}")
            return answers[url]

    async def allowed(url: str) -> bool:
        log.append(f"ask {url}")
        return "/no/" not in url

    with pytest.raises(RobotsBlocked) as e:
        asyncio.run(guarded_get(Api(), "https://a.example/1", None, allowed))
    assert e.value.url == "https://a.example/no/3"
    assert log == ["get https://a.example/1", "ask https://a.example/2", "get https://a.example/2",
                   "ask https://a.example/no/3"]
    assert all(answers[f"https://a.example/{n}"].disposed for n in (1, 2))
    with pytest.raises(RiskyAddress):  # signed in: refused before robots.txt is even asked
        asyncio.run(guarded_get(Api(), "https://a.example/risky", lambda u: "logout" in u, allowed))
    assert log[-1] == "get https://a.example/risky"


def test_robots_txt_is_fetched_once_when_several_ask_together():
    calls: list[str] = []
    notes: list[str] = []

    class Answer:
        ok, status = False, 503

        async def dispose(self) -> None:
            pass

    class Context:
        class request:
            @staticmethod
            async def get(url, **kw):
                calls.append(url)
                await asyncio.sleep(0.02)
                return Answer()

    async def go() -> list[bool]:
        robots = Robots(Context(), 5, notes.append)
        return await asyncio.gather(*(robots.allowed(f"https://a.example/{n}.jpg") for n in range(5)))

    assert asyncio.run(go()) == [False] * 5
    assert calls == ["https://a.example/robots.txt"] and len(notes) == 1


# ---- the address that is checked is the address that is asked for ------------------------------------


@pytest.mark.parametrize("path, want", [
    ("", "/"), ("/", "/"), ("/a/b.jpg", "/a/b.jpg"), ("/open/../private/a.jpg", "/private/a.jpg"),
    ("/open/%2e%2E/private/a.jpg", "/private/a.jpg"), ("/a/.%2e/%2e/b", "/b"), ("/../../a", "/a"),
    ("/a//b.jpg", "/a//b.jpg"), ("/a/b/..", "/a/"), ("/a/.", "/a/"), ("/a/...", "/a/..."),
])
def test_dot_segments_as_a_browser_reads_them(path, want):
    assert remove_dot_segments(path) == want


def test_redirect_resolution_matches_chromium():
    """resolve_url against Chromium's own URL parser."""
    base = "https://cdn.example/go/x/y.jpg?q=1"
    refs = ["img//big.jpg", "../a.jpg", "/a/../b//c.jpg", "//other.example/a/../b", "https://o.example/x/%2e%2e/y?z=../1",
            "?only=query", "./", "..", "/", "a;b=1/c.jpg", "https://o.example", "\\a\\..\\b.jpg",
            "///o.example/a.jpg", "https:///o.example/a.jpg", "http:/o.example/private/a.jpg", "http:o.example/a.jpg",
            "https:/a/b.jpg", "https:b.jpg", "HTTPS://o.example\\x\\..\\y.jpg",
            "////o.example//a//b.jpg", "https:\\\\o.example\\a", "a/%2e/b/.%2E/c", "/a?b=/../c", "#frag", "/%2e%2e"]

    async def chromium() -> list[str]:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                page = await browser.new_page()
                return await page.evaluate("([b, refs]) => refs.map(r => new URL(r, b).href)", [base, refs])
            finally:
                await browser.close()

    assert [resolve_url(base, r) for r in refs] == asyncio.run(chromium())


def test_a_rule_cannot_be_walked_around_with_dots():
    rules = RobotsRules("User-agent: *\nDisallow: /private/\n")
    assert not rules.can_fetch("https://a.example/open/../private/a.jpg")
    assert not rules.can_fetch("https://a.example/open/%2e%2e/private/a.jpg")
    assert not rules.can_fetch("https://a.example\\private/a.jpg")
    assert not rules.can_fetch("http:/a.example/private/a.jpg")
    quoted = RobotsRules("User-agent: *\nDisallow: /img?q=a%27b\n")
    assert not quoted.can_fetch("https://a.example/img?q=a'b")
    assert rules.can_fetch("https://a.example/private/../open/a.jpg")


def test_redirect_location_bytes_are_utf8():
    raw = "/café.jpg".encode("utf-8").decode("latin-1")  # how the header arrives
    assert redirect_target("https://a.example/x", 302, {"location": raw}) == "https://a.example/café.jpg"


def test_one_timeout_for_the_whole_redirect_chain():
    given: list[float] = []

    class Api:
        async def get(self, url, timeout, **kw):
            given.append(timeout)
            await asyncio.sleep(0.05)
            return _Resp(302, "/b") if url.endswith("/a") else _Resp(200)

    async def allowed(url: str) -> bool:
        await asyncio.sleep(0.2)  # a slow robots.txt doesn't count against the picture
        return True

    asyncio.run(guarded_get(Api(), "https://a.example/a", None, allowed, timeout=1000))
    assert given[0] == 1000 and 800 < given[1] < 960
    given.clear()
    with pytest.raises(PlaywrightError, match="timeout"):  # used up by the first hop: no second request
        asyncio.run(guarded_get(Api(), "https://a.example/a", None, allowed, timeout=20))
    assert given == [20]


def test_one_site_however_its_address_is_written():
    assert url_origin("https://CDN.example:443/a") == url_origin("https://cdn.example/b") == "https://cdn.example"
    assert url_origin("http://cdn.example:8080/a") == "http://cdn.example:8080"
    assert url_origin("https://cdn.example\\folder/a.jpg") == url_origin("https:/cdn.example/a") == "https://cdn.example"
    assert url_origin("https://User:Pass@CDN.example/a") == "https://User:Pass@cdn.example"


def test_a_blocked_redirect_keeps_what_an_earlier_search_saw(tmp_path, redirect_site, fake_service, monkeypatch):
    url, _, _ = redirect_site
    old = f"{url}go/secret.jpg"

    async def keep_prior(self, robots, cand, blocked_origins):
        self.seen.add_urls([old])  # as _pipeline does with the earlier list
        self._prior_urls.add(old)  # as if it got here as a promoted backup, which the seen check leaves out
        return cand

    monkeypatch.setattr(Run, "_robots_filter", keep_prior)
    run = asyncio.run(_run(tmp_path, fake_service, url, respect=True))
    assert run.stats["images_blocked"] == 2
    seen, _ = load_seen(run.storage.folder)
    assert old in seen and not any(u.endswith("/go/twice.jpg") for u in seen)
