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
from playwright.async_api import async_playwright

from crawler_app.config import AppSettings
from crawler_app.crawler import ImageCandidate
from crawler_app.runs import Run, RunOptions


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
