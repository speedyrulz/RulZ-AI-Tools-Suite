"""Audit 2026-12 (fourth round), the crawl, the files a search writes, and the server: each test failed before 1.17.9."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import signal
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from playwright.async_api import async_playwright
from review_support import make_client, wait_until
from test_robustness import _html, _jpeg, _serve

import crawler_app.dataset_export as de
from crawler_app import crawler, storage
from crawler_app.config import AppSettings
from crawler_app.crawler import PageError, extract_candidates
from crawler_app.review import LABELS_FILE, LabelError, LabelStore
from crawler_app.runs import RunManager, RunOptions
from crawler_app.search_queue import QueueError, QueueStore
from crawler_app.seen import SEEN_FILE, SeenSet
from crawler_app.server import HistoryIndex, create_app, resolve_folder
from crawler_app.storage import RunStorage, make_run_dir

JPG = {"Content-Type": "image/jpeg"}
TAG = {"id": "red", "rubric": "REQUIRE: red.", "threshold": 0.7, "prompt": "red"}
INDEX = Path(crawler.__file__).parent / "static" / "index.html"


# ---- pages nobody thought of -----------------------------------------------------------------------------------------


def _urls(img: dict, **raw) -> list[str]:
    page = {"base": "https://s.com/", "imgs": [{"nw": 640, "nh": 480, "pic": [], "wider": [], **img}], **raw}
    return [c.url for c in extract_candidates(page, "https://s.com/")[0]]


@pytest.mark.parametrize("srcset, expected", [("/a.jpg 0x", "/a.jpg"), ("/a.jpg 0x, /b.jpg 2x", "/b.jpg")])
def test_a_srcset_that_says_0x(srcset, expected):
    assert _urls({"src": "/a.jpg", "current": "https://s.com/a.jpg", "srcset": srcset}) == ["https://s.com" + expected]


@pytest.mark.parametrize("link", ["data://[x", "data://a\u2100b/x"])
def test_a_link_to_a_data_address_that_cannot_be_split(link):
    assert _urls({"src": "/b.jpg", "current": "https://s.com/b.jpg", "link": link}) == ["https://s.com/b.jpg"]


async def _crawl(tmp_path, service, url, check=None, **opts):
    """A whole website search in real Chromium -> the finished run."""
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        try:
            mgr = RunManager(AppSettings(output_dir=tmp_path / "out"), service, browser)
            run = mgr.create(RunOptions(url=url, tags=[TAG], page_delay_s=0.0, **opts))
            if check is not None:
                await check(run, browser)
            await asyncio.wait_for(run.wait(), 60)
            return run
        finally:
            await browser.close()


def test_a_page_that_cannot_be_read_costs_only_that_page(tmp_path, fake_service, monkeypatch):
    real = crawler.extract_candidates

    def odd(raw, url, *a):
        if url.endswith("/bad"):
            raise KeyError("something new")
        return real(raw, url, *a)

    monkeypatch.setattr(crawler, "extract_candidates", odd)
    server, port = _serve({"/": _html('<a href="/bad">1</a><a href="/good">2</a>'), "/bad": _html("x"),
                           "/good": _html('<img src="/a.jpg">'), "/a.jpg": (200, JPG, _jpeg("red"))})
    try:
        run = asyncio.run(_crawl(tmp_path, fake_service, f"http://127.0.0.1:{port}/"))
    finally:
        server.shutdown()
    assert (run.status, run.stats["pages_failed"], run.stats["matches"]) == ("done", 1, 1)
    assert any("could not read the page's pictures and links" in e for e in run.errors)


def test_windows_a_page_opens_do_not_stay_open(tmp_path, fake_service):
    """window.open does nothing, and a window opened another way (a form with a target) is closed."""
    popups = "<script>for (let i = 0; i < 3; i++) window.open('/pop' + i)</script>"
    form = "<form id=f action='/pop9' target=_blank></form><script>document.getElementById('f').submit()</script>"
    asked: list[str] = []

    class Routes(dict):
        def get(self, path, default=None):
            asked.append(path)
            return super().get(path, default)

    routes = Routes({"/": _html(popups + form + '<img src="/a.jpg"><a href="/2">2</a>'), "/2": _html('<img src="/b.jpg">'),
                     "/a.jpg": (200, JPG, _jpeg("red")), "/b.jpg": (200, JPG, _jpeg((200, 20, 20)))})
    routes |= {f"/pop{i}": _html("popup") for i in (0, 1, 2, 9)}
    most = 0

    async def check(run, browser):
        nonlocal most
        while not run.finished:
            if run.stats["pages_crawled"] >= 1:
                most = max(most, *(len(c.pages) for c in browser.contexts), 0)
            await asyncio.sleep(0.02)

    server, port = _serve(routes)
    try:
        run = asyncio.run(_crawl(tmp_path, fake_service, f"http://127.0.0.1:{port}/", check))
    finally:
        server.shutdown()
    assert (run.status, run.stats["pages_crawled"], run.stats["matches"]) == ("done", 2, 2)
    assert not {"/pop0", "/pop1", "/pop2"} & set(asked)
    assert most <= 2  # the crawl's page, and at most the form's window on its way out


@pytest.mark.parametrize("target", ["_self", "_top"])
def test_a_page_that_moves_itself_on_with_window_open_is_still_followed(tmp_path, fake_service, target):
    server, port = _serve({"/": _html(f"<script>window.open('/real', '{target}')</script>"),
                           "/real": _html('<img src="/a.jpg">'), "/a.jpg": (200, JPG, _jpeg("red"))})
    try:
        run = asyncio.run(_crawl(tmp_path, fake_service, f"http://127.0.0.1:{port}/"))
    finally:
        server.shutdown()
    assert (run.status, run.stats["matches"]) == ("done", 1), run.errors


# ---- the browser's driver ----------------------------------------------------------------------------------------------


def _node_children() -> set[int]:
    """The Playwright driver processes this process started (Linux)."""
    out = set()
    for p in Path("/proc").glob("[0-9]*"):
        try:
            stat, cmd = (p / "stat").read_text(), (p / "cmdline").read_bytes()
        except OSError:
            continue
        if int(stat.rsplit(")", 1)[1].split()[1]) == os.getpid() and b"run-driver" in cmd:
            out.add(int(p.name))
    return out


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="finds the driver process in /proc")
def test_searches_work_again_after_the_browsers_driver_died(tmp_path, fake_service):
    server, port = _serve({"/": _html('<img src="/a.jpg">'), "/a.jpg": (200, JPG, _jpeg("red"))})
    before = _node_children()
    try:
        app = create_app(AppSettings(output_dir=tmp_path / "out"), fake_service)
        with TestClient(app, base_url="http://127.0.0.1") as c:
            (driver,) = _node_children() - before
            os.kill(driver, signal.SIGKILL)
            time.sleep(0.5)
            r = c.post("/api/runs", json={"url": f"http://127.0.0.1:{port}/", "tag": TAG, "page_delay_s": 0})
            assert r.status_code == 200, r.text
            run = next(iter(app.state.manager.runs.values()))
            wait_until(lambda: run.finished, 30)
            assert (run.status, run.stats["matches"]) == ("done", 1), run.errors
    finally:
        server.shutdown()
    assert _node_children() == before  # the new driver is stopped with the app


def test_a_slow_browser_is_not_taken_for_a_dead_one(monkeypatch):
    monkeypatch.setattr("crawler_app.runs.BROWSER_PROBE_S", 0.05)

    class Slow:
        def is_connected(self):
            return True

        async def new_context(self):
            await asyncio.sleep(30)

    async def relaunch():
        raise AssertionError("another search may be using it")

    asyncio.run(RunManager(AppSettings(), None, Slow(), relaunch=relaunch).ensure_browser())


# ---- files -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["file", "dangling link"])
def test_an_output_folder_that_cannot_be_one_is_said(tmp_path, kind):
    out = tmp_path / "output"
    if kind == "file":
        out.write_text("x")
    else:
        try:
            out.symlink_to(tmp_path / "gone", target_is_directory=True)
        except OSError:
            pytest.skip("no right to make links here")
    got: list[BaseException] = []

    def go():
        try:
            make_run_dir(out, "https://s.com/", "red")
        except OSError as e:
            got.append(e)

    t = threading.Thread(target=go, daemon=True)  # it used to try -2, -3, ... for ever
    t.start()
    t.join(5)
    assert got and "cannot be used" in str(got[0])


def test_a_full_disk_leaves_no_half_written_files(tmp_path, monkeypatch):
    st = RunStorage(tmp_path, {"tag": {"id": "red"}})

    def full(*a, **k):
        yield b"half"
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(storage, "manifest_pieces", full)
    with pytest.raises(OSError):
        st.write_manifest()
    real = Path.write_bytes

    def write_half(self, data):
        real(self, data[:3])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", write_half)
    with pytest.raises(OSError):
        de.save_settings(tmp_path / "export_settings.json", de.SavedSettings())
    assert not list(tmp_path.rglob("*.part"))


def test_the_seen_list_waits_for_a_reader_like_the_other_files(tmp_path, monkeypatch):
    real, tries = os.replace, []

    def held_once(a, b):
        tries.append(b)
        if len(tries) == 1:
            raise PermissionError(13, "in use")
        real(a, b)

    monkeypatch.setattr(os, "replace", held_once)
    seen = SeenSet()
    seen.write(tmp_path)
    assert len(tries) == 2 and (tmp_path / SEEN_FILE).is_file()


@pytest.mark.parametrize("failures", [1, 99])
def test_marks_that_cannot_be_read_for_a_moment_are_not_lost(tmp_path, monkeypatch, failures):
    store = LabelStore()
    store.set(tmp_path, "red", "a.jpg", True)
    before = (tmp_path / LABELS_FILE).read_bytes()
    real_bytes, real_text, left = Path.read_bytes, Path.read_text, [failures]

    def held(real):
        def read(self, *a, **k):
            if self.name == LABELS_FILE and left[0] > 0:
                left[0] -= 1
                raise PermissionError(13, "in use")
            return real(self, *a, **k)
        return read

    with monkeypatch.context() as m:
        m.setattr(Path, "read_bytes", held(real_bytes))
        m.setattr(Path, "read_text", held(real_text))
        with pytest.raises(LabelError, match="nothing was changed"):
            store.set(tmp_path, "red", "b.jpg", False)
    assert (tmp_path / LABELS_FILE).read_bytes() == before and len(list(tmp_path.iterdir())) == 1
    assert store.set(tmp_path, "red", "b.jpg", False) == {"a.jpg": True, "b.jpg": False}


def test_a_queue_file_that_could_not_be_read_is_not_called_newer(tmp_path, monkeypatch):
    path = tmp_path / "queue.json"
    path.write_text('{"version": 1, "items": []}')
    with monkeypatch.context() as m:
        def refuse(self):
            raise PermissionError(13, "Permission denied")

        m.setattr(Path, "read_bytes", refuse)
        q = QueueStore(path)
    with pytest.raises(QueueError) as e:
        q.add({}, False, "x")
    why = q.snapshot()["readonly_why"]
    assert e.value.message == why and "could not be read" in why and "newer" not in why
    assert "queue.readonly_why" in INDEX.read_text(encoding="utf-8")


def test_a_number_no_answer_can_hold_leaves_out_only_its_own_folder(tmp_path):
    for name, threshold in (("2026-12-01_1000_a_red", "0.7"), ("2026-12-01_1001_b_red", "1e400")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "matches.json").write_text(
            '{"tag": {"id": "red"}, "threshold": %s, "status": "done", "matches": []}' % threshold)
    assert [s["id"] for s in HistoryIndex(tmp_path).summaries()] == ["2026-12-01_1000_a_red"]


# ---- the server ----------------------------------------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path, fake_service):
    with make_client(tmp_path, fake_service) as c:
        yield c


@pytest.mark.parametrize("path, body", [
    ("/api/checklists", '{"name": "\\ud83d", "prompt": "x", "tag_id": "x", "rubric": "x"}'),
    ("/api/runs", '{"url": "https://s.com", "threshold": NaN}'),
    ("/api/runs", '{"url": "https://s.com", "threshold": 1e400}'),
    ("/api/rubric", '{"prompt": Infinity}'),
])
def test_a_value_that_cannot_be_repeated_is_refused_with_a_sentence(client, path, body):
    r = client.post(path, content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert all(set(d) == {"type", "loc", "msg"} and d["msg"] for d in r.json()["detail"])


def test_an_origin_nobody_can_read_is_a_cross_site_one(client):
    assert client.post("/api/rubric", json={"prompt": "x"}, headers={"Origin": "http://["}).status_code == 403


def test_the_page_cannot_be_put_in_another_sites_frame(client):
    for path in ("/", "/api/health"):
        h = client.get(path).headers
        assert h["x-frame-options"] == "SAMEORIGIN" and h["content-security-policy"] == "frame-ancestors 'self'"


def test_a_folder_of_an_unknown_user_is_a_folder_not_found(monkeypatch):
    def unknown(self):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "expanduser", unknown)
    with pytest.raises(ValueError, match="folder not found"):
        resolve_folder("~backup/pics")


def test_an_export_folder_that_cannot_be_looked_at_is_a_sentence(tmp_path, monkeypatch):
    def denied(self, **k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "exists", denied)
    with pytest.raises(de.HTTPException) as e:
        de.prepare_target(str(tmp_path / "x"), [])
    assert e.value.status_code == 422 and "cannot be used" in e.value.detail


def test_the_page_never_cuts_an_emoji_in_half():
    """The page's own cut() in real Chromium."""
    from playwright.sync_api import sync_playwright

    line = next(x for x in INDEX.read_text(encoding="utf-8").splitlines() if x.strip().startswith("const cut ="))
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        got = browser.new_page().evaluate(
            "() => {" + line + " return [cut('a'.repeat(79) + '\\u{1F600}b', 80).length, cut('ab\\u{1F600}', 4), cut('abc', 2)] }")
        browser.close()
    assert got == [79, "ab\U0001f600", "ab"]
