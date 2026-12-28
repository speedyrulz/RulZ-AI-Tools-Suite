"""Starting the app: the page answers while Chromium still starts, which takes longer than all the rest together. A
website search that comes meanwhile waits for it. Told by who waits for whom, never by a time."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import playwright.async_api
import pytest
from fastapi.testclient import TestClient
from review_support import LOCAL, RED, TAG, PicFake, photos, settings, wait_final, wait_until
from test_load_more import Site

from crawler_app import runs
from crawler_app.runs import BROWSER_DOWN_MESSAGE
from crawler_app.server import create_app

SEARCH = {"tags": [dict(TAG, threshold=0.7)], "max_pages": 1, "page_delay_s": 0.0}
GIVE_UP_S = 20  # how long a start of Chromium waits for the test


class Gate:
    """Stands in for playwright.async_api.async_playwright: Chromium starts only once `open` is set. `error`: how the
    first start ends then. `real`: the real Playwright, else a browser that can only be closed."""

    def __init__(self, monkeypatch, real=False, error=None):
        self.open, self.asked = threading.Event(), threading.Event()
        self.log, self.error, self.real = [], error, playwright.async_api.async_playwright if real else None
        monkeypatch.setattr(playwright.async_api, "async_playwright", lambda: self)

    async def start(self):
        self.pw = await self.real().start() if self.real else None
        self.chromium = self
        return self

    async def launch(self, **kwargs):
        self.log.append("launch")
        self.asked.set()
        end = time.monotonic() + GIVE_UP_S
        while not self.open.is_set():
            if time.monotonic() > end:
                self.log.append("gave up")
                raise RuntimeError("nobody opened the gate")
            await asyncio.sleep(0.01)
        if self.error is not None:
            raise self.error
        self.log.append("launched")
        return await self.pw.chromium.launch(**kwargs) if self.real else self

    async def close(self):
        self.log.append("browser closed")

    async def stop(self):
        self.log.append("driver stopped")
        if self.pw is not None:
            await self.pw.stop()


def app(tmp_path):
    return TestClient(create_app(settings(tmp_path), service=PicFake()), base_url=LOCAL)


def test_the_page_and_a_folder_scan_do_not_wait_for_chromium(tmp_path, monkeypatch):
    gate = Gate(monkeypatch)
    src = photos(tmp_path, a=RED)
    with app(tmp_path) as c:
        assert c.get("/").status_code == 200 and c.get("/api/health").json()["server"] == "up"
        scan = c.post("/api/runs", json={"folder": str(src), **SEARCH}).json()["run_id"]
        assert wait_final(c, scan)["stats"]["matches"] == 1
        assert c.get("/api/history").json()[0]["matches"] == 1
        assert gate.asked.wait(GIVE_UP_S) and gate.log == ["launch"]  # and is asked for without a search
        gate.open.set()
        wait_until(lambda: "launched" in gate.log)
    assert gate.log == ["launch", "launched", "browser closed", "driver stopped"]


def test_a_website_search_during_the_start_waits_for_it_and_uses_that_browser(tmp_path, monkeypatch):
    gate = Gate(monkeypatch, real=True)
    with Site({"/": "<img src=/i1.png>"}) as site, app(tmp_path) as c, ThreadPoolExecutor(1) as other:
        assert gate.asked.wait(GIVE_UP_S)
        answer = other.submit(c.post, "/api/runs", json={"url": site.root + "/", **SEARCH})
        time.sleep(0.2)
        assert not answer.done() and c.get("/api/runs").status_code == 200  # the page goes on answering
        gate.open.set()
        assert wait_final(c, answer.result(30).json()["run_id"])["stats"]["matches"] == 1
        assert gate.log == ["launch", "launched"]  # started once


@pytest.mark.parametrize("path", ["/api/runs", "/api/test"])
def test_a_start_that_fails_is_logged_and_the_search_that_waited_tries_again(tmp_path, monkeypatch, caplog, path):
    gate = Gate(monkeypatch, error=RuntimeError("no Chromium here"))
    caplog.set_level(logging.ERROR, "crawler_app")
    with app(tmp_path) as c, ThreadPoolExecutor(1) as other:
        answer = other.submit(c.post, path, json={"url": "http://127.0.0.1:9/", **SEARCH})
        gate.open.set()
        got = answer.result(30)
        assert (got.status_code, got.json()) == (500, {"detail": BROWSER_DOWN_MESSAGE})
        assert gate.log.count("launch") == 4  # each start tries a second time with a new driver
        assert [r.getMessage() for r in caplog.records if "next website search" in r.getMessage()] == [
            "Chromium could not be started; the next website search tries again: no Chromium here"]
    assert "browser closed" not in gate.log


def test_an_app_closed_during_the_start_leaves_no_browser(tmp_path, monkeypatch):
    gate = Gate(monkeypatch)
    with app(tmp_path):
        assert gate.asked.wait(GIVE_UP_S)
        threading.Timer(0.2, gate.open.set).start()
    assert gate.log == ["launch", "launched", "browser closed", "driver stopped"]


def test_a_start_that_hangs_does_not_hold_up_the_end(tmp_path, monkeypatch):
    gate = Gate(monkeypatch)
    monkeypatch.setattr(runs, "CLEANUP_TIMEOUT_S", 0.2)
    with app(tmp_path):
        assert gate.asked.wait(GIVE_UP_S)
    assert gate.log == ["launch", "driver stopped"]


def test_an_app_that_never_gets_a_browser_ends_as_well(tmp_path, monkeypatch):
    gate = Gate(monkeypatch, error=OSError(2, "no such file"))
    gate.open.set()
    with app(tmp_path) as c:
        assert c.get("/").status_code == 200
    assert gate.log.count("launch") == 2 and "browser closed" not in gate.log
