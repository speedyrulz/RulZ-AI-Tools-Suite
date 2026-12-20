"""Open items 2026-12: a byte budget for images waiting on the model (O3) and one run per identical search (O4).
Folder runs only, so no browser is needed."""

from __future__ import annotations

import asyncio
import os
import time

import pytest
from conftest import _shape
from fastapi.testclient import TestClient
from test_runs import _folder_run

from crawler_app.config import AppSettings
from crawler_app.runs import ByteBudget
from crawler_app.server import create_app

LOCAL = "http://127.0.0.1:8000"


def _photos(tmp_path, n=3):
    src = tmp_path / "photos"
    src.mkdir()
    for i in range(n):
        _shape(src / f"red-{i}.jpg", "circle", (210, 0, 0), (640 + 40 * i, 480))  # different sizes: no duplicates
    return src


def _watch_concurrency(fake_service, delay=0.05):
    """Wraps classify so it takes `delay` seconds and records how many calls overlap."""
    real = fake_service.classify
    state = {"now": 0, "max": 0}

    async def classify(images, tags, threshold=None):
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        try:
            await asyncio.sleep(delay)
            return await real(images, tags, threshold)
        finally:
            state["now"] -= 1

    fake_service.classify = classify
    return state


# ---- O3: the byte budget ------------------------------------------------------------------------------


def test_budget_hands_out_in_order_and_gives_back():
    async def go():
        b = ByteBudget(100)
        await b.acquire(60)
        got = []

        async def want(n, name):
            await b.acquire(n)
            got.append(name)

        t1 = asyncio.create_task(want(50, "a"))  # does not fit next to the 60
        t2 = asyncio.create_task(want(10, "b"))  # would fit, but a was first
        await asyncio.sleep(0.05)
        assert got == []
        b.release(60)
        await asyncio.wait_for(asyncio.gather(t1, t2), 2)
        assert got == ["a", "b"] and b.free == 40

    asyncio.run(go())


def test_an_image_bigger_than_the_whole_budget_takes_all_of_it_and_runs_alone():
    async def go():
        b = ByteBudget(100)
        await b.acquire(10_000)  # charged 100
        assert b.free == 0
        t = asyncio.create_task(b.acquire(1))
        await asyncio.sleep(0.05)
        assert not t.done()
        b.release(10_000)
        await asyncio.wait_for(t, 2)
        assert b.free == 99

    asyncio.run(go())


def test_a_cancelled_wait_for_the_budget_leaves_nothing_behind():
    async def go():
        b = ByteBudget(100)
        await b.acquire(100)
        t = asyncio.create_task(b.acquire(50))
        await asyncio.sleep(0.05)
        t.cancel()
        await asyncio.gather(t, return_exceptions=True)
        b.release(100)
        assert b.free == 100
        await asyncio.wait_for(b.acquire(100), 1)  # nobody is stuck in front of this

    asyncio.run(go())


def test_with_a_small_budget_images_are_classified_one_at_a_time_and_all_of_them(tmp_path, fake_service):
    src = _photos(tmp_path, 4)
    state = _watch_concurrency(fake_service)

    async def go():
        run = _folder_run(tmp_path, fake_service, src)
        biggest = max(p.stat().st_size for p in src.iterdir())
        run._budget = ByteBudget(int(biggest * 1.5))  # room for one image, not two
        run.start()
        await asyncio.wait_for(run.wait(), 30)
        return run

    run = asyncio.run(go())
    assert run.status == "done", run.message
    assert run.stats["classified"] == 4 and run.stats["matches"] == 4
    assert state["max"] == 1


def test_a_normal_budget_keeps_images_classifying_side_by_side(tmp_path, fake_service):
    src = _photos(tmp_path, 4)
    state = _watch_concurrency(fake_service)

    async def go():
        run = _folder_run(tmp_path, fake_service, src)
        run.start()
        await asyncio.wait_for(run.wait(), 30)
        return run

    run = asyncio.run(go())
    assert run.status == "done" and run.stats["classified"] == 4
    assert state["max"] > 1


def test_images_bigger_than_the_budget_still_get_classified(tmp_path, fake_service):
    src = _photos(tmp_path, 3)

    async def go():
        run = _folder_run(tmp_path, fake_service, src)
        run._budget = ByteBudget(100)  # every photo is far bigger than this
        run.start()
        await asyncio.wait_for(run.wait(), 30)
        return run

    run = asyncio.run(go())
    assert run.status == "done", run.message
    assert run.stats["classified"] == 3 and run.stats["matches"] == 3


def test_cancel_while_the_run_waits_for_budget_ends_it_cancelled(tmp_path, fake_service):
    src = _photos(tmp_path, 3)
    real = fake_service.classify
    state = {"calls": 0}

    async def classify(images, tags, threshold=None):
        state["calls"] += 1
        await asyncio.sleep(3600)  # never answers: the first image keeps the whole budget
        return await real(images, tags, threshold)

    fake_service.classify = classify

    async def go():
        run = _folder_run(tmp_path, fake_service, src)
        run._budget = ByteBudget(100)
        run.start()
        for _ in range(200):  # the first image is being judged, the scan waits for the budget
            if state["calls"] == 1:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)
        assert state["calls"] == 1 and run.status == "running"
        run.cancel()
        await asyncio.wait_for(run.wait(), 10)
        return run

    run = asyncio.run(go())
    assert run.status == "cancelled"


def test_max_inflight_mb_setting(monkeypatch):
    monkeypatch.delenv("CRAWLER_MAX_INFLIGHT_MB", raising=False)
    assert AppSettings().max_inflight_mb == 512
    monkeypatch.setenv("CRAWLER_MAX_INFLIGHT_MB", "2")
    assert AppSettings().max_inflight_mb == 16
    monkeypatch.setenv("CRAWLER_MAX_INFLIGHT_MB", "64")
    assert AppSettings().max_inflight_mb == 64


# ---- O4: the same search is not started twice -----------------------------------------------------------


def _slow_service(fake_service):
    """classify waits until state["go"] is set, so a started run stays active."""
    real = fake_service.classify
    state = {"go": False}

    async def classify(images, tags, threshold=None):
        while not state["go"]:
            await asyncio.sleep(0.01)
        return await real(images, tags, threshold)

    fake_service.classify = classify
    return state


def _body(src, rubric="red", tag="red_shape"):
    return {"folder": str(src), "tag": {"id": tag, "rubric": rubric}, "threshold": 0.8}


def _finish(app, state, run_ids):
    state["go"] = True
    for run_id in run_ids:
        run = app.state.manager.get(run_id)
        for _ in range(300):
            if run.finished:
                break
            time.sleep(0.05)
        assert run.finished


def test_the_same_search_twice_is_refused_while_the_first_runs(tmp_path, fake_service):
    src = _photos(tmp_path, 1)
    state = _slow_service(fake_service)
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        first = c.post("/api/runs", json=_body(src))
        assert first.status_code == 200
        second = c.post("/api/runs", json=_body(src))
        assert second.status_code == 409
        assert second.json()["detail"] == "This search is already running."
        assert len(app.state.manager.runs) == 1
        _finish(app, state, [first.json()["run_id"]])


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive paths")
def test_a_folder_written_in_another_case_is_the_same_search_on_windows(tmp_path, fake_service):
    src = _photos(tmp_path, 1)
    state = _slow_service(fake_service)
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        first = c.post("/api/runs", json=_body(src))
        assert first.status_code == 200
        other = _body(src)
        other["folder"] = str(src).upper()
        assert c.post("/api/runs", json=other).status_code == 409
        _finish(app, state, [first.json()["run_id"]])


def test_another_rubric_or_tag_is_a_different_search(tmp_path, fake_service):
    src = _photos(tmp_path, 1)
    state = _slow_service(fake_service)
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        ids = [c.post("/api/runs", json=_body(src)).json()["run_id"]]
        r = c.post("/api/runs", json=_body(src, rubric="a red shape, nothing else"))
        assert r.status_code == 200
        ids.append(r.json()["run_id"])
        r = c.post("/api/runs", json=_body(src, tag="other_tag"))
        assert r.status_code == 200
        ids.append(r.json()["run_id"])
        _finish(app, state, ids)


def test_the_same_search_is_allowed_again_once_the_first_has_finished(tmp_path, fake_service):
    src = _photos(tmp_path, 1)
    state = _slow_service(fake_service)
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    with TestClient(app, base_url=LOCAL) as c:
        first = c.post("/api/runs", json=_body(src)).json()["run_id"]
        _finish(app, state, [first])
        again = c.post("/api/runs", json=_body(src))
        assert again.status_code == 200 and again.json()["run_id"] != first
        _finish(app, state, [again.json()["run_id"]])


def test_star_hosts_still_refuse_a_cross_site_post(tmp_path, fake_service):
    app = create_app(AppSettings(output_dir=tmp_path), service=fake_service, browser=object(), allowed_hosts=["*"])
    with TestClient(app, base_url="http://pc.lan:8000") as c:
        assert c.get("/api/health").status_code == 200
        r = c.post("/api/rubric", json={"prompt": "red shapes"}, headers={"Origin": "http://evil.example"})
        assert r.status_code == 403
        r = c.post("/api/rubric", json={"prompt": "red shapes"}, headers={"Origin": "http://pc.lan:8000"})
        assert r.status_code != 403
