"""1.12.0 feature 7: the search queue (queue.json, one search at a time, paused after a restart)."""

from __future__ import annotations

import asyncio
import json
import threading
import time

from review_support import (
    BLUE, GREEN, RED, TAG, PicFake, make_client, photos, settings, wait_until,
)

from crawler_app.search_queue import QueueStore

DESC = {"id": "red_shape", "rubric": TAG["rubric"], "prompt": "red shapes"}


def _body(src, **kw):
    return {"folder": str(src), "tag": DESC, "threshold": 0.7, **kw}


def _srcs(tmp_path, n=3):
    return [photos(tmp_path / f"s{i}", red=RED, green=GREEN, blue=BLUE) for i in range(n)]


def _states(c):
    return [i["state"] for i in c.get("/api/queue").json()["items"]]


def _add(c, body):
    r = c.post("/api/queue", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_items_run_one_at_a_time_in_order_and_finish_done(tmp_path):
    svc = PicFake()
    a, b, c3 = _srcs(tmp_path)
    with make_client(tmp_path, svc) as c:
        c.post("/api/queue/pause")
        for src in (a, b, c3):
            _add(c, _body(src))
        assert _states(c) == ["waiting"] * 3
        svc.gate = asyncio.Event()  # the model holds the first search
        assert c.post("/api/queue/resume").json()["paused"] is False
        wait_until(lambda: _states(c)[0] == "running", what="the first item running")
        time.sleep(0.4)
        assert _states(c) == ["running", "waiting", "waiting"]  # one at a time
        # the loop is on the app's own event loop, so release the gate from there
        c.portal.call(svc.gate.set)
        wait_until(lambda: _states(c) == ["done"] * 3, 60, "all three done")
        items = c.get("/api/queue").json()["items"]
        assert all(i["folder"] and i["run_id"] for i in items) and len({i["folder"] for i in items}) == 3
        assert len({i["label"] for i in items}) == 3  # labelled by their folders
        assert c.post("/api/queue/clear").json()["items"] == []


def test_a_manual_start_is_allowed_and_the_queue_waits_for_it(tmp_path):
    svc = PicFake()
    a, b, _ = _srcs(tmp_path)
    with make_client(tmp_path, svc) as c:
        svc.gate = asyncio.Event()
        manual = c.post("/api/runs", json=_body(a))
        assert manual.status_code == 200
        _add(c, _body(b))
        time.sleep(0.5)
        assert _states(c) == ["waiting"]  # a search is running: the queue does not start
        c.portal.call(svc.gate.set)
        wait_until(lambda: _states(c) == ["done"], 60, "the queued search done after the manual one")


def test_the_queue_is_saved_and_after_a_restart_it_is_paused_and_a_running_item_waits_again(tmp_path):
    svc = PicFake()
    a, b, _ = _srcs(tmp_path)
    path = tmp_path / "queue.json"
    with make_client(tmp_path, svc) as c:
        c.post("/api/queue/pause")
        _add(c, _body(a))
        _add(c, _body(b))
        svc.gate = asyncio.Event()
        c.post("/api/queue/resume")
        wait_until(lambda: _states(c)[0] == "running")
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["version"] == 1 and [i["state"] for i in doc["items"]] == ["running", "waiting"]
        wait_until(lambda: not list(tmp_path.glob("queue.json.part")), what="no half-written queue file")
    # the app closed with a search running: it comes back waiting, and nothing starts by itself
    store = QueueStore(path)
    assert [i["state"] for i in store.snapshot()["items"]] == ["waiting", "waiting"]
    assert store.paused is True
    assert all(i["run_id"] is None and i["folder"] is None for i in store.items)
    svc2 = PicFake()
    with make_client(tmp_path, svc2) as c:
        time.sleep(0.5)
        q = c.get("/api/queue").json()
        assert q["paused"] is True and _states(c) == ["waiting", "waiting"] and svc2.seen == []
        c.post("/api/queue/resume")
        wait_until(lambda: _states(c) == ["done", "done"], 60)
    # an empty queue after a restart is not paused: the first item added starts at once
    with make_client(tmp_path, PicFake()) as c:
        c.post("/api/queue/clear")
    with make_client(tmp_path, PicFake()) as c:
        assert c.get("/api/queue").json()["paused"] is False


def test_move_remove_pause_skip_and_clear(tmp_path):
    svc = PicFake()
    srcs = _srcs(tmp_path, 4)
    with make_client(tmp_path, svc) as c:
        c.post("/api/queue/pause")
        ids = [_add(c, _body(s))["items"][-1]["id"] for s in srcs]
        names = lambda: [i["id"] for i in c.get("/api/queue").json()["items"]]  # noqa: E731
        assert c.post("/api/queue/move", json={"id": ids[2], "direction": "up"}).status_code == 200
        assert names() == [ids[0], ids[2], ids[1], ids[3]]
        c.post("/api/queue/move", json={"id": ids[2], "direction": "up"})
        c.post("/api/queue/move", json={"id": ids[2], "direction": "up"})  # already first: nothing happens
        assert names()[0] == ids[2]
        c.post("/api/queue/move", json={"id": ids[3], "direction": "down"})  # already last
        assert names()[-1] == ids[3]
        assert c.post("/api/queue/move", json={"id": ids[3], "direction": "sideways"}).status_code == 422
        assert c.post("/api/queue/move", json={"id": "nope", "direction": "up"}).status_code == 404
        assert c.post("/api/queue/remove", json={"id": ids[3]}).status_code == 200
        assert ids[3] not in names()
        # only waiting items can be removed or moved
        svc.gate = asyncio.Event()
        c.post("/api/queue/resume")
        wait_until(lambda: _states(c)[0] == "running")
        first = names()[0]
        assert c.post("/api/queue/remove", json={"id": first}).status_code == 409
        assert c.post("/api/queue/move", json={"id": first, "direction": "down"}).status_code == 409
        # pause: what runs carries on, nothing new starts
        c.post("/api/queue/pause")
        assert c.post("/api/queue/skip").status_code == 200
        wait_until(lambda: _states(c)[0] == "skipped")
        time.sleep(0.5)
        assert _states(c) == ["skipped", "waiting", "waiting"]  # paused: the next did not start
        assert c.post("/api/queue/skip").status_code == 409  # nothing is running
        c.portal.call(svc.gate.set)
        c.post("/api/queue/resume")
        wait_until(lambda: _states(c) == ["skipped", "done", "done"], 60)
        assert c.post("/api/queue/clear").json()["items"] == []


def test_an_item_whose_start_is_refused_with_409_fails_and_the_queue_moves_on(tmp_path):
    """The queue only starts when nothing runs, but a manual Start can still slip in between its look and its
    start: that start is refused (409, the same search is running). The item fails with the reason; the next goes."""
    from fastapi import HTTPException

    from crawler_app.search_queue import QueueRunner

    store = QueueStore(tmp_path / "queue.json")
    for name in ("one", "two", "three"):
        store.add({"folder": name}, False, name)
    started = []

    class FakeRun:
        id = "r1"
        finished = False
        status = "running"
        message = ""
        storage = None

        def cancel(self):
            self.finished = True

    runs: dict = {}

    async def start(item):
        if item["label"] == "one":
            raise HTTPException(409, "That search is already running.")
        started.append(item["label"])
        run = FakeRun()
        run.id = f"run-{item['label']}"
        runs[run.id] = run
        return run

    runner = QueueRunner(store, start, lambda: runs, tick_s=0.01)

    async def go():
        store.paused = False
        await runner.tick()  # "one" is refused
        assert [i["state"] for i in store.snapshot()["items"]] == ["failed", "waiting", "waiting"]
        assert "already running" in store.snapshot()["items"][0]["error"]
        await runner.tick()  # "two" starts
        assert started == ["two"] and store.running()["label"] == "two"
        await runner.tick()  # still running: "three" waits
        assert started == ["two"]
        runs["run-two"].finished, runs["run-two"].status = True, "done"
        await runner.tick()  # two is done
        await runner.tick()  # three starts
        assert started == ["two", "three"]

    asyncio.run(go())
    assert [i["state"] for i in store.snapshot()["items"]] == ["failed", "done", "running"]


def test_a_model_that_is_down_leaves_the_item_waiting_with_a_note(tmp_path):
    svc = PicFake()
    svc.down = True
    a, _, _ = _srcs(tmp_path)
    with make_client(tmp_path, svc) as c:
        r = c.post("/api/queue", json=_body(a))
        # the page checks the model before it queues: a down model is refused or the item waits
        if r.status_code == 200:
            # the model is looked at before an item is taken: it stays waiting, and the note says why
            wait_until(lambda: "model" in c.get("/api/queue").json()["note"].lower(), what="the note")
            c.post("/api/queue/pause")
            wait_until(lambda: _states(c) == ["waiting"], what="waiting again")
            assert svc.seen == []
            svc.down = False
            c.post("/api/queue/resume")
            wait_until(lambda: _states(c) == ["done"], 60)
        else:
            assert r.status_code == 503


def test_a_damaged_queue_file_is_moved_aside_and_a_newer_one_is_read_only(tmp_path):
    path = tmp_path / "queue.json"
    path.write_text("{ not json", encoding="utf-8")
    store = QueueStore(path)
    assert store.items == [] and not store.readonly
    assert len(list(tmp_path.glob("queue.json.bad-*"))) == 1 and not path.exists()
    # a file with one bad item is also moved aside whole
    path.write_text(json.dumps({"version": 1, "items": [{"id": "x"}]}), encoding="utf-8")
    QueueStore(path)
    assert len(list(tmp_path.glob("queue.json.bad-*"))) == 2
    # a newer version: shown, never changed
    newer = {"version": 2, "items": [{"id": "a1", "request": {"folder": "x"}, "label": "from the future", "state": "waiting"}],
             "extra": "kept"}
    raw = json.dumps(newer).encode("utf-8")
    path.write_bytes(raw)
    svc = PicFake()
    a, _, _ = _srcs(tmp_path)
    with make_client(tmp_path, svc) as c:
        q = c.get("/api/queue").json()
        assert q["readonly"] is True and q["items"][0]["label"] == "from the future"
        assert c.post("/api/queue", json=_body(a)).status_code == 409
        assert c.post("/api/queue/clear").status_code in (200, 409)
        assert c.post("/api/queue/remove", json={"id": "a1"}).status_code == 409
        c.post("/api/queue/resume")
        time.sleep(0.4)
        assert svc.seen == []  # nothing starts from a queue we may not change
    assert path.read_bytes() == raw
    assert len(list(tmp_path.glob("queue.json.bad-*"))) == 2  # not moved aside


def test_queue_endpoints_sit_behind_the_host_and_origin_checks(tmp_path):
    a, _, _ = _srcs(tmp_path)
    from fastapi.testclient import TestClient

    from crawler_app.server import create_app

    app = create_app(settings(tmp_path), service=PicFake(), browser=object())
    with TestClient(app, base_url="http://evil.example") as c:
        assert c.get("/api/queue").status_code == 403
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        r = c.post("/api/queue", json=_body(a), headers={"Origin": "http://evil.example"})
        assert r.status_code == 403
        assert c.get("/api/queue").status_code == 200


def test_a_manual_start_during_a_slow_queue_start_wins_and_the_queue_item_waits(tmp_path):
    """Review fix 2: the queue looks (nothing runs), claims, and its start awaits the model's health check. A manual
    start that comes in meanwhile is seen at the moment the queue would register its run: two different searches
    never run at once."""
    svc = PicFake()
    a, b, _ = _srcs(tmp_path)
    with make_client(tmp_path, svc) as c:
        c.post("/api/queue/pause")
        _add(c, _body(b))
        svc.gate = asyncio.Event()  # whatever runs stays running
        # The queue asks for the model's health twice: before it claims the item, and in the start itself. That second
        # check is held until the manual start is done, however slow this machine is.
        release, held, health = asyncio.Event(), threading.Event(), svc.health

        async def slow_start():
            if svc.health_calls == 1 and not held.is_set():
                held.set()
                await release.wait()
            return await health()

        svc.health = slow_start
        c.post("/api/queue/resume")
        wait_until(held.is_set, what="the queue's start, in its health check")
        assert _states(c) == ["running"]
        manual = c.post("/api/runs", json=_body(a))  # a different search, started by hand
        assert manual.status_code == 200
        c.portal.call(release.set)  # the queue's own start goes on, and finds the manual one
        wait_until(lambda: _states(c) == ["waiting"], what="the item back to waiting")
        runs = [r for r in c.get("/api/runs").json() if r["status"] not in ("done", "cancelled", "failed")]
        assert [r["id"] for r in runs] == [manual.json()["run_id"]]  # only the manual one
        assert svc.seen == []
        c.portal.call(svc.gate.set)
        wait_until(lambda: _states(c) == ["done"], 60, "the queued search runs after the manual one")


def test_pausing_while_the_queue_is_starting_an_item_stops_it(tmp_path):
    svc = PicFake()
    _, b, _ = _srcs(tmp_path)
    with make_client(tmp_path, svc) as c:
        c.post("/api/queue/pause")
        _add(c, _body(b))
        # As in the test above: the start's own health check, the second one, is held until the pause is in.
        release, held, health = asyncio.Event(), threading.Event(), svc.health

        async def slow_start():
            if svc.health_calls == 1 and not held.is_set():
                held.set()
                await release.wait()
            return await health()

        svc.health = slow_start
        c.post("/api/queue/resume")
        wait_until(held.is_set, what="the queue's start, in its health check")
        assert _states(c) == ["running"]
        c.post("/api/queue/pause")  # inside the window
        c.portal.call(release.set)
        wait_until(lambda: _states(c) == ["waiting"], what="the item waiting again")
        assert svc.seen == [] and not [r for r in c.get("/api/runs").json()]
        c.post("/api/queue/resume")
        wait_until(lambda: _states(c) == ["done"], 60)


def test_a_skip_between_the_start_and_the_stored_run_id_cancels_the_run(tmp_path):
    """The item is "running" with no run id while its search starts. A Skip then has no run to cancel; the run, once
    started, must be cancelled instead of going on under a "skipped" row (and blocking the next item)."""
    from crawler_app.search_queue import QueueRunner

    store = QueueStore(tmp_path / "queue.json")
    store.add({"folder": "a"}, False, "a")
    store.add({"folder": "b"}, False, "b")
    store.paused = False

    class FakeRun:
        id = "run-a"
        finished = False
        status = "running"
        message = ""
        storage = None
        cancelled = False

        def cancel(self):
            self.cancelled = True
            self.finished = True
            self.status = "cancelled"

    runs: dict = {}
    made = []

    async def start(item):
        if item["label"] == "a":
            assert await runner.skip_current() is True  # the user presses Skip while it is being started
        run = FakeRun()
        run.id = f"run-{item['label']}"
        runs[run.id] = run
        made.append(run)
        return run

    runner = QueueRunner(store, start, lambda: runs, tick_s=0.01)

    async def go():
        await runner.tick()
        assert made[0].cancelled is True  # not left going
        assert store.snapshot()["items"][0]["state"] == "skipped"
        await runner.tick()  # nothing active any more: b starts
        assert [r.id for r in made] == ["run-a", "run-b"] and made[1].cancelled is False

    asyncio.run(go())
