"""rulztrainer/app/live.py: the /api/v1/live WebSocket (docs/new-ui-contract.md, "Live connection"), on a fresh
FastAPI app with fake hooks and short intervals."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.app import api, live  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402

URL = "ws://127.0.0.1:7870/api/v1/live"  # (TestClient joins a bare path onto ws://testserver, whatever its base_url)
ORIGIN = {"origin": "http://127.0.0.1:7870"}
# fast topics and pings; a roomy hello timeout (a slow test machine must not turn a handshake into a 4401)
FAST = live.Timing(hello_timeout=10.0, current_every=0.02, machine_every=0.05, ping_every=0.03)


def make_world(tmp_path, timing):
    job = JobState(job_file=tmp_path / "job.json")
    queue = {"waiting": [], "paused": False}
    hooks = api.Hooks(version="4.71.3", job=job, history_root=lambda: tmp_path / "history",
                      queue_snapshot=lambda: queue,
                      disk_rows=lambda: [{"label": "runs", "free": 100.0, "total": 200.0, "path": "C:/x",
                                          "level": "ok"}])
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(), timing=timing)
    client = TestClient(app, base_url="http://127.0.0.1:7870", client=("127.0.0.1", 50000))
    return SimpleNamespace(app=app, ui=ui, client=client, queue=queue, hooks=hooks)


@pytest.fixture
def world(tmp_path):
    return make_world(tmp_path, FAST)


def closed_with(ws) -> int:
    with pytest.raises(WebSocketDisconnect) as e:
        for _ in range(100):
            ws.receive_json()
    return e.value.code


def next_event(ws, limit=400) -> dict:
    """The next event, skipping pings (they come every 30 ms here, so this never waits for ever)."""
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == "event":
            return msg
        assert msg == {"type": "ping"}, msg
    raise AssertionError("no event")


def say_hello(world, ws):
    ws.send_json({"type": "hello", "token": world.ui.tokens.issue()})
    assert ws.receive_json() == {"type": "hello", "version": "4.71.3"}


@pytest.mark.parametrize("headers", [{"origin": "http://evil.example"}, {"origin": "http://127.0.0.1:7871"},
                                     {}, {"origin": "null"},
                                     {"origin": "http://evil.example:7870", "host": "evil.example:7870"}])
def test_a_wrong_origin_or_host_is_closed_with_4403(world, headers):
    with world.client.websocket_connect(URL, headers=headers) as ws:
        assert closed_with(ws) == 4403


def test_the_origin_may_be_the_proxys_forwarded_host(world):
    headers = {"origin": "https://mypc.ts.net:7870", "x-forwarded-host": "mypc.ts.net:7870"}
    with world.client.websocket_connect(URL, headers=headers) as ws:
        say_hello(world, ws)


def test_a_late_hello_is_closed_with_4401(tmp_path):
    short = make_world(tmp_path, live.Timing(hello_timeout=0.2, current_every=0.02, machine_every=0.05,
                                             ping_every=0.03))
    with short.client.websocket_connect(URL, headers=ORIGIN) as ws:
        assert closed_with(ws) == 4401  # nothing sent within hello_timeout


def test_hello_and_subscribe_sent_together_as_the_page_does(world):
    """web/src/live.ts sends hello and subscribe back to back on open, without waiting for the hello answer."""
    with world.client.websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_json({"type": "hello", "token": world.ui.tokens.issue()})
        ws.send_json({"type": "subscribe", "topics": ["current", "machine"]})
        assert ws.receive_json() == {"type": "hello", "version": "4.71.3"}
        got = {next_event(ws)["topic"], next_event(ws)["topic"]}
        assert got == {"current", "machine"}


@pytest.mark.parametrize("first", [{"type": "hello", "token": "wrong"}, {"type": "hello"},
                                   {"type": "subscribe", "topics": ["current"]}, "not json", [1, 2]])
def test_a_wrong_hello_is_closed_with_4401(world, first):
    with world.client.websocket_connect(URL, headers=ORIGIN) as ws:
        if isinstance(first, str):
            ws.send_text(first)
        else:
            ws.send_json(first)
        assert closed_with(ws) == 4401


def test_the_hello_timeout_is_10_s_by_default():
    t = live.Timing()
    assert (t.hello_timeout, t.current_every, t.machine_every, t.ping_every) == (10.0, 1.0, 10.0, 25.0)


def test_subscribe_sends_the_value_then_only_changes(world):
    with world.client.websocket_connect(URL, headers=ORIGIN) as ws:
        say_hello(world, ws)
        ws.send_json({"type": "subscribe", "topics": ["current", "no-such-topic", 7]})
        first = next_event(ws)
        assert first["topic"] == "current" and set(first["data"]) == {"run", "queue", "autostop"}
        assert first["data"]["queue"] == {"waiting": 0, "paused": False}
        # nothing changed: only pings for a while (many current checks run meanwhile)
        for _ in range(15):
            assert ws.receive_json() == {"type": "ping"}
        world.queue["waiting"] = [{"job": "a"}]
        changed = next_event(ws)
        assert changed["topic"] == "current" and changed["data"]["queue"] == {"waiting": 1, "paused": False}
        assert world.ui.cache.computed["machine"] == 0  # never subscribed: never read


def test_a_new_subscribe_replaces_the_set_and_sends_values_again(world):
    with world.client.websocket_connect(URL, headers=ORIGIN) as ws:
        say_hello(world, ws)
        ws.send_json({"type": "subscribe", "topics": ["current"]})
        assert next_event(ws)["topic"] == "current"
        ws.send_json({"type": "subscribe", "topics": ["machine"]})
        ev = next_event(ws)
        while ev["topic"] == "current":  # (one may have been on its way before the new subscribe)
            ev = next_event(ws)
        assert ev == {"type": "event", "topic": "machine",
                      "data": {"machine": {"free_gb": 100.0, "level": "ok",
                                           "rows": [{"label": "runs", "free": 100.0, "total": 200.0,
                                                     "path": "C:/x"}]}, "credit": None}}
        world.queue["waiting"] = [{"job": "a"}, {"job": "b"}]  # a change to a topic no longer subscribed
        for _ in range(15):
            msg = ws.receive_json()
            assert msg == {"type": "ping"}, msg
        ws.send_json({"type": "subscribe", "topics": ["machine"]})  # the same set again: its value again
        assert next_event(ws)["topic"] == "machine"


def test_pings_keep_coming(world):
    with world.client.websocket_connect(URL, headers=ORIGIN) as ws:
        say_hello(world, ws)
        assert [ws.receive_json() for _ in range(3)] == [{"type": "ping"}] * 3


def test_the_topic_cache_reads_once_per_interval_for_every_page():
    calls = []
    clock = SimpleNamespace(t=0.0)
    cache = live.TopicCache({"current": lambda: calls.append(1) or {"n": len(calls)}}, live.Timing(),
                            clock=lambda: clock.t)
    assert cache.get("current") == {"n": 1} and cache.get("current") == {"n": 1}  # a second page: the same reading
    clock.t += 0.9
    assert cache.get("current") == {"n": 2} and len(calls) == 2


def test_bad_messages_after_the_hello_are_ignored(world):
    with world.client.websocket_connect(URL, headers=ORIGIN) as ws:
        say_hello(world, ws)
        ws.send_text("{broken")
        ws.send_json({"type": "subscribe", "topics": "current"})  # not a list: an empty set
        ws.send_json({"type": "who knows"})
        ws.send_json({"type": "subscribe", "topics": ["current"]})
        assert next_event(ws)["topic"] == "current"
        json.dumps(world.ui.cache.computed)
