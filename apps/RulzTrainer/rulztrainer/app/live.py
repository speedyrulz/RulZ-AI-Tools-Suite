"""GET /api/v1/live, the new UI's one WebSocket (docs/new-ui-contract.md, "Live connection").

1. Origin and Host are checked first: a wrong one is closed with 4403 before anything is read.
2. The first message must be {"type": "hello", "token": <the page's token>} within 10 s: else 4401.
3. {"type": "subscribe", "topics": [...], "run": "<run id>"} replaces the set (unknown topics are ignored; "run"
   names the run of the run.* topics). Right after it each subscribed topic's current value is sent, then only
   changes: {"type": "event", "topic", "data"}. run.status sends a full answer first, then diffs; run.log sends what
   was appended.
4. {"type": "ping"} every 25 s.

NiceGUI shares the event loop with the classic page, so nothing here reads a file or a process on it: a topic's value
is computed in a worker thread (asyncio.to_thread), at most once per its interval however many pages ask (TopicCache),
and only for topics some connection subscribed to.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass
from typing import Callable

from starlette.websockets import WebSocket, WebSocketDisconnect

from .runview import apply_diff, diff_status, slide_of  # noqa: F401
from .security import HostPolicy, TokenStore, is_local_viewer, origin_allowed

CLOSE_ORIGIN = 4403
CLOSE_TOKEN = 4401


@dataclass
class Timing:
    hello_timeout: float = 10.0
    current_every: float = 1.0
    machine_every: float = 10.0
    ping_every: float = 25.0
    runs_every: float = 2.0
    queue_every: float = 1.0
    run_status_every: float = 1.0
    run_log_every: float = 1.0
    run_images_every: float = 3.0
    gpus_every: float = 2.0
    draft_every: float = 1.0
    fleet_every: float = 2.0  # phase 6: the Fleet's instances and running runs (files the Fleet's ticker writes)
    credit_every: float = 10.0  # phase 6: the account watch's last look (no call to vast.ai)

    def every(self, topic: str) -> float:
        return {"current": self.current_every, "machine": self.machine_every, "runs": self.runs_every,
                "queue": self.queue_every, "run.status": self.run_status_every, "run.log": self.run_log_every,
                "run.images": self.run_images_every, "gpus": self.gpus_every,
                "draft": self.draft_every, "fleet": self.fleet_every,
                "vast.credit": self.credit_every}.get(topic, self.machine_every)


# (draft: the settings draft's {"id", "rev"}, from the draft's own numbers, never the disk)
# (fleet, vast.credit: phase 6, remoterun.fleet_topic and state.credit_topic; {"available": false} on an instance)
GLOBAL_TOPICS = ("current", "machine", "runs", "queue", "gpus", "draft", "fleet", "vast.credit")
RUN_TOPICS = ("run.status", "run.log", "run.images")  # per run id (the subscribe message's "run")
TOPICS = GLOBAL_TOPICS + RUN_TOPICS
RUN_CACHE_KEEP = 8  # runs whose values are kept at once: the cache stays bounded however many runs are visited


class TopicCache:
    """Each topic's value, computed at most once per its interval whoever asks (every open page shares one reading).
    get() blocks: call it in a worker thread. One lock per topic, so a slow disk read never holds up the run pill.
    The run topics are per run id: `compute_run[topic](run_id)`, kept for the last RUN_CACHE_KEEP runs asked about."""

    def __init__(self, compute: dict[str, Callable[[], dict]], timing: Timing, clock=time.monotonic,
                 compute_run: dict[str, Callable[[str], dict]] | None = None):
        self.compute, self.timing, self.clock = compute, timing, clock
        self.compute_run = compute_run or {}
        self._locks = {t: threading.Lock() for t in compute}
        self._values: dict[str, tuple[float, dict]] = {}
        self.computed = {t: 0 for t in [*compute, *self.compute_run]}  # how often each was read (tests)
        self._run_lock = threading.Lock()
        self._run_locks: dict[tuple, threading.Lock] = {}
        self._run_values: dict[tuple, tuple[float, dict]] = {}
        self._run_order: list[str] = []  # run ids, least recently asked first

    def get(self, topic: str, run_id: str | None = None) -> dict:
        if topic in self.compute_run:
            return self._get_run(topic, str(run_id))
        with self._locks[topic]:
            seen = self._values.get(topic)
            # (a little under the interval: a page asking on its own 1 s beat still gets a fresh value each time)
            if seen is not None and self.clock() - seen[0] < self.timing.every(topic) * 0.8:
                return seen[1]
            value = self.compute[topic]()
            self.computed[topic] += 1
            self._values[topic] = (self.clock(), value)
            return value

    def _get_run(self, topic: str, run_id: str) -> dict:
        key = (topic, run_id)
        with self._run_lock:
            if run_id in self._run_order:
                self._run_order.remove(run_id)
            self._run_order.append(run_id)
            while len(self._run_order) > RUN_CACHE_KEEP:
                old = self._run_order.pop(0)
                for k in [k for k in self._run_values if k[1] == old]:
                    del self._run_values[k]
                for k in [k for k in self._run_locks if k[1] == old]:
                    del self._run_locks[k]
            lock = self._run_locks.setdefault(key, threading.Lock())
        with lock:
            seen = self._run_values.get(key)
            if seen is not None and self.clock() - seen[0] < self.timing.every(topic) * 0.8:
                return seen[1]
            value = self.compute_run[topic](run_id)
            self.computed[topic] += 1
            with self._run_lock:
                if run_id in self._run_order:  # (not dropped meanwhile)
                    self._run_values[key] = (self.clock(), value)
            return value

    def run_ids(self) -> list[str]:
        with self._run_lock:
            return list(self._run_order)


def _parse(message: dict):
    """A received WebSocket message as JSON (None when it is not JSON); raises WebSocketDisconnect at the close."""
    if message.get("type") == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code") or 1000)
    raw = message.get("text")
    if raw is None and message.get("bytes") is not None:
        raw = message["bytes"].decode("utf-8", errors="replace")
    try:
        return json.loads(raw) if raw is not None else None
    except ValueError:
        return None


async def serve(ws: WebSocket, *, policy: HostPolicy, tokens: TokenStore, cache: TopicCache, version: str,
                timing: Timing) -> None:
    local = is_local_viewer(ws)
    headers = ws.headers
    if not policy.allowed(headers.get("host")) or not origin_allowed(headers.get("origin"), headers.get("host"),
                                                                     headers.get("x-forwarded-host")):
        await ws.accept()  # (accepted first, so the browser sees the code instead of a failed handshake)
        await ws.close(code=CLOSE_ORIGIN)
        return
    await ws.accept()
    try:
        hello = _parse(await asyncio.wait_for(ws.receive(), timing.hello_timeout))
    except asyncio.TimeoutError:
        await _close(ws, CLOSE_TOKEN)
        return
    except WebSocketDisconnect:
        return
    if not (isinstance(hello, dict) and hello.get("type") == "hello" and tokens.check(hello.get("token"))):
        await _close(ws, CLOSE_TOKEN)
        return
    try:
        await ws.send_json({"type": "hello", "version": version})
        await _run(ws, cache, timing, local)
    except (WebSocketDisconnect, RuntimeError, ConnectionError):
        return  # the page went away (a send after the close raises one of these)


async def _close(ws: WebSocket, code: int) -> None:
    try:
        await ws.close(code=code)
    except (RuntimeError, ConnectionError):
        pass




RUN_ID_MAX = 300


def render(topic: str, run_id: str | None, value, mem: dict, first: bool, local: bool):
    """What to send for a topic's fresh value, or None when nothing changed. `mem` is this connection's memory of the
    key (what it was last sent)."""
    if topic == "queue" and not local and isinstance(value, dict):
        value = {**value, "after": None}
    if topic == "run.status":
        return _render_status(run_id, value, mem, first)
    if topic == "run.log":
        return _render_log(run_id, value, mem, first)
    if topic == "run.images":
        data = {"id": run_id, "rev": value.get("rev") if isinstance(value, dict) else None}
        if isinstance(value, dict) and value.get("missing"):
            data["missing"] = True
    else:
        data = value
    text = json.dumps(data, sort_keys=True, default=str)
    if first or text != mem.get("text"):
        mem["text"] = text
        return data
    return None


def _render_status(run_id, value, mem: dict, first: bool):
    if not isinstance(value, dict) or value.get("missing"):
        text = json.dumps(value, sort_keys=True, default=str)
        if first or text != mem.get("text"):
            mem.update(text=text, value=None)
            return {"id": run_id, "missing": True}
        return None
    old = mem.get("value")
    if first or old is None or not isinstance(old.get("status"), dict) or not isinstance(value.get("status"), dict) \
            or old.get("canonical") != value.get("canonical"):
        mem.update(value=value, text=None)
        return {"id": run_id, "full": value}
    if old is value or old == value:
        return None
    diff = diff_status(old["status"], value["status"])
    rest = {k: v for k, v in value.items() if k != "status" and old.get(k) != v}
    mem["value"] = value
    if not (diff["set"] or diff["drop"] or diff["slide"] or rest):
        return None
    return {"id": run_id, "diff": diff, "rest": rest}


def _render_log(run_id, value, mem: dict, first: bool):
    lines = list(value.get("lines") or []) if isinstance(value, dict) else []
    old = mem.get("lines")
    mem["lines"] = lines
    if first or old is None:
        return {"id": run_id, "reset": True, "lines": lines}
    if old == lines:
        return None
    slid = slide_of(old, lines)
    if slid is None:
        return {"id": run_id, "reset": True, "lines": lines}
    return {"id": run_id, "append": slid[1]}


async def _run(ws: WebSocket, cache: TopicCache, timing: Timing, local: bool = True) -> None:
    loop = asyncio.get_running_loop()
    subscribed: set[tuple] = set()  # (topic, run id or None)
    fresh: set[tuple] = set()  # subscribed just now: their value goes out whether it changed or not
    mem: dict[tuple, dict] = {}  # per key: what this connection was last sent
    due: dict[tuple, float] = {}
    wake = asyncio.Event()

    async def reader():
        while True:
            msg = _parse(await ws.receive())
            if isinstance(msg, dict) and msg.get("type") == "subscribe":
                topics = msg.get("topics")
                run = msg.get("run")
                run = run if isinstance(run, str) and 0 < len(run) <= RUN_ID_MAX else None
                chosen: set[tuple] = set()
                for t in topics if isinstance(topics, list) else []:
                    if isinstance(t, str) and t in GLOBAL_TOPICS:
                        chosen.add((t, None))
                    elif isinstance(t, str) and t in RUN_TOPICS and run is not None:
                        chosen.add((t, run))
                subscribed.clear()
                subscribed.update(chosen)
                fresh.clear()
                fresh.update(chosen)
                for k in list(mem):
                    if k not in chosen:
                        del mem[k]
                for k in chosen:
                    mem.pop(k, None)  # (a new subscribe sends the full value again)
                wake.set()

    reading = asyncio.create_task(reader())
    next_ping = loop.time() + timing.ping_every
    try:
        while not reading.done():
            wake.clear()  # (before the work: a subscribe that arrives meanwhile wakes the wait below at once)
            for key in sorted(subscribed, key=lambda k: (k[0], k[1] or "")):
                topic, run_id = key
                if key not in subscribed or (key not in fresh and loop.time() < due.get(key, 0.0)):
                    continue
                first = key in fresh
                fresh.discard(key)
                due[key] = loop.time() + timing.every(topic)
                value = await asyncio.to_thread(cache.get, topic, run_id)
                if key not in subscribed:
                    continue  # the page changed its mind while it was read
                data = render(topic, run_id, value, mem.setdefault(key, {}), first, local)
                if data is not None:
                    event = {"type": "event", "topic": topic, "data": data}
                    await ws.send_text(json.dumps(event, default=str))
            if loop.time() >= next_ping:
                await ws.send_json({"type": "ping"})
                next_ping = loop.time() + timing.ping_every
            wake_at = min([next_ping] + [due.get(k, 0.0) for k in subscribed])
            if fresh:
                continue
            waiter = asyncio.ensure_future(wake.wait())
            await asyncio.wait({reading, waiter}, timeout=max(0.0, wake_at - loop.time()),
                               return_when=asyncio.FIRST_COMPLETED)
            waiter.cancel()
        reading.result()  # (raises the reader's WebSocketDisconnect: the page went away)
    finally:
        if not reading.done():
            reading.cancel()
        elif not reading.cancelled():
            reading.exception()  # (retrieved, so asyncio does not log it as never retrieved)
