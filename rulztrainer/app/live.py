"""GET /api/v1/live, the new UI's one WebSocket (docs/new-ui-contract.md, "Live connection").

1. Origin and Host are checked first: a wrong one is closed with 4403 before anything is read.
2. The first message must be {"type": "hello", "token": <the page's token>} within 10 s: else 4401.
3. {"type": "subscribe", "topics": [...]} replaces the set (unknown topics are ignored). Right after it each
   subscribed topic's current value is sent, then only changes: {"type": "event", "topic", "data"}.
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

from .security import HostPolicy, TokenStore, origin_allowed

CLOSE_ORIGIN = 4403
CLOSE_TOKEN = 4401


@dataclass
class Timing:
    hello_timeout: float = 10.0
    current_every: float = 1.0
    machine_every: float = 10.0
    ping_every: float = 25.0

    def every(self, topic: str) -> float:
        return self.current_every if topic == "current" else self.machine_every


TOPICS = ("current", "machine")


class TopicCache:
    """Each topic's value, computed at most once per its interval whoever asks (every open page shares one reading).
    get() blocks: call it in a worker thread. One lock per topic, so a slow disk read never holds up the run pill."""

    def __init__(self, compute: dict[str, Callable[[], dict]], timing: Timing, clock=time.monotonic):
        self.compute, self.timing, self.clock = compute, timing, clock
        self._locks = {t: threading.Lock() for t in compute}
        self._values: dict[str, tuple[float, dict]] = {}
        self.computed = {t: 0 for t in compute}  # how often each was read (tests: nothing for an unsubscribed one)

    def get(self, topic: str) -> dict:
        with self._locks[topic]:
            seen = self._values.get(topic)
            # (a little under the interval: a page asking on its own 1 s beat still gets a fresh value each time)
            if seen is not None and self.clock() - seen[0] < self.timing.every(topic) * 0.8:
                return seen[1]
            value = self.compute[topic]()
            self.computed[topic] += 1
            self._values[topic] = (self.clock(), value)
            return value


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
        await _run(ws, cache, timing)
    except (WebSocketDisconnect, RuntimeError, ConnectionError):
        return  # the page went away (a send after the close raises one of these)


async def _close(ws: WebSocket, code: int) -> None:
    try:
        await ws.close(code=code)
    except (RuntimeError, ConnectionError):
        pass


async def _run(ws: WebSocket, cache: TopicCache, timing: Timing) -> None:
    loop = asyncio.get_running_loop()
    subscribed: set[str] = set()
    fresh: set[str] = set()  # subscribed just now: their value goes out whether it changed or not
    last: dict[str, str] = {}  # topic -> the JSON last sent
    due: dict[str, float] = {}
    wake = asyncio.Event()

    async def reader():
        while True:
            msg = _parse(await ws.receive())
            if isinstance(msg, dict) and msg.get("type") == "subscribe":
                topics = msg.get("topics")
                chosen = {t for t in topics if isinstance(t, str) and t in TOPICS} if isinstance(topics, list) else set()
                subscribed.clear()
                subscribed.update(chosen)
                fresh.clear()
                fresh.update(chosen)
                for t in list(last):
                    if t not in chosen:
                        del last[t]
                wake.set()

    reading = asyncio.create_task(reader())
    next_ping = loop.time() + timing.ping_every
    try:
        while not reading.done():
            wake.clear()  # (before the work: a subscribe that arrives meanwhile wakes the wait below at once)
            for topic in TOPICS:
                if topic not in subscribed or (topic not in fresh and loop.time() < due.get(topic, 0.0)):
                    continue
                first = topic in fresh
                fresh.discard(topic)
                due[topic] = loop.time() + timing.every(topic)
                value = await asyncio.to_thread(cache.get, topic)
                if topic not in subscribed:
                    continue  # the page changed its mind while it was read
                text = json.dumps(value, sort_keys=True, default=str)
                if first or text != last.get(topic):
                    last[topic] = text
                    await ws.send_json({"type": "event", "topic": topic, "data": value})
            if loop.time() >= next_ping:
                await ws.send_json({"type": "ping"})
                next_ping = loop.time() + timing.ping_every
            wake_at = min([next_ping] + [due.get(t, 0.0) for t in subscribed])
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
