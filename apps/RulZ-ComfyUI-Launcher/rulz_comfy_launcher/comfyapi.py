"""Reads a running ComfyUI server's own status (queue and GPU memory) over its HTTP API.

``GET /prompt`` says how many jobs run and wait; ``GET /system_stats`` says how much GPU
memory the server's PyTorch holds. ``StatusPoller`` asks every watched server each
interval without ever blocking the window (Qt network replies are asynchronous), and
notices a server that stopped answering, so a stuck server is not mistaken for an idle one.
``QueueReading`` is one extra look at one server's queue, right before it is stopped.
``StatusPoller.read_jobs`` reads the finished jobs (see jobs.py), apart from the status rounds.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from time import monotonic
from typing import Callable

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply, QNetworkRequest

from .jobs import HISTORY_LIMIT, JOBS_LIMIT, UNFILTERED_LIMIT, parse_history, parse_jobs, server_time

_GIB = 1024 ** 3
_DOT = chr(0xB7)

_NEWEST = "sort_by=created_at&sort_order=desc"
# The ways to ask for the finished jobs, the newest ComfyUI first.
_JOB_WAYS = (
    (f"/api/jobs?status=completed,failed,cancelled&{_NEWEST}&limit={JOBS_LIMIT}", parse_jobs),
    (f"/api/jobs?{_NEWEST}&limit={UNFILTERED_LIMIT}", parse_jobs),   # it does not know a status (HTTP 400)
    (f"/history?max_items={HISTORY_LIMIT}", parse_history),          # it has no /api/jobs
)
_HISTORY_WAY = len(_JOB_WAYS) - 1


@dataclass(frozen=True)
class DeviceStatus:
    """One GPU as ComfyUI reports it (bytes)."""
    name: str
    index: int
    vram_total: int
    vram_free: int
    torch_vram_total: int


@dataclass(frozen=True)
class ServerStatus:
    """What one server said in one round: its queue and its devices."""
    running: int
    pending: int
    devices: tuple[DeviceStatus, ...]
    read_at: float

    @property
    def busy(self) -> bool:
        return self.running + self.pending > 0

    @property
    def server_vram_bytes(self) -> int:
        """GPU memory this server's PyTorch has reserved (not the whole card's use)."""
        return sum(d.torch_vram_total for d in self.devices)

    def text(self) -> str:
        parts = [f"{self.running} running", f"{self.pending} waiting"] if self.busy else ["Idle"]
        if not self.devices or any(d.vram_total > 0 for d in self.devices):   # not for a server on the CPU
            parts.append(f"{self.server_vram_bytes / _GIB:.1f} GB")
        return f" {_DOT} ".join(parts)


def _count(value) -> int | None:
    return len(value) if isinstance(value, (list, tuple)) else None


def parse_queue(data) -> tuple[int, int] | None:
    """(running, pending) from a ``/queue`` answer, or None when it is not that shape."""
    if not isinstance(data, dict):
        return None
    running, pending = _count(data.get("queue_running")), _count(data.get("queue_pending"))
    if running is None or pending is None:
        return None
    return running, pending


def parse_queue_size(data) -> tuple[int, int] | None:
    """(running, pending) from a ``GET /prompt`` answer (``{"exec_info": {"queue_remaining": n}}``), or None
    when it is not that shape. The number counts the running job too, and ComfyUI runs one job at a time."""
    info = data.get("exec_info") if isinstance(data, dict) else None
    count = info.get("queue_remaining") if isinstance(info, dict) else None
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        return None
    return min(count, 1), max(0, count - 1)


def _int(value, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):   # JSON's 1e999, NaN
        return int(value)
    return default


def parse_system_stats(data) -> tuple[DeviceStatus, ...] | None:
    """The devices from a ``/system_stats`` answer; junk entries are skipped, a bad shape is None."""
    if not isinstance(data, dict):
        return None
    devices = data.get("devices")
    if not isinstance(devices, list):
        return None
    out = []
    for i, d in enumerate(devices):
        if not isinstance(d, dict):
            continue
        # For the CPU ComfyUI reports the PC's RAM in the memory fields: no GPU memory, so zero here.
        card = d if d.get("type") not in ("cpu", "mps") else {}
        out.append(DeviceStatus(
            name=str(d.get("name", "")),
            index=_int(d.get("index"), i),
            vram_total=_int(card.get("vram_total")),
            vram_free=_int(card.get("vram_free")),
            torch_vram_total=_int(card.get("torch_vram_total")),
        ))
    return tuple(out)


def _loads(raw: bytes):
    try:
        return json.loads(bytes(raw).decode("utf-8", "replace"))
    except (ValueError, RecursionError):   # RecursionError: lists nested thousands deep
        return None


def _send(nam: QNetworkAccessManager, base_url: str, path: str, timeout_ms: int) -> QNetworkReply:
    req = QNetworkRequest(QUrl(base_url + path))
    req.setTransferTimeout(int(timeout_ms))
    req.setAttribute(QNetworkRequest.Attribute.CacheLoadControlAttribute,
                     QNetworkRequest.CacheLoadControl.AlwaysNetwork)
    reply = nam.get(req)
    if base_url.startswith("https:"):
        # The user's own server on this PC, often with a self-signed certificate.
        reply.sslErrors.connect(lambda _errs, r=reply: r.ignoreSslErrors())
    return reply


class QueueReading(QObject):
    """One look at a server's queue, for a decision that cannot wait for the next round.

    ``done`` is called once, from the event loop and never from the constructor, with (running, pending), or
    with None when there was no usable answer within ``timeout_ms`` (all of it together). Not at all after
    ``cancel``."""

    def __init__(self, nam: QNetworkAccessManager, url: str, done: Callable[[tuple[int, int] | None], None],
                 timeout_ms: int, parent: QObject | None = None):
        super().__init__(parent)
        self._nam = nam
        self._url = url.rstrip("/")
        self._done: Callable[[tuple[int, int] | None], None] | None = done
        self._timeout_ms = int(timeout_ms)
        self._reply: QNetworkReply | None = None
        self._finished = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(lambda: self._finish(None))
        self._timer.start(self._timeout_ms)
        self._get(StatusPoller._PATHS["queue"])

    def cancel(self) -> None:
        self._done = None
        self._finish(None)

    def _get(self, path: str) -> None:
        reply = _send(self._nam, self._url, path, self._timeout_ms)
        self._reply = reply
        reply.finished.connect(lambda: self._on_reply(reply, path))

    def _on_reply(self, reply: QNetworkReply, path: str) -> None:
        if self._finished or reply is not self._reply:
            return
        self._reply = None
        code = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        parsed = None
        full = path == StatusPoller._FULL_QUEUE
        if reply.error() == QNetworkReply.NetworkError.NoError and (code is None or int(code) == 200):
            parsed = (parse_queue if full else parse_queue_size)(_loads(reply.readAll().data()))
        reply.deleteLater()
        if parsed is None and not full and code in (200, 404, 405):
            self._get(StatusPoller._FULL_QUEUE)   # it answers, but not with the size (see StatusPoller)
            return
        self._finish(parsed)

    def _finish(self, result: tuple[int, int] | None) -> None:
        if self._finished:
            return
        self._finished = True
        self._timer.stop()
        reply, self._reply = self._reply, None
        if reply is not None:
            reply.finished.disconnect()   # an aborted reply still emits finished
            reply.abort()
            reply.deleteLater()
        # Not from inside the network reply's own signal: the answer may open a box (a nested event loop).
        QTimer.singleShot(0, self, lambda: self._deliver(result))

    def _deliver(self, result: tuple[int, int] | None) -> None:
        done, self._done = self._done, None
        self.deleteLater()
        if done is not None:
            done(result)


class _Watch:
    """The state of one watched server. A new object per watch, so a late reply can tell it is stale."""

    def __init__(self, profile_id: str, url: str):
        self.profile_id = profile_id
        self.url = url.rstrip("/")
        self.replies: dict[str, QNetworkReply] = {}   # kind -> reply in flight
        self.results: dict[str, object] = {}           # kind -> parsed value, or None for a failure
        self.answered = False                          # a round succeeded at least once
        self.responding = True
        self.fails = 0
        self.full_queue = False                        # /prompt does not give the queue's size: read /queue
        self.jobs_reply: QNetworkReply | None = None   # apart from ``replies``: not part of a round
        self.jobs_way = 0                              # which of _JOB_WAYS this server answers

    @property
    def in_flight(self) -> bool:
        return bool(self.replies)


class StatusPoller(QObject):
    """Polls ``/prompt`` (the queue's size) and ``/system_stats`` of each watched server on a timer.

    Not ``/queue``: its answer holds the whole workflow of every waiting job, megabytes for a long queue, made
    by the server and parsed in the GUI thread each round. It is only read when ``/prompt`` does not have the size.

    ``status(profile_id, ServerStatus)`` fires when both replies of a round arrived and parsed.
    ``responding(profile_id, bool)`` fires False once after ``fail_limit`` failed rounds in a row,
    and True once when a round succeeds again; never for a server that has not answered yet
    (it is still loading). ``round_failed(profile_id)`` fires for every failed round, so a caller
    can treat the gap as unknown even before ``responding(False)``.
    """
    status = Signal(str, object)
    responding = Signal(str, bool)
    round_failed = Signal(str)
    # (profile_id, list of jobs.Job or None when the read failed, the server's time in ms or None): the
    # answer to ``read_jobs``.
    jobs = Signal(str, object, object)

    _PATHS = {"queue": "/prompt", "stats": "/system_stats"}
    _FULL_QUEUE = "/queue"

    def __init__(self, interval_ms: int = 5000, timeout_ms: int = 3000, fail_limit: int = 3,
                 parent: QObject | None = None, jobs_timeout_ms: int = 10000, *, deadline_ms: int = 30000,
                 max_bytes: int = 64 * 1024 * 1024):
        super().__init__(parent)
        self._timeout_ms = int(timeout_ms)       # without any new data
        self._jobs_timeout_ms = int(jobs_timeout_ms)
        self._deadline_ms = int(deadline_ms)     # for a whole answer, also one that keeps trickling
        self._max_bytes = int(max_bytes)         # a long /queue is a few MB
        self._fail_limit = max(1, int(fail_limit))
        self._watches: dict[str, _Watch] = {}
        self._nam = QNetworkAccessManager(self)
        # The user's own server: never through a system proxy (as in ui/page_opener.py).
        self._nam.setProxy(QNetworkProxy(QNetworkProxy.ProxyType.NoProxy))
        self._timer = QTimer(self)
        self._timer.setInterval(int(interval_ms))
        self._timer.timeout.connect(self.poll_now)

    # -- watching ----------------------------------------------------------
    def watch(self, profile_id: str, url: str) -> None:
        cur = self._watches.get(profile_id)
        if cur is not None:
            if cur.url == url.rstrip("/"):
                return
            self.unwatch(profile_id)
        self._watches[profile_id] = _Watch(profile_id, url)
        if not self._timer.isActive():
            self._timer.start()
        QTimer.singleShot(0, self, lambda pid=profile_id: self._poll(pid))

    def unwatch(self, profile_id: str) -> None:
        w = self._watches.pop(profile_id, None)
        if w is not None:
            self._abort(w)
        if not self._watches:
            self._timer.stop()

    def unwatched_all(self) -> None:
        for pid in list(self._watches):
            self.unwatch(pid)

    def watched(self) -> list[str]:
        return list(self._watches)

    def set_interval(self, interval_ms: int) -> None:
        if self._timer.interval() != int(interval_ms):
            self._timer.setInterval(int(interval_ms))

    def read_queue(self, url: str, done: Callable[[tuple[int, int] | None], None],
                   timeout_ms: int = 1000) -> QueueReading:
        """One fresh look at the queue of the server at ``url``, apart from the rounds (see QueueReading)."""
        return QueueReading(self._nam, url, done, timeout_ms, self)

    # -- finished jobs -----------------------------------------------------
    def read_jobs(self, profile_id: str) -> bool:
        """Ask a watched server for its finished jobs; ``jobs`` answers. False when it is not watched or a
        read is out already. A failed or slow one never counts as a missed status round."""
        w = self._watches.get(profile_id)
        if w is None or w.jobs_reply is not None:
            return False
        self._get_jobs(w, w.jobs_way)
        return True

    def _get_jobs(self, w: _Watch, way: int) -> None:
        reply = _send(self._nam, w.url, _JOB_WAYS[way][0], self._jobs_timeout_ms)
        w.jobs_reply = reply
        reply.finished.connect(lambda: self._on_jobs(w, way, reply))
        self._limit(reply)

    def _on_jobs(self, w: _Watch, way: int, reply: QNetworkReply) -> None:
        if self._watches.get(w.profile_id) is not w or w.jobs_reply is not reply:
            reply.deleteLater()    # unwatched (or re-watched) meanwhile: drop it
            return
        w.jobs_reply = None
        code = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        parsed = None
        if reply.error() == QNetworkReply.NetworkError.NoError and (code is None or int(code) == 200):
            parsed = _JOB_WAYS[way][1](_loads(reply.readAll().data()))
        server_ms = server_time(reply.rawHeader("Date").data())
        reply.deleteLater()
        if way < _HISTORY_WAY and code in (404, 405):
            self._get_jobs(w, _HISTORY_WAY)
            return
        if way == 0 and code == 400:
            self._get_jobs(w, 1)
            return
        if parsed is not None:
            w.jobs_way = way
        self.jobs.emit(w.profile_id, parsed, server_ms)

    # -- polling -----------------------------------------------------------
    def poll_now(self) -> None:
        for pid in list(self._watches):
            self._poll(pid)

    def _poll(self, profile_id: str) -> None:
        w = self._watches.get(profile_id)
        if w is None or w.in_flight:
            return    # never two requests of one kind at once: wait for (or time out) the last round
        w.results = {}
        for kind, path in self._PATHS.items():
            self._get(w, kind, self._FULL_QUEUE if kind == "queue" and w.full_queue else path)

    def _get(self, w: _Watch, kind: str, path: str) -> None:
        reply = _send(self._nam, w.url, path, self._timeout_ms)
        w.replies[kind] = reply
        reply.finished.connect(lambda: self._on_finished(w, kind, reply, path))
        self._limit(reply)

    def _limit(self, reply: QNetworkReply) -> None:
        """An answer that is too big or takes too long is aborted: it finishes with an error, a failed round."""
        reply.downloadProgress.connect(self._on_progress)
        deadline = QTimer(reply)
        deadline.setSingleShot(True)
        # Not timeout.connect(reply.abort): PySide keeps a little memory for good for each such connect.
        deadline.timeout.connect(self._on_deadline)
        deadline.start(self._deadline_ms)

    def _on_deadline(self) -> None:
        self.sender().parent().abort()

    def _on_progress(self, received: int, _total: int) -> None:
        # Not a lambda that holds the reply: that crashed when the poller was destroyed after _abort(), as on exit.
        if received > self._max_bytes:
            self.sender().abort()

    def _abort(self, w: _Watch) -> None:
        replies, w.replies = list(w.replies.values()), {}
        if w.jobs_reply is not None:
            replies.append(w.jobs_reply)
            w.jobs_reply = None
        for r in replies:
            r.finished.disconnect()    # an aborted reply still emits finished: nobody should hear it
            r.abort()
            r.deleteLater()

    def _on_finished(self, w: _Watch, kind: str, reply: QNetworkReply, path: str) -> None:
        if self._watches.get(w.profile_id) is not w or w.replies.get(kind) is not reply:
            reply.deleteLater()    # unwatched (or re-watched) meanwhile: drop it
            return
        del w.replies[kind]
        parsed = None
        code = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        if reply.error() == QNetworkReply.NetworkError.NoError:
            if code is None or int(code) == 200:
                data = _loads(reply.readAll().data())
                parse = (parse_system_stats if kind == "stats"
                         else parse_queue if path == self._FULL_QUEUE else parse_queue_size)
                parsed = parse(data)
        reply.deleteLater()
        if parsed is None and kind == "queue" and path != self._FULL_QUEUE and code in (200, 404, 405):
            self._get(w, kind, self._FULL_QUEUE)   # it answers, but not with the size: same round, the long way
            return
        if path == self._FULL_QUEUE and parsed is not None:
            w.full_queue = True
        w.results[kind] = parsed
        if not w.replies:
            self._finish_round(w)

    def _finish_round(self, w: _Watch) -> None:
        queue, devices = w.results.get("queue"), w.results.get("stats")
        if queue is None or devices is None:
            w.fails += 1
            self.round_failed.emit(w.profile_id)
            if w.answered and w.responding and w.fails >= self._fail_limit:
                w.responding = False
                self.responding.emit(w.profile_id, False)
            return
        w.fails = 0
        w.answered = True
        if not w.responding:
            w.responding = True
            self.responding.emit(w.profile_id, True)
        self.status.emit(w.profile_id, ServerStatus(queue[0], queue[1], devices, monotonic()))
