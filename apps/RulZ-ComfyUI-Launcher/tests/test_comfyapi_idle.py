"""Server status reader (against a local fake HTTP server) and the idle stop logic. No ComfyUI, no GPU."""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from rulz_comfy_launcher.comfyapi import (DeviceStatus, ServerStatus, StatusPoller, parse_queue, parse_queue_size,
                                          parse_system_stats)
from rulz_comfy_launcher.idle import IdleTracker

GIB = 1024 ** 3
DOT = chr(0xB7)

QUEUE_OK = {"queue_running": [[0, "a"]], "queue_pending": [[1, "b"], [2, "c"]]}
STATS_OK = {"system": {"os": "posix"},
            "devices": [{"name": "cuda:0 RTX", "type": "cuda", "index": 0, "vram_total": 24 * GIB,
                         "vram_free": 8 * GIB, "torch_vram_total": 14 * GIB,
                         "torch_vram_free": 1 * GIB}]}


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


# --------------------------------------------------------------------------
# parsers and text
# --------------------------------------------------------------------------
def test_parse_queue_real_and_broken():
    assert parse_queue(QUEUE_OK) == (1, 2)
    assert parse_queue({"queue_running": [], "queue_pending": []}) == (0, 0)
    for bad in (None, [], "x", 5, {}, {"queue_running": []}, {"queue_running": 1, "queue_pending": 2},
                {"queue_running": None, "queue_pending": []}):
        assert parse_queue(bad) is None


def test_parse_system_stats_real_and_broken():
    devs = parse_system_stats(STATS_OK)
    assert devs == (DeviceStatus("cuda:0 RTX", 0, 24 * GIB, 8 * GIB, 14 * GIB),)
    assert parse_system_stats({"devices": []}) == ()
    for bad in (None, [], "x", {}, {"devices": "no"}, {"devices": None}):
        assert parse_system_stats(bad) is None
    # Junk entries are skipped; missing numbers become 0.
    got = parse_system_stats({"devices": ["junk", 3, {"name": "cpu"}, {"torch_vram_total": "x", "index": True}]})
    assert [d.name for d in got] == ["cpu", ""]
    assert all(d.torch_vram_total == 0 for d in got)


def _status(running=0, pending=0, torch_gb=14.2):
    dev = DeviceStatus("g", 0, 24 * GIB, 8 * GIB, int(torch_gb * GIB))
    return ServerStatus(running, pending, (dev,), 0.0)


def test_server_status_text_and_properties():
    assert _status().busy is False
    assert _status(2, 5).busy is True
    assert _status(0, 1).busy is True
    assert _status(2, 5).text() == f"2 running {DOT} 5 waiting {DOT} 14.2 GB"
    assert _status().text() == f"Idle {DOT} 14.2 GB"
    two = ServerStatus(0, 0, (DeviceStatus("a", 0, 1, 1, GIB), DeviceStatus("b", 1, 1, 1, GIB)), 0.0)
    assert two.server_vram_bytes == 2 * GIB
    assert ServerStatus(0, 0, (), 0.0).text() == f"Idle {DOT} 0.0 GB"


# --------------------------------------------------------------------------
# the poller, against a fake server
# --------------------------------------------------------------------------
class FakeComfy:
    """A local HTTP server whose behaviour per path can be changed while the test runs."""

    def __init__(self):
        self.mode = "ok"        # ok | slow | error | junk
        self.delay = 0.0
        self.hits: list[str] = []
        self.answers = {"/prompt": {"exec_info": {"queue_remaining": 3}}, "/queue": QUEUE_OK,
                        "/system_stats": STATS_OK}
        self.missing = 404
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.hits.append(self.path)
                if outer.mode == "slow":
                    time.sleep(outer.delay)
                if outer.mode == "error":
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path not in outer.answers:
                    self.send_response(outer.missing)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if outer.mode == "junk":
                    body = b"<html>not json"
                else:
                    body = json.dumps(outer.answers[self.path]).encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def fake(qapp):
    f = FakeComfy()
    yield f
    f.close()


def pump(cond, timeout=5.0):
    """Run the Qt event loop until cond() is true or the timeout passes."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def pump_for(seconds):
    pump(lambda: False, seconds)


class Recorder:
    def __init__(self, poller):
        self.statuses: list[tuple[str, ServerStatus]] = []
        self.resp: list[tuple[str, bool]] = []
        poller.status.connect(lambda pid, st: self.statuses.append((pid, st)))
        poller.responding.connect(lambda pid, ok: self.resp.append((pid, ok)))
        self.failed: list[str] = []
        poller.round_failed.connect(self.failed.append)


def make_poller(**kw):
    kw.setdefault("interval_ms", 60)
    kw.setdefault("timeout_ms", 300)
    p = StatusPoller(**kw)
    return p, Recorder(p)


def test_poller_reads_status(fake):
    p, rec = make_poller()
    p.watch("a", fake.url)
    assert pump(lambda: rec.statuses)
    pid, st = rec.statuses[0]
    assert pid == "a" and (st.running, st.pending) == (1, 2)
    assert st.server_vram_bytes == 14 * GIB and st.read_at > 0
    assert "/prompt" in fake.hits and "/system_stats" in fake.hits
    assert "/queue" not in fake.hits            # it holds every waiting workflow
    assert rec.resp == []
    p.unwatched_all()


@pytest.mark.parametrize("answer, missing", [({"exec_info": {}}, 404), ([], 404), (None, 404), (None, 405)])
def test_poller_reads_the_whole_queue_when_the_size_is_not_given(fake, answer, missing):
    if answer is None:
        del fake.answers["/prompt"]
    else:
        fake.answers["/prompt"] = answer
    fake.missing = missing
    p, rec = make_poller(interval_ms=40)
    p.watch("a", fake.url)
    assert pump(lambda: len(rec.statuses) >= 3)
    assert all((st.running, st.pending) == (1, 2) for _pid, st in rec.statuses)
    assert rec.failed == [] and fake.hits.count("/prompt") == 1   # found out once
    p.unwatched_all()


@pytest.mark.parametrize("data, expected", [
    ({"exec_info": {"queue_remaining": 0}}, (0, 0)),
    ({"exec_info": {"queue_remaining": 1}}, (1, 0)),
    ({"exec_info": {"queue_remaining": 7}}, (1, 6)),
    ({"exec_info": {"queue_remaining": -1}}, None),
    ({"exec_info": {"queue_remaining": True}}, None),
    ({"exec_info": None}, None), ({}, None), (None, None), ("x", None),
])
def test_parse_queue_size(data, expected):
    assert parse_queue_size(data) == expected


def test_poller_watch_bookkeeping_and_timer(qapp):
    p, _ = make_poller()
    assert p.watched() == [] and not p._timer.isActive()
    p.watch("a", "http://127.0.0.1:1")
    p.watch("b", "http://127.0.0.1:2")
    assert sorted(p.watched()) == ["a", "b"] and p._timer.isActive()
    p.unwatch("a")
    assert p.watched() == ["b"] and p._timer.isActive()
    p.unwatch("nope")
    p.unwatched_all()
    assert p.watched() == [] and not p._timer.isActive()


def test_never_answered_server_is_not_reported_as_not_responding(qapp):
    # A closed port: connection refused every round, but it never answered, so it is still loading.
    f = FakeComfy()
    port = f.port
    f.close()
    p, rec = make_poller(interval_ms=30, fail_limit=2)
    p.watch("a", f"http://127.0.0.1:{port}")
    pump_for(0.6)
    assert rec.resp == [] and rec.statuses == []
    p.unwatched_all()


@pytest.mark.parametrize("mode", ["error", "junk"])
def test_not_responding_after_fail_limit_and_back(fake, mode):
    p, rec = make_poller(interval_ms=40, fail_limit=3)
    p.watch("a", fake.url)
    assert pump(lambda: rec.statuses)
    fake.mode = mode
    assert pump(lambda: rec.resp)
    assert rec.resp == [("a", False)]
    n = len(rec.statuses)
    pump_for(0.3)
    assert rec.resp == [("a", False)]          # emitted once, not every round
    assert len(rec.statuses) == n              # failed rounds give no status
    fake.mode = "ok"
    assert pump(lambda: len(rec.resp) == 2)
    assert rec.resp[-1] == ("a", True)
    pump_for(0.3)
    assert rec.resp == [("a", False), ("a", True)]
    p.unwatched_all()


def test_two_failures_do_not_trigger(fake):
    p, rec = make_poller(interval_ms=40, fail_limit=3)
    p.watch("a", fake.url)
    assert pump(lambda: rec.statuses)
    fake.mode = "error"
    seen = len(fake.hits)
    assert pump(lambda: len(fake.hits) >= seen + 4)   # about two failed rounds (two requests each)
    fake.mode = "ok"
    pump_for(0.3)
    assert rec.resp == []
    assert rec.failed and set(rec.failed) == {"a"}  # each failed round is signalled
    p.unwatched_all()


def test_server_that_stops_answering_after_connection_refused(qapp):
    f = FakeComfy()
    p, rec = make_poller(interval_ms=30, fail_limit=2)
    p.watch("a", f.url)
    assert pump(lambda: rec.statuses)
    f.close()
    assert pump(lambda: rec.resp)
    assert rec.resp == [("a", False)]
    p.unwatched_all()


def test_slow_answer_times_out_and_counts_as_failure(fake):
    p, rec = make_poller(interval_ms=40, timeout_ms=150, fail_limit=2)
    p.watch("a", fake.url)
    assert pump(lambda: rec.statuses)
    fake.mode, fake.delay = "slow", 1.0
    t0 = time.monotonic()
    assert pump(lambda: rec.resp, timeout=4.0)
    assert rec.resp == [("a", False)]
    assert time.monotonic() - t0 < 1.5          # reported on the timeout, not after the slow answer
    p.unwatched_all()


def test_one_request_of_each_kind_in_flight(fake):
    fake.mode, fake.delay = "slow", 0.4
    p, rec = make_poller(interval_ms=20, timeout_ms=2000)
    p.watch("a", fake.url)
    pump_for(0.3)
    # Many timer ticks passed while the first round was waiting: still one request per path.
    assert fake.hits.count("/prompt") == 1 and "/queue" not in fake.hits and fake.hits.count("/system_stats") == 1
    p.unwatched_all()


def test_unwatch_drops_late_replies(fake):
    fake.mode, fake.delay = "slow", 0.3
    p, rec = make_poller(interval_ms=1000, timeout_ms=2000)
    p.watch("a", fake.url)
    assert pump(lambda: len(fake.hits) >= 2)
    p.unwatch("a")
    pump_for(0.6)
    assert rec.statuses == [] and rec.resp == []
    assert p.watched() == []


def test_rewatch_with_new_url_ignores_old_replies(fake):
    fake.mode, fake.delay = "slow", 0.3
    other = FakeComfy()
    try:
        p, rec = make_poller(interval_ms=1000, timeout_ms=2000)
        p.watch("a", fake.url)
        assert pump(lambda: len(fake.hits) >= 2)
        p.watch("a", other.url)
        assert pump(lambda: rec.statuses)
        pump_for(0.5)
        assert len(rec.statuses) == 1             # only the new server's round
        p.unwatched_all()
    finally:
        other.close()


def test_two_servers_report_separately(fake):
    other = FakeComfy()
    try:
        p, rec = make_poller()
        p.watch("a", fake.url)
        p.watch("b", other.url)
        assert pump(lambda: {pid for pid, _ in rec.statuses} == {"a", "b"})
        p.unwatched_all()
    finally:
        other.close()


# --------------------------------------------------------------------------
# idle tracker
# --------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def idle(): return _status(0, 0)
def busy(): return _status(1, 0)


def test_idle_warn_then_stop_once():
    c = Clock()
    tr = IdleTracker(c)
    tr.start("a", 5)
    assert tr.update("a", idle(), True) is None
    c.advance(239)
    assert tr.update("a", idle(), True) is None
    c.advance(1)                       # 4 minutes idle: one minute left
    assert tr.update("a", idle(), True) == "warn"
    c.advance(10)
    assert tr.update("a", idle(), True) is None      # warned once only
    c.advance(50)                      # 5 minutes
    assert tr.update("a", idle(), True) == "stop"
    assert tr.update("a", idle(), True) is None      # stop once only
    assert tr.idle_seconds("a") == 300.0


def test_idle_clock_starts_at_the_first_reading():
    """Time before the first reading is unknown, so it never counts as idle, however long."""
    c = Clock()
    tr = IdleTracker(c)
    tr.start("a", 2)
    c.advance(10_000)
    assert tr.update("a", idle(), True) is None
    assert tr.idle_seconds("a") == 0.0
    c.advance(60)
    assert tr.update("a", idle(), True) == "warn"
    c.advance(60)
    assert tr.update("a", idle(), True) == "stop"


def test_busy_resets_and_rearms_warning():
    c = Clock()
    tr = IdleTracker(c)
    tr.start("a", 3)
    assert tr.update("a", idle(), True) is None   # the first reading starts the idle clock
    c.advance(120)
    assert tr.update("a", idle(), True) == "warn"
    c.advance(10)
    assert tr.update("a", busy(), True) is None
    assert tr.idle_seconds("a") == 0.0
    c.advance(119)
    assert tr.update("a", idle(), True) is None
    c.advance(1)
    assert tr.update("a", idle(), True) == "warn"    # re-armed
    c.advance(60)
    assert tr.update("a", idle(), True) == "stop"


def test_pending_only_counts_as_busy():
    c = Clock()
    tr = IdleTracker(c)
    tr.start("a", 1)
    c.advance(100)
    assert tr.update("a", _status(0, 3), True) is None
    assert tr.idle_seconds("a") == 0.0


def test_unknown_or_stuck_never_stops():
    c = Clock()
    tr = IdleTracker(c)
    tr.start("a", 2)
    c.advance(100)
    assert tr.update("a", None, True) is None        # no reading this round
    assert tr.idle_seconds("a") == 0.0
    c.advance(100)
    assert tr.update("a", idle(), False) is None     # not responding
    assert tr.idle_seconds("a") == 0.0
    c.advance(10_000)
    assert tr.update("a", None, False) is None
    assert tr.update("a", idle(), True) is None      # idle counting only starts now


def test_one_minute_has_no_warning():
    c = Clock()
    tr = IdleTracker(c)
    tr.start("a", 1)
    assert tr.update("a", idle(), True) is None   # the first reading starts the idle clock
    c.advance(30)
    assert tr.update("a", idle(), True) is None
    c.advance(30)
    assert tr.update("a", idle(), True) == "stop"


def test_stop_forgets_and_untracked_is_ignored():
    c = Clock()
    tr = IdleTracker(c)
    assert tr.update("x", idle(), True) is None and tr.idle_seconds("x") is None
    tr.start("a", 1)
    assert tr.tracked("a")
    tr.stop("a")
    c.advance(1000)
    assert not tr.tracked("a")
    assert tr.update("a", idle(), True) is None
    assert tr.idle_seconds("a") is None
    tr.stop("a")                                     # harmless twice
    tr.start("a", 1)                                 # a fresh start works again
    assert tr.update("a", idle(), True) is None   # the first reading starts the idle clock
    c.advance(60)
    assert tr.update("a", idle(), True) == "stop"


def test_servers_tracked_independently():
    c = Clock()
    tr = IdleTracker(c)
    tr.start("a", 1)
    tr.start("b", 10)
    assert tr.update("a", idle(), True) is None and tr.update("b", idle(), True) is None
    c.advance(60)
    assert tr.update("a", idle(), True) == "stop"
    assert tr.update("b", idle(), True) is None


def test_a_missed_reading_restarts_the_idle_time():
    """One failed round (no status) is unknown time: the idle time starts again after it."""
    c = Clock()
    tr = IdleTracker(c)
    tr.start("a", 30)
    assert tr.update("a", idle(), True) is None   # the first reading starts the idle clock
    c.advance(29 * 60)
    assert tr.update("a", idle(), True) == "warn"
    c.advance(5)
    assert tr.update("a", None, True) is None        # a failed round
    c.advance(60)
    assert tr.update("a", idle(), True) is None      # not stopped: only 60 s idle since the gap
    assert tr.idle_seconds("a") == 60.0
