"""2.9.0: the queue rescue over real connections (rescuehttp.py), against a local fake of ComfyUI's HTTP side."""
from __future__ import annotations

import json
import os
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PySide6.QtCore import QIODevice
from PySide6.QtNetwork import QNetworkRequest

from rulz_comfy_launcher import rescue, rescuehttp
from rulz_comfy_launcher.rescue import (LOST, TOO_BIG, UNSENT, Answer, LookFirst, Outcome, PutBack, Request,
                                        RescueStore, Send, TakeOff)
from rulz_comfy_launcher.rescuehttp import RescueRunner
from test_comfyapi_idle import pump, pump_for, qapp   # noqa: F401
from test_rescue import FakeComfy, files, filled

pytestmark = pytest.mark.usefixtures("qapp")


class Web:
    """``comfy`` over HTTP. ``trouble(method, path)`` may return "close" or "reset" (the connection ends without an
    answer, after the request was carried out), "slow", "half", "redirect", or bytes to answer with."""

    def __init__(self, comfy):
        self.comfy = comfy
        self.lock = threading.Lock()
        self.trouble = lambda method, path: None
        self.seen: list[tuple[str, str]] = []
        self.release = threading.Event()
        web = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            wbufsize = -1                  # head and body in one packet, as aiohttp sends them
            disable_nagle_algorithm = True

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.go(None)

            def do_POST(self):
                self.go(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

            def go(self, body):
                web.seen.append((self.command, self.path))
                kind = web.trouble(self.command, self.path)
                if kind == "redirect":
                    self.send_response(307)
                    self.send_header("Location", "/elsewhere")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if kind == "slow":
                    web.release.wait(10)
                with web.lock:
                    status, data = web.comfy.handle(self.command, self.path, body)
                raw = kind if isinstance(kind, bytes) else b"" if data is None else json.dumps(data).encode()
                try:
                    if kind in ("close", "reset"):
                        self.close_connection = True
                        if kind == "reset":
                            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                                                       struct.pack("hh" if os.name == "nt" else "ii", 1, 0))
                        self.connection.shutdown(socket.SHUT_RDWR) if kind == "close" else None
                        self.connection.close()
                        return
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(raw) + (100 if kind == "half" else 0)))
                    self.end_headers()
                    self.wfile.write(raw)
                    self.close_connection = self.close_connection or kind == "half"
                except OSError:
                    self.close_connection = True

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, *args):
                pass

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def web():
    made = []

    def make(comfy):
        made.append(Web(comfy))
        return made[-1]
    yield make
    for one in made:
        one.close()


@pytest.fixture
def store(tmp_path):
    return RescueStore(tmp_path / "config.json")


def run(url, flow, seconds=10.0):
    got, runner = [], RescueRunner(url, flow)
    runner.finished.connect(got.append)
    assert got == []                       # never from the constructor
    assert pump(lambda: got, seconds)
    pump_for(0.02)
    assert len(got) == 1
    return got[0]


class One:
    """A flow of one request."""

    def __init__(self, *request, **options):
        self.request = Request(*request, **options)

    def cancel(self):
        pass

    def run(self):
        return (yield self.request)


def dead_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def test_there_and_back_again(web, store):
    server = web(filled(5))
    server.comfy.classes["A / b (c)?%41"] = {"input": {}}
    server.comfy.add("odd", node="A / b (c)?%41")
    asked = run(server.url + "/", LookFirst())
    assert len(asked.waiting_ids) == 6 and asked.can_offer and not asked.skipped
    book = store.new("p1", "x", "run1")
    texts, got = [], []
    runner = RescueRunner(server.url, TakeOff(store, book, asked, True))
    runner.progress.connect(lambda e: texts.append(e.text))
    runner.finished.connect(got.append)
    assert pump(lambda: got) and got[0].stop_now and server.comfy.queue == []
    assert texts == ["Saving 7 waiting jobs", "Taking 6 jobs off the server"]
    assert book.old_server_ended() == ""
    fresh = FakeComfy()
    fresh.classes = server.comfy.classes
    new = web(fresh)
    outcome = run(new.url, Send(book, "run2", auto=True, token=book.token, profile_id="p1"))
    assert outcome.ok and fresh.names() == ["r", "j0", "j1", "j2", "j3", "j4", "odd"]
    assert files(store) == []


@pytest.mark.parametrize("trouble", ["close", "reset", "half"])
def test_a_lost_answer_never_sends_a_job_twice(web, store, trouble):
    """Qt up to 6.8 at least repeats a POST by itself when the connection closes before the answer."""
    server = web(filled(3))
    book = store.new("p1", "x", "run1")
    run(server.url, TakeOff(store, book, run(server.url, LookFirst()), False))
    new = web(FakeComfy())
    new.trouble = lambda method, path: trouble if path == "/prompt" else None
    outcome = run(new.url, Send(book, "run2", auto=True, token=book.token, profile_id="p1"), 15)
    assert outcome.ok and new.comfy.names() == ["j0", "j1", "j2"]
    assert new.seen.count(("POST", "/prompt")) == 3


@pytest.mark.parametrize("trouble", ["close", "reset"])
def test_a_request_with_a_body_is_made_once(web, trouble):
    server = web(FakeComfy())
    server.trouble = lambda method, path: trouble if method == "POST" else None
    for size in (10, 300_000):
        server.seen.clear()
        assert run(server.url, One("POST", "/queue", {"delete": ["x" * size]})) == Answer(error=LOST)
        assert server.seen == [("POST", "/queue")]


def test_the_body_can_be_read_only_once(web, monkeypatch):
    """The tests above pass on newer versions of Qt even with an ordinary body. This one is about what stops the older
    ones: a body that is not kept, from a device that cannot go back."""
    posts = []

    class Manager(rescuehttp.QNetworkAccessManager):
        def post(self, request, body):
            posts.append((body, request.attribute(QNetworkRequest.Attribute.DoNotBufferUploadDataAttribute)))
            assert isinstance(body, QIODevice) and body.isOpen() and body.isSequential()
            return super().post(request, body)
    monkeypatch.setattr(rescuehttp, "QNetworkAccessManager", Manager)
    server = web(FakeComfy())
    server.trouble = lambda method, path: "close"
    assert run(server.url, One("POST", "/queue", {"delete": ["x"]})) == Answer(error=LOST)
    assert len(posts) == 1 and posts[0][1] is True and server.seen == [("POST", "/queue")]


def test_the_device_gives_its_data_once(qapp):   # noqa: F811
    device = rescuehttp._Once(b"abcdef", qapp)
    assert device.isSequential() and bytes(device.read(2)) == b"ab" and bytes(device.readAll()) == b"cdef"
    assert device.taken == 6 and bytes(device.readAll()) == b"" and device.bytesAvailable() == 0


def test_only_a_request_that_never_left_is_called_unsent():
    assert run(dead_url(), One("POST", "/queue", {"delete": []})) == Answer(error=UNSENT)
    assert run(dead_url(), One("GET", "/queue")) == Answer(error=UNSENT)


def test_answers_that_are_not_usable(web):
    server = web(FakeComfy())
    for data, expected in ((b"<html>", None), (b"\xff{}", None), (b"[" * 100_000, None), (b"[1]", [1])):
        server.trouble = lambda method, path: data
        answer = run(server.url, One("GET", "/queue"))
        assert answer.status == 200 and answer.data == expected
    server.trouble = lambda method, path: "redirect"
    server.seen.clear()
    assert run(server.url, One("GET", "/queue")).status == 307
    assert run(server.url, One("POST", "/queue", {"delete": []})).status in (307, None)
    assert server.seen == [("GET", "/queue"), ("POST", "/queue")]       # not followed
    server.trouble = lambda method, path: "half"
    assert run(server.url, One("GET", "/queue")) == Answer(error=LOST)


def test_the_size_limit(web):
    server = web(filled(40))
    assert run(server.url, One("GET", "/queue", max_bytes=2000)) == Answer(error=TOO_BIG)
    assert run(server.url, One("GET", "/queue")).status == 200


def test_the_time_limit_is_for_all_of_it_and_the_window_goes_on(web):
    server = web(filled(1))
    server.trouble = lambda method, path: "slow"
    begin = time.monotonic()
    assert run(server.url, One("GET", "/queue", seconds=0.3)) == Answer(error=LOST)
    assert 0.25 < time.monotonic() - begin < 5.0


def test_a_silent_server_changes_nothing(web, store, monkeypatch):
    server = web(filled(3))
    asked = run(server.url, LookFirst())
    server.trouble = lambda method, path: "slow"
    flow = TakeOff(store, store.new("p1", "x", "run1"), asked, False)
    monkeypatch.setattr(rescue._Flow._ask, "__defaults__", (None, 0.2, True))
    outcome = run(server.url, flow)
    assert not outcome.stop_now and "does not answer" in outcome.text and files(store) == []


def test_drop_ends_it_at_once_and_the_file_is_right(web, store):
    server = web(filled(3))
    book = store.new("p1", "x", "run1")
    run(server.url, TakeOff(store, book, run(server.url, LookFirst()), False))
    new = web(FakeComfy())
    new.trouble = lambda method, path: "slow" if path == "/prompt" else None
    got = []
    runner = RescueRunner(new.url, Send(book, "run2", auto=True, token=book.token, profile_id="p1"))
    runner.finished.connect(got.append)
    runner.progress.connect(got.append)
    assert pump(lambda: ("POST", "/prompt") in new.seen)
    got.clear()
    runner.drop()                          # the launcher exits
    assert runner.over and not book.busy
    new.release.set()                      # and the server takes the job after all
    assert pump(lambda: new.comfy.queue)
    pump_for(0.1)
    assert got == []
    later = RescueStore(store._folder / "config.json")
    later.load()
    loaded, = later.open_books("p1")
    assert len(loaded.left) == 3 and loaded.unsure == 1
    assert run(new.url, Send(loaded, "run2")).ok
    assert sorted(new.comfy.names()) == ["j0", "j1", "j2"]


def test_drop_before_the_first_step_and_twice(web):
    server = web(filled(1))
    runner = RescueRunner(server.url, LookFirst())
    runner.drop()
    runner.drop()
    pump_for(0.1)
    assert server.seen == []


def test_cancel_puts_the_jobs_back(web, store):
    server = web(filled(3))
    order = server.comfy.names()
    asked, got = run(server.url, LookFirst()), []
    runner = RescueRunner(server.url, TakeOff(store, store.new("p1", "x", "run1"), asked, False))
    runner.progress.connect(lambda e: runner.cancel() if e.kind == "removing" else None)
    runner.finished.connect(got.append)
    assert pump(lambda: got) and "Cancelled" in got[0].text
    assert server.comfy.names() == order and files(store) == []


def test_the_server_is_not_stopped_after_all(web, store):
    server = web(filled(3))
    order = server.comfy.names()
    book = store.new("p1", "x", "run1")
    assert run(server.url, TakeOff(store, book, run(server.url, LookFirst()), False)).stop_now
    outcome = run(server.url, PutBack(book))
    assert outcome.left == 0 and server.comfy.names() == order


def test_a_mistake_in_a_flow_ends_it_without_its_text():
    class Wrong(TakeOff):
        def __init__(self):
            pass

        def run(self):
            raise KeyError("a very private prompt")
            yield
    outcome = run("http://127.0.0.1:9", Wrong())
    assert isinstance(outcome, Outcome) and "KeyError" in outcome.text and "private" not in outcome.text

    class WrongLook(LookFirst):
        def run(self):
            raise ValueError
            yield
    assert run("http://127.0.0.1:9", WrongLook()).refused


def test_a_worker_that_never_rests(web, store):
    """The server really runs jobs while they are taken off: each one runs once, on one of the two servers."""
    server = web(filled(30))
    going = threading.Event()

    def work():
        while not going.is_set():
            with server.lock:
                server.comfy.finish()
                server.comfy.start()
            time.sleep(0.004)
    asked = run(server.url, LookFirst())
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    book = store.new("p1", "x", "run1")
    outcome = run(server.url, TakeOff(store, book, asked, False), 20)
    going.set()
    thread.join()
    assert outcome.stop_now
    new = web(FakeComfy())
    run(new.url, Send(book, "run2", auto=True, token=book.token, profile_id="p1"), 20)
    new.comfy.drain()
    kept = [j.prompt["9"]["inputs"]["name"] for j in book.left]       # it had started, and says so
    assert len(kept) <= 1
    names = set(server.comfy.finished) | set(new.comfy.finished) | set(kept)
    assert names == {"r"} | {f"j{n}" for n in range(30)}
    assert not set(server.comfy.finished) & set(new.comfy.finished)
