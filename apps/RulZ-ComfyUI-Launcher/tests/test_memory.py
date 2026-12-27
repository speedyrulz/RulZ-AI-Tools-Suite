"""Memory: reading the log out in pieces gives exactly what reading it whole gave, and a command to the launcher
or a look at a server leaves nothing behind."""
from __future__ import annotations

import gc
import random
import threading
import tracemalloc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

import test_httpcontrol as http
import test_ipc as pipe
from rulz_comfy_launcher import comfyapi, httpcontrol, ipc
from rulz_comfy_launcher.ui import page_opener, widgets
from rulz_comfy_launcher.ui.widgets import LogView
from test_httpcontrol import service  # noqa: F401 - a fixture
from test_ipc import cleanup, server  # noqa: F401 - fixtures


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


# -- the log ------------------------------------------------------------------------
def _saved_whole(log: LogView) -> bytes:
    text = log.toPlainText()
    return (text + "\n" if text and not text.endswith("\n") else text).encode("utf-8")


# Final sigma and dotted capital I change with their neighbours or their length in lower case; the others are
# characters Qt's toPlainText() replaces.
_ALPHABET = ["a", "A", "b", " ", "\n", "\n", "\u03a3", "\u03c3", "\u03c2", "\u0130", "\u00a0", "\u2028", "\u2029",
             "\ufdd0", "\ufdd1", "\ufffc", "\U0001f600", "\u2588"]


@pytest.mark.parametrize("piece", [1, 2, 3, 2000])
def test_pieces_count_and_save_the_same_as_the_whole_log(qapp, monkeypatch, tmp_path, piece):
    monkeypatch.setattr(widgets, "_PIECE_LINES", piece)
    rng = random.Random(piece)
    for _round in range(60):
        log = LogView(max_lines=rng.choice([5, 5000]))
        log.feed("".join(rng.choice(_ALPHABET) for _ in range(rng.randrange(0, 60))))
        log._flush()
        whole = log.toPlainText()
        assert "\n".join(log._plain_pieces()) == whole
        for word in ("a", "ab", "\u03c3", "\u03c2", "i", " ", "\U0001f600", "\n", "a\n"):
            assert log.count_matches(word) == whole.lower().count(word.lower()), (whole, word)
        log.save_to(tmp_path / "log.txt")
        assert (tmp_path / "log.txt").read_bytes() == _saved_whole(log), repr(whole)
        log.deleteLater()


def test_search_and_save_never_hold_the_whole_log(qapp, tmp_path):
    log = LogView(max_lines=60000)
    log.feed("a line of the log \u2588\u2588 with some text\n" * 60000)
    log._flush()
    size = len(log.toPlainText())
    gc.collect()
    tracemalloc.start()
    try:
        assert log.count_matches("text") > 59000
        log.save_to(tmp_path / "log.txt")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < size   # as one string (2 bytes a character here) and again in lower case it was 4 times that


# -- commands -----------------------------------------------------------------------
def _left_behind(module, run, rounds: int = 100, connect: str = "self.timer.timeout.connect(") -> int:
    """How many more blocks made by ``module``'s connect of the linger timer are still there after ``rounds``
    more commands (it was about one for each): the least of four stretches. A leak grows in every one; the
    blocks Python keeps for reuse, a varying number, do not."""
    lines = Path(module.__file__).read_text(encoding="utf-8").splitlines()
    line = max(n for n, text in enumerate(lines, 1) if text.strip().startswith(connect))
    only = [tracemalloc.Filter(True, module.__file__, line)]

    def blocks() -> int:
        gc.collect()
        return sum(s.count for s in tracemalloc.take_snapshot().filter_traces(only).statistics("filename"))

    def once():
        run()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)   # deleteLater(), outside app.exec()

    tracemalloc.start()
    try:
        for _ in range(30):
            once()
        counts = [blocks()]
        for _stretch in range(4):
            for _ in range(rounds):
                once()
            counts.append(blocks())
        return min(after - before for before, after in zip(counts, counts[1:]))
    finally:
        tracemalloc.stop()


def test_a_control_request_leaves_nothing_behind(service):   # noqa: F811
    def run():
        assert http.request(service)[0] == 200
        assert http.pump(lambda: service.open_connections() == 0)
    assert _left_behind(httpcontrol, run) < 50


def test_an_rcl_command_leaves_nothing_behind(server):   # noqa: F811
    def run():
        client = pipe.Client(server.name)
        client.send(b'RCL1 {"cmd": "status"}\n')
        assert pipe.pump(lambda: client.closed and server.open_connections() == 0)
        pipe._OPEN.remove(client)
        client.socket.deleteLater()
    assert _left_behind(ipc, run) < 50


# -- requests to a ComfyUI ------------------------------------------------------------
@pytest.fixture
def comfy():
    """A server that answers every request with the size of its queue."""
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            body = b'{"exec_info": {"queue_remaining": 1}, "devices": []}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join()


def test_a_status_round_leaves_nothing_behind(qapp, comfy):
    poller, rounds = comfyapi.StatusPoller(10 ** 8), []
    poller.status.connect(lambda _id, status: rounds.append(status))
    poller.watch("a", comfy)
    try:
        assert http.pump(lambda: rounds)

        def run():
            rounds.clear()
            poller.poll_now()
            assert http.pump(lambda: rounds)
        assert _left_behind(comfyapi, run, connect="deadline.timeout.connect(") < 50
    finally:
        poller.unwatched_all()


def test_an_opened_page_leaves_nothing_behind(qapp, comfy):
    opened = []
    opener = page_opener.PageOpener(opened.append, lambda _text: None, qapp)

    def run():
        opened.clear()
        opener.open("a", "A", comfy, True, lambda: True)
        assert http.pump(lambda: opened)
    assert _left_behind(page_opener, run, connect="timer.timeout.connect(") < 50
    opener.deleteLater()


# -- the linger cut -----------------------------------------------------------------
# A client that never reads keeps the hang-up waiting. How much the system takes without a reader differs (Windows
# takes any answer whole on a TCP socket), so here the hang-up itself is held back: only the linger timer can end
# the connection then.
def _hold_hang_up(owner, name: str):
    """A handler that keeps the connection it answers from hanging up."""
    def handler(_request):
        setattr(owner._connections[0].socket, name, lambda: None)
        return {"ok": True, "code": 0, "message": ""}
    return handler


@pytest.mark.parametrize("linger, cut", [(200, True), (60000, False)])
def test_http_client_that_never_reads_is_cut(service, monkeypatch, linger, cut):   # noqa: F811
    monkeypatch.setattr(httpcontrol, "LINGER_MS", linger)
    service.handler = _hold_hang_up(service, "disconnectFromHost")
    sock = http.connect(service.port)
    try:
        sock.sendall(f"GET /status HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\n"
                     f"Authorization: Bearer {http.TOKEN}\r\n\r\n".encode())
        assert http.pump(lambda: any(c.done for c in service._connections))
        assert bool(http.pump(lambda: service.open_connections() == 0, 3.0 if cut else 0.6)) is cut
    finally:
        sock.close()


@pytest.mark.parametrize("linger, cut", [(200, True), (60000, False)])
def test_rcl_client_that_never_reads_is_cut(server, monkeypatch, linger, cut):   # noqa: F811
    monkeypatch.setattr(ipc, "LINGER_MS", linger)
    server.handler = _hold_hang_up(server, "disconnectFromServer")
    client = pipe.Client(server.name)
    client.send(b'RCL1 {"cmd": "status"}\n')
    assert pipe.pump(lambda: any(c.done for c in server._connections))
    assert bool(pipe.pump(lambda: server.open_connections() == 0, 3.0 if cut else 0.6)) is cut
