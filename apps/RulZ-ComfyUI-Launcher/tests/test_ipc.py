"""ipc.py and app.py: the launcher's local socket. Each test listens on its own random pipe name, never on a real
launcher's; nothing reaches WSL or a GPU."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QLockFile
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from rulz_comfy_launcher import app as launcher_app
from rulz_comfy_launcher import control, ipc, pipename, rcl
from rulz_comfy_launcher.control import StartResult
from rulz_comfy_launcher.model import Profile


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def pump(condition, timeout=3.0):
    """Run the event loop until condition() is true (or the time is up); returns its last value."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        value = condition()
        if value:
            return value
        time.sleep(0.005)
    return condition()


class FakeTarget:
    def __init__(self):
        self.profiles = [Profile(id="aaa111", name="Main"), Profile(id="bbb222", name="Video")]
        self.calls: list[tuple] = []

    def control_available(self):
        return True

    def control_profiles(self):
        return self.profiles

    def start_unattended(self, profiles, source):
        self.calls.append(("start", profiles[0].id, source))
        return StartResult(started=[profiles[0].id])

    def stop_by_command(self, profile_id):
        self.calls.append(("stop", profile_id))
        return "stopping"

    def stop_all_by_command(self):
        self.calls.append(("stop-all",))

    def control_status(self):
        return [{"name": p.name, "id": p.id, "state": "stopped"} for p in self.profiles]


_OPEN: list = []   # sockets and servers of the running test, closed in order when it ends


@pytest.fixture(autouse=True)
def cleanup(qapp):
    yield
    from PySide6.QtWidgets import QWidget
    for thing in reversed(_OPEN):
        if isinstance(thing, Client):
            thing.socket.abort()
        elif isinstance(thing, QWidget):
            timer = getattr(thing, "_tray_retry_timer", None)
            if timer is not None:
                timer.stop()
            thing.hide()
        else:
            thing.close()
    pump(lambda: False, 0.05)
    for thing in reversed(_OPEN):
        (thing.socket if isinstance(thing, Client) else thing).deleteLater()
    _OPEN.clear()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()


def make_server(handler, **kwargs) -> ipc.ControlServer:
    srv = ipc.ControlServer(f"rcl-test-{uuid.uuid4().hex}", handler, **kwargs)
    _OPEN.append(srv)
    assert srv.listen(), srv.error_string()
    return srv


@pytest.fixture
def server(qapp):
    target = FakeTarget()
    shows = []
    srv = make_server(lambda request: control.handle(target, request, control.SOURCE_RCL), read_timeout_ms=300)
    srv.show_requested.connect(lambda: shows.append(1))
    srv.target, srv.shows = target, shows
    return srv


class Client:
    """A QLocalSocket client in the test's own thread (the event loop is pumped by hand)."""

    def __init__(self, name):
        self.socket = QLocalSocket()
        self.data = b""
        self.closed = False
        self.socket.readyRead.connect(self._read)
        self.socket.disconnected.connect(self._closed)
        _OPEN.append(self)
        self.socket.connectToServer(name)
        assert self.socket.waitForConnected(2000)

    def _read(self):
        self.data += bytes(self.socket.readAll().data())

    def _closed(self):
        self._read()
        self.closed = True

    def send(self, data: bytes):
        self.socket.write(data)
        self.socket.flush()


# ---------------------------------------------------------------- the old meaning: show the window
def test_a_second_launcher_writing_show_shows_the_window(server):
    client = Client(server.name)
    client.send(b"show")
    assert pump(lambda: server.shows)
    assert pump(lambda: client.closed)
    assert client.data == b"" and server.target.calls == []


def test_the_old_already_running_helper_still_works(server):
    assert launcher_app._already_running(server.name) is True
    assert pump(lambda: server.shows)


def test_a_silent_connection_shows_the_window_after_the_timer(server):
    client = Client(server.name)
    pump(lambda: False, 0.1)
    assert server.shows == []
    assert pump(lambda: server.shows, 2.0)
    assert pump(lambda: client.closed)


def test_a_connection_that_closes_at_once_shows_the_window(server):
    client = Client(server.name)
    client.socket.disconnectFromServer()
    assert pump(lambda: server.shows)


def test_a_partial_prefix_then_silence_shows_the_window(server):
    client = Client(server.name)
    client.send(b"RCL")
    assert pump(lambda: server.shows, 2.0)


# ---------------------------------------------------------------- RCL1 messages
def ask(server, payload: bytes) -> tuple[Client, dict | None]:
    client = Client(server.name)
    client.send(payload)
    pump(lambda: client.closed, 3.0)
    line = client.data.split(b"\n")[0]
    return client, (json.loads(line) if line else None)


def test_status_round_trip_then_hang_up(server):
    client, answer = ask(server, b'RCL1 {"cmd": "status"}\n')
    assert answer["ok"] is True and [c["id"] for c in answer["configurations"]] == ["aaa111", "bbb222"]
    assert client.data.endswith(b"\n") and client.data.count(b"\n") == 1
    assert client.closed and server.shows == []


def test_start_and_stop_round_trip(server):
    _client, answer = ask(server, b'RCL1 {"cmd": "start", "name": "video"}\n')
    assert answer["code"] == 0 and answer["state"] == "starting" and answer["id"] == "bbb222"
    _client, answer = ask(server, b'RCL1 {"cmd": "stop", "name": "Main"}\n')
    assert answer["code"] == 0 and answer["state"] == "stopping"
    assert server.target.calls == [("start", "bbb222", control.SOURCE_RCL), ("stop", "aaa111")]


def test_a_message_sent_in_pieces(server):
    client = Client(server.name)
    for piece in (b"RC", b"L1 {\"cmd\":", b" \"status\"}", b"\n"):
        client.send(piece)
        pump(lambda: False, 0.02)
    pump(lambda: client.closed)
    assert json.loads(client.data)["ok"] is True


def test_bad_json_is_a_usage_reply(server):
    _client, answer = ask(server, b"RCL1 {not json\n")
    assert answer["code"] == control.USAGE
    _client, answer = ask(server, b"RCL1 \xff\xfe\n")
    assert answer["code"] == control.USAGE
    _client, answer = ask(server, b'RCL1 ["status"]\n')
    assert answer["code"] == control.USAGE


def test_an_oversize_line_is_closed_without_a_reply(server):
    client = Client(server.name)
    client.send(pipename.PREFIX + b"x" * (pipename.MAX_LINE + 10))
    assert pump(lambda: client.closed, 3.0)
    assert client.data == b""
    assert server.target.calls == [] and server.shows == []


def test_a_line_just_too_long_with_its_newline_is_closed_too(server):
    client = Client(server.name)
    body = b'{"cmd": "status", "name": "' + b"x" * pipename.MAX_LINE + b'"}'
    client.send(pipename.PREFIX + body + b"\n")
    assert pump(lambda: client.closed, 3.0)
    assert client.data == b""


def test_an_unfinished_rcl_line_is_dropped_without_a_reply(server):
    client = Client(server.name)
    client.send(b'RCL1 {"cmd": "sta')
    assert pump(lambda: client.closed, 2.0)
    assert client.data == b"" and server.shows == []


def test_a_handler_error_is_a_reply_not_a_crash(qapp):
    def boom(request):
        raise RuntimeError("kaput")
    srv = make_server(boom, read_timeout_ms=300)
    client = Client(srv.name)
    client.send(b'RCL1 {"cmd": "status"}\n')
    pump(lambda: client.closed)
    answer = json.loads(client.data)
    assert answer["code"] == control.NOT_AVAILABLE and "kaput" in answer["message"]


def test_connections_over_the_cap_are_closed_at_once(qapp):
    srv = make_server(lambda r: {}, read_timeout_ms=2000, max_connections=2)
    first, second = Client(srv.name), Client(srv.name)
    assert pump(lambda: srv.open_connections() == 2)
    third = Client(srv.name)
    assert pump(lambda: third.closed, 2.0)
    assert not first.closed and not second.closed
    srv.close()
    assert pump(lambda: first.closed and second.closed)
    assert srv.open_connections() == 0


def test_only_the_same_user_may_open_the_pipe(server):
    assert server._server.socketOptions() & QLocalServer.SocketOption.UserAccessOption


def test_encode_reply_is_one_ascii_line():
    line = ipc.encode_reply({"message": "Café – ok"})
    assert line.endswith(b"\n") and line.count(b"\n") == 1
    assert json.loads(line)["message"] == "Café – ok"


# ---------------------------------------------------------------- rcl against the real server
def in_thread(fn):
    """Run fn in a thread while the Qt event loop is pumped here; returns its result."""
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as exc:   # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    pump(lambda: not thread.is_alive(), 10.0)
    assert not thread.is_alive()
    if "error" in box:
        raise box["error"]
    return box["value"]


def test_rcl_exchange_round_trip(server):
    path = pipename.pipe_path(server.name)
    answer = in_thread(lambda: rcl.exchange(path, {"cmd": "start", "name": "Main"}))
    assert answer["code"] == 0 and answer["id"] == "aaa111"
    answer = in_thread(lambda: rcl.exchange(path, {"cmd": "status"}))
    assert [c["name"] for c in answer["configurations"]] == ["Main", "Video"]


def test_rcl_against_an_old_launcher_says_too_old(qapp):
    """A 1.5.0 launcher: any connection shows the window and is closed, with no answer."""
    name = f"rcl-test-{uuid.uuid4().hex}"
    old = QLocalServer()
    _OPEN.append(old)
    assert old.listen(name)
    shown = []

    def on_connection():
        connection = old.nextPendingConnection()
        if connection is not None:
            connection.disconnectFromServer()
            connection.deleteLater()
        shown.append(1)

    old.newConnection.connect(on_connection)
    try:
        with pytest.raises(rcl.RclError) as caught:
            in_thread(lambda: rcl.exchange(pipename.pipe_path(name), {"cmd": "status"}))
        assert caught.value.code == rcl.EXIT_UNAVAILABLE and "1.5.0" in caught.value.message
        assert shown
    finally:
        pass


def test_rcl_finds_no_launcher(qapp):
    path = pipename.pipe_path(f"rcl-test-{uuid.uuid4().hex}")
    with pytest.raises(rcl.NoLauncher):
        rcl.exchange(path, {"cmd": "status"}, connect_timeout=0.2)


# ---------------------------------------------------------------- app.py: pipe name, quiet starts, --minimized
def test_the_pipe_name_is_the_same_for_the_launcher_and_rcl(tmp_path):
    config = tmp_path / "Some Folder" / "config.json"
    assert launcher_app._server_name(config) == pipename.server_name(config)
    assert pipename.server_name(config) == pipename.server_name(type(config)(str(config).upper()))
    assert pipename.pipe_path("abc") == "\\\\.\\pipe\\abc"
    assert pipename.config_path_from_arg(str(config)) == config.resolve()
    assert pipename.config_path_from_arg(None).name == "config.json"


class _FakeLock:
    def __init__(self, error):
        self._error = error

    def tryLock(self, _ms):
        return False

    def error(self):
        return self._error


def test_a_quiet_start_shows_no_box_and_does_not_poke_the_other_launcher(qapp, monkeypatch, tmp_path):
    boxes, pokes = [], []
    monkeypatch.setattr(launcher_app.QMessageBox, "information", staticmethod(lambda *a: boxes.append(a)))
    monkeypatch.setattr(launcher_app.QMessageBox, "warning", staticmethod(lambda *a: boxes.append(a)))
    monkeypatch.setattr(launcher_app, "_already_running", lambda name: pokes.append(name) or True)
    assert launcher_app._take_lock(_FakeLock(QLockFile.LockError.LockFailedError), "x",
                                   quiet=True, log_folder=tmp_path) is False
    assert launcher_app._take_lock(_FakeLock(QLockFile.LockError.PermissionError), "x",
                                   quiet=True, log_folder=tmp_path) is True
    assert boxes == [] and pokes == []
    log = (tmp_path / "error.log").read_text(encoding="utf-8")
    assert "already running" in log and "No permission" in log


def _window_class(events, hidden_ok):
    from PySide6.QtWidgets import QWidget

    class W(QWidget):
        def start_hidden(self):
            events.append("hidden")
            return hidden_ok

        def showMinimized(self):
            events.append("minimized")

    class Tracked(W):
        def __init__(self):
            super().__init__()
            _OPEN.append(self)   # stopped and deleted by the cleanup fixture, not left to the collector

    return Tracked


def test_minimized_start_goes_to_the_tray_when_there_is_one(qapp):
    events = []
    window = _window_class(events, True)()
    launcher_app._start_minimized(window, tray_available=lambda: True)
    assert events == ["hidden"]
    assert getattr(window, "_tray_retry_timer", None) is None


def test_minimized_start_waits_for_the_tray_then_uses_it(qapp):
    tray = {"up": False}
    events = []
    window = _window_class(events, True)()
    launcher_app._start_minimized(window, tray_available=lambda: tray["up"], interval_ms=20, tries=50)
    pump(lambda: False, 0.1)
    assert events == []                  # no tray yet, and nothing shown either (still within the minute)
    tray["up"] = True
    assert pump(lambda: events, 1.0) == ["hidden"]
    assert not window._tray_retry_timer.isActive()


def test_minimized_start_without_a_tray_ends_minimized(qapp):
    events = []
    window = _window_class(events, False)()
    launcher_app._start_minimized(window, tray_available=lambda: False, interval_ms=10, tries=5)
    assert pump(lambda: "minimized" in events, 1.0)
    assert events == ["minimized"]       # never left invisible without a tray icon


def test_minimized_start_never_hides_a_window_shown_meanwhile(qapp):
    events = []
    tray = {"up": False}
    window = _window_class(events, True)()
    launcher_app._start_minimized(window, tray_available=lambda: tray["up"], interval_ms=10, tries=50)
    window.show()                        # a second launcher asked this one to show itself
    tray["up"] = True
    pump(lambda: False, 0.2)
    assert events == [] and not window._tray_retry_timer.isActive()


def test_a_client_that_reads_late_still_gets_the_whole_reply(server):
    """The launcher hangs up right after writing; a client that reads only later must not lose the line."""
    path = pipename.pipe_path(server.name)

    def slow_client():
        with open(path, "r+b", buffering=0) as handle:
            handle.write(b'RCL1 {"cmd": "status"}\n')
            time.sleep(0.4)
            data = b""
            while b"\n" not in data:
                try:
                    chunk = handle.read(4096)
                except OSError:
                    break
                if not chunk:
                    break
                data += chunk
            return data

    data = in_thread(slow_client)
    assert json.loads(data.split(b"\n")[0])["ok"] is True
