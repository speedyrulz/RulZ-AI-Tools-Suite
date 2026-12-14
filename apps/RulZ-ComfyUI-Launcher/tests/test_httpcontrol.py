"""httpcontrol.py: the HTTP control service, its token file and its Preferences section. The service listens on a
free port picked by the system (never the default 8799); a plain Python socket is the client."""
from __future__ import annotations

import json
import os
import socket
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QDialog, QLineEdit

import ui_support
from rulz_comfy_launcher import control, httpcontrol
from rulz_comfy_launcher.control import StartResult
from rulz_comfy_launcher.model import Profile
from rulz_comfy_launcher.ui import main_window
from test_control import FakePoller, FakeRamMonitor, Recorder

TOKEN = "t" * 43


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def pump(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        value = condition()
        if value:
            return value
        time.sleep(0.003)
    return condition()


class FakeTarget:
    def __init__(self):
        self.profiles = [Profile(id="aaa111", name="Main"), Profile(id="bbb222", name="Video")]
        self.calls: list[tuple] = []
        self.available = True
        self.result = None

    def control_available(self):
        return self.available

    def control_profiles(self):
        return self.profiles

    def start_unattended(self, profiles, source):
        self.calls.append(("start", profiles[0].id, source))
        return self.result or StartResult(started=[profiles[0].id])

    def stop_by_command(self, profile_id):
        self.calls.append(("stop", profile_id))
        return "stopping"

    def stop_all_by_command(self):
        self.calls.append(("stop-all",))

    def control_status(self):
        return [{"name": p.name, "id": p.id, "state": "stopped"} for p in self.profiles]


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def service(qapp):
    target = FakeTarget()
    clock = Clock()
    srv = httpcontrol.HttpControlService(lambda r: control.handle(target, r, control.SOURCE_HTTP),
                                         clock=clock, deadline_ms=400, fail_delay_ms=400)
    srv.set_token(TOKEN)
    assert srv.start(0), srv.error
    srv.target, srv.clock = target, clock
    yield srv
    srv.stop()
    srv.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()


def connect(port: int) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", port), timeout=2)
    sock.setblocking(False)
    return sock


def collect(sock: socket.socket, timeout=3.0) -> tuple[bytes, bool]:
    """Read until the server closes (pumping Qt meanwhile). Returns (data, closed)."""
    data = b""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        try:
            chunk = sock.recv(65536)
        except BlockingIOError:
            time.sleep(0.003)
            continue
        except (ConnectionResetError, ConnectionAbortedError):
            return data, True
        if not chunk:
            return data, True
        data += chunk
    return data, False


def raw(srv, payload: bytes, timeout=3.0):
    sock = connect(srv.port)
    try:
        sock.sendall(payload)
        data, closed = collect(sock, timeout)
    finally:
        sock.close()
    assert closed, "the service must close the connection after one answer"
    return parse(data)


def parse(data: bytes):
    head, _sep, body = data.partition(b"\r\n\r\n")
    lines = head.decode("ascii").split("\r\n")
    status = int(lines[0].split(" ")[1])
    headers = {}
    for line in lines[1:]:
        name, _s, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    return status, headers, (json.loads(body) if body else None)


def request(srv, method="GET", path="/status", body=None, token=TOKEN, host=None, extra=b""):
    host = host if host is not None else f"127.0.0.1:{srv.port}"
    lines = [f"{method} {path} HTTP/1.1", f"Host: {host}"]
    if token is not None:
        lines.append(f"Authorization: Bearer {token}")
    data = b""
    if body is not None:
        data = json.dumps(body).encode("utf-8")
    if method == "POST" or body is not None:
        lines.append(f"Content-Length: {len(data)}")
    payload = ("\r\n".join(lines)).encode("ascii") + b"\r\n" + extra + b"\r\n" + data
    return raw(srv, payload)


# ---------------------------------------------------------------- happy paths
def test_status(service):
    status, headers, body = request(service)
    assert status == 200 and body["ok"] is True
    assert [c["id"] for c in body["configurations"]] == ["aaa111", "bbb222"]
    assert headers["connection"] == "close" and headers["content-type"].startswith("application/json")
    assert headers["cache-control"] == "no-store"
    assert not any(h.startswith("access-control-") for h in headers)


def test_localhost_host_works_too(service):
    assert request(service, host=f"localhost:{service.port}")[0] == 200
    assert request(service, host=f"LOCALHOST:{service.port}")[0] == 200


def test_start_stop_stop_all(service):
    status, _h, body = request(service, "POST", "/start", {"name": "video"})
    assert status == 200 and body["state"] == "starting" and body["id"] == "bbb222"
    status, _h, body = request(service, "POST", "/stop", {"name": "Main"})
    assert status == 200 and body["state"] == "stopping"
    assert request(service, "POST", "/stop-all")[0] == 200
    assert request(service, "POST", "/stop-all", {})[0] == 200
    assert service.target.calls == [("start", "bbb222", control.SOURCE_HTTP), ("stop", "aaa111"),
                                    ("stop-all",), ("stop-all",)]


def test_status_codes_follow_the_reply_codes(service):
    assert request(service, "POST", "/start", {"name": "Nope"})[0] == 404
    assert request(service, "POST", "/start", {})[0] == 400
    service.target.result = StartResult(refused={"aaa111": ["Main: port 8188 is in use."]})
    status, _h, body = request(service, "POST", "/start", {"name": "Main"})
    assert status == 409 and body["reasons"] == ["Main: port 8188 is in use."]
    service.target.available = False
    assert request(service)[0] == 503


def test_bad_bodies(service):
    assert request(service, "POST", "/start", extra=b"")[0] == 400        # an empty body has no name
    assert request(service, "POST", "/start", {"name": "Main", "cmd": "stop-all"})[0] == 400
    assert request(service, "POST", "/start", ["Main"])[0] == 400
    assert request(service, "POST", "/stop-all", {"name": "Main"})[0] == 400
    payload = (f"POST /start HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {TOKEN}\r\n"
               "Content-Length: 5\r\n\r\n{nope").encode("ascii")
    assert raw(service, payload)[0] == 400
    assert service.target.calls == []


def test_unknown_address_and_wrong_method(service):
    assert request(service, "GET", "/nothing")[0] == 404
    assert request(service, "GET", "/status?token=x")[0] == 404
    status, _h, _b = request(service, "GET", "/start")
    assert status == 405
    assert request(service, "POST", "/status", {})[0] == 405


# ---------------------------------------------------------------- the checks
def test_a_token_is_required(service):
    status, headers, body = request(service, token=None)
    assert status == 401 and headers["www-authenticate"] == "Bearer" and body["ok"] is False


def test_a_wrong_token_is_refused(service):
    assert request(service, token="x" * 43)[0] == 401
    assert request(service, token=TOKEN + "x")[0] == 401
    payload = (f"GET /status HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nAuthorization: Basic {TOKEN}\r\n"
               "\r\n").encode("ascii")
    assert raw(service, payload)[0] == 401
    assert service.target.calls == []


def test_no_token_set_refuses_everything(service):
    service.set_token("")
    assert request(service, token="")[0] == 401


def test_after_five_bad_tokens_the_answer_is_slow(service):
    for _ in range(5):
        began = time.monotonic()
        assert request(service, token="bad")[0] == 401
        assert time.monotonic() - began < 0.35
    began = time.monotonic()
    assert request(service, token="bad")[0] == 401
    assert time.monotonic() - began >= 0.35          # held back by a QTimer, not a sleep
    began = time.monotonic()
    assert request(service)[0] == 200                # the right token is never slowed down
    assert time.monotonic() - began < 0.35
    service.clock.now += 61                          # the old failures are forgotten after a minute
    began = time.monotonic()
    assert request(service, token="bad")[0] == 401
    assert time.monotonic() - began < 0.35


@pytest.mark.parametrize("host", ["evil.example:{port}", "127.0.0.1", "127.0.0.1:1", "localhost",
                                  "127.0.0.1:{port}.evil", "[::1]:{port}", ""])
def test_a_bad_host_is_refused(service, host):
    status, _h, _b = request(service, host=host.format(port=service.port))
    assert status == 403
    assert service.target.calls == []


def test_a_missing_host_is_refused(service):
    payload = f"GET /status HTTP/1.1\r\nAuthorization: Bearer {TOKEN}\r\n\r\n".encode("ascii")
    assert raw(service, payload)[0] == 403


def test_any_origin_is_refused(service):
    for origin in (b"Origin: http://127.0.0.1:%d\r\n" % service.port, b"Origin: null\r\n",
                   b"Origin: https://evil.example\r\n"):
        status, headers, _b = request(service, extra=origin)
        assert status == 403
        assert not any(h.startswith("access-control-") for h in headers)


def test_options_is_not_allowed(service):
    status, headers, _b = request(service, "OPTIONS", "/start", token=None)
    assert status == 405 and headers["allow"] == "GET, POST"
    assert not any(h.startswith("access-control-") for h in headers)


@pytest.mark.parametrize("extra", [b"Transfer-Encoding: chunked\r\n", b"Transfer-Encoding: identity\r\n",
                                   b"transfer-encoding: chunked\r\n"])
def test_transfer_encoding_is_refused(service, extra):
    payload = (f"POST /start HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {TOKEN}\r\n"
               ).encode("ascii") + extra + b"\r\n5\r\nhello\r\n0\r\n\r\n"
    assert raw(service, payload)[0] == 400
    assert service.target.calls == []


def test_content_length_rules(service):
    base = f"POST /stop-all HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {TOKEN}\r\n"
    assert raw(service, (base + "Content-Length: 0\r\nContent-Length: 0\r\n\r\n").encode())[0] == 400
    assert raw(service, (base + "\r\n").encode())[0] == 411
    assert raw(service, (base + "Content-Length: -1\r\n\r\n").encode())[0] == 400
    assert raw(service, (base + "Content-Length: +2\r\n\r\n{}").encode())[0] == 400
    get = f"GET /status HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {TOKEN}\r\n"
    assert raw(service, (get + "Content-Length: 2\r\n\r\n{}").encode())[0] == 400
    assert service.target.calls == []


def test_duplicate_headers_that_matter_are_refused(service):
    base = f"GET /status HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\n"
    assert raw(service, (base + f"Host: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {TOKEN}\r\n\r\n"
                         ).encode())[0] == 400
    assert raw(service, (base + f"Authorization: Bearer {TOKEN}\r\nAuthorization: Bearer {TOKEN}\r\n\r\n"
                         ).encode())[0] == 400


def test_malformed_requests(service):
    port = service.port
    for payload in (b"GET /status\r\n\r\n", b"GET  /status HTTP/1.1\r\n\r\n", b"get /status HTTP/1.1\r\n\r\n",
                    b"GET http://127.0.0.1/status HTTP/1.1\r\n\r\n", b"GET /status HTTP/2\r\n\r\n",
                    (f"GET /status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n folded\r\n\r\n").encode(),
                    (f"GET /status HTTP/1.1\r\nHost : 127.0.0.1:{port}\r\n\r\n").encode(),
                    (f"GET /status HTTP/1.1\r\nHost: 127.0.0.1:{port}\nX: y\r\n\r\n").encode(),
                    "GET /stätus HTTP/1.1\r\n\r\n".encode("utf-8")):
        assert raw(service, payload)[0] == 400, payload


def test_oversize_head_and_body(service):
    big_head = (f"GET /status HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nX-Pad: " + "a" * 9000 + "\r\n\r\n")
    assert raw(service, big_head.encode())[0] == 431
    endless = b"GET /status HTTP/1.1\r\nX-Pad: " + b"a" * 9000     # no end of the head at all
    assert raw(service, endless)[0] == 431
    body = f"POST /start HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {TOKEN}\r\n" \
           f"Content-Length: {httpcontrol.MAX_BODY + 1}\r\n\r\n"
    assert raw(service, body.encode())[0] == 413


def test_a_slow_request_hits_the_deadline(service):
    sock = connect(service.port)
    try:
        sock.sendall(f"GET /status HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\n".encode())
        began = time.monotonic()
        data, closed = collect(sock, 3.0)
    finally:
        sock.close()
    assert closed and parse(data)[0] == 408
    assert 0.3 <= time.monotonic() - began < 2.0


def test_a_body_that_never_comes_hits_the_deadline(service):
    sock = connect(service.port)
    try:
        sock.sendall((f"POST /start HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {TOKEN}"
                      "\r\nContent-Length: 50\r\n\r\n{\"na").encode())
        data, closed = collect(sock, 3.0)
    finally:
        sock.close()
    assert closed and parse(data)[0] == 408
    assert service.target.calls == []


def test_a_request_in_pieces(service):
    sock = connect(service.port)
    try:
        text = (f"POST /start HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {TOKEN}\r\n"
                'Content-Length: 16\r\n\r\n{"name": "Main"}').encode()
        for i in range(0, len(text), 7):
            sock.sendall(text[i:i + 7])
            pump(lambda: False, 0.005)
        data, closed = collect(sock)
    finally:
        sock.close()
    assert closed and parse(data)[0] == 200


def test_connections_over_the_cap_are_closed_at_once(service):
    service.deadline_ms = 3000
    idle = [connect(service.port) for _ in range(httpcontrol.MAX_CONNECTIONS)]
    try:
        assert pump(lambda: service.open_connections() == httpcontrol.MAX_CONNECTIONS)
        extra = connect(service.port)
        data, closed = collect(extra, 1.0)
        extra.close()
        assert closed and data == b""
        assert service.open_connections() == httpcontrol.MAX_CONNECTIONS
    finally:
        for sock in idle:
            sock.close()
    assert pump(lambda: service.open_connections() == 0)


def test_handler_error_is_an_answer(qapp):
    def boom(request):
        raise RuntimeError("kaput")
    srv = httpcontrol.HttpControlService(boom)
    srv.set_token(TOKEN)
    assert srv.start(0)
    try:
        status, _h, body = request(srv)
        assert status == 503 and "kaput" in body["message"]
    finally:
        srv.stop()


# ---------------------------------------------------------------- listening
def test_only_127_0_0_1(service):
    from PySide6.QtNetwork import QHostAddress
    assert service._server.serverAddress() == QHostAddress(QHostAddress.SpecialAddress.LocalHost)
    assert service.state_text() == f"Listening on 127.0.0.1:{service.port}"


def busy_port():
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    return holder, holder.getsockname()[1]


def test_a_port_in_use_is_reported_and_no_other_port_is_tried(qapp):
    holder, port = busy_port()
    srv = httpcontrol.HttpControlService(lambda r: {})
    changes = []
    srv.state_changed.connect(lambda: changes.append(1))
    try:
        assert srv.start(port) is False
        assert not srv.is_listening() and srv.error
        assert srv.port == port
        assert srv.state_text().startswith(f"Not listening: 127.0.0.1:{port} could not be used")
        assert changes
    finally:
        holder.close()
        srv.stop()


def free_port() -> int:
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


# ---------------------------------------------------------------- token file
def test_token_file_next_to_the_config(tmp_path):
    path = httpcontrol.token_path(tmp_path / "config.json")
    assert path == tmp_path / "config.control-token"
    assert httpcontrol.token_path(tmp_path / "work.json").name == "work.control-token"
    assert httpcontrol.read_token(path) is None
    first = httpcontrol.ensure_token(path)
    assert len(first) >= 43 and httpcontrol.read_token(path) == first
    assert httpcontrol.ensure_token(path) == first
    second = httpcontrol.new_token(path)
    assert second != first and httpcontrol.read_token(path) == second


def test_a_junk_token_file_is_not_used(tmp_path):
    path = tmp_path / "config.control-token"
    for junk in ("short", "x" * 31, "has spaces in it and is long enough ok", "ä" * 40):
        path.write_text(junk, encoding="utf-8")
        assert httpcontrol.read_token(path) is None


# ---------------------------------------------------------------- in the window
@pytest.fixture
def make(qapp, tmp_path, monkeypatch):
    windows = []
    monkeypatch.setattr(main_window, "WslMemoryMonitor", FakeRamMonitor)
    monkeypatch.setattr(main_window, "StatusPoller", FakePoller)

    def build(profiles=None, **kwargs):
        window = ui_support.make_window(tmp_path, monkeypatch, profiles=profiles, **kwargs)
        window.notifier = Recorder()
        windows.append(window)
        return window

    yield build
    for window in windows:
        window.control_http.stop()
        ui_support.close_window(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def test_nothing_listens_when_off(make, tmp_path):
    window = make()
    assert window.store.settings.control_http_enabled is False
    assert not window.control_http.is_listening()
    assert window.control_http.state_text() == "Off"
    assert not (tmp_path / "config.control-token").exists()


def test_on_at_start_listens_with_the_saved_token(make, tmp_path):
    port = free_port()
    token = httpcontrol.new_token(tmp_path / "config.control-token")
    window = make(settings={"control_http_enabled": True, "control_http_port": port})
    assert window.control_http.is_listening() and window.control_http.port == port
    status, _h, body = request(window.control_http, token=token)
    assert status == 200 and body["configurations"][0]["name"] == "Main ComfyUI"
    window._save_now()
    assert token not in (tmp_path / "config.json").read_text(encoding="utf-8")


def test_a_bind_failure_is_shown(make, tmp_path):
    holder, port = busy_port()
    try:
        window = make(settings={"control_http_enabled": True, "control_http_port": port})
        assert not window.control_http.is_listening()
        assert f"127.0.0.1:{port}" in window.statusBar().currentMessage()
        dialog = main_window.PreferencesDialog(window.store.settings, window, control_service=window.control_http,
                                               token_file=window._control_token_path())
        assert "could not be used" in dialog.control_state.text()
        assert dialog.control_state.objectName() == "notice"
    finally:
        holder.close()


def test_preferences_switch_it_on_with_a_new_token(make, tmp_path, monkeypatch):
    window = make()
    port = free_port()

    def accept(dialog):
        assert dialog.token_field.echoMode() == QLineEdit.EchoMode.Password and dialog.token_field.isReadOnly()
        assert dialog.token_field.text() == "" and not dialog.copy_token.isEnabled()
        dialog.control_enabled.setChecked(True)       # makes the token now, so it can be copied
        assert dialog.token_field.text()
        dialog.control_port.setValue(port)
        dialog.copy_token.click()
        assert QGuiApplication.clipboard().text() == dialog.token_field.text()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(main_window.PreferencesDialog, "exec", accept)
    window._open_preferences()
    settings = window.store.settings
    assert settings.control_http_enabled is True and settings.control_http_port == port
    assert window.control_http.is_listening() and window.control_http.port == port
    token = httpcontrol.read_token(tmp_path / "config.control-token")
    assert token and request(window.control_http, token=token)[0] == 200

    def make_new(dialog):
        assert dialog.control_state.text() == f"Listening on 127.0.0.1:{port}"
        old = dialog.token_field.text()
        dialog.new_token_button.click()
        assert dialog.token_field.text() != old
        return QDialog.DialogCode.Rejected       # the new token is in use at once, even on Cancel

    monkeypatch.setattr(main_window.PreferencesDialog, "exec", make_new)
    window._open_preferences()
    new = httpcontrol.read_token(tmp_path / "config.control-token")
    assert new != token
    assert request(window.control_http, token=token)[0] == 401
    assert request(window.control_http, token=new)[0] == 200

    def switch_off(dialog):
        dialog.control_enabled.setChecked(False)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(main_window.PreferencesDialog, "exec", switch_off)
    window._open_preferences()
    assert not window.control_http.is_listening()


def test_the_dialog_without_the_service_has_no_control_section(make):
    window = make()
    dialog = main_window.PreferencesDialog(window.store.settings, window)
    assert dialog.control_enabled is None


def test_settings_round_trip_and_clamp():
    from rulz_comfy_launcher.model import Settings
    s = Settings.from_dict({"control_http_enabled": True, "control_http_port": 9001})
    assert (s.control_http_enabled, s.control_http_port) == (True, 9001)
    assert Settings.from_dict(s.to_dict()).control_http_port == 9001
    assert Settings.from_dict({"control_http_port": 80}).control_http_port == 1024
    assert Settings.from_dict({"control_http_port": 70000}).control_http_port == 65535
    assert Settings.from_dict({"control_http_enabled": "yes"}).control_http_enabled is False
    assert Settings().control_http_enabled is False and Settings().control_http_port == 8799
