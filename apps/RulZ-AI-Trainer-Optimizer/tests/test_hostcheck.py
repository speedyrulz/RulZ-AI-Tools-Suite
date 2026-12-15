"""Security finding S13: random run-file tokens and the Host header check against DNS rebinding."""

import hashlib
import http.client
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from rulz_optimizer.hostcheck import LOOPBACK_HOSTS, HostCheck, install, is_loopback, parse_host

APP = Path(__file__).resolve().parents[1]
BAD = "Invalid Host header"


# ---------------------------------------------------------------------------------------------------------------------
# parse_host / is_loopback
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    ("localhost", "localhost"),
    ("localhost:8775", "localhost"),
    ("LOCALHOST:8775", "localhost"),
    ("localhost.", "localhost"),
    ("localhost.:8775", "localhost"),
    ("127.0.0.1", "127.0.0.1"),
    ("127.0.0.1:8775", "127.0.0.1"),
    ("[::1]", "::1"),
    ("[::1]:8775", "::1"),
    ("evil.com", "evil.com"),
    ("Evil.COM:80", "evil.com"),
    ("attacker.localhost", "attacker.localhost"),
])
def test_parse_host_good(value, expected):
    assert parse_host(value) == expected


@pytest.mark.parametrize("value", [
    "", "   ", ":8775", "localhost:", "localhost:abc", "localhost:80:80", "localhost:123456", "::1", "[::1",
    "[]", "[]:80", "[::1]8775", "[::1]:", "[::1]:x", "::1]", "local]host", ".", ".:80", "localhost:８",
    "[localhost]", "[127.0.0.1]:8775", "[localhost.]",
])
def test_parse_host_malformed(value):
    assert parse_host(value) is None


def test_is_loopback_uses_the_shared_constant():
    assert LOOPBACK_HOSTS == frozenset({"127.0.0.1", "localhost", "::1"})
    for h in ("127.0.0.1", "localhost", "::1", "LocalHost", "[::1]", "localhost.", "127.0.0.2", " 127.0.0.1 "):
        assert is_loopback(h)
    for h in ("0.0.0.0", "192.168.1.5", "::", "", "example.com", "[::]", "localhost.example.com", "128.0.0.1"):
        assert not is_loopback(h)


def test_main_warning_uses_hostcheck_constant():
    src = (APP / "rulz_optimizer" / "main.py").read_text(encoding="utf-8")
    assert "hostcheck.is_loopback(host)" in src
    assert '("127.0.0.1", "localhost", "::1")' not in src


# ---------------------------------------------------------------------------------------------------------------------
# HostCheck middleware on a tiny Starlette app
# ---------------------------------------------------------------------------------------------------------------------

def _tiny_app():
    async def home(request):
        return PlainTextResponse("ok")

    async def ws(websocket):
        await websocket.accept()
        await websocket.send_text("hello")
        await websocket.close()

    app = Starlette(routes=[Route("/", home), WebSocketRoute("/ws", ws)])
    app.add_middleware(HostCheck)
    return app


@pytest.fixture
def client():
    with TestClient(_tiny_app(), base_url="http://localhost:8775") as c:
        yield c


@pytest.mark.parametrize("host", ["localhost:8775", "127.0.0.1:8775", "[::1]:8775", "localhost", "LOCALHOST.:1"])
def test_good_host_passes(client, host):
    r = client.get("/", headers={"host": host})
    assert r.status_code == 200 and r.text == "ok"


@pytest.mark.parametrize("host", ["evil.com", "evil.com:8775", "attacker.localhost:8775", "127.0.0.2:8775",
                                  "localhost:x", "[::1"])
def test_bad_host_refused(client, host):
    r = client.get("/", headers={"host": host})
    assert r.status_code == 400
    assert r.text == BAD
    assert r.headers["content-type"].startswith("text/plain")
    assert "evil" not in r.text and "attacker" not in r.text


async def _call(app, headers):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    await app({"type": "http", "method": "GET", "path": "/", "headers": headers, "query_string": b""}, receive, send)
    return sent


def _run(coro):
    import asyncio
    return asyncio.run(coro)


def test_missing_host_refused():
    called = []

    async def inner(scope, receive, send):
        called.append(scope)

    sent = _run(_call(HostCheck(inner), []))
    assert not called
    assert sent[0]["status"] == 400 and sent[1]["body"] == BAD.encode()


def test_two_host_headers_refused():
    called = []

    async def inner(scope, receive, send):
        called.append(scope)

    sent = _run(_call(HostCheck(inner), [(b"host", b"localhost:8775"), (b"host", b"localhost:8775")]))
    assert not called
    assert sent[0]["status"] == 400 and sent[1]["body"] == BAD.encode()
    sent = _run(_call(HostCheck(inner), [(b"host", b"localhost:8775"), (b"host", b"evil.com")]))
    assert not called and sent[0]["status"] == 400


def test_lifespan_passes_through():
    called = []

    async def inner(scope, receive, send):
        called.append(scope["type"])

    async def go():
        await HostCheck(inner)({"type": "lifespan"}, None, None)

    _run(go())
    assert called == ["lifespan"]


def test_websocket_good_host_connects(client):
    with client.websocket_connect("/ws", headers={"host": "127.0.0.1:8775"}) as ws:
        assert ws.receive_text() == "hello"


@pytest.mark.parametrize("host", ["evil.com", "attacker.localhost:8775"])
def test_websocket_bad_host_refused(client, host):
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/ws", headers={"host": host}):
            pass
    assert e.value.code == 1008


# ---------------------------------------------------------------------------------------------------------------------
# install()
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "[::1]", "localhost.", "127.0.0.2"])
def test_install_on_loopback(host):
    app = Starlette()
    assert install(app, host) is True
    assert [m.cls for m in app.user_middleware] == [HostCheck]


def test_install_allows_the_bind_address_and_refuses_others():
    async def ok(request):
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/", ok)])
    install(app, "127.0.0.2")
    c = TestClient(app)
    assert c.get("/", headers={"host": "127.0.0.2:8775"}).status_code == 200
    assert c.get("/", headers={"host": "localhost:8775"}).status_code == 200
    assert c.get("/", headers={"host": "evil.com"}).status_code == 400


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5"])
def test_install_not_on_network(host):
    app = Starlette()
    assert install(app, host) is False
    assert app.user_middleware == []


# ---------------------------------------------------------------------------------------------------------------------
# run_token
# ---------------------------------------------------------------------------------------------------------------------

def test_run_token_random_and_stable(tmp_path):
    from rulz_optimizer.ui import common
    run = tmp_path / "run_a"
    run.mkdir()
    token = common.run_token(run)
    old = hashlib.sha1(str(run.resolve()).lower().encode("utf-8")).hexdigest()[:12]
    assert token != old
    assert len(token) >= 20
    assert common.run_token(run) == token
    assert common.run_token(Path(str(run) + os.sep + ".")) == token
    other = tmp_path / "run_b"
    other.mkdir()
    assert common.run_token(other) != token


@pytest.mark.skipif(sys.platform != "win32", reason="case-insensitive paths are a Windows thing")
def test_run_token_same_for_other_case(tmp_path):
    from rulz_optimizer.ui import common
    run = tmp_path / "CaseRun"
    run.mkdir()
    assert common.run_token(Path(str(run).upper())) == common.run_token(Path(str(run).lower()))


def test_probe_url_refuses_outside_files(tmp_path):
    from rulz_optimizer.ui import common
    run = tmp_path / "run"
    run.mkdir()
    inside = run / "probe.png"
    inside.write_bytes(b"x")
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"x")
    url = common.probe_url(run, inside)
    token = common.run_token(run)
    assert url == f"/run-file/{token}/probe.png"
    assert common.resolve_run_file(token, "probe.png") == inside.resolve()
    assert common.probe_url(run, outside) is None
    assert common.resolve_run_file(token, "../secret.png") is None
    assert common.resolve_run_file("not-a-token", "probe.png") is None


# ---------------------------------------------------------------------------------------------------------------------
# End to end: the real app in a subprocess
# ---------------------------------------------------------------------------------------------------------------------

def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(port, path, host):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", host)
        conn.endheaders()
        r = conn.getresponse()
        return r.status, r.read()
    finally:
        conn.close()


def _kill_tree(proc):
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def test_end_to_end_host_check(tmp_path):
    from rulz_optimizer.main import PING_PATH
    port = _free_port()
    # NiceGUI treats PYTEST_CURRENT_TEST as its own screen-test mode (fixed test port): keep pytest's vars out
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "NICEGUI_"))}
    env.update(RULZ_OPT_CONFIG_DIR=str(tmp_path / "config"), CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    log = open(tmp_path / "server.log", "wb")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    proc = subprocess.Popen([sys.executable, "-m", "rulz_optimizer.main", "--no-browser", "--port", str(port)],
                            cwd=str(APP), env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    try:
        deadline = time.monotonic() + 60
        while True:
            if proc.poll() is not None:
                log.flush()
                pytest.fail(f"the app exited early: {(tmp_path / 'server.log').read_text(errors='replace')[-800:]}")
            try:
                if _get(port, PING_PATH, f"127.0.0.1:{port}")[0] == 200:
                    break
            except (OSError, http.client.HTTPException):
                pass
            if time.monotonic() > deadline:
                log.flush()  # a hang (or a check that blocks the ping) must fail, not skip
                pytest.fail(f"the app did not answer the ping within 60 s: "
                            f"{(tmp_path / 'server.log').read_text(errors='replace')[-800:]}")
            time.sleep(0.3)

        paths = {
            "/": 200,
            PING_PATH: 200,
            "/run-file/doesnotexist/x.png": 404,
            "/run-file/doesnotexist/x.png?thumb=1": 404,
            "/_nicegui_ws/socket.io/?EIO=4&transport=polling": 200,
        }
        results = {}
        for path, want in paths.items():
            status, body = _get(port, path, "evil.com")
            results[("evil.com", path)] = status
            assert status == 400, (path, status)
            assert body == BAD.encode()
            for good in (f"localhost:{port}", f"127.0.0.1:{port}", f"[::1]:{port}"):
                status, _ = _get(port, path, good)
                results[(good, path)] = status
                assert status == want, (good, path, status)
        print(results)
    finally:
        _kill_tree(proc)
        log.close()
