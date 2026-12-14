"""The /_rulz/status route rulz_tray.py asks before it quits the app: {"busy", "what", "urls"}."""
import asyncio

from rulz_optimizer import main as app_main
from rulz_optimizer.ui import common


def test_strict_port_message_only_with_the_variable():
    assert app_main.strict_port_message(8775, {}) is None
    assert app_main.strict_port_message(8775, {"RULZ_STRICT_PORT": "0"}) is None
    assert app_main.strict_port_message(8775, {"RULZ_STRICT_PORT": "1"}) == "Port 8775 is in use by another program."


def test_idle_is_not_busy():
    assert common.rulz_status() == {"busy": False, "what": "", "urls": []}


def test_a_running_call_is_busy_and_ends_idle(monkeypatch):
    seen = []

    async def fake_io_bound(fn, *a, **k):
        seen.append(common.rulz_status())
        return fn(*a, **k)

    monkeypatch.setattr(common.run, "io_bound", fake_io_bound)

    def validate(path):
        return True, "ok"

    assert asyncio.run(common.io(validate, "x")) == (True, "ok")
    assert seen == [{"busy": True, "what": "A config check", "urls": []}]
    assert common.rulz_status()["busy"] is False


def test_a_failing_call_still_clears_the_busy_flag(monkeypatch):
    async def fake_io_bound(fn, *a, **k):
        return fn(*a, **k)

    monkeypatch.setattr(common.run, "io_bound", fake_io_bound)

    def ask():
        raise RuntimeError("boom")

    try:
        asyncio.run(common.io(ask))
    except RuntimeError:
        pass
    assert common.rulz_status()["busy"] is False


def test_other_calls_are_not_busy(monkeypatch):
    seen = []

    async def fake_io_bound(fn, *a, **k):
        seen.append(common.rulz_status()["busy"])
        return fn(*a, **k)

    monkeypatch.setattr(common.run, "io_bound", fake_io_bound)

    def find_runs():
        return []

    asyncio.run(common.io(find_runs))
    assert seen == [False]

import pytest  # noqa: E402

QUIT_MODULE = common


# ---------------------------------------------------------------- POST /_rulz/quit: the tray's graceful Quit

QUIT_TOKEN = "t0ken-for-tests"
QUIT_OK = {"host": "127.0.0.1:7870", "x-rulz-tray-token": QUIT_TOKEN}
QUIT_ENV = {"RULZ_TRAY_TOKEN": QUIT_TOKEN}


@pytest.mark.parametrize("client_host,headers,env,ok", [
    ("127.0.0.1", QUIT_OK, QUIT_ENV, True),
    ("::1", {**QUIT_OK, "host": "[::1]:7870"}, QUIT_ENV, True),
    ("127.0.0.1", {**QUIT_OK, "host": "localhost"}, QUIT_ENV, True),
    ("127.0.0.1", QUIT_OK, {}, False),  # no token in the environment (a console start, a vast.ai instance): never
    ("127.0.0.1", QUIT_OK, {"RULZ_TRAY_TOKEN": ""}, False),
    ("127.0.0.1", {**QUIT_OK, "x-rulz-tray-token": "wrong"}, QUIT_ENV, False),
    ("127.0.0.1", {"host": "127.0.0.1:7870"}, QUIT_ENV, False),  # no token sent
    ("192.168.1.5", QUIT_OK, QUIT_ENV, False),  # another computer
    ("127.0.0.1", {**QUIT_OK, "tailscale-user-login": "me@example.com"}, QUIT_ENV, False),  # tailscale serve
    ("127.0.0.1", {**QUIT_OK, "x-forwarded-for": "10.0.0.2"}, QUIT_ENV, False),  # a reverse proxy
    ("127.0.0.1", {**QUIT_OK, "host": "pc.tailnet.ts.net"}, QUIT_ENV, False),
    ("127.0.0.1", {**QUIT_OK, "host": "127.0.0.1.example.com:80"}, QUIT_ENV, False),
    ("::1", {**QUIT_OK, "host": "[::1]evil.example.com"}, QUIT_ENV, False),
    ("::1", {**QUIT_OK, "host": "[::1x"}, QUIT_ENV, False),
    ("127.0.0.1", {**QUIT_OK, "host": "localhost:bogus"}, QUIT_ENV, False),
])
def test_quit_allowed(client_host, headers, env, ok):
    assert QUIT_MODULE.rulz_quit_allowed(client_host, headers, env) is ok


def test_the_token_is_taken_out_of_the_environment(monkeypatch):
    # what the module took from the environment as it loaded still counts; the programs it starts do not get it
    monkeypatch.delenv("RULZ_TRAY_TOKEN", raising=False)
    monkeypatch.setattr(QUIT_MODULE, "_RULZ_TRAY_TOKEN", QUIT_TOKEN)
    assert QUIT_MODULE.rulz_quit_allowed("127.0.0.1", QUIT_OK) is True
    monkeypatch.setattr(QUIT_MODULE, "_RULZ_TRAY_TOKEN", "")
    assert QUIT_MODULE.rulz_quit_allowed("127.0.0.1", QUIT_OK) is False


def _quit_client(app):
    from fastapi.testclient import TestClient

    return TestClient(app, base_url="http://127.0.0.1:7870", client=("127.0.0.1", 50123))


def _check_quit_route(client, monkeypatch, stopped):
    """403 without the tray's token, 202 with it, and the graceful stop a moment after the answer."""
    monkeypatch.delenv("RULZ_TRAY_TOKEN", raising=False)
    assert client.post("/_rulz/quit", headers={"X-RulZ-Tray-Token": QUIT_TOKEN}).status_code == 403
    monkeypatch.setenv("RULZ_TRAY_TOKEN", QUIT_TOKEN)
    assert client.post("/_rulz/quit", headers={"X-RulZ-Tray-Token": "wrong"}).status_code == 403
    assert client.post("/_rulz/quit", headers={"X-RulZ-Tray-Token": QUIT_TOKEN,
                                                "X-Forwarded-For": "10.0.0.2"}).status_code == 403
    assert not stopped.wait(0.5)
    r = client.post("/_rulz/quit", headers={"X-RulZ-Tray-Token": QUIT_TOKEN})
    assert r.status_code == 202 and r.json() == {"quitting": True}
    assert stopped.wait(3)


def test_quit_route_stops_gracefully(monkeypatch):
    import threading

    common.register_routes()
    stopped = threading.Event()
    monkeypatch.setattr(common, "_quit_server", stopped.set)
    _check_quit_route(_quit_client(common.app), monkeypatch, stopped)


def test_quit_server_is_nicegui_graceful_shutdown(monkeypatch):
    from nicegui import app as nicegui_app

    calls = []
    monkeypatch.setattr(nicegui_app, "shutdown", lambda: calls.append(1))
    QUIT_MODULE._quit_server()
    assert calls == [1]
