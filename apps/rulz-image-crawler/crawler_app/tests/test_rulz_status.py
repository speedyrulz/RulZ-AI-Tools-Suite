"""The /_rulz/status route, which rulz_tray.py asks before it quits the app: {"busy", "what", "urls"}."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from crawler_app.config import AppSettings
from crawler_app.server import create_app

LOCAL = "http://127.0.0.1:8000"


def _client(tmp_path, fake_service):
    return TestClient(create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object()), base_url=LOCAL)


def _status(c):
    r = c.get("/_rulz/status")
    assert r.status_code == 200
    return r.json()


def test_idle_is_not_busy(tmp_path, fake_service):
    with _client(tmp_path, fake_service) as c:
        assert _status(c) == {"busy": False, "what": "", "urls": []}


def test_a_running_search_is_busy_and_a_finished_one_is_not(tmp_path, fake_service):
    with _client(tmp_path, fake_service) as c:
        runs = c.app.state.manager.runs
        runs["a"] = SimpleNamespace(finished=False)
        st = _status(c)
        assert st["busy"] is True and st["what"] == "A search or folder scan"
        runs["b"] = SimpleNamespace(finished=False)
        assert _status(c)["what"] == "2 searches or folder scans"
        runs["a"].finished = runs["b"].finished = True
        assert _status(c)["busy"] is False
        runs.clear()  # the stand-ins have no cancel(), which shutdown calls


def test_a_missing_manager_counts_as_not_busy(tmp_path, fake_service):
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    c = TestClient(app, base_url=LOCAL)  # no `with`: the start-up never ran, so there is no manager yet
    assert _status(c)["busy"] is False

import pytest  # noqa: E402

from crawler_app import server as server_module  # noqa: E402

QUIT_MODULE = server_module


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


def test_quit_route_stops_the_uvicorn_server_gracefully(tmp_path, fake_service, monkeypatch):
    import threading

    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    stopped = threading.Event()

    class Server:  # the uvicorn.Server main() keeps on app.state
        @property
        def should_exit(self):
            return stopped.is_set()

        @should_exit.setter
        def should_exit(self, value):
            if value:
                stopped.set()

    app.state.uvicorn_server = Server()
    with _quit_client(app) as c:
        _check_quit_route(c, monkeypatch, stopped)


def test_quit_without_a_uvicorn_server_is_503(tmp_path, fake_service, monkeypatch):
    app = create_app(AppSettings(output_dir=tmp_path / "out"), service=fake_service, browser=object())
    monkeypatch.setenv("RULZ_TRAY_TOKEN", QUIT_TOKEN)
    with _quit_client(app) as c:
        assert c.post("/_rulz/quit", headers={"X-RulZ-Tray-Token": QUIT_TOKEN}).status_code == 503
        assert c.post("/_rulz/quit", headers={"X-RulZ-Tray-Token": "wrong"}).status_code == 403
