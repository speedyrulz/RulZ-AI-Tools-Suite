"""webui's /_rulz/status route, which rulz_tray.py asks before it quits the WebUI: {"busy", "what", "urls"}."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402


class _Proc:
    """A stand-in for the Popen of a run this process started."""

    def __init__(self, alive=True):
        self.alive = alive

    def poll(self):
        return None if self.alive else 0


@pytest.fixture()
def idle(monkeypatch):
    monkeypatch.setattr(webui.JOB, "proc", None)
    monkeypatch.setattr(webui.JOB, "adopted", None)
    monkeypatch.setattr(webui, "lt_live_test", lambda *a, **k: None)
    monkeypatch.setattr(webui.scoreruns, "holder", lambda *a, **k: None)
    monkeypatch.setattr(webui, "vastui", None)
    monkeypatch.setattr(webui, "_RENDER_HELPERS", None)
    monkeypatch.setattr(webui, "TAILSCALE_URLS", [])


def test_idle_is_not_busy(idle):
    assert webui.rulz_status() == {"busy": False, "what": "", "urls": []}


def test_training_run_is_busy(idle, monkeypatch):
    monkeypatch.setattr(webui.JOB, "proc", _Proc(True))
    st = webui.rulz_status()
    assert st["busy"] is True and st["what"] == "A training run"


def test_an_ended_run_is_not_busy(idle, monkeypatch):
    monkeypatch.setattr(webui.JOB, "proc", _Proc(False))
    assert webui.rulz_status()["busy"] is False


def test_an_adopted_run_is_not_busy(idle, monkeypatch):
    # a run an earlier WebUI process started keeps going when this one quits (taskkill /T does not reach it)
    class Adopted:
        pid = 1234

        def is_running(self):
            return True

        def status(self):
            return "running"

    monkeypatch.setattr(webui.JOB, "adopted", Adopted())
    assert webui._running() is True  # the page still shows it as running
    assert webui.rulz_status() == {"busy": False, "what": "", "urls": []}


def test_several_jobs_and_tailscale_url(idle, monkeypatch):
    monkeypatch.setattr(webui.JOB, "proc", _Proc(True))
    monkeypatch.setattr(webui, "lt_live_test", lambda *a, **k: "t1")
    monkeypatch.setattr(webui, "TAILSCALE_URLS", ["https://pc.tail.ts.net:7870"])
    st = webui.rulz_status()
    assert st == {"busy": True, "what": "A training run and A LoRA test", "urls": ["https://pc.tail.ts.net:7870"]}


def test_a_failing_probe_counts_as_not_busy(idle, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no state")

    class Bad:
        def poll(self):
            raise RuntimeError("no state")

    monkeypatch.setattr(webui.JOB, "proc", Bad())
    monkeypatch.setattr(webui, "lt_live_test", boom)
    assert webui.rulz_status()["busy"] is False


def test_route_serves_it(idle, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(webui.JOB, "proc", _Proc(True))
    r = TestClient(webui.app).get("/_rulz/status")
    assert r.status_code == 200 and r.json()["busy"] is True

QUIT_MODULE = webui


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


def test_quit_route_stops_gracefully(idle, monkeypatch):
    import threading

    stopped = threading.Event()
    monkeypatch.setattr(webui, "_quit_server", stopped.set)
    _check_quit_route(_quit_client(webui.app), monkeypatch, stopped)


def test_quit_server_is_nicegui_graceful_shutdown(monkeypatch):
    from nicegui import app as nicegui_app

    calls = []
    monkeypatch.setattr(nicegui_app, "shutdown", lambda: calls.append(1))
    QUIT_MODULE._quit_server()
    assert calls == [1]
