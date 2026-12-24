"""The WebUI's /_rulz/status route, which rulz_tray.py asks before it quits the WebUI: {"busy", "what", "urls"}."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rulzllm.webui import app as webui_app  # noqa: E402
from rulzllm.webui import state  # noqa: E402


class Proc:
    def __init__(self, running: bool) -> None:
        self.running = running

    def poll(self):
        return None if self.running else 0


@pytest.fixture()
def idle(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZLLM_APP_DIR", str(tmp_path))
    return state.reset()


def test_idle_is_not_busy(idle):
    assert webui_app.rulz_status() == {"busy": False, "what": "", "urls": []}


def test_training_run_is_busy(idle):
    idle.jobs._proc = Proc(True)
    st = webui_app.rulz_status()
    assert st["busy"] is True and st["what"] == "A training run"


def test_an_ended_process_is_not_busy(idle):
    idle.jobs._proc = Proc(False)
    idle.export._proc = Proc(False)
    assert webui_app.rulz_status()["busy"] is False


def test_several_jobs_are_named(idle):
    idle.export._proc = Proc(True)
    idle.prep._proc = Proc(True)
    idle.taskscores._proc = Proc(True)
    assert webui_app.rulz_status()["what"] == "An export and A data check and A task-scores run"


def test_a_failing_probe_counts_as_not_busy(idle, monkeypatch):
    monkeypatch.setattr(state, "get", lambda: (_ for _ in ()).throw(RuntimeError("no state")))
    assert webui_app.rulz_status()["busy"] is False


@pytest.fixture()
def queued(idle):
    """A state whose runner owns a queue of `queued.fill(n)` waiting runs, not paused."""
    from rulzllm.webui import train_queue

    def fill(n, state_="waiting"):
        entry = {"output_root": "x", "config": {}, "state": state_}
        with idle.queue._edit() as data:
            data["entries"] = [{**entry, "id": str(i), "name": f"run-{i}"} for i in range(n)]
        return idle

    idle.runner = train_queue.QueueRunner(idle, idle.queue, cards=lambda: [], scan=lambda roots: "x")
    idle.runner.tick()
    assert idle.runner.view["owner"]
    idle.fill = fill
    yield idle
    idle.runner.close()


def test_a_queue_that_would_go_on_by_itself_is_busy(queued):
    assert webui_app.rulz_status()["busy"] is False  # empty
    queued.fill(2)
    assert webui_app.rulz_status() == {"busy": True, "what": "The run queue (2 runs waiting)", "urls": []}
    queued.fill(1)
    assert webui_app.rulz_status()["what"] == "The run queue (1 run waiting)"
    queued.jobs._proc = Proc(True)
    assert webui_app.rulz_status()["what"] == "A training run and The run queue (1 run waiting)"


def test_a_queue_that_starts_nothing_is_not_busy(queued):
    queued.fill(2, "held")
    assert webui_app.rulz_status()["busy"] is False
    queued.fill(2)
    queued.queue.pause()
    assert webui_app.rulz_status()["busy"] is False
    queued.queue.resume()
    assert webui_app.rulz_status()["busy"] is True
    queued.runner.close()  # another copy of the app runs the queue now
    assert webui_app.rulz_status()["busy"] is False


def test_a_failing_runner_counts_as_not_busy(idle):
    class Broken:
        def busy_text(self):
            raise RuntimeError("no queue")

    idle.runner = Broken()
    idle.fit._proc = Proc(True)
    assert webui_app.rulz_status()["what"] == "A fit check"


def test_route_serves_it(idle):
    from fastapi.testclient import TestClient
    from nicegui import app

    webui_app.register_pages()
    idle.fit._proc = Proc(True)
    r = TestClient(app).get("/_rulz/status")
    assert r.status_code == 200 and r.json() == {"busy": True, "what": "A fit check", "urls": []}

QUIT_MODULE = webui_app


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

    from nicegui import app

    webui_app.register_pages()
    stopped = threading.Event()
    # NiceGUI's own shutdown, not this module's _quit_server: another test may have reloaded the module, and the
    # route registered first (from the module copy before the reload) is the one that answers
    monkeypatch.setattr(app, "shutdown", stopped.set)
    _check_quit_route(_quit_client(app), monkeypatch, stopped)


def test_quit_server_is_nicegui_graceful_shutdown(monkeypatch):
    from nicegui import app as nicegui_app

    calls = []
    monkeypatch.setattr(nicegui_app, "shutdown", lambda: calls.append(1))
    QUIT_MODULE._quit_server()
    assert calls == [1]
