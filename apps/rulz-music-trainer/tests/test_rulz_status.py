"""The WebUI's /_rulz/status route, which rulz_tray.py asks before it quits the WebUI: {"busy", "what", "urls"}."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rulzmusic.webui import app as webui_app  # noqa: E402
from rulzmusic.webui import state, vastui  # noqa: E402


class Proc:
    def __init__(self, running: bool) -> None:
        self.running = running

    def poll(self):
        return None if self.running else 0


@pytest.fixture()
def idle(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(tmp_path))
    state.reset()
    monkeypatch.setattr(vastui.SERVICES, "manager", None)
    monkeypatch.setattr(vastui.SERVICES, "fleet", None)  # (another test's Fleet must not count as a download here)
    monkeypatch.delitem(sys.modules, "rulzmusic.webui.fleet_page", raising=False)
    return state.get()


def test_idle_is_not_busy(idle):
    assert webui_app.rulz_status() == {"busy": False, "what": "", "urls": []}


def test_training_run_is_busy(idle):
    idle.jobs._proc = Proc(True)
    st = webui_app.rulz_status()
    assert st["busy"] is True and st["what"] == "A training run"


def test_an_ended_process_is_not_busy(idle):
    idle.jobs._proc = Proc(False)
    idle.encoder.proc = Proc(False)
    assert webui_app.rulz_status()["busy"] is False


def test_several_jobs_are_named(idle):
    idle.race._proc = Proc(True)
    idle.prep._proc = Proc(True)
    idle.encoder.proc = Proc(True)
    assert webui_app.rulz_status()["what"] == "A race and A dataset preparation and An encode"


def test_a_send_is_busy(idle, monkeypatch):
    class Manager:
        def sends(self, active=False):
            assert active is True
            return [{"id": "s1"}]

    monkeypatch.setattr(vastui.SERVICES, "manager", Manager())
    assert webui_app.rulz_status() == {"busy": True, "what": "A send to a vast.ai instance", "urls": []}


def test_render_on_this_pc_is_busy(idle, monkeypatch):
    class Helpers:
        _procs = {"1": object()}

        def running(self, iid):
            return True

    fake = type(sys)("rulzmusic.webui.fleet_page")
    fake.RENDER_HELPERS = Helpers()
    monkeypatch.setitem(sys.modules, "rulzmusic.webui.fleet_page", fake)
    assert webui_app.rulz_status()["what"] == "Render on this PC"


def test_a_compare_export_is_busy_while_it_runs(idle, monkeypatch):
    from rulzmusic.webui import compare_page

    seen = []

    def fake(run_dir, step):
        seen.append(webui_app.rulz_status())
        raise RuntimeError("the export failed")

    monkeypatch.setattr(compare_page, "_run_export", fake)
    with pytest.raises(RuntimeError):
        compare_page.run_export("run", 100)
    assert seen == [{"busy": True, "what": "A Compare export", "urls": []}]
    assert compare_page.exports_running() == 0 and webui_app.rulz_status()["busy"] is False  # counted down on failure


@pytest.mark.parametrize("entries,busy", [
    ([{"run": "r", "state": "going"}], True),
    ([{"run": "r"}], True),  # no state yet: going (as the Fleet page shows it)
    ([{"run": "r", "state": "done"}, {"run": "s", "state": "failed"}], False),
    ([], False),
])
def test_a_fleet_download_is_busy(idle, monkeypatch, entries, busy):
    class Fleet:
        def downloads(self):
            return entries

    monkeypatch.setattr(vastui.SERVICES, "fleet", Fleet())
    st = webui_app.rulz_status()
    assert st["busy"] is busy and st["what"] == ("A Fleet download" if busy else "")


def test_no_fleet_yet_is_not_busy_and_is_not_made(idle, monkeypatch):
    monkeypatch.setattr(vastui.SERVICES, "fleet", None)
    monkeypatch.setattr(vastui.SERVICES, "get_fleet", lambda: pytest.fail("rulz_status must not make the Fleet"))
    assert webui_app.rulz_status()["busy"] is False


def test_a_failing_probe_counts_as_not_busy(idle, monkeypatch):
    class Bad:
        def sends(self, active=False):
            raise RuntimeError("no state")

    monkeypatch.setattr(vastui.SERVICES, "manager", Bad())
    monkeypatch.setattr(state, "get", lambda: (_ for _ in ()).throw(RuntimeError("no state")))
    assert webui_app.rulz_status()["busy"] is False


def test_route_serves_it(idle):
    from fastapi.testclient import TestClient
    from nicegui import app

    webui_app.register_pages()
    idle.jobs._proc = Proc(True)
    r = TestClient(app).get("/_rulz/status")
    assert r.status_code == 200 and r.json() == {"busy": True, "what": "A training run", "urls": []}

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
