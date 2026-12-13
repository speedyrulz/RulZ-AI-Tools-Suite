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
