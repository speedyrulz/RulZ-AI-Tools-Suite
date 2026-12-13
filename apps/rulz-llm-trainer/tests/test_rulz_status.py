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


def test_route_serves_it(idle):
    from fastapi.testclient import TestClient
    from nicegui import app

    webui_app.register_pages()
    idle.fit._proc = Proc(True)
    r = TestClient(app).get("/_rulz/status")
    assert r.status_code == 200 and r.json() == {"busy": True, "what": "A fit check", "urls": []}
