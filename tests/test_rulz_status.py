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
