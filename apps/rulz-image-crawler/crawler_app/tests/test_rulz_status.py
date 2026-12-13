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
