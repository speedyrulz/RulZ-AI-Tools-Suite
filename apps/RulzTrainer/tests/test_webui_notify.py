"""The WebUI's notification glue: cached settings, the Fleet reader hook (a fake Fleet folder, a fake notifier)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
pytest.importorskip("nicegui")
pytest.importorskip("psutil")

import webui  # noqa: E402
from rulztrainer import notify as N  # noqa: E402


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "SETTINGS_FILE", tmp_path / ".rulz_settings.json")
    monkeypatch.setattr(webui, "_FLEET_READER", None)
    monkeypatch.setitem(webui._notify_cache, "data", None)
    monkeypatch.setitem(webui._notify_cache, "stamp", None)
    return tmp_path


def test_settings_are_read_again_when_the_file_changes(isolated):
    assert webui.notify_settings()["channels"] == []
    N.save(webui.SETTINGS_FILE, {"channels": [{"id": "a", "kind": "ntfy", "url": "https://ntfy.sh/t"}]})
    assert [c["id"] for c in webui.notify_settings()["channels"]] == ["a"]


def test_fleet_notify_does_nothing_without_a_channel_and_never_replays(isolated, monkeypatch):
    home = isolated / "fleet"
    home.mkdir()
    (home / "events.jsonl").write_text(json.dumps({"seq": 1, "kind": "run_done", "job": "old"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(webui, "fleet", lambda: SimpleNamespace(home=home))
    posted = []
    monkeypatch.setattr(webui, "notify_post", posted.append)
    webui.fleet_notify()  # no channel: not even a cursor
    assert not (home / "notify_cursor.json").exists() and posted == []
    N.save(webui.SETTINGS_FILE, {"channels": [{"id": "a", "kind": "ntfy", "url": "https://ntfy.sh/t"}]})
    webui.fleet_notify()  # first look: history is not sent
    assert posted == []
    with open(home / "events.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"seq": 2, "kind": "run_lost", "job": "new", "instance": 4}) + "\n")
    webui.fleet_notify()
    assert [(e["kind"], e["source"], e["job"]) for e in posted] == [("run_lost", "fleet", "new")]


def test_notify_post_never_raises(monkeypatch):
    monkeypatch.setattr(webui, "notifier", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    webui.notify_post({"kind": "queue_empty"})
