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


# ---- pictures and the link

def ticked(**channel):
    N.save(webui.SETTINGS_FILE, {"channels": [{"id": "a", "kind": "ntfy", "url": "https://ntfy.sh/t", **channel}]})


def test_a_vast_run_that_ended_is_posted_with_its_picture_and_link(isolated, monkeypatch):
    home = isolated / "fleet"
    home.mkdir()
    (home / "events.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(webui, "fleet", lambda: SimpleNamespace(home=home))
    posted = []
    monkeypatch.setattr(webui, "notify_post", lambda event, **media: posted.append((event["kind"], sorted(media))))
    ticked(send_pictures=True, link=True)
    webui.tailnet_url("https://pc.tail0.ts.net:7870")
    webui.fleet_notify()
    with open(home / "events.jsonl", "a", encoding="utf-8") as f:
        for seq, kind in ((1, "run_done"), (2, "run_lost")):
            f.write(json.dumps({"seq": seq, "kind": kind, "job": "j", "instance": 4, "run": "4-j"}) + "\n")
    webui.fleet_notify()
    assert posted == [("run_done", ["link", "picture"]), ("run_lost", [])]
    webui.tailnet_url("")  # the WebUI stopped serving: no link
    assert sorted(webui.fleet_media({"kind": "run_done", "source": "fleet", "run": "4-j"})) == ["picture"]


def test_run_media_is_empty_unless_ticked_and_never_raises(isolated, monkeypatch):
    ended = {"kind": "run_finished", "source": "local", "job": "j"}
    ticked()
    webui.tailnet_url("https://pc.tail0.ts.net:7870")
    assert webui.run_media(ended, isolated / "j", {}) == {}
    webui._notify_cache["data"] = None
    ticked(send_pictures=True, link=True)
    assert sorted(webui.run_media(ended, isolated / "j", {})) == ["link", "picture"]
    monkeypatch.setattr(webui, "notify_settings", lambda: 1 / 0)
    assert webui.run_media(ended, isolated / "j", {}) == {} and webui.fleet_media(ended) == {}


def test_a_run_with_no_picture_sends_the_text_and_reports_no_problem():
    """What the README says: Last problem is for a picture that was refused or not uploaded, not for none at all."""
    sent = []
    opener = lambda req, timeout=None: sent.append(req) or SimpleNamespace(status=200, close=lambda: None)
    n = N.Notifier(lambda: N.normalize({"channels": [{"id": "a", "url": "https://ntfy.sh/t", "send_pictures": True}]}),
                   opener=opener, threaded=False)
    n.post({"kind": "run_finished", "source": "local", "job": "j"}, picture=lambda: None)
    assert [r.get_method() for r in sent] == ["POST"] and n.last_errors() == {}
    readme = " ".join((REPO / "README.md").read_text(encoding="utf-8").split())
    assert "A run with no still picture gives the text alone. So does" in readme


def test_the_dialog_and_the_web_ui_both_say_where_a_picture_goes():
    page = (REPO / "web" / "src" / "SettingsPage.tsx").read_text(encoding="utf-8")
    for text in (webui.NOTIFY_PICTURES_HINT, webui.NOTIFY_LINK_HINT):
        assert text in page
