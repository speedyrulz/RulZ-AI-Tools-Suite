"""The Settings page's Notifications card (0.11): masking, validating and building the saved dict (pure functions),
the Save / Send a test handlers and the local-viewer rule, then the card in the running page. No network."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts" / "vast"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rulzmusic import notify  # noqa: E402
from rulzmusic.webui import settings_page as sp  # noqa: E402
from rulzmusic.webui import state  # noqa: E402

URL = "https://ntfy.example.org/very-secret-topic-1234"


def row(**kw):
    base = {"id": "c1", "kind": "ntfy", "url": URL, "saved_url": "", "enabled": True, "events": ["run_finished"]}
    return {**base, **kw}


class FakeNotifier:
    def __init__(self, result=(True, "")):
        self.result, self.sent = result, []

    def send_test(self, channel):
        self.sent.append(channel)
        return self.result


# ---------------------------------------------------------------- pure functions

def test_mask_shows_only_an_ellipsis_and_the_last_four_characters():
    assert sp.mask_url(URL) == chr(0x2026) + "1234"
    assert "secret" not in sp.mask_url(URL)
    assert sp.mask_url("") == "" and sp.mask_url(None) == ""
    assert sp.mask_url("http://a") == chr(0x2026)


def test_the_unchanged_mask_keeps_the_saved_url_and_anything_else_replaces_it():
    mask = sp.mask_url(URL)
    assert sp.resolve_url(mask, URL) == URL
    assert sp.resolve_url("  https://new.example/x  ", URL) == "https://new.example/x"
    assert sp.resolve_url("", URL) == ""  # emptied: cleared
    assert sp.resolve_url(mask, "") == mask  # nothing saved: the text is just text (and then refused)


def test_build_settings_makes_the_saved_dict():
    data, problems = sp.build_settings([row(events=["run_failed", "bogus", "watch"]),
                                        row(id="c2", kind="discord", url="https://d.example/w", enabled=False)])
    assert problems == []
    assert [c["id"] for c in data["channels"]] == ["c1", "c2"]
    assert data["channels"][0]["events"] == ["run_failed", "watch"]  # in the page's order, unknown dropped
    assert data["channels"][1]["enabled"] is False
    assert all(set(c) == {"id", "kind", "url", "enabled", "events"} for c in data["channels"])


def test_build_settings_keeps_a_saved_url_behind_its_mask():
    data, problems = sp.build_settings([row(url=sp.mask_url(URL), saved_url=URL)])
    assert problems == [] and data["channels"][0]["url"] == URL


@pytest.mark.parametrize("url", ["ftp://x.org/a", "ntfy.sh/topic", "file:///x", "javascript:1"])
def test_build_settings_refuses_a_url_that_is_not_http(url):
    data, problems = sp.build_settings([row(url=url)])
    assert data is None and len(problems) == 1
    assert "http://" in problems[0] and "Channel 1" in problems[0] and "ntfy" in problems[0]


def test_an_enabled_channel_needs_a_url_but_a_disabled_one_may_wait():
    data, problems = sp.build_settings([row(url="", enabled=True)])
    assert data is None and "enter its URL" in problems[0]
    data, problems = sp.build_settings([row(url="", enabled=False)])
    assert problems == [] and data["channels"][0]["url"] == ""


def test_an_unknown_kind_becomes_ntfy():
    data, _ = sp.build_settings([row(kind="carrier-pigeon")])
    assert data["channels"][0]["kind"] == "ntfy"


# ---------------------------------------------------------------- handlers

def test_save_writes_the_notify_file_only(tmp_path):
    path = tmp_path / sp.NOTIFY_FILE
    assert sp.save_notifications([row()], local=True, path=path) == (True, "Notification settings saved.")
    assert notify.load(path)["channels"][0]["url"] == URL
    assert sp.NOTIFY_FILE == ".webui_notify.json" and sorted(p.name for p in tmp_path.iterdir()) == [sp.NOTIFY_FILE]


def test_save_refuses_a_remote_viewer_and_writes_nothing(tmp_path):
    path = tmp_path / sp.NOTIFY_FILE
    assert sp.save_notifications([row()], local=False, path=path) == (False, sp.REMOTE_NOTE)
    assert not path.exists()


def test_save_says_why_it_cannot(tmp_path):
    ok, msg = sp.save_notifications([row(url="ftp://x")], local=True, path=tmp_path / "n.json")
    assert not ok and "http://" in msg and not (tmp_path / "n.json").exists()
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    ok, msg = sp.save_notifications([row()], local=True, path=blocker / "n.json")
    assert not ok and "Could not save" in msg and URL not in msg


def test_test_sends_the_form_values_even_when_the_channel_is_off(tmp_path):
    fake = FakeNotifier()
    ok, msg = sp.send_channel_test(row(enabled=False, url="https://t.example/x"), local=True, notifier=fake)
    assert ok and msg == "Test message sent."
    assert fake.sent[0]["url"] == "https://t.example/x"


def test_test_reports_a_failure_without_the_url():
    fake = FakeNotifier((False, "The service answered HTTP 404."))
    ok, msg = sp.send_channel_test(row(), local=True, notifier=fake)
    assert not ok and "404" in msg and URL not in msg


def test_test_refuses_a_remote_viewer_a_bad_url_and_an_empty_url():
    fake = FakeNotifier()
    assert sp.send_channel_test(row(), local=False, notifier=fake) == (False, sp.REMOTE_NOTE)
    assert sp.send_channel_test(row(url="ftp://x"), local=True, notifier=fake)[0] is False
    assert sp.send_channel_test(row(url=""), local=True, notifier=fake) == (False, "Enter the channel's URL first.")
    assert fake.sent == []


def test_without_a_page_there_is_no_local_viewer():
    assert sp.request_is_local() is False  # no request: never local


def test_a_proxied_or_remote_request_is_not_local(monkeypatch):
    class Req:
        def __init__(self, host, headers=()):
            self.client = type("C", (), {"host": host})()
            self.headers = {h: "x" for h in headers}

    from rulzmusic.webui import vastui
    assert vastui.is_local_viewer(Req("127.0.0.1")) is True
    assert vastui.is_local_viewer(Req("192.168.1.9")) is False
    assert vastui.is_local_viewer(Req("127.0.0.1", ["tailscale-user-login"])) is False


# ---------------------------------------------------------------- the card in the page

pytest.importorskip("nicegui")
pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds: float = 10.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


@pytest.fixture
def sim_env(tmp_path, monkeypatch):
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    yield state.reset()


@pytest.mark.anyio
async def test_the_card_lists_saved_channels_masked_and_saves_changes(sim_env, tmp_path):
    app_dir = tmp_path / "app"
    notify.save(app_dir / ".webui_notify.json", {"channels": [{**notify.new_channel(), "id": "keep1", "url": URL}]})
    async with simulate() as user:
        await user.open("/settings")
        await user.should_see("Notifications", retries=40)
        await user.should_see("anyone who knows it can read your messages", retries=40)
        await user.should_see("Send a test")
        await user.should_see("Remove")
        shown = [e.value for e in user.find(kind=ui.input, content="URL").elements]
        assert shown == [chr(0x2026) + "1234"]  # only the last four characters are on the page
        user.find(kind=ui.button, content="Add channel").click()
        user.find(kind=ui.button, content="Update channels").click()
        await user.should_see("enter its URL", retries=40)  # the new, empty, enabled channel stops the save
    saved = notify.load(app_dir / ".webui_notify.json")["channels"]
    assert [c["id"] for c in saved] == ["keep1"] and saved[0]["url"] == URL
    assert not (app_dir / ".webui_settings.json").exists() or "notify" not in json.loads(
        (app_dir / ".webui_settings.json").read_text(encoding="utf-8"))
