"""rulzmusic/notify.py: the settings file, the message texts, sending (fake opener, fake sleep: no network, no
waiting), the Notifier's routing and the Fleet event reader's cursor."""
from __future__ import annotations

import json
import logging
import sys
import urllib.error
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts" / "vast"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rulzmusic import notify  # noqa: E402

SECRET = "https://ntfy.example.org/very-secret-topic-1234"


class Resp:
    def __init__(self, status=200):
        self.status = status
        self.closed = False

    def close(self):
        self.closed = True


class Opener:
    """Answers from a list (an int is a status, an exception is raised); records every request."""

    def __init__(self, *answers):
        self.answers = list(answers) or [200]
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(a, BaseException):
            raise a
        return Resp(a)


def chan(kind="ntfy", url=SECRET, **kw):
    return {**notify.new_channel(kind), "url": url, **kw}


def no_sleep(_):
    no_sleep.calls += 1


no_sleep.calls = 0


# ---------------------------------------------------------------- settings

def test_a_missing_or_damaged_file_reads_as_no_channels(tmp_path):
    assert notify.load(tmp_path / "nope.json") == {"channels": []}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert notify.load(bad) == {"channels": []}
    bad.write_text("[1, 2]", encoding="utf-8")
    assert notify.load(bad) == {"channels": []}


def test_save_and_load_round_trip_and_drop_junk(tmp_path):
    path = tmp_path / "n.json"
    c = chan("discord", url="https://discord.com/api/webhooks/1/abc", events=["run_failed", "nonsense", "run_failed"])
    notify.save(path, {"channels": [c, "junk", {**c}]})  # a duplicate id and a non-dict are dropped
    got = notify.load(path)["channels"]
    assert len(got) == 1
    assert got[0]["events"] == ["run_failed"]
    assert set(got[0]) == {"id", "kind", "url", "enabled", "events"}  # text only: no pictures key
    assert not list(tmp_path.glob("*.tmp"))


def test_save_is_atomic_and_keeps_the_old_file_when_it_fails(tmp_path, monkeypatch):
    path = tmp_path / "n.json"
    notify.save(path, {"channels": [chan()]})
    before = path.read_text(encoding="utf-8")

    def boom(*a, **k):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(notify.os, "replace", boom)
        with pytest.raises(OSError):
            notify.save(path, {"channels": []})
    assert path.read_text(encoding="utf-8") == before
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("url", ["ftp://x.org/a", "file:///c:/x", "javascript:alert(1)", "ntfy.sh/topic", "//x.org/a"])
def test_save_refuses_a_url_that_is_not_http(tmp_path, url):
    with pytest.raises(ValueError, match="http://"):
        notify.save(tmp_path / "n.json", {"channels": [chan(url=url)]})
    assert not (tmp_path / "n.json").exists()


def test_save_allows_an_empty_url_and_http_and_https(tmp_path):
    notify.save(tmp_path / "n.json", {"channels": [chan(url=""), chan(url="http://192.168.1.5/t"), chan()]})
    assert len(notify.load(tmp_path / "n.json")["channels"]) == 3


def test_new_channel_defaults():
    c = notify.new_channel()
    assert c["kind"] == "ntfy" and c["enabled"] is True and c["url"] == ""
    assert c["events"] == notify.DEFAULT_EVENTS
    assert notify.new_channel("nope")["kind"] == "ntfy"
    assert notify.new_channel("webhook")["kind"] == "webhook"


def test_event_groups_cover_every_kind_once():
    flat = [k for kinds in notify.GROUPS.values() for k in kinds]
    assert sorted(flat) == sorted(notify.EVENT_LABELS)
    assert len(flat) == len(set(flat))
    assert list(notify.GROUPS) == ["This PC", "Fleet", "Spend"]
    assert "run_failed" in notify.GROUPS["This PC"]
    assert "queue_empty" not in notify.EVENT_LABELS
    assert set(notify.DEFAULT_EVENTS) == {"run_finished", "run_failed", "all_done", "after_queue", "run_done",
                                          "run_lost", "watch", "budget", "credit_low"}
    for k in ("run_stopped", "dispatch_failed", "instance_down", "send_alert"):
        assert k not in notify.DEFAULT_EVENTS


# ---------------------------------------------------------------- the words

def test_local_run_messages():
    ev = {"kind": "run_finished", "run": "song-lora", "folder": r"C:\Users\me\out\song-lora", "detail": "done"}
    title, text = notify.message(ev)
    assert title == "Run finished" and "song-lora" in text and "C:" not in text and "Users" not in text
    assert notify.message({**ev, "kind": "run_failed", "detail": "failed"})[0] == "Run failed"
    assert "was stopped" in notify.message({**ev, "kind": "run_stopped"})[1]
    assert "crashed" in notify.message({**ev, "kind": "run_failed", "detail": "crashed"})[1]


def test_a_race_is_one_message():
    ev = {"kind": "run_finished", "run": "race1", "folder": "x", "detail": "done",
          "runs": [{"run": "race1-a", "result": "done"}, {"run": "race1-b", "result": "failed"}]}
    title, text = notify.message(ev)
    assert title == "Race finished"
    assert "race1-a: done" in text and "race1-b: failed" in text


def test_fleet_run_messages():
    ev = {"kind": "run_done", "source": "fleet", "job": "j1", "instance": 7, "step": 1200}
    assert notify.message(ev) == ("Run finished", "Run j1 on instance 7 finished at step 1,200.")
    assert notify.message({**ev, "kind": "run_failed"})[0] == "Run failed"
    assert notify.message({**ev, "kind": "run_lost", "step": None})[1] == "Run j1 on instance 7 was lost."
    assert "could not be started" in notify.message({**ev, "kind": "dispatch_failed", "message": "no GPU"})[1]
    assert notify.message({"kind": "instance_down", "source": "fleet", "instance": 3})[1] == "Instance 3 is down."


@pytest.mark.parametrize("metric,words", [("drift", "style drift"), ("held_out", "held-out similarity"),
                                          ("wer_change", "lyric WER change"), ("pq", "audio quality (PQ)"),
                                          ("flagged", "memorization flags"), ("loss", "loss"),
                                          ("avg_loss", "average loss"), ("disk_free_gb", "free disk space")])
def test_watch_names_the_metric_in_words(metric, words):
    ev = {"kind": "watch", "source": "fleet", "watch": "w1", "metric": metric, "op": "above", "value": 0.35,
          "actual": 0.412, "instance": 4, "job": "song-lora", "step": 900, "note": None}
    title, text = notify.message(ev)
    assert title == "Watch went off"
    assert words in text and "went above 0.35" in text and "now 0.412" in text
    assert "song-lora" in text and "step 900" in text and "instance 4" in text


def test_a_machine_watch_has_no_run_and_below_is_worded():
    ev = {"kind": "watch", "source": "fleet", "metric": "disk_free_gb", "op": "below", "value": 20, "actual": 12.5,
          "instance": 2, "note": "clean up"}
    text = notify.message(ev)[1]
    assert "went below 20" in text and "now 12.5" in text and "on instance 2" in text and "run" not in text.lower()
    assert text.endswith("Note: clean up")


def test_all_done_and_after_queue_mention_rented_instances_only_when_there_are_some():
    assert "still rented" not in notify.message({"kind": "all_done", "rented": (0, 0.0)})[1]
    assert "still rented" not in notify.message({"kind": "all_done"})[1]
    text = notify.message({"kind": "all_done", "rented": (2, 0.756)})[1]
    assert "2 of this app's instances are still rented ($0.76/h)" in text
    assert "1 of this app's instances is still rented ($0.30/h)" in notify.message(
        {"kind": "all_done", "rented": [1, 0.3]})[1]
    title, text = notify.message({"kind": "after_queue", "action": "hibernate", "seconds": 60, "rented": [1, 0.5]})
    assert "hibernate in 60 seconds" in text and "cancel" in text and "still rented" in text
    assert "go to sleep" in notify.message({"kind": "after_queue", "action": "sleep", "seconds": 5})[1]
    assert "shut down" in notify.message({"kind": "after_queue", "action": "shutdown", "seconds": 5})[1]


def test_spend_messages_say_whole_account():
    assert "whole vast.ai account" in notify.message({"kind": "budget", "spent": 5, "limit": 4})[1]
    assert "whole vast.ai account" in notify.message({"kind": "credit_low", "hours_left": 2, "limit": 3})[1]


def test_an_odd_event_never_raises():
    for ev in ({}, {"kind": "watch", "source": "fleet"}, {"kind": "all_done", "rented": "x"},
               {"kind": "after_queue", "seconds": "?"}, {"kind": "run_failed", "runs": [None, 3]}):
        title, text = notify.message(ev)
        assert isinstance(title, str) and isinstance(text, str)


# ---------------------------------------------------------------- sending

def test_ntfy_posts_the_text_with_a_title():
    op = Opener(200)
    assert notify.send(chan(), "Run finished", "Run a finished.", opener=op, sleep=no_sleep) == (True, "")
    req = op.requests[0]
    assert req.full_url == SECRET and req.get_method() == "POST"
    assert req.data == b"Run a finished." and req.get_header("Title") == "Run finished"


def test_discord_and_webhook_bodies():
    op = Opener(204)
    notify.send(chan("discord", url="https://discord.com/api/webhooks/1/x"), "T", "body", opener=op)
    assert json.loads(op.requests[0].data) == {"content": "**T**\nbody"}
    op = Opener(200)
    ev = {"kind": "run_done", "run": "a", "folder": r"C:\private\a", "job": "a"}
    notify.send(chan("webhook", url="https://hooks.example.org/x"), "T", "body", opener=op, event=ev)
    body = json.loads(op.requests[0].data)
    assert body["title"] == "T" and body["text"] == "body" and body["event"]["job"] == "a"
    assert "folder" not in body["event"]  # no local path leaves this PC


def test_json_webhook_sends_only_plain_allowed_fields():
    ev = {"kind": "send_alert", "job": "a", "detail": r"failed in C:\Users\me\data", "error": r"C:\x",
          "nested": {"path": r"C:\y"}, "runs": [{"run": "r", "result": "done"}], "step": 300}
    body = json.loads(notify._request({"kind": "webhook", "url": "https://example.invalid/h"}, "T", "body",
                                      ev).data)
    assert body["event"] == {"kind": "send_alert", "job": "a", "step": 300}


def test_a_long_discord_message_is_cut():
    op = Opener(200)
    notify.send(chan("discord", url="https://d.example/x"), "T", "x" * 5000, opener=op)
    assert len(json.loads(op.requests[0].data)["content"]) <= notify.DISCORD_LIMIT


@pytest.mark.parametrize("url", ["ftp://x.org/a", "file:///etc/passwd", "ntfy.sh/topic", "javascript:1"])
def test_send_refuses_a_url_that_is_not_http_without_calling_the_opener(url):
    op = Opener(200)
    ok, err = notify.send(chan(url=url), "T", "x", opener=op)
    assert not ok and "http://" in err and not op.requests


def test_send_with_no_url():
    op = Opener(200)
    assert notify.send(chan(url=""), "T", "x", opener=op) == (False, "This channel has no URL.")
    assert not op.requests


def test_two_retries_on_a_network_error_then_success():
    no_sleep.calls = 0
    op = Opener(urllib.error.URLError("down"), OSError("reset"), 200)
    assert notify.send(chan(), "T", "x", opener=op, sleep=no_sleep) == (True, "")
    assert len(op.requests) == 3 and no_sleep.calls == 2


def test_gives_up_after_the_retries_and_the_error_has_no_url():
    no_sleep.calls = 0
    op = Opener(OSError(f"cannot reach {SECRET}"))
    ok, err = notify.send(chan(), "T", "x", opener=op, sleep=no_sleep)
    assert not ok and len(op.requests) == 3
    assert SECRET not in err and "very-secret-topic" not in err


def test_a_refusal_is_not_retried_but_a_server_error_is():
    op = Opener(404)
    assert notify.send(chan(), "T", "x", opener=op, sleep=no_sleep) == (False, "The service answered HTTP 404.")
    assert len(op.requests) == 1
    op = Opener(urllib.error.HTTPError(SECRET, 403, "no", {}, None))
    assert notify.send(chan(), "T", "x", opener=op, sleep=no_sleep)[1] == "The service answered HTTP 403."
    assert len(op.requests) == 1
    op = Opener(503, 503, 200)
    assert notify.send(chan(), "T", "x", opener=op, sleep=no_sleep)[0] is True
    assert len(op.requests) == 3


def test_send_never_raises_on_a_broken_channel():
    assert notify.send(None, "T", "x", opener=Opener(200))[0] is False  # type: ignore[arg-type]


# ---------------------------------------------------------------- the Notifier

def settings_file(tmp_path, *channels):
    path = tmp_path / "n.json"
    notify.save(path, {"channels": list(channels)})
    return path


def test_post_goes_only_to_enabled_channels_that_chose_the_kind(tmp_path):
    a = chan(url="https://a.example/1", events=["run_failed"])
    b = chan(url="https://b.example/2", events=["run_finished"])
    c = chan(url="https://c.example/3", events=["run_failed"], enabled=False)
    d = chan("discord", url="https://d.example/4", events=["run_failed", "run_done"])
    op = Opener(200)
    n = notify.Notifier(settings_file(tmp_path, a, b, c, d), opener=op, threaded=False, sleep=no_sleep)
    assert n.post({"kind": "run_failed", "run": "r"}) == [a["id"], d["id"]]
    assert sorted(r.full_url for r in op.requests) == ["https://a.example/1", "https://d.example/4"]
    assert n.post({"kind": "watch", "source": "fleet"}) == []  # nobody chose it
    assert n.post({"kind": "run_continued", "source": "fleet"}) == []  # not a kind at all


def test_fleet_and_local_run_failed_share_one_choice(tmp_path):
    a = chan(events=["run_failed"])
    op = Opener(200)
    n = notify.Notifier(settings_file(tmp_path, a), opener=op, threaded=False)
    n.post({"kind": "run_failed", "run": "r"})
    n.post({"kind": "run_failed", "source": "fleet", "job": "j", "instance": 1})
    assert len(op.requests) == 2


def test_post_reads_the_file_each_time(tmp_path):
    path = settings_file(tmp_path)
    op = Opener(200)
    n = notify.Notifier(path, opener=op, threaded=False)
    assert n.post({"kind": "run_finished", "run": "r"}) == []
    c = chan(events=["run_finished"])
    notify.save(path, {"channels": [c]})
    assert n.post({"kind": "run_finished", "run": "r"}) == [c["id"]]


def test_post_never_raises_and_a_failed_channel_logs_one_redacted_line(tmp_path, caplog):
    c = chan(events=["run_finished"])
    op = Opener(OSError(f"boom {SECRET}"))
    n = notify.Notifier(settings_file(tmp_path, c), opener=op, threaded=False, sleep=no_sleep)
    with caplog.at_level(logging.WARNING, logger="rulzmusic.notify"):
        assert n.post({"kind": "run_finished", "run": "r"}) == [c["id"]]
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1
    assert "very-secret-topic" not in lines[0] and SECRET not in lines[0]
    assert c["id"] in n.last_errors()
    # a broken settings source and a settings file that is not there are swallowed too
    assert notify.Notifier(lambda: 1 / 0, opener=op, threaded=False).post({"kind": "run_finished"}) == []
    assert notify.Notifier(tmp_path / "missing.json", opener=op, threaded=False).post({"kind": "x"}) == []


def test_threaded_post_delivers_after_join(tmp_path):
    c = chan(events=["all_done"])
    op = Opener(200)
    n = notify.Notifier(settings_file(tmp_path, c), opener=op, sleep=no_sleep)
    assert n.post({"kind": "all_done", "rented": (0, 0)}) == [c["id"]]
    n.join()
    assert len(op.requests) == 1


def test_send_test_works_for_a_disabled_channel_and_reports_failure():
    n = notify.Notifier(lambda: {"channels": []}, opener=Opener(200), threaded=False)
    assert n.send_test(chan(enabled=False)) == (True, "")
    assert n.opener.requests[0].data.decode().startswith("This is a test message")
    bad = notify.Notifier(lambda: {"channels": []}, opener=Opener(500), threaded=False, sleep=no_sleep)
    ok, err = bad.send_test(chan())
    assert not ok and "500" in err
    assert n.send_test(None)[0] is False  # type: ignore[arg-type]


# ---------------------------------------------------------------- the Fleet event reader

def write_events(home, seqs, kind="run_done"):
    home.mkdir(parents=True, exist_ok=True)
    with open(home / "events.jsonl", "a", encoding="utf-8") as f:
        for s in seqs:
            f.write(json.dumps({"seq": s, "kind": kind, "job": f"j{s}"}) + "\n")


def test_the_first_poll_skips_history_then_new_events_come_once(tmp_path):
    home = tmp_path / "fleet"
    write_events(home, [1, 2, 3])
    r = notify.FleetEventReader(home)
    assert r.poll() == []
    assert json.loads((home / "notify_cursor.json").read_text(encoding="utf-8")) == {"seq": 3}
    write_events(home, [4, 5])
    got = r.poll()
    assert [e["seq"] for e in got] == [4, 5] and all(e["source"] == "fleet" for e in got)
    assert r.poll() == []


def test_a_second_reader_shares_the_cursor(tmp_path):
    home = tmp_path / "fleet"
    write_events(home, [1])
    a, b = notify.FleetEventReader(home), notify.FleetEventReader(home)
    a.poll()
    write_events(home, [2])
    assert [e["seq"] for e in a.poll()] == [2]
    assert b.poll() == []  # a already moved the cursor


def test_a_restarted_events_file_does_not_replay_or_stall(tmp_path):
    home = tmp_path / "fleet"
    write_events(home, [1, 2, 3, 4, 5])
    r = notify.FleetEventReader(home)
    r.poll()
    (home / "events.jsonl").write_text("", encoding="utf-8")
    write_events(home, [1, 2])
    assert r.poll() == []  # cursor beyond the end: start over from the end
    write_events(home, [3])
    assert [e["seq"] for e in r.poll()] == [3]


def test_no_events_file_and_damaged_lines(tmp_path):
    home = tmp_path / "fleet"
    r = notify.FleetEventReader(home)
    assert r.poll() == []  # no file: cursor starts at 0
    write_events(home, [1])
    with open(home / "events.jsonl", "a", encoding="utf-8") as f:
        f.write("not json\n[1]\n" + json.dumps({"kind": "x"}) + "\n")
    write_events(home, [2])
    assert [e["seq"] for e in r.poll()] == [1, 2]


def test_the_default_fleet_home_is_the_music_state_home():
    import music_identity
    assert notify.FleetEventReader().home == music_identity.state_home() / "fleet"
