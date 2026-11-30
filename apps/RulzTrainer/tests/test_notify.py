"""Notifications: settings, message wording, request shapes (fake opener only: nothing goes to the network),
retries, filtering and the Fleet event reader (temp folders only)."""
import json
import urllib.error

from rulztrainer import comfycopy as CC
from rulztrainer import notify as N


class FakeResp:
    def __init__(self, status=200):
        self.status = status
        self.closed = False

    def close(self):
        self.closed = True


class FakeOpener:
    """Records each request; answers from a list (a number is a status, an exception is raised)."""

    def __init__(self, *answers):
        self.answers = list(answers) or [200]
        self.calls = []

    def __call__(self, req, timeout=None):
        self.calls.append((req, timeout))
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(a, BaseException):
            raise a
        return FakeResp(a)


def chan(kind="ntfy", url="https://ntfy.sh/secret-topic", **kw):
    return {"id": kw.pop("id", "c1"), "kind": kind, "url": url, "enabled": True, "events": list(N.DEFAULT_EVENTS),
            "pictures": False, **kw}


def nosleep(_s):
    pass


# ---- settings file shared with comfycopy

def test_notify_and_comfycopy_keep_each_others_keys(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    CC.save_settings(f, {"comfy_loras": "D:\\loras", "comfy_subfolders": False})
    N.save(f, {"channels": [chan()]})
    CC.save_settings(f, {"comfy_loras": "E:\\other", "comfy_subfolders": True})
    data = json.loads(f.read_text(encoding="utf-8"))
    assert data["comfy_loras"] == "E:\\other" and data["comfy_subfolders"] is True
    assert data["notify"]["channels"][0]["url"] == "https://ntfy.sh/secret-topic"
    N.save(f, {"channels": []})
    assert CC.load_settings(f)["comfy_loras"] == "E:\\other"
    assert not list(tmp_path.glob("*.tmp"))


def test_comfycopy_save_keeps_unknown_keys(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    f.write_text(json.dumps({"after_queue": {"action": "sleep"}, "x": 1}), encoding="utf-8")
    CC.save_settings(f, {"comfy_loras": "D:\\l"})
    data = json.loads(f.read_text(encoding="utf-8"))
    assert data["after_queue"] == {"action": "sleep"} and data["x"] == 1 and data["comfy_loras"] == "D:\\l"


def test_load_missing_or_broken_is_no_channels(tmp_path):
    assert N.load(tmp_path / "none.json")["channels"] == []
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    assert N.load(bad)["channels"] == []


def test_normalize_cleans_channels():
    out = N.normalize({"channels": [{"kind": "bogus", "url": " https://x.test/a ", "events": ["queue_empty", "zzz"]},
                                    "junk", {"id": "a", "kind": "discord"}, {"id": "a", "kind": "ntfy"}]})
    assert [c["kind"] for c in out["channels"]] == ["ntfy", "discord"]
    assert out["channels"][0]["url"] == "https://x.test/a" and out["channels"][0]["events"] == ["queue_empty"]
    assert out["channels"][1]["events"] == N.DEFAULT_EVENTS and out["channels"][1]["id"] == "a"


def test_default_events_and_labels():
    assert set(N.DEFAULT_EVENTS) <= set(N.EVENT_LABELS)
    assert "queue_empty" in N.DEFAULT_EVENTS and "fleet_watch" in N.DEFAULT_EVENTS
    assert all(N.EVENT_LABELS.values())


# ---- wording and secrets

def test_messages_are_plain():
    assert N.message({"kind": "run_finished", "job": "my_lora", "step": 2000}) == \
        ("Run finished", "Run my_lora finished at step 2,000")
    assert N.message({"kind": "run_lost", "source": "fleet", "job": "x", "instance": 123})[1] == \
        "Run x on instance 123 was lost"
    assert "queue is empty" in N.message({"kind": "queue_empty"})[1]
    assert N.message({"kind": "instance_down", "source": "fleet", "instance": 7})[1] == "Instance 7 is down"


def test_messages_hold_no_paths():
    ev = {"kind": "watch", "source": "fleet", "instance": 5,
          "message": r"loss high in C:\coding\RulZ\output\job1\train.log and /workspace/out/job1/x.log",
          "job": r"C:\jobs\my_run"}
    for e in (ev, {**ev, "kind": "dispatch_failed"}, {**ev, "kind": "send_alert"}):
        title, text = N.message(e)
        for bad in ("C:\\", "coding", "/workspace", "output"):
            assert bad not in title + text, (bad, text)
    assert "my_run" in N.message({**ev, "kind": "dispatch_failed"})[1]


def test_mask_never_shows_the_secret():
    assert N.mask("https://ntfy.sh/secret-topic") == "https://ntfy.sh/…"
    assert N.mask("https://discord.com/api/webhooks/1/abcDEF") == "https://discord.com/…"
    assert N.mask("https://ntfy.sh") == "https://ntfy.sh"
    assert N.mask("http://10.0.0.2:8080/t?auth=k") == "http://10.0.0.2:8080/…"
    assert N.mask("") == "" and N.mask("not a url") == "…"


# ---- request shapes

def test_ntfy_request():
    op = FakeOpener(200)
    assert N.send(chan(), "Run finished", "Run a finished at step 5", opener=op, sleep=nosleep) == (True, "")
    req, timeout = op.calls[0]
    assert req.get_method() == "POST" and req.full_url == "https://ntfy.sh/secret-topic"
    assert req.data == b"Run a finished at step 5"
    assert req.get_header("Title") == "Run finished" and timeout == 10


def test_ntfy_title_is_header_safe():
    op = FakeOpener(200)
    N.send(chan(), "Run \u00e9nd\u2713", "x", opener=op, sleep=nosleep)
    op.calls[0][0].get_header("Title").encode("ascii")


def test_discord_request():
    op = FakeOpener(204)
    ok, err = N.send(chan("discord", "https://discord.com/api/webhooks/1/tok"), "Run failed", "Run b failed",
                     opener=op, sleep=nosleep)
    assert ok and err == ""
    req = op.calls[0][0]
    assert req.get_method() == "POST" and req.get_header("Content-type") == "application/json"
    assert json.loads(req.data) == {"content": "**Run failed**\nRun b failed"}


def test_webhook_request():
    op = FakeOpener(200)
    ev = {"kind": "run_failed", "job": "b", "step": 3}
    N.send(chan("webhook", "https://hooks.test/x"), "Run failed", "Run b failed at step 3", opener=op, event=ev,
           sleep=nosleep)
    body = json.loads(op.calls[0][0].data)
    assert body == {"title": "Run failed", "text": "Run b failed at step 3", "event": ev}


def test_bad_url_never_opens():
    op = FakeOpener(200)
    assert N.send(chan(url=""), "t", "x", opener=op)[0] is False
    ok, err = N.send(chan(url="file:///etc/passwd"), "t", "x", opener=op)
    assert not ok and "http" in err and not op.calls


# ---- retries, never raising

def test_retries_twice_then_gives_up_without_the_url():
    url = "https://ntfy.sh/secret-topic"
    op = FakeOpener(urllib.error.URLError(f"cannot reach {url}"))
    sleeps = []
    ok, err = N.send(chan(url=url), "t", "x", opener=op, sleep=sleeps.append)
    assert not ok and len(op.calls) == 3 and len(sleeps) == 2
    assert "secret-topic" not in err


def test_retry_then_success():
    op = FakeOpener(OSError("boom"), 200)
    assert N.send(chan(), "t", "x", opener=op, sleep=nosleep) == (True, "")
    assert len(op.calls) == 2


def test_client_error_is_not_retried_and_server_error_is():
    op = FakeOpener(404)
    ok, err = N.send(chan(), "t", "x", opener=op, sleep=nosleep)
    assert not ok and "404" in err and len(op.calls) == 1
    op = FakeOpener(503)
    ok, err = N.send(chan(), "t", "x", opener=op, sleep=nosleep)
    assert not ok and "503" in err and len(op.calls) == 3


def test_http_error_exception_and_odd_exceptions_never_raise():
    err = urllib.error.HTTPError("https://ntfy.sh/secret-topic", 401, "no", {}, None)
    ok, text = N.send(chan(), "t", "x", opener=FakeOpener(err), sleep=nosleep)
    assert not ok and "401" in text and "secret-topic" not in text
    ok, text = N.send(chan(), "t", "x", opener=FakeOpener(ValueError("x")), sleep=nosleep)
    assert not ok and text


# ---- the Notifier

def settings_of(*channels):
    return lambda: N.normalize({"channels": list(channels)})


def test_notifier_filters_per_channel():
    op = FakeOpener(200)
    a = chan(id="a", events=["run_finished"])
    b = chan(id="b", url="https://ntfy.sh/other", events=["run_failed", "fleet_run_failed"])
    off = chan(id="off", url="https://ntfy.sh/off", enabled=False)
    n = N.Notifier(settings_of(a, b, off), opener=op, threaded=False, sleep=nosleep)
    assert n.post({"kind": "run_finished", "source": "local", "job": "j"}) == ["a"]
    assert n.post({"kind": "run_failed", "source": "local", "job": "j"}) == ["b"]
    assert n.post({"kind": "run_failed", "source": "fleet", "job": "j", "instance": 1}) == ["b"]
    assert n.post({"kind": "run_done", "source": "fleet", "job": "j"}) == []  # nobody asked for it
    assert n.post({"kind": "run_stopped", "source": "local"}) == []
    assert len(op.calls) == 3
    assert n.wants("run_finished") and not n.wants("run_stopped")
    assert n.wants_fleet()


def test_notifier_wants_fleet_only_for_fleet_keys():
    n = N.Notifier(settings_of(chan(events=["run_finished", "queue_empty"])), opener=FakeOpener(), threaded=False)
    assert not n.wants_fleet()


def test_notifier_keeps_last_error_and_clears_it():
    op = FakeOpener(500, 500, 500, 200)
    n = N.Notifier(settings_of(chan(id="a")), opener=op, threaded=False, sleep=nosleep)
    n.post({"kind": "run_finished", "job": "j"})
    assert "500" in n.last_errors()["a"] and "secret-topic" not in n.last_errors()["a"]
    n.post({"kind": "run_finished", "job": "j"})
    assert n.last_errors() == {}


def test_notifier_threaded_sends_and_never_raises():
    op = FakeOpener(200)
    n = N.Notifier(settings_of(chan()), opener=op, sleep=nosleep)
    assert n.post({"kind": "queue_empty"}) == ["c1"]
    n.join()
    assert len(op.calls) == 1

    def boom():
        raise RuntimeError("settings broke")

    assert N.Notifier(boom, opener=op).post({"kind": "queue_empty"}) == []


def test_send_test_works_for_a_disabled_channel():
    op = FakeOpener(200)
    n = N.Notifier(settings_of(), opener=op, threaded=False, sleep=nosleep)
    assert n.send_test(chan(enabled=False)) == (True, "")
    assert b"test message" in op.calls[0][0].data


# ---- Fleet event reader

def add_events(home, *kinds, start=1):
    home.mkdir(parents=True, exist_ok=True)
    with open(home / "events.jsonl", "a", encoding="utf-8") as f:
        for i, kind in enumerate(kinds):
            f.write(json.dumps({"seq": start + i, "time": 1.0, "kind": kind, "instance": 9}) + "\n")


def test_reader_first_poll_sends_nothing_and_sets_the_cursor(tmp_path):
    home = tmp_path / "fleet"
    add_events(home, "run_started", "run_done")
    r = N.FleetEventReader(home)
    assert r.poll() == []
    assert json.loads((home / "notify_cursor.json").read_text(encoding="utf-8")) == {"seq": 2}
    add_events(home, "run_failed", start=3)
    got = r.poll()
    assert [e["seq"] for e in got] == [3] and got[0]["source"] == "fleet" and got[0]["kind"] == "run_failed"
    assert r.poll() == []


def test_reader_first_poll_without_any_events_file(tmp_path):
    home = tmp_path / "fleet"
    home.mkdir()
    r = N.FleetEventReader(home)
    assert r.poll() == []
    add_events(home, "run_done")
    assert [e["kind"] for e in r.poll()] == ["run_done"]


def test_two_readers_never_repeat_an_event(tmp_path):
    home = tmp_path / "fleet"
    add_events(home, "run_started")
    a, b = N.FleetEventReader(home), N.FleetEventReader(home)
    a.poll()
    add_events(home, "run_done", "watch", start=2)
    first = a.poll()
    second = b.poll()
    assert [e["seq"] for e in first] == [2, 3] and second == []
    add_events(home, "run_lost", start=4)
    assert [e["seq"] for e in b.poll()] == [4] and a.poll() == []


def test_reader_skips_bad_lines_and_restarts_after_a_reset(tmp_path):
    home = tmp_path / "fleet"
    add_events(home, "a", "b", "c")
    r = N.FleetEventReader(home)
    r.poll()
    (home / "events.jsonl").write_text("not json\n" + json.dumps({"seq": 1, "kind": "x"}) + "\n", encoding="utf-8")
    assert r.poll() == []  # the cursor was past the end: set back, nothing replayed
    add_events(home, "y", start=2)
    assert [e["kind"] for e in r.poll()] == ["y"]


# ---- how a watched run's end is worded

def test_run_end_event_classification():
    ev = N.run_end_event("j", {"done": True, "step": 2000, "total": 2000})
    assert ev["kind"] == "run_finished" and ev["step"] == 2000 and ev["job"] == "j" and ev["source"] == "local"
    assert N.run_end_event("j", {"done": True, "step": 500, "total": 2000})["kind"] == "run_stopped"
    assert N.run_end_event("j", {"done": True, "error": "boom", "step": 5, "total": 9})["kind"] == "run_failed"
    assert N.run_end_event("j", {"done": False, "step": 5, "total": 9})["kind"] == "run_failed"
    assert N.run_end_event("j", {"done": False, "step": 5, "total": 9}, killed=True)["kind"] == "run_stopped"
    assert N.run_end_event("j", None)["kind"] == "run_failed"
    assert N.run_end_event("j", {"error": "x", "done": True, "step": "bad"})["step"] == 0


def test_queue_empty_message_carries_the_countdown():
    text = N.message({"kind": "queue_empty", "countdown": "The PC will shut down in 60 s"})[1]
    assert "The PC will shut down in 60 s" in text
