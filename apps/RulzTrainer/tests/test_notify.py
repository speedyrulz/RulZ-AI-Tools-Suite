"""Notifications: settings, message wording, request shapes (fake opener only: nothing goes to the network),
retries, filtering and the Fleet event reader (temp folders only)."""
import base64
import email
import email.policy
import json
import urllib.error
from email.header import decode_header, make_header

import pytest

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


def test_the_automatic_test_messages():
    assert {"test_finished", "test_failed"} <= set(N.LOCAL_KINDS) and {"test_finished", "test_failed"} <= set(N.DEFAULT_EVENTS)
    assert N.message({"kind": "test_finished", "job": "a", "message": "Winner: the best save."}) == \
        ("LoRA test finished", "Run a: Winner: the best save.")
    title, text = N.message({"kind": "test_failed", "job": "a", "message": r"no C:\me\out\x.safetensors"})
    assert title == "LoRA test failed" and "me" not in text.replace("message", "") and "x.safetensors" in text
    assert N.message({"kind": "run_finished", "job": "a", "step": 5, "not_tested": "a race is not tested"})[1] == \
        "Run a finished at step 5. Not tested: a race is not tested"


def test_an_alert_about_a_send_says_what_is_wrong():
    event = {"kind": "send_alert", "source": "fleet", "instance": "salad:rulz-trainer-1"}
    text = r"rulz-trainer-1 MAY STILL BE BILLING (C:\me\rentals.json). Stop it now."
    assert N.message({**event, "error": text}) == ("Send needs you", "rulz-trainer-1 MAY STILL BE BILLING (rentals.json). Stop it now.")
    assert N.message({**event, "instance": 7, "error": "Instance 7 still bills."})[1] == "Instance 7 still bills."
    assert "fleet_send_alert" in N.DEFAULT_EVENTS
    assert N.message({"kind": "run_done", "source": "fleet", "job": "a", "instance": "salad:rulz-trainer-1"})[1] == \
        "Run a on rulz-trainer-1 (SaladCloud) finished"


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
    assert n.wants("fleet_run_failed") and not n.wants("fleet_run_done")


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


# ---- pictures and the link

PIC = ("picture.jpg", b"\xff\xd8pixels\r\n\x00\xff\xd9", "image/jpeg")
LINK = "https://pc.tail0.ts.net:7870/app/runs/local%3Aabc/pictures"


def refused(code, headers=None):
    return urllib.error.HTTPError("u", code, "no", headers or {}, None)


def test_the_old_pictures_key_is_dropped_and_never_turns_sending_on():
    [ch] = N.normalize({"channels": [{"id": "a", "url": "https://ntfy.sh/t", "pictures": True}]})["channels"]
    assert "pictures" not in ch and ch["send_pictures"] is False and ch["link"] is False
    [ch] = N.normalize({"channels": [{"send_pictures": "true", "link": 1}]})["channels"]
    assert ch["send_pictures"] is False and ch["link"] is False  # only a real true
    [ch] = N.normalize({"channels": [{"send_pictures": True, "link": True}]})["channels"]
    assert ch["send_pictures"] is True and ch["link"] is True
    assert N.new_channel()["send_pictures"] is False and N.new_channel()["link"] is False


@pytest.mark.parametrize("kind, data, headers", [
    ("ntfy", b"Run caf\xc3\xa9 finished", {"Title": "Run finished", "Content-type": "text/plain; charset=utf-8"}),
    ("discord", b'{"content": "**Run finished**\\nRun caf\\u00e9 finished"}', {"Content-type": "application/json"}),
    ("webhook", b'{"title": "Run finished", "text": "Run caf\\u00e9 finished", "event": {"kind": "run_finished"}}',
     {"Content-type": "application/json"}),
])
def test_without_a_picture_and_a_link_the_request_is_the_words_alone(kind, data, headers):
    op = FakeOpener(200)
    N.send(chan(kind, send_pictures=True, link=True), "Run finished", "Run caf\u00e9 finished", opener=op,
           event={"kind": "run_finished"}, sleep=nosleep)
    [(req, timeout)] = op.calls
    assert (req.get_method(), req.data, dict(req.header_items()), timeout) == ("POST", data, headers, 10)


def decoded(value):
    return str(make_header(decode_header(value)))


def test_ntfy_sends_the_picture_as_the_body_with_the_words_in_headers():
    op = FakeOpener(200)
    assert N.send(chan(), "Run finished", "Run caf\u00e9 \u2713 finished", PIC, opener=op, sleep=nosleep,
                  link=LINK) == (True, "")
    [(req, timeout)] = op.calls
    assert (req.get_method(), req.data, timeout) == ("PUT", PIC[1], 30)
    headers = dict(req.header_items())
    assert headers == {"Filename": "picture.jpg", "Title": "Run finished", "Message": headers["Message"],
                       "Content-type": "image/jpeg", "Click": LINK}
    assert headers["Message"].isascii() and headers["Message"].startswith("=?UTF-8?B?")
    assert decoded(headers["Message"]) == "Run caf\u00e9 \u2713 finished"


def test_ntfy_link_without_a_picture_is_the_usual_post_with_a_click():
    op = FakeOpener(200)
    N.send(chan(), "Run finished", "Run a finished", opener=op, sleep=nosleep, link=LINK)
    [(req, _)] = op.calls
    assert req.get_method() == "POST" and req.data == b"Run a finished" and req.get_header("Click") == LINK


def test_discord_uploads_the_picture_as_multipart():
    op = FakeOpener(200)
    N.send(chan("discord", "https://discord.com/api/webhooks/1/tok"), "Run finished", "Run a finished", PIC,
           opener=op, sleep=nosleep, link=LINK)
    [(req, _)] = op.calls
    raw = b"Content-Type: " + req.get_header("Content-type").encode() + b"\r\n\r\n" + req.data
    parts = email.message_from_bytes(raw, policy=email.policy.HTTP).get_payload()
    assert [p.get_param("name", header="content-disposition") for p in parts] == ["payload_json", "files[0]"]
    body = json.loads(parts[0].get_payload(decode=True))
    assert body == {"content": f"**Run finished**\nRun a finished\n<{LINK}>",
                    "attachments": [{"id": 0, "filename": "picture.jpg"}]}
    assert parts[1].get_filename() == "picture.jpg" and parts[1].get_content_type() == "image/jpeg"
    assert PIC[1] in req.data  # byte for byte


def test_discord_keeps_the_whole_link_of_a_long_message():
    op = FakeOpener(200)
    N.send(chan("discord"), "T", "x" * 3000, opener=op, sleep=nosleep, link=LINK)
    content = json.loads(op.calls[0][0].data)["content"]
    assert len(content) == N.DISCORD_LIMIT and content.endswith(f"\n<{LINK}>")


def test_webhook_holds_the_picture_and_the_link_beside_the_event():
    op = FakeOpener(200)
    ev = {"kind": "run_finished", "job": "a"}
    N.send(chan("webhook"), "Run finished", "Run a finished", PIC, opener=op, event=ev, sleep=nosleep, link=LINK)
    body = json.loads(op.calls[0][0].data)
    assert body == {"title": "Run finished", "text": "Run a finished", "event": {"kind": "run_finished", "job": "a"},
                    "picture": {"filename": "picture.jpg", "mime": "image/jpeg",
                                "base64": base64.b64encode(PIC[1]).decode()}, "link": LINK}


@pytest.mark.parametrize("kind", ["ntfy", "discord", "webhook"])
def test_a_refused_picture_leaves_the_text(kind):
    op = FakeOpener(refused(413), 200)
    ok, note = N.send(chan(kind), "Run finished", "Run a finished", PIC, opener=op, sleep=nosleep)
    assert ok and note == "The message went without its picture. The service answered HTTP 413."
    assert len(op.calls) == 2
    plain = FakeOpener(200)
    N.send(chan(kind), "Run finished", "Run a finished", opener=plain, sleep=nosleep)
    assert op.calls[1][0].data == plain.calls[0][0].data


def test_a_picture_that_cannot_be_uploaded_leaves_the_text():
    slept = []
    op = FakeOpener(TimeoutError("slow"), TimeoutError("slow"), TimeoutError("slow"), 200)
    ok, note = N.send(chan(), "T", "x", PIC, opener=op, sleep=slept.append)
    assert ok and note.startswith("The message went without its picture. TimeoutError")
    assert [c[0].get_method() for c in op.calls] == ["PUT", "PUT", "PUT", "POST"]
    op = FakeOpener(500)
    ok, err = N.send(chan(), "T", "x", PIC, opener=op, sleep=nosleep)
    assert not ok and err == "The service answered HTTP 500." and len(op.calls) == 6


@pytest.mark.parametrize("asked, waited", [("2", 2.0), ("900", 30.0), ("Wed, 21 Oct 2026", 0.5), (None, 0.5)])
def test_retry_after_is_honoured_up_to_30_seconds(asked, waited):
    slept = []
    op = FakeOpener(refused(429, {"Retry-After": asked} if asked else {}), 200)
    assert N.send(chan(), "T", "x", PIC, opener=op, sleep=slept.append) == (True, "")
    assert slept == [waited] and [c[0].get_method() for c in op.calls] == ["PUT", "PUT"]  # asked again, picture and all


def test_the_picture_is_made_only_for_channels_that_send_it_and_once():
    made = []

    def picture():
        made.append(1)
        return PIC

    channels = [chan(id="off", send_pictures=False), chan(id="other", events=["queue_empty"], send_pictures=True),
                chan(id="disabled", send_pictures=True, enabled=False)]
    op = FakeOpener(200)
    n = N.Notifier(lambda: {"channels": channels}, opener=op, threaded=False, sleep=nosleep)
    ev = {"kind": "run_finished", "source": "local", "job": "a"}
    assert n.post(ev, picture=picture, link=LINK) == ["off"]
    assert made == [] and op.calls[0][0].get_method() == "POST" and op.calls[0][0].get_header("Click") is None
    channels[:] = [chan(id="a", send_pictures=True, link=True), chan(id="b", send_pictures=True), chan(id="c")]
    op.calls.clear()
    n.threaded = True
    n.post(ev, picture=picture, link=LINK)
    n.join()
    assert made == [1]
    seen = sorted((c[0].get_method(), c[0].get_header("Click") or "") for c in op.calls)
    assert seen == [("POST", ""), ("PUT", ""), ("PUT", LINK)]
    assert ev == {"kind": "run_finished", "source": "local", "job": "a"}  # the webhook's event stays as it was


def test_a_broken_picture_maker_sends_the_text_and_a_dropped_picture_is_reported():
    op = FakeOpener(200)
    n = N.Notifier(lambda: {"channels": [chan(send_pictures=True)]}, opener=op, threaded=False, sleep=nosleep)
    ev = {"kind": "run_finished", "job": "a"}
    n.post(ev, picture=lambda: 1 / 0)
    assert op.calls[0][0].get_method() == "POST" and n.last_errors() == {}
    n.opener = FakeOpener(refused(400), 200)
    n.post(ev, picture=lambda: PIC)
    assert "without its picture" in n.last_errors()["c1"]
    n.opener = FakeOpener(200)
    n.post(ev, picture=lambda: PIC)
    assert n.last_errors() == {}
