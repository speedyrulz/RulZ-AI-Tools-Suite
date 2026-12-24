"""alerts.py: only local HTTP servers and child processes of this Python; no outside service is contacted."""
from __future__ import annotations

import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from rulz_comfy_launcher import alerts as A
from rulz_comfy_launcher import winlaunch
from rulz_comfy_launcher.privatefile import is_user_only

ROOT = Path(A.__file__).resolve().parent.parent
SECRET = "s3cr3t-topic"
TOKEN = "tk_VerySecretToken123"


# ---------------------------------------------------------------- helpers
class Server:
    """A local HTTP server that records requests and answers what it was told to."""

    def __init__(self, *answers, tls=None):
        self.requests = []
        self.answers = list(answers) or [(200, {})]
        self.hang = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.requests.append((self.path, dict(self.headers), body))
                if outer.answers[0] == "drop":                 # took it, then the connection broke off
                    self.close_connection = True
                    return
                answer = outer.answers.pop(0) if len(outer.answers) > 1 else outer.answers[0]
                if answer == "hang":
                    outer.hang.wait(30)
                    return
                status, headers = answer
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_POST

            def do_CONNECT(self):                       # as a proxy: note the tunnel and refuse it
                outer.requests.append((self.path, dict(self.headers), b""))
                self.send_error(502)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.httpd.handle_error = lambda *args: None
        if tls:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(*tls)
            self.httpd.socket = context.wrap_socket(self.httpd.socket, server_side=True)
        self.base = f"{'https' if tls else 'http'}://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, args=(0.05,), daemon=True).start()

    def close(self):
        self.hang.set()
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def serve():
    made = []

    def make(*answers, **kwargs):
        made.append(Server(*answers, **kwargs))
        return made[-1]

    yield make
    for server in made:
        server.close()


@pytest.fixture
def make_alerts(tmp_path):
    made = []

    def make(*channels, **kwargs):
        kwargs.setdefault("retry_delays", (0.01, 0.01))
        kwargs.setdefault("timeout", 5)
        obj = A.Alerts(tmp_path / "config.alerts.json", **kwargs)
        if channels:
            obj.configure(channels)
        made.append(obj)
        return obj

    yield make
    for obj in made:
        obj.close(0.5)


def until(condition, seconds=15.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def ntfy(server, **kwargs):
    return A.Channel(A.NTFY, url=f"{server.base}/{SECRET}", **kwargs)


def run_test(obj, channel):
    result = []
    done = threading.Event()
    obj.test(channel, lambda ok, text: (result.append((ok, text)), done.set()))
    assert done.wait(20)
    return result[0]


def quoted(*args):
    return " ".join(f'"{a}"' for a in args)


def script_channel(tmp_path, code, *args):
    folder = tmp_path / "my scripts"          # a path with a space
    folder.mkdir(exist_ok=True)
    script = folder / f"s{len(list(folder.iterdir()))}.py"
    script.write_text(code, encoding="utf-8")
    return A.Channel(A.COMMAND, command=" ".join([quoted(sys.executable, script), *args]))


CRASH = A.Event(A.CRASHED, server="Flux", server_id="1", exit_code=3)


# ---------------------------------------------------------------- formats
def test_ntfy_format_with_token(serve, make_alerts):
    server = serve()
    obj = make_alerts(ntfy(server, token=TOKEN))
    assert obj.send(CRASH)
    until(lambda: server.requests)
    path, headers, body = server.requests[0]
    assert path == f"/{SECRET}" and body == b"Flux crashed (exit code 3)."
    assert headers["Title"] == "Server crashed" and headers["Authorization"] == f"Bearer {TOKEN}"
    assert headers["User-Agent"].startswith("RulZ-ComfyUI-Launcher/")


def test_discord_format_suppresses_mentions_and_markdown(serve, make_alerts):
    server = serve((204, {}))
    obj = make_alerts(A.Channel(A.DISCORD, url=f"{server.base}/api/webhooks/1/abc-DEF"))
    obj.send(A.Event(A.CRASHED, server="@everyone **x** [a](http://e) <@1>", exit_code=1))
    until(lambda: server.requests)
    body = json.loads(server.requests[0][2])
    assert body["allowed_mentions"] == {"parse": []}
    assert body["content"].startswith("**Server crashed**\n")
    assert "**x**" not in body["content"] and r"\*\*x\*\*" in body["content"]
    assert r"\[a\]\(http\://e\)" in body["content"] and r"\<@1\>" in body["content"]


def test_webhook_format_and_typed_data(serve, make_alerts):
    server = serve()
    obj = make_alerts(A.Channel(A.WEBHOOK, url=f"{server.base}/hook?key={SECRET}"))
    obj.send(A.Event(A.QUEUE_FINISHED, server="Flux", jobs=6, failed=1, seconds=7800))
    until(lambda: server.requests)
    assert json.loads(server.requests[0][2]) == {
        "title": "Queue finished", "text": "Flux: queue finished, 6 jobs, 1 failed, 2 h 10 min.",
        "event": {"kind": "queue_finished", "server": "Flux", "jobs": 6, "failed": 1, "seconds": 7800}}


def test_message_words():
    text = lambda **kw: A.build_message(A.Event(**kw)).text
    assert text(kind=A.GAVE_UP, server="A", tries=3) == "A was not restarted again after 3 tries."
    assert text(kind=A.GAVE_UP, server="A") == "A was not restarted."
    assert text(kind=A.CRASHED, server="A") == "A stopped unexpectedly."
    assert text(kind=A.NOT_RESPONDING, server="A").startswith("A is not answering.")
    assert text(kind=A.JOB_FAILED, server="A", error_type="torch.OutOfMemoryError", node_type="KSampler") == \
        "A job failed on A: torch.OutOfMemoryError in KSampler."
    assert text(kind=A.QUEUE_FINISHED, server="A", jobs=1, seconds=42) == "A: queue finished, 1 job, 42 s."


@pytest.mark.parametrize("bad", [
    r"C:\Users\me\models\x.safetensors", "/home/me/out.png", "https://example.com/x",
    "CUDA out of memory. Tried to allocate 2 GiB", "a cat\nsitting", "x" * 65])
def test_free_text_never_gets_into_a_message(bad):
    message = A.build_message(A.Event(A.JOB_FAILED, server="A", node_type=bad, error_type=bad))
    assert message.text == "A job failed on A."
    assert message.data["error_type"] == "" and message.data["node_type"] == ""


@pytest.mark.parametrize("name", ["a\r\nTitle: x", "a\x00b\x1b[31m", "‮evil‬", "x" * 5000, "", "  \t ",
                                  "Ünï 日本 🚀", "\ud800"])
def test_nasty_server_names(serve, make_alerts, name):
    server = serve()
    obj = make_alerts(ntfy(server))
    obj.send(A.Event(A.CRASHED, server=name, exit_code=1))
    until(lambda: server.requests)
    text = server.requests[0][2].decode("utf-8")
    assert len(text) < 100 and text.endswith(" crashed (exit code 1).")
    assert not any(c in text for c in "\r\n\x00\x1b‮")


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("url", [
    "https://ntfy.sh/topic", "https://ntfy.example.com/sub/my_topic-1", "http://localhost:8080/t",
    "http://127.0.0.1/t", "http://192.168.1.5/t", "http://10.0.0.2/t", "http://172.31.0.1/t", "http://[::1]:90/t",
    "http://[fd00::1]/t"])
def test_good_ntfy_addresses(url):
    assert A.validate(A.Channel(A.NTFY, url=f"  {url}  ")).url == url


@pytest.mark.parametrize("url", [
    "", "ntfy.sh/topic", "ftp://ntfy.sh/t", "http://ntfy.sh/t", "http://8.8.8.8/t", "http://172.32.0.1/t",
    "http://nas.local/t", "http://127.0.0.1.example.com/t", f"https://user:{SECRET}@ntfy.sh/t",
    "https://ntfy.sh", "https://ntfy.sh/", "https://ntfy.sh/bad.topic", "https://ntfy.sh/a b",
    f"https://ntfy.sh/{'x' * 65}", "https://ntfy.sh/t?auth=abc", "https://ntfy.sh/t#f", "https://host:99999/t",
    "https://[half/t", "http://127.0.0.1\\@evil.example/t", "https://ntfy.sh/t\r\nX: y"])
def test_bad_ntfy_addresses(url):
    with pytest.raises(A.AlertError) as caught:
        A.validate(A.Channel(A.NTFY, url=url))
    assert SECRET not in f"{caught.value} {caught.value!r}" and caught.value.__context__ is None


def test_other_validation():
    for bad in (A.Channel("sms"), A.Channel(A.DISCORD, url="https://discord.com/channels/1"),
                A.Channel(A.NTFY, url="https://ntfy.sh/t", token="a\r\nb"), A.Channel(A.COMMAND),
                A.Channel(A.COMMAND, command='"unclosed'), A.Channel(A.COMMAND, command="{server} x")):
        with pytest.raises(A.AlertError):
            A.validate(bad)
    A.validate(A.Channel(A.DISCORD, url="https://discord.com/api/webhooks/123/a-b_c"))
    A.validate(A.Channel(A.NTFY, enabled=False))


@pytest.mark.parametrize("program", ["x.bat", r"C:\a\x.CMD", "x.cmd.", "cmd", "cmd.exe", "powershell", "pwsh.exe",
                                     "bash", "sh", "wsl.exe"])
def test_no_placeholders_for_programs_that_read_arguments_as_code(program):
    with pytest.raises(A.AlertError):
        A.validate(A.Channel(A.COMMAND, command=f'"{program}" "say {{message}}"'))
    A.validate(A.Channel(A.COMMAND, command=f'"{program}" plain'))


def test_split_command():
    split = A.split_command
    assert split(r'"C:\Program Files\x\a.exe" -f C:\dir\ "two words" ""') == [
        r"C:\Program Files\x\a.exe", "-f", "C:\\dir\\", "two words", ""]
    assert split(r'a \"q\" "b \" c" d\\"e f"') == ["a", '"q"', 'b " c', "d\\e f"]
    assert split("a 'b c' & | > x") == ["a", "'b", "c'", "&", "|", ">", "x"]
    assert split("   ") == []


def test_values_for_cmd_lose_what_cmd_would_act_on():
    message = A.build_message(A.Event(A.CRASHED, server='a"&calc|x>y<z^%PATH%!v!(', exit_code=1))
    env = A._command_env(message, True)
    for key, value in env.items():
        if key.startswith("RULZ_ALERT_"):
            assert not set(value) & set('"&|<>^%!()'), key
    assert A._command_env(message, False)["RULZ_ALERT_SERVER"] == 'a"&calc|x>y<z^%PATH%!v!('
    assert "RULZ_ALERT_MESSAGE" in env["WSLENV"]


# ---------------------------------------------------------------- settings file
def test_off_by_default_and_saved_privately(tmp_path, serve, make_alerts):
    obj = make_alerts()
    assert obj.channels == () and not obj.wants(A.CRASHED) and not obj.send(CRASH) and obj.load_problem == ""
    assert not obj.path.exists()
    channel = A.Channel(A.NTFY, url="https://ntfy.sh/" + SECRET, token=TOKEN, events=frozenset({A.CRASHED}))
    obj.configure([channel])
    assert is_user_only(obj.path) and not list(tmp_path.glob("*.tmp"))
    again = make_alerts()
    assert again.channels == (channel,) and again.wants(A.CRASHED) and not again.wants(A.JOB_FAILED)
    again.configure([])
    assert not obj.path.exists()
    assert A.secrets_path(tmp_path / "other.json") == tmp_path / "other.alerts.json"


@pytest.mark.parametrize("content", [b"", b"{", b"\xff\xfe", b"[]", b'{"channels": 5}', b'{"channels": [1, {}]}',
                                     b'{"channels": [{"kind": "ntfy", "url": "http://example.com/t"}]}',
                                     b'{"channels": [{"kind": "ntfy", "url": 5}]}', b"[" * 100000])
def test_a_broken_file_means_off(tmp_path, make_alerts, content):
    (tmp_path / "config.alerts.json").write_bytes(content)
    obj = make_alerts()
    assert obj.channels == () and not obj.send(CRASH)


def test_file_that_cannot_be_made_private_is_not_used(tmp_path, make_alerts, monkeypatch):
    make_alerts(A.Channel(A.NTFY, url="https://ntfy.sh/t"))

    def refuse(path):
        raise OSError("no")

    monkeypatch.setattr(A, "restrict_to_user", refuse)
    obj = make_alerts()
    assert obj.channels == () and "private" in obj.load_problem


def test_a_failed_configure_changes_nothing(make_alerts, monkeypatch):
    good = A.Channel(A.NTFY, url="https://ntfy.sh/t")
    obj = make_alerts(good)
    before = obj.path.read_bytes()
    with pytest.raises(A.AlertError, match="^Channel 2: Use https"):
        obj.configure([good, A.Channel(A.WEBHOOK, url="http://example.com/" + SECRET)])
    with pytest.raises(A.AlertError):
        obj.configure([good] * (A.MAX_CHANNELS + 1))
    assert obj.channels == (good,) and obj.path.read_bytes() == before


def test_secrets_never_in_any_text(tmp_path, serve, make_alerts, caplog, capfd):
    server = serve((404, {}))
    problems = []
    channels = [ntfy(server, token=TOKEN),
                A.Channel(A.WEBHOOK, url=f"http://127.0.0.1:1/{SECRET}"),        # nothing listens there
                A.Channel(A.COMMAND, command=f"definitely-not-a-program-xyz --key {TOKEN}")]
    obj = make_alerts(*channels, on_problem=lambda sid, text: problems.append(text))
    obj.send(CRASH)
    until(lambda: len(problems) == 3)
    texts = problems + [repr(obj), repr(obj.channels), str(obj.channels), obj.load_problem]
    texts += [run_test(obj, c)[1] for c in channels]
    for bad in (A.Channel(A.NTFY, url=f"http://example.com/{SECRET}", token=TOKEN),
                A.Channel(A.COMMAND, command=f'"{TOKEN}')):
        try:
            obj.configure([bad])
        except A.AlertError as error:
            texts += [str(error), repr(error), "".join(traceback.format_exception(error))]
        texts.append(run_test(obj, bad)[1])
    out, err = capfd.readouterr()
    texts += [out, err, caplog.text, A.mask_url(channels[0].url)]
    for text in texts:
        assert SECRET not in text and TOKEN not in text, text
    assert "Phone alert (ntfy) was not sent: The address answered 404." in problems
    assert A.mask_url("https://ntfy.sh/abc") == "https://ntfy.sh/..."


# ---------------------------------------------------------------- retries, redirects, TLS
@pytest.mark.parametrize("status, tries", [(400, 1), (401, 1), (404, 1), (429, 3), (500, 1), (502, 1), (503, 3),
                                           (504, 1)])
def test_retries(serve, make_alerts, status, tries):
    server = serve((status, {}))
    problems = []
    obj = make_alerts(ntfy(server), on_problem=lambda sid, text: problems.append(text))
    obj.send(CRASH)
    until(lambda: problems)
    assert len(server.requests) == tries and str(status) in problems[0]


def test_429_then_ok_honours_retry_after(serve, make_alerts):
    server = serve((429, {"Retry-After": "1"}), (200, {}))
    problems = []
    obj = make_alerts(ntfy(server), on_problem=lambda sid, text: problems.append(text))
    start = time.monotonic()
    obj.send(CRASH)
    until(lambda: len(server.requests) == 2)
    assert time.monotonic() - start >= 0.9 and not problems


def test_a_long_retry_after_is_not_waited_for(serve, make_alerts):
    server = serve((429, {"Retry-After": "3600"}))
    problems = []
    obj = make_alerts(ntfy(server), on_problem=lambda sid, text: problems.append(text))
    obj.send(CRASH)
    until(lambda: problems)
    assert len(server.requests) == 1


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_redirects_are_not_followed(serve, make_alerts, status):
    elsewhere = serve()
    server = serve((status, {"Location": elsewhere.base + "/x"}))
    ok, reason = run_test(make_alerts(), ntfy(server, token=TOKEN))
    assert not ok and str(status) in reason and "redirects" in reason
    assert elsewhere.requests == []


def test_test_button_reasons(serve, make_alerts):
    obj = make_alerts()
    server = serve((404, {}), (200, {}))
    assert run_test(obj, ntfy(server, enabled=False)) == (False, "The address answered 404.")
    assert run_test(obj, ntfy(server)) == (True, "The test message was sent.")
    assert b"test message" in server.requests[-1][2] and obj.channels == () and not obj.path.exists()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    assert "refused" in run_test(obj, A.Channel(A.NTFY, url=f"http://127.0.0.1:{port}/t"))[1]
    slow = serve("hang")
    assert "in time" in run_test(make_alerts(timeout=0.3), ntfy(slow))[1]


@pytest.mark.skipif(not shutil.which("openssl"), reason="needs the openssl program")
def test_certificates_are_verified(tmp_path, serve, make_alerts):
    key, cert = tmp_path / "k.pem", tmp_path / "c.pem"
    made = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj",
                           "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key),
                           "-out", str(cert)], capture_output=True)
    if made.returncode:
        pytest.skip("this openssl cannot make the certificate")
    server = serve(tls=(cert, key))
    assert run_test(make_alerts(), ntfy(server)) == (False, "The server's certificate could not be verified.")
    assert server.requests == []


def test_proxy_only_for_public_https(serve, make_alerts, monkeypatch):
    proxy = serve()
    target = serve()
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, proxy.base)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    assert run_test(make_alerts(), ntfy(target))[0]
    assert proxy.requests == [] and len(target.requests) == 1
    public = A.Channel(A.NTFY, url=f"https://example.invalid/{SECRET}", token=TOKEN)
    assert not run_test(make_alerts(), public)[0]
    path, headers, _ = proxy.requests[0]                # only a tunnel: no topic and no token in the clear
    assert path == "example.invalid:443" and SECRET not in str(headers) and TOKEN not in str(headers)


# ---------------------------------------------------------------- limits and the queue
class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def test_not_responding_once_in_15_minutes_per_server(serve, make_alerts):
    server, clock = serve(), Clock()
    obj = make_alerts(ntfy(server), clock=clock)
    event = lambda sid: A.Event(A.NOT_RESPONDING, server=sid, server_id=sid)
    assert obj.send(event("a")) and not obj.send(event("a")) and obj.send(event("b"))
    clock.now += 15 * 60 - 1
    assert not obj.send(event("a"))
    clock.now += 1
    assert obj.send(event("a"))
    until(lambda: len(server.requests) == 3)
    assert b"1 more alert was held back" in server.requests[1][2]        # said once, by the next message
    assert b"1 more alert was held back" in server.requests[2][2]


def test_several_failed_jobs_in_one_message():
    text = lambda **kw: A.build_message(A.Event(A.JOB_FAILED, server="A", **kw)).text
    assert text(failed=3, error_type="RuntimeError", node_type="KSampler") == \
        "3 jobs failed on A. The last one: RuntimeError in KSampler."
    assert text(failed=2) == "2 jobs failed on A."
    assert text(failed=2, node_type="VAEDecode") == "2 jobs failed on A. The last one: an error in VAEDecode."
    assert text(failed=1, error_type="KeyError") == "A job failed on A: KeyError."


def test_a_failing_channel_is_reported_once_per_server_and_reason(serve, make_alerts):
    server, clock = serve((404, {})), Clock()
    problems = []
    obj = make_alerts(ntfy(server), clock=clock, on_problem=lambda sid, text: problems.append(sid))
    for sid in ("a", "a", "a", "b"):
        obj.send(A.Event(A.CRASHED, server=sid, server_id=sid, exit_code=1))
    until(lambda: len(server.requests) == 4 and len(problems) == 2)
    assert problems == ["a", "b"]
    clock.now += 600
    obj.send(A.Event(A.CRASHED, server="a", server_id="a", exit_code=1))
    until(lambda: len(problems) == 3)


def test_a_file_that_could_not_be_read_is_kept_aside_when_replaced(tmp_path, make_alerts):
    (tmp_path / "config.alerts.json").write_bytes(b"{ damaged")
    obj = make_alerts()
    assert obj.load_problem
    obj.configure([A.Channel(A.NTFY, url="https://ntfy.sh/t")])
    aside = list(tmp_path.glob("config.alerts.unreadable-*.json"))
    assert len(aside) == 1 and aside[0].read_bytes() == b"{ damaged" and is_user_only(aside[0])
    assert obj.load_problem == ""


def test_a_channel_that_cannot_be_read_is_said(tmp_path, make_alerts):
    (tmp_path / "config.alerts.json").write_text(json.dumps({"channels": [
        {"kind": "ntfy", "url": "https://ntfy.sh/t", "enabled": True}, {"kind": "sms"}]}), encoding="utf-8")
    obj = make_alerts()
    assert len(obj.channels) == 1 and obj.load_problem


def test_a_crash_loop_cannot_flood(serve, make_alerts):
    server, clock = serve(), Clock()
    obj = make_alerts(ntfy(server), clock=clock)
    assert sum(obj.send(CRASH) for _ in range(100)) == 10
    assert sum(obj.send(A.Event(A.GAVE_UP, server="Flux")) for _ in range(9)) == 3
    until(lambda: len(server.requests) == 13)
    assert b"90 more alerts were held back" in server.requests[10][2]
    clock.now += 600
    assert obj.send(CRASH)
    until(lambda: len(server.requests) == 14)
    assert b"6 more alerts were held back" in server.requests[-1][2]


def test_events_nobody_wants_use_no_limit(serve, make_alerts):
    server = serve()
    obj = make_alerts(ntfy(server, events=frozenset({A.GAVE_UP})))
    assert not any(obj.send(CRASH) for _ in range(30))
    assert obj.send(A.Event(A.GAVE_UP, server="x"))
    until(lambda: server.requests)
    assert b"held back" not in server.requests[0][2]


def test_send_never_blocks_and_the_queue_is_bounded(serve, make_alerts, monkeypatch):
    server = serve("hang")
    monkeypatch.setattr(A, "WINDOW_LIMIT", 1000)
    obj = make_alerts(ntfy(server))
    start = time.monotonic()
    results = [obj.send(CRASH) for _ in range(200)]
    assert time.monotonic() - start < 2
    lane, = obj._lanes.values()
    assert A.QUEUE_SIZE <= sum(results) <= A.QUEUE_SIZE + 1 and A.QUEUE_SIZE - 1 <= len(lane.queue) <= A.QUEUE_SIZE
    assert lane.dropped > 0                      # said with the next one that fits


def test_new_settings_drop_what_still_waits(serve, make_alerts):
    old, new = serve("hang"), serve()
    obj = make_alerts(ntfy(old), timeout=0.5, retry_delays=())
    obj.send(CRASH)
    obj.send(CRASH)
    until(lambda: old.requests)
    obj.configure([ntfy(new)])
    obj.send(CRASH)
    until(lambda: new.requests)
    assert len(old.requests) == 1 and len(new.requests) == 1


def test_close_with_a_hanging_server(serve, make_alerts):
    server = serve("hang")
    obj = make_alerts(ntfy(server), timeout=60)
    obj.send(CRASH)
    until(lambda: server.requests)
    start = time.monotonic()
    obj.close()
    assert 1.5 < time.monotonic() - start < 3.5
    assert not obj.send(CRASH)
    obj.close()


def test_close_lets_a_message_being_sent_finish(tmp_path, make_alerts):
    done = tmp_path / "done"
    obj = make_alerts(script_channel(
        tmp_path, f"import time, pathlib\npathlib.Path({str(tmp_path / 'began')!r}).touch()\ntime.sleep(0.5)\n"
                  f"pathlib.Path({str(done)!r}).touch()\n"))
    obj.send(CRASH)
    until((tmp_path / "began").exists)
    obj.close()
    assert done.exists()


# ---------------------------------------------------------------- your own command
def test_command_gets_variables_and_placeholders(tmp_path, make_alerts):
    out = tmp_path / "out.json"
    channel = script_channel(
        tmp_path, "import json, os, sys\n"
                  f"json.dump([sys.argv[1:], {{k: v for k, v in os.environ.items() if k.startswith('RULZ_ALERT_')}}],"
                  f" open({str(out) + '.tmp'!r}, 'w', encoding='utf-8'))\n"
                  f"os.replace({str(out) + '.tmp'!r}, {str(out)!r})\n",
        "{server}", '"text={message}"', "{event}", "{other}")
    name = 'x" & echo pwned; $(id) `id` {title} %PATH% é'
    obj = make_alerts(channel)
    obj.send(A.Event(A.CRASHED, server=name, exit_code=-1073741819))
    until(out.exists)
    args, env = json.loads(out.read_text(encoding="utf-8"))
    text = f"{name} crashed (exit code -1073741819)."
    assert args == [name, f"text={text}", "crashed", "{other}"]
    assert env["RULZ_ALERT_SERVER"] == name and env["RULZ_ALERT_MESSAGE"] == text
    assert env["RULZ_ALERT_EXIT_CODE"] == "-1073741819" and env["RULZ_ALERT_JOBS"] == ""


def test_command_results(tmp_path, make_alerts):
    obj = make_alerts()
    assert run_test(obj, script_channel(tmp_path, "print('x' * 1000000)\n"))[0]
    assert run_test(obj, script_channel(tmp_path, "raise SystemExit(7)\n")) == (
        False, "The command ended with exit code 7.")
    assert "not found" in run_test(obj, A.Channel(A.COMMAND, command="no-such-program-xyz"))[1]
    assert "not found" in run_test(obj, A.Channel(A.COMMAND, command=quoted(tmp_path / "no" / "a.exe")))[1]


def test_a_program_in_the_current_folder_is_not_picked_up(tmp_path, make_alerts, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(A.shutil, "which", lambda name: os.path.join(".", name))
    assert "not found" in run_test(make_alerts(), A.Channel(A.COMMAND, command="planted"))[1]


def beating(tmp_path):
    """A script that starts a child which keeps writing to a file; both then hang."""
    beat = tmp_path / "beat"
    child = tmp_path / "child.py"
    child.write_text("import time\nwhile True:\n"
                     f"    open({str(beat)!r}, 'a').write('.')\n    time.sleep(0.05)\n", encoding="utf-8")
    code = f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, {str(child)!r}])\ntime.sleep(120)\n"
    return script_channel(tmp_path, code), beat


def assert_stopped(beat):
    time.sleep(0.5)
    size = beat.stat().st_size
    time.sleep(0.5)
    assert beat.stat().st_size == size


def test_a_hanging_command_is_ended_with_its_children(tmp_path, make_alerts):
    channel, beat = beating(tmp_path)
    ok, reason = run_test(make_alerts(command_timeout=3), channel)
    assert not ok and "did not end within 3 seconds" in reason
    assert_stopped(beat)


def test_close_ends_a_running_command(tmp_path, make_alerts):
    channel, beat = beating(tmp_path)
    obj = make_alerts(channel)
    obj.send(CRASH)
    until(beat.exists)
    start = time.monotonic()
    obj.close()
    assert time.monotonic() - start < 3.5
    assert_stopped(beat)


def test_the_process_exits_with_a_hanging_server_and_command(tmp_path, serve):
    server = serve("hang")
    channel, beat = beating(tmp_path)
    program = (
        "import sys, time, pathlib\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from rulz_comfy_launcher import alerts as A\n"
        f"obj = A.Alerts(pathlib.Path({str(tmp_path / 'p.alerts.json')!r}), timeout=600, command_timeout=600)\n"
        f"obj.configure([A.Channel('command', command={channel.command!r})])\n"
        f"obj.test(A.Channel('ntfy', url={server.base + '/t'!r}), lambda ok, text: None)\n"
        "obj.send(A.Event('crashed', server='x'))\n"
        f"while not pathlib.Path({str(beat)!r}).exists(): time.sleep(0.01)\n"
        "print('closing', flush=True)\n"
        "obj.close()\n")
    process = subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "closing"
        start = time.monotonic()
        assert process.wait(20) == 0
        assert time.monotonic() - start < 6
    finally:
        process.kill()
        process.stdout.close()
    assert_stopped(beat)


@pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe")
def test_batch_file_gets_harmless_variables(tmp_path, make_alerts):
    out, planted = tmp_path / "out.txt", tmp_path / "planted"
    batch = tmp_path / "my alert.bat"
    batch.write_text(f'@echo %RULZ_ALERT_SERVER%> "{out}"\n', encoding="ascii")
    obj = make_alerts(A.Channel(A.COMMAND, command=quoted(batch)))
    assert obj.send(A.Event(A.CRASHED, server=f"a&echo x>{planted}", exit_code=1))
    until(out.exists)
    time.sleep(0.5)
    assert not planted.exists()


# ---------------------------------------------------------------- review fixes
def test_a_dead_channel_holds_no_other_up(serve, make_alerts):
    dead, live = serve("hang"), serve()
    obj = make_alerts(ntfy(dead), A.Channel(A.WEBHOOK, url=f"{live.base}/h"), timeout=30)
    start = time.monotonic()
    for number in range(3):
        obj.send(A.Event(A.CRASHED, server=f"s{number}", exit_code=1))
    until(lambda: len(live.requests) == 3, 5)
    assert [json.loads(r[2])["event"]["server"] for r in live.requests] == ["s0", "s1", "s2"]    # in order
    assert len(dead.requests) == 1
    start = time.monotonic()
    obj.close()
    assert time.monotonic() - start < 3.5


def test_exit_waits_once_for_all_channels_and_a_logoff_not_at_all(serve, make_alerts):
    servers = [serve("hang") for _ in range(4)]
    channels = [ntfy(s) for s in servers]
    for wait, most in ((A.CLOSE_WAIT, 3.5), (0, 0.5)):
        obj = make_alerts(*channels, timeout=30)
        obj.send(CRASH)
        until(lambda: all(s.requests for s in servers))
        for server in servers:
            server.requests.clear()
        start = time.monotonic()
        obj.close(wait)
        assert time.monotonic() - start < most


def test_a_channel_can_be_told_something_else_or_nothing(serve, make_alerts):
    first, second = serve(), serve()
    a, b = ntfy(first), ntfy(second)
    obj = make_alerts(a, b)
    assert obj.send(CRASH, lambda channel: A.Event(A.CRASHED, server="only a", exit_code=1) if channel == a else None)
    until(lambda: first.requests)
    assert first.requests[0][2].startswith(b"only a") and second.requests == []


@pytest.mark.parametrize("answer", ["late", "broken off"])
def test_no_second_delivery_when_the_first_may_have_arrived(serve, make_alerts, answer):
    server = serve("hang" if answer == "late" else "drop")
    problems = []
    obj = make_alerts(ntfy(server), timeout=0.3, on_problem=lambda sid, text: problems.append(text))
    obj.send(CRASH)
    until(lambda: problems)
    time.sleep(0.2)
    assert len(server.requests) == 1 and "may not have been sent" in problems[0]
    assert "may have arrived" in run_test(obj, ntfy(server))[1]


def test_a_connection_that_never_stood_is_tried_again(make_alerts, monkeypatch):
    tries = []
    real = A._post
    monkeypatch.setattr(A, "_post", lambda *args: tries.append(1) or real(*args))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    problems = []
    obj = make_alerts(A.Channel(A.NTFY, url=f"http://127.0.0.1:{port}/t"),
                      on_problem=lambda sid, text: problems.append(text))
    obj.send(CRASH)
    until(lambda: problems, 30)
    assert len(tries) == 3 and "was not sent" in problems[0]


def test_the_command_gets_no_frozen_or_qt_variables(tmp_path, make_alerts, monkeypatch):
    for name in ("QT_PLUGIN_PATH", "QML2_IMPORT_PATH", "_PYI_APPLICATION_HOME_DIR", "_MEIPASS2", "PYTHONHOME"):
        monkeypatch.setenv(name, "bundle")
    monkeypatch.setenv("MY_OWN", "kept")
    env = A._command_env(A.build_message(CRASH), False)
    assert not [k for k in env if k.upper().startswith(("QT_", "QML", "_PYI", "_MEIPASS", "PYTHONHOME"))]
    assert env["MY_OWN"] == "kept" and env["RULZ_ALERT_SERVER"] == "Flux"
    assert env.get("PYTHONUNBUFFERED") == os.environ.get("PYTHONUNBUFFERED")     # ComfyUI's additions are not here


def test_comfyuis_environment_is_as_before():
    base = {"Path": "C:\\b;C:\\x", "QT_X": "1", "PYTHONPATH": "p", "A": "1", "_MEIPASS2": "m"}
    env = winlaunch.child_environment(base, [["B", "2"]], bundle_dir="C:\\b")
    assert list(env.items()) == [("Path", "C:\\x"), ("A", "1"),
                                 ("PYTHONIOENCODING", "utf-8"), ("PYTHONUNBUFFERED", "1"), ("B", "2")]


def test_a_saved_ntfy_address_loses_its_last_slash(serve, make_alerts):
    server = serve()
    obj = make_alerts(A.Channel(A.NTFY, url=f"{server.base}/{SECRET}//"))
    assert obj.channels[0].url == f"{server.base}/{SECRET}"
    obj.send(CRASH)
    until(lambda: server.requests)
    assert server.requests[0][0] == f"/{SECRET}"
    other = A.validate(A.Channel(A.WEBHOOK, url="https://example.com/hook/"))
    assert other.url == "https://example.com/hook/"                  # only ntfy


def helper_command(tmp_path, seconds, wait_in_parent=0.0):
    """A command that starts a helper and ends without waiting for it."""
    done = tmp_path / "helper-done"
    helper = tmp_path / "helper.py"
    helper.write_text(f"import pathlib, time\ntime.sleep({seconds})\npathlib.Path({str(done)!r}).touch()\n",
                      encoding="utf-8")
    code = f"import subprocess, sys\nsubprocess.Popen([sys.executable, {str(helper)!r}])\n"
    return script_channel(tmp_path, code), done


def test_what_a_command_started_may_finish(tmp_path, make_alerts):
    channel, done = helper_command(tmp_path, 1.0)
    assert run_test(make_alerts(), channel) == (True, "The test message was sent.")
    assert done.exists()


def test_what_a_command_started_is_ended_after_the_limit(tmp_path, make_alerts):
    channel, done = helper_command(tmp_path, 8)
    ok, reason = run_test(make_alerts(command_timeout=2), channel)
    assert not ok and "still ran after 2 seconds" in reason and "may have arrived" in reason
    time.sleep(7)
    assert not done.exists()


@pytest.mark.parametrize("program, code, hinted", [
    ("powershell", 1, True), ("pwsh.exe", 1, True), ("powershell", 2, False), ("python", 1, False)])
def test_the_powershell_hint(make_alerts, monkeypatch, program, code, hinted):
    monkeypatch.setattr(A.Alerts, "_run",
                        lambda self, channel, message: A._Outcome(f"The command ended with exit code {code}."))
    reason = run_test(make_alerts(), A.Channel(A.COMMAND, command=f"{program} -File a.ps1"))[1]
    assert ("RemoteSigned" in reason) == hinted and "Bypass" not in reason


def test_the_help_names_a_policy_that_runs_a_script():
    from rulz_comfy_launcher.ui.alerts_ui import _HELP
    texts = [_HELP[A.COMMAND], (ROOT / "README.md").read_text(encoding="utf-8")]
    for text in texts:
        assert "powershell -NoProfile -ExecutionPolicy RemoteSigned -File" in text
        assert "powershell -File" not in text
