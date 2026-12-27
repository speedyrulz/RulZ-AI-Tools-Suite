"""rulz_tray.py's pure parts (argument parsing, log rotation, log tail, status parsing, names): no display, no Windows,
no pystray needed."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rulz_tray  # noqa: E402


def test_parse_args_splits_at_double_dash():
    a = rulz_tray.parse_args(["--name", "RulZ AI Trainer", "--icon", "assets\\icon.ico", "--port", "7870", "--log",
                              "logs\\webui.log", "--start-timeout", "30", "--", "venv\\Scripts\\python.exe", "webui.py",
                              "--port", "7870", "--open"])
    assert (a.name, a.icon, a.port, a.log, a.start_timeout) == ("RulZ AI Trainer", "assets\\icon.ico", 7870,
                                                                "logs\\webui.log", 30.0)
    # everything after the first "--" belongs to the server, even its own "--port"
    assert a.command == ["venv\\Scripts\\python.exe", "webui.py", "--port", "7870", "--open"]


def test_parse_args_defaults_and_errors():
    a = rulz_tray.parse_args(["--name", "X", "--port", "1", "--log", "l", "--", "prog"])
    assert a.start_timeout == 120.0 and a.icon == "" and a.command == ["prog"]
    with pytest.raises(SystemExit):
        rulz_tray.parse_args(["--name", "X", "--port", "1", "--log", "l", "prog"])  # no "--"
    with pytest.raises(SystemExit):
        rulz_tray.parse_args(["--name", "X", "--port", "1", "--log", "l", "--"])  # nothing to run
    with pytest.raises(SystemExit):
        rulz_tray.parse_args(["--port", "1", "--log", "l", "--", "prog"])  # no name


def test_rotate_log_replaces_old_dot_one(tmp_path):
    log = tmp_path / "webui.log"
    assert rulz_tray.rotate_log(log) is False  # none yet
    log.write_bytes(b"x" * 10)
    assert rulz_tray.rotate_log(log, limit=100) is False and log.exists()
    log.write_bytes(b"new" * 100)
    (tmp_path / "webui.log.1").write_text("old")
    assert rulz_tray.rotate_log(log, limit=100) is True
    assert not log.exists() and (tmp_path / "webui.log.1").read_bytes() == b"new" * 100


def test_tail_lines(tmp_path):
    p = tmp_path / "l.log"
    assert rulz_tray.tail_lines(p) == ""
    p.write_text("\n".join(f"line {i}" for i in range(40)) + "\n\n", encoding="utf-8")
    t = rulz_tray.tail_lines(p, 15).splitlines()
    assert len(t) == 15 and t[-1] == "line 39" and t[0] == "line 25"
    p.write_bytes(b"ok\n\xff\xfe broken\n")  # not UTF-8: replaced, not raised
    assert "broken" in rulz_tray.tail_lines(p)


@pytest.mark.parametrize("text,expected", [
    ('{"busy": true, "what": "A training run", "urls": ["https://pc.ts.net:7870"]}',
     {"busy": True, "what": "A training run", "urls": ["https://pc.ts.net:7870"]}),
    ('{"busy": false, "what": "", "urls": []}', {"busy": False, "what": "", "urls": []}),
    ('{"busy": "yes"}', {"busy": False, "what": "", "urls": []}),  # only a real true counts
    ('{"busy": true}', {"busy": True, "what": "", "urls": []}),
    ('{"busy": true, "urls": ["javascript:alert(1)", 5, "http://a"]}', {"busy": True, "what": "", "urls": ["http://a"]}),
    ('[1, 2]', {"busy": False, "what": "", "urls": []}),
    ("not json", {"busy": False, "what": "", "urls": []}),
    (None, {"busy": False, "what": "", "urls": []}),
])
def test_parse_status(text, expected):
    assert rulz_tray.parse_status(text) == expected


def test_names_and_texts():
    assert rulz_tray.mutex_name("RulZ AI Trainer", 7870) == "Local\\RulZTray-RulZ_AI_Trainer-7870"
    assert rulz_tray.quit_event_name("RulZ AI Trainer", 7870) == "Local\\RulZTrayQuitAsk-RulZ_AI_Trainer-7870"
    # the same sanitising as the mutex: runs of other characters become one "_", "_", "." and "-" stay
    assert rulz_tray.quit_event_name("A  b/c_d.e-f", 1) == "Local\\RulZTrayQuitAsk-A_b_c_d.e-f-1"
    assert rulz_tray.mutex_name("A  b/c_d.e-f", 1) == "Local\\RulZTray-A_b_c_d.e-f-1"
    assert "couldn't tell whether App is running a job" in rulz_tray.unknown_question("App")
    assert rulz_tray.tooltip("App", 1, False) == "App: starting…"
    assert rulz_tray.tooltip("App", 1, True) == "App: http://127.0.0.1:1"
    assert len(rulz_tray.tooltip("A" * 300, 1, True)) == 127
    assert rulz_tray.quit_question("App", "A training run") == "A training run is still running. Quit App and stop it?"


class _Handler(BaseHTTPRequestHandler):
    body = b"{}"
    code = 200

    def do_GET(self):
        self.send_response(self.code)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *a):
        pass


def _serve(code, body):
    handler = type("H", (_Handler,), {"code": code, "body": body})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_fetch_status_and_http_answers():
    srv = _serve(200, json.dumps({"busy": True, "what": "A LoRA test", "urls": []}).encode())
    try:
        port = srv.server_address[1]
        assert rulz_tray.fetch_status(port) == {"busy": True, "what": "A LoRA test", "urls": []}
        assert rulz_tray.http_answers(rulz_tray.local_url(port, rulz_tray.STATUS_PATH))
    finally:
        srv.shutdown()
        srv.server_close()
    srv = _serve(404, b"nope")  # an app without the endpoint: answers, and is "not busy"
    try:
        port = srv.server_address[1]
        assert rulz_tray.fetch_status(port)["busy"] is False
        assert rulz_tray.http_answers(rulz_tray.local_url(port, rulz_tray.STATUS_PATH))
    finally:
        srv.shutdown()
        srv.server_close()
    # nothing listens any more: not an answer, and not busy
    assert rulz_tray.http_answers(rulz_tray.local_url(port), timeout=0.5) is False
    assert rulz_tray.fetch_status(port, timeout=0.5)["busy"] is False


@pytest.mark.parametrize("code,text,expected", [
    (200, '{"busy": false, "what": "", "urls": []}', {"state": "idle", "what": ""}),
    (200, '{"busy": false}', {"state": "idle", "what": ""}),
    (200, '{"busy": true, "what": " A training run "}', {"state": "busy", "what": "A training run"}),
    (200, '{"busy": true}', {"state": "busy", "what": ""}),
    # anything else is unknown, never idle: Quit asks then
    (200, '{"busy": "no"}', {"state": "unknown", "what": ""}),
    (200, '{"busy": 0}', {"state": "unknown", "what": ""}),
    (200, '{"busy": null}', {"state": "unknown", "what": ""}),
    (200, '{"what": "x"}', {"state": "unknown", "what": ""}),
    (200, '[false]', {"state": "unknown", "what": ""}),
    (200, 'not json', {"state": "unknown", "what": ""}),
    (200, None, {"state": "unknown", "what": ""}),
    (404, '{"busy": false}', {"state": "unknown", "what": ""}),
    (500, '{"busy": false}', {"state": "unknown", "what": ""}),
    (None, None, {"state": "unknown", "what": ""}),
])
def test_busy_state(code, text, expected):
    assert rulz_tray.busy_state(code, text) == expected


def test_check_busy_over_http():
    for code, body, state in ((200, b'{"busy": false}', "idle"), (200, b'{"busy": true, "what": "A run"}', "busy"),
                              (404, b'{"busy": false}', "unknown"), (200, b"<html></html>", "unknown"),
                              (302, b"", "unknown")):
        srv = _serve(code, body)
        try:
            assert rulz_tray.check_busy(srv.server_address[1])["state"] == state, (code, body)
        finally:
            srv.shutdown()
            srv.server_close()
    port = srv.server_address[1]
    assert rulz_tray.check_busy(port, timeout=0.5) == {"state": "unknown", "what": ""}  # nothing listens


def _quit_with_status(tmp_path, monkeypatch, state, answer):
    """quit(ask=True) against a status `state`, the Yes/No box answering `answer`: (boxes, taskkill calls)."""
    proc = _FakeProc()
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    calls = _fake_run(monkeypatch, proc, returncode=0, ends=True)
    tray.icon = type("I", (), {"stop": lambda self: None})()
    monkeypatch.setattr(rulz_tray, "check_busy", lambda port: {"state": state, "what": "A run" if state == "busy" else ""})
    monkeypatch.setattr(rulz_tray, "message_box", lambda text, title, flags: boxes.append((text, flags)) or answer)
    tray.quit(ask=True)
    return boxes, calls


def test_quit_asks_unless_the_app_says_idle(tmp_path, monkeypatch):
    boxes, calls = _quit_with_status(tmp_path / "a", monkeypatch, "idle", 0)
    assert boxes == [] and len(calls) == 1  # idle: no question, stopped
    boxes, calls = _quit_with_status(tmp_path / "b", monkeypatch, "busy", 0)
    assert len(boxes) == 1 and "A run is still running" in boxes[0][0] and calls == []  # No: nothing stopped
    boxes, calls = _quit_with_status(tmp_path / "c", monkeypatch, "unknown", 0)
    assert len(boxes) == 1 and "couldn't tell" in boxes[0][0] and boxes[0][1] & rulz_tray.MB_YESNO and calls == []
    boxes, calls = _quit_with_status(tmp_path / "d", monkeypatch, "unknown", rulz_tray.IDYES)
    assert len(boxes) == 1 and len(calls) == 1  # Yes: stopped


# ------------------------------------------------------------------ stopping the server, Quit against the monitor


class _FakeProc:
    pid = 4242

    def __init__(self, code=None, ends_on_kill=True, ends_on_taskkill=False):
        self.code = code
        self.ends_on_kill = ends_on_kill
        self.ends_on_taskkill = ends_on_taskkill
        self.killed = 0

    def poll(self):
        return self.code

    def kill(self):
        self.killed += 1
        if self.ends_on_kill:
            self.code = 1

    def wait(self, timeout=None):
        if self.code is None:
            raise rulz_tray.subprocess.TimeoutExpired("server", timeout)
        return self.code


def _tray(tmp_path, proc, monkeypatch):
    a = rulz_tray.parse_args(["--name", "App", "--port", "1", "--log", str(tmp_path / "app.log"), "--", "prog"])
    tray = rulz_tray.Tray(a)
    tray.proc = proc
    boxes = []
    monkeypatch.setattr(rulz_tray, "message_box", lambda text, title, flags: boxes.append((text, flags)) or 0)
    return tray, boxes


def _fake_run(monkeypatch, proc, returncode=None, raises=None, ends=False):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        if raises is not None:
            raise raises
        if ends:
            proc.code = 1
        return rulz_tray.subprocess.CompletedProcess(cmd, returncode)

    monkeypatch.setattr(rulz_tray.subprocess, "run", run)
    return calls


def test_stop_server_taskkill_ok(tmp_path, monkeypatch):
    proc = _FakeProc()
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    calls = _fake_run(monkeypatch, proc, returncode=0, ends=True)
    assert tray.stop_server() is True
    assert calls == [["taskkill", "/PID", "4242", "/T", "/F"]] and proc.killed == 0 and boxes == []


def test_stop_server_failed_taskkill_falls_back_to_kill(tmp_path, monkeypatch):
    proc = _FakeProc(ends_on_kill=True)
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    _fake_run(monkeypatch, proc, returncode=1)  # taskkill ran but failed: no exception
    assert tray.stop_server() is True
    assert proc.killed == 1 and boxes == []
    assert "taskkill exited with code 1" in (tmp_path / "app.log").read_text(encoding="utf-8")


def test_stop_server_taskkill_raising_falls_back_to_kill(tmp_path, monkeypatch):
    proc = _FakeProc()
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    _fake_run(monkeypatch, proc, raises=FileNotFoundError("taskkill"))
    assert tray.stop_server() is True and proc.killed == 1 and boxes == []


def test_stop_server_code_128_means_already_gone(tmp_path, monkeypatch):
    proc = _FakeProc()
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    _fake_run(monkeypatch, proc, returncode=128, ends=True)  # no such process: not an error
    assert tray.stop_server() is True and proc.killed == 0 and boxes == []
    log = tmp_path / "app.log"
    assert not log.exists() or "taskkill exited" not in log.read_text(encoding="utf-8")


def test_stop_server_still_alive_shows_an_error_with_the_pid(tmp_path, monkeypatch):
    proc = _FakeProc(ends_on_kill=False)
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    _fake_run(monkeypatch, proc, returncode=5)
    assert tray.stop_server() is False
    assert proc.killed == 1 and tray.stop_failed
    assert len(boxes) == 1 and "4242" in boxes[0][0] and "may still be running" in boxes[0][0]
    assert boxes[0][1] == rulz_tray.MB_ICONERROR


def test_quit_does_not_remove_the_icon_silently_when_the_server_survives(tmp_path, monkeypatch):
    proc = _FakeProc(ends_on_kill=False)
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    _fake_run(monkeypatch, proc, returncode=5)
    stopped = []
    tray.icon = type("I", (), {"stop": lambda self: stopped.append(1)})()
    restarts = []
    monkeypatch.setattr(tray, "restart_monitor", lambda: restarts.append(1))
    tray.quit(ask=False)
    assert len(boxes) == 1 and "4242" in boxes[0][0]
    assert stopped == []  # the server may still run: the icon stays
    assert not tray.quitting.is_set() and restarts == [1] and not tray.stop_failed
    tray.quit(ask=False)  # Quit can be tried again
    assert len(boxes) == 2 and stopped == []
    _fake_run(monkeypatch, proc, returncode=0, ends=True)
    tray.quit(ask=False)  # and works once the server goes
    assert stopped == [1] and tray.quitting.is_set()


def test_server_ending_later_after_a_failed_quit_is_not_an_error(tmp_path, monkeypatch):
    proc = _FakeProc(ends_on_kill=False)
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    _fake_run(monkeypatch, proc, returncode=5)
    stopped = []
    tray.icon = type("I", (), {"stop": lambda self: stopped.append(1)})()
    monkeypatch.setattr(tray, "restart_monitor", lambda: None)
    tray.quit(ask=False)
    assert stopped == [] and len(boxes) == 1
    proc.code = 1  # the taskkill that had not worked in time takes effect later
    tray.monitor()  # the restarted monitor sees it
    assert len(boxes) == 1 and stopped == [1]  # no "stopped with an error" box; the icon goes


def test_restart_monitor_starts_a_new_monitor(tmp_path, monkeypatch):
    proc = _FakeProc()
    tray, _ = _tray(tmp_path, proc, monkeypatch)
    ran = threading.Event()
    monkeypatch.setattr(tray, "monitor", ran.set)
    tray.restart_monitor()
    assert ran.wait(2)


# ------------------------------------------------------------------ main(): is the port ours?


def _main_env(monkeypatch, tmp_path, port):
    monkeypatch.delenv("RULZ_BACKGROUND", raising=False)  # a coding agent's shell sets it: these tests are about the normal start
    monkeypatch.setattr(rulz_tray, "take_mutex", lambda name: (object(), False))
    monkeypatch.setattr(rulz_tray, "create_quit_event", lambda name: 1)  # no real named event in tests
    opened, boxes, ran = [], [], []
    monkeypatch.setattr(rulz_tray.webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setattr(rulz_tray, "message_box", lambda text, title, flags: boxes.append(text) or 0)
    monkeypatch.setattr(rulz_tray.Tray, "run", lambda self: ran.append(1) or 0)
    monkeypatch.chdir(tmp_path)
    argv = ["--name", "App", "--port", str(port), "--log", str(tmp_path / "app.log"), "--", "prog"]
    return argv, opened, boxes, ran


def test_main_opens_the_browser_when_our_app_answers(tmp_path, monkeypatch):
    srv = _serve(200, json.dumps({"busy": False, "what": "", "urls": []}).encode())
    try:
        argv, opened, boxes, ran = _main_env(monkeypatch, tmp_path, srv.server_address[1])
        assert rulz_tray.main(argv) == 0
        assert opened == [rulz_tray.local_url(srv.server_address[1])] and boxes == [] and ran == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_main_opens_no_browser_in_background_mode(tmp_path, monkeypatch):
    srv = _serve(200, json.dumps({"busy": False, "what": "", "urls": []}).encode())
    try:
        argv, opened, boxes, ran = _main_env(monkeypatch, tmp_path, srv.server_address[1])
        monkeypatch.setenv("RULZ_BACKGROUND", "1")
        assert rulz_tray.main(argv) == 0
        assert opened == [] and boxes == [] and ran == []
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("code,body", [(404, b"nope"), (200, b"<html>hi</html>"), (200, b"[1]")])
def test_main_refuses_a_port_held_by_another_program(tmp_path, monkeypatch, code, body):
    srv = _serve(code, body)
    try:
        port = srv.server_address[1]
        argv, opened, boxes, ran = _main_env(monkeypatch, tmp_path, port)
        assert rulz_tray.main(argv) == 1
        assert ran == [] and opened == []
        assert boxes == [f"App can't start: port {port} is already in use by another program. Close it, or start App "
                         f"on another port."]
    finally:
        srv.shutdown()
        srv.server_close()


def test_main_starts_normally_on_a_free_port(tmp_path, monkeypatch):
    srv = _serve(200, b"{}")
    port = srv.server_address[1]
    srv.shutdown()
    srv.server_close()  # now nothing listens
    argv, opened, boxes, ran = _main_env(monkeypatch, tmp_path, port)
    # Windows needs 2 seconds to say that nobody listens, so a free port is not asked over HTTP: the start waited 3.
    asked = []
    monkeypatch.setattr(rulz_tray, "_open_local", lambda url, timeout: asked.append(url) or 1 / 0)
    assert rulz_tray.main(argv) == 0
    assert ran == [1] and opened == [] and boxes == [] and asked == []


def test_is_our_app():
    srv = _serve(200, b'{"busy": false}')
    try:
        assert rulz_tray.is_our_app(srv.server_address[1]) is True
    finally:
        srv.shutdown()
        srv.server_close()
    for code, body in ((404, b"{}"), (200, b"nope"), (200, b"[]")):
        srv = _serve(code, body)
        try:
            assert rulz_tray.is_our_app(srv.server_address[1]) is False
        finally:
            srv.shutdown()
            srv.server_close()


def test_quit_box_open_while_the_server_ends_keeps_the_monitors_error_box(tmp_path, monkeypatch):
    proc = _FakeProc()
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    calls = _fake_run(monkeypatch, proc, returncode=0, ends=True)
    stopped = []
    tray.icon = type("I", (), {"stop": lambda self: stopped.append(1)})()
    monkeypatch.setattr(rulz_tray, "check_busy", lambda port: {"state": "busy", "what": "A run"})
    monitor_done = []

    def box(text, title, flags):
        boxes.append((text, flags))
        if flags & rulz_tray.MB_YESNO:  # the Quit question is up: the server dies and the monitor reacts meanwhile
            proc.code = 3
            th = threading.Thread(target=lambda: (tray.monitor(), monitor_done.append(1)), daemon=True)
            th.start()
            th.join(5)  # the monitor must not wait for the lock this thread holds
            assert monitor_done, "the monitor was blocked by the open Quit box (deadlock)"
            return rulz_tray.IDYES
        return 0

    monkeypatch.setattr(rulz_tray, "message_box", box)
    tray.quit(ask=True)
    errors = [b for b in boxes if not b[1] & rulz_tray.MB_YESNO]
    assert len(errors) == 1 and "stopped with an error" in errors[0][0]
    assert calls == [] and proc.killed == 0  # Quit did not stop anything: the server was gone
    assert stopped == [1]  # the monitor stopped the icon after its own box, once
    assert tray.quitting.is_set()


def test_monitor_ending_first_makes_quit_a_no_op(tmp_path, monkeypatch):
    proc = _FakeProc(code=0)
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    calls = _fake_run(monkeypatch, proc, returncode=0)
    tray.monitor()
    assert tray.quitting.is_set()
    tray.quit(ask=False)
    assert calls == [] and boxes == []


# ------------------------------------------------------------------ graceful Quit: POST /_rulz/quit first


def test_parse_args_quit_timeout():
    a = rulz_tray.parse_args(["--name", "X", "--port", "1", "--log", "l", "--", "prog"])
    assert a.quit_timeout == 10.0
    a = rulz_tray.parse_args(["--name", "X", "--port", "1", "--log", "l", "--quit-timeout", "30", "--", "prog"])
    assert a.quit_timeout == 30.0


def test_descendants_lists_the_tree_parents_first():
    parents = {10: 1, 11: 10, 12: 10, 13: 11, 20: 1, 21: 20, 14: 14}
    assert rulz_tray.descendants(10, parents) == [11, 12, 13]
    assert rulz_tray.descendants(20, parents) == [21]
    assert rulz_tray.descendants(99, parents) == []
    assert rulz_tray.descendants(10, {11: 10, 10: 11}) == [11]  # a loop (reused pids) ends


class _QuitHandler(BaseHTTPRequestHandler):
    code = 202
    seen: list = []

    def do_POST(self):
        self.seen.append((self.path, self.headers.get(rulz_tray.TOKEN_HEADER)))
        self.send_response(self.code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *a):
        pass


def test_request_quit_sends_the_token_and_reads_the_answer():
    for code, expected in ((202, True), (200, True), (403, False), (404, False), (405, False)):
        seen = []
        handler = type("H", (_QuitHandler,), {"code": code, "seen": seen})
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            assert rulz_tray.request_quit(srv.server_address[1], "tok") is expected
            assert seen == [(rulz_tray.QUIT_PATH, "tok")]
            assert rulz_tray.request_quit(srv.server_address[1], "") is False and len(seen) == 1  # no token: no ask
        finally:
            srv.shutdown()
            srv.server_close()
    assert rulz_tray.request_quit(srv.server_address[1], "tok", timeout=0.5) is False  # nothing listens


def test_request_quit_does_not_follow_a_redirect():
    seen = []

    class H(_QuitHandler):
        def do_POST(self):
            seen.append((self.path, self.headers.get(rulz_tray.TOKEN_HEADER)))
            if self.path == rulz_tray.QUIT_PATH:
                self.send_response(307)
                self.send_header("Location", "/elsewhere")
            else:
                self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert rulz_tray.request_quit(srv.server_address[1], "tok") is False
        assert seen == [(rulz_tray.QUIT_PATH, "tok")]  # the token went nowhere else
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_failed_quit_puts_the_tooltip_back(tmp_path, monkeypatch):
    proc = _FakeProc(ends_on_kill=False)
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    tray.token, tray.ready = "tok", True
    tips = []
    tray.icon = type("I", (), {"stop": lambda self: None})()
    monkeypatch.setattr(tray, "set_tip", lambda ready, note="": tips.append((ready, note)))
    monkeypatch.setattr(tray, "restart_monitor", lambda: None)
    _graceful(monkeypatch)  # accepted, but the server never ends
    _fake_run(monkeypatch, proc, returncode=5)
    tray.quit(ask=False)
    assert tips == [(False, "stopping\u2026"), (True, "")]


def _graceful(monkeypatch, accepted=True):
    """A fake ProcessTree and request_quit. `ended` lists each end() (with the tree's pid), `closed` each close()."""
    asked, ended, closed = [], [], []

    class Tree:
        def __init__(self, root):
            self.root = root

        def end(self):
            ended.append(self.root)
            return 1

        def close(self):
            closed.append(self.root)

    monkeypatch.setattr(rulz_tray, "ProcessTree", Tree)
    monkeypatch.setattr(rulz_tray, "request_quit", lambda port, token: asked.append(token) or accepted)
    return asked, ended, closed


class _EndsOnWait(_FakeProc):
    def wait(self, timeout=None):  # the app quit when asked: its server ends within the wait
        self.code = 0
        return 0


def test_stop_server_quits_gracefully_and_ends_what_the_server_left(tmp_path, monkeypatch):
    proc = _EndsOnWait()
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    tray.token = "tok"
    asked, ended, closed = _graceful(monkeypatch)
    calls = _fake_run(monkeypatch, proc, returncode=0)
    assert tray.stop_server() is True
    assert asked == ["tok"] and calls == [] and proc.killed == 0 and boxes == []  # no taskkill, no kill
    assert ended == [4242] and closed == [4242]
    assert "ended after the quit request" in (tmp_path / "app.log").read_text(encoding="utf-8")


def test_stop_server_refused_quit_falls_back_to_taskkill_and_still_ends_leftovers(tmp_path, monkeypatch):
    proc = _FakeProc()
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    tray.token = "tok"
    asked, ended, closed = _graceful(monkeypatch, accepted=False)  # an app without the route, or a 403
    calls = _fake_run(monkeypatch, proc, returncode=0, ends=True)
    assert tray.stop_server() is True
    assert asked == ["tok"] and calls == [["taskkill", "/PID", "4242", "/T", "/F"]] and boxes == []
    # the handles were kept through taskkill: what the server left (had it ended just before) is ended, then closed
    assert ended == [4242] and closed == [4242]


def test_stop_server_slow_quit_falls_back_to_taskkill(tmp_path, monkeypatch):
    proc = _FakeProc()  # wait() times out: the server still runs after --quit-timeout
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    tray.token = "tok"
    asked, ended, closed = _graceful(monkeypatch)
    calls = _fake_run(monkeypatch, proc, returncode=0, ends=True)
    assert tray.stop_server() is True
    assert calls == [["taskkill", "/PID", "4242", "/T", "/F"]] and ended == [4242] and closed == [4242]
    assert "after the quit request: ending it" in (tmp_path / "app.log").read_text(encoding="utf-8")


def test_stop_server_that_cannot_stop_the_server_ends_nothing_else(tmp_path, monkeypatch):
    proc = _FakeProc(ends_on_kill=False)
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    tray.token = "tok"
    asked, ended, closed = _graceful(monkeypatch, accepted=False)
    _fake_run(monkeypatch, proc, returncode=5)
    assert tray.stop_server() is False and len(boxes) == 1
    assert ended == [] and closed == [4242]  # the server still runs: its processes are its own


def test_stop_server_without_a_token_or_with_quit_timeout_0_goes_straight_to_taskkill(tmp_path, monkeypatch):
    for token, timeout in (("", "10"), ("tok", "0")):
        proc = _FakeProc()
        a = rulz_tray.parse_args(["--name", "App", "--port", "1", "--log", str(tmp_path / "app.log"),
                                  "--quit-timeout", timeout, "--", "prog"])
        tray = rulz_tray.Tray(a)
        tray.proc, tray.token = proc, token
        asked, ended, closed = _graceful(monkeypatch)
        calls = _fake_run(monkeypatch, proc, returncode=0, ends=True)
        assert tray.stop_server() is True
        assert asked == [] and ended == [] and closed == [] and calls == [["taskkill", "/PID", "4242", "/T", "/F"]]


def test_start_server_hands_the_token_to_the_server(tmp_path, monkeypatch):
    seen = {}

    class P:
        pid = 1

        def __init__(self, cmd, **kw):
            seen.update(kw["env"])

    monkeypatch.setattr(rulz_tray.subprocess, "Popen", P)
    tray, _ = _tray(tmp_path, None, monkeypatch)
    tray.start_server()
    tray.logf.close()
    assert len(tray.token) >= 32 and seen[rulz_tray.TOKEN_ENV] == tray.token


# ------------------------------------------------------------------ a real stand-in server (Windows: the tray's home)

STANDIN = r'''
import os, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port, mode, pidfile = int(sys.argv[1]), sys.argv[2], sys.argv[3]
# a child that outlives this server's clean exit, as a training run outlives the WebUI
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                         creationflags=0x8)  # DETACHED_PROCESS: not ended with the hidden console
with open(pidfile, "w") as f:
    f.write(str(child.pid))


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"busy": false, "what": "", "urls": []}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        ok = (mode.startswith("graceful") and self.path == "/_rulz/quit"
              and self.headers.get("X-RulZ-Tray-Token") == os.environ.get("RULZ_TRAY_TOKEN"))
        self.send_response(202 if ok else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()
        if ok:
            if mode == "graceful-late":  # a process started during the shutdown, after the tray looked
                late = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                         creationflags=0x8)  # DETACHED_PROCESS: not ended with the hidden console
                with open(pidfile + ".late", "w") as f:
                    f.write(str(late.pid))
            threading.Thread(target=srv.shutdown).start()

    def log_message(self, *a):
        pass


srv = ThreadingHTTPServer(("127.0.0.1", port), H)
print("stand-in listening", flush=True)
srv.serve_forever()
print("stand-in: graceful exit", flush=True)
sys.exit(0)
'''


def _alive(pid: int) -> bool:
    import ctypes

    k = ctypes.WinDLL("kernel32")
    k.OpenProcess.restype = ctypes.c_void_p
    h = k.OpenProcess(rulz_tray.SYNCHRONIZE, False, pid)
    if not h:
        return False
    try:
        return k.WaitForSingleObject(ctypes.c_void_p(h), 0) == rulz_tray.WAIT_TIMEOUT
    finally:
        k.CloseHandle(ctypes.c_void_p(h))


def _standin_tray(tmp_path, monkeypatch, mode, starter=()):
    import socket
    import time

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    script = tmp_path / "standin.py"
    script.write_text(STANDIN, encoding="utf-8")
    pidfile = tmp_path / "child.pid"
    a = rulz_tray.parse_args(["--name", "Stand-in", "--port", str(port), "--log", str(tmp_path / "app.log"), "--",
                              sys.executable, *starter, str(script), str(port), mode, str(pidfile)])
    tray = rulz_tray.Tray(a)
    monkeypatch.setattr(rulz_tray, "message_box", lambda *a: 0)
    tray.start_server()
    deadline = time.time() + 20
    while not (pidfile.exists() and pidfile.read_text().strip()
               and rulz_tray.http_answers(rulz_tray.local_url(port, rulz_tray.STATUS_PATH), 0.5)):
        assert time.time() < deadline, "the stand-in did not start"
        time.sleep(0.1)
    return tray, int(pidfile.read_text())


@pytest.mark.skipif(sys.platform != "win32", reason="the tray runs on Windows")
def test_standin_quits_gracefully_without_a_kill(tmp_path, monkeypatch):
    tray, child = _standin_tray(tmp_path, monkeypatch, "graceful")
    try:
        assert _alive(child)
        kills = []
        real_run = rulz_tray.subprocess.run
        monkeypatch.setattr(rulz_tray.subprocess, "run", lambda cmd, **kw: kills.append(cmd) or real_run(cmd, **kw))
        assert tray.stop_server() is True
        assert kills == []  # no taskkill
        assert tray.proc.returncode == 0  # it ended by itself, cleanly
        assert not _alive(child)  # and what it had started is gone, as taskkill /T would have done
        tray.logf.close()
        log = (tmp_path / "app.log").read_text(encoding="utf-8")
        assert "stand-in: graceful exit" in log
        assert "process(es) it had started" in log  # the child (and the hidden console's conhost.exe)
    finally:
        if tray.proc.poll() is None:
            tray.proc.kill()
        if _alive(child):
            real_run = __import__("subprocess").run
            real_run(["taskkill", "/PID", str(child), "/F"], capture_output=True)


@pytest.mark.skipif(sys.platform != "win32", reason="the tray runs on Windows")
@pytest.mark.parametrize("below", [False, True], ids=["the server itself", "a starter, as a venv's python.exe is"])
def test_standin_child_started_during_the_shutdown_is_ended_too(tmp_path, monkeypatch, below):
    # (below: the tray's process only starts the real server, which has ended when the tray looks for the late child)
    starter = ("-c", "import subprocess, sys; sys.exit(subprocess.call([sys.executable, *sys.argv[1:]]))") if below else ()
    tray, child = _standin_tray(tmp_path, monkeypatch, "graceful-late", starter)
    late = None
    try:
        assert tray.stop_server() is True and tray.proc.returncode == 0
        late = int((tmp_path / "child.pid.late").read_text())
        assert not _alive(child) and not _alive(late)
    finally:
        if tray.proc.poll() is None:
            tray.proc.kill()
        for pid in (child, late):
            if pid and _alive(pid):
                __import__("subprocess").run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
        if tray.logf:
            tray.logf.close()


@pytest.mark.skipif(sys.platform != "win32", reason="the tray runs on Windows")
def test_standin_without_the_route_is_ended_by_taskkill(tmp_path, monkeypatch):
    tray, child = _standin_tray(tmp_path, monkeypatch, "old")  # an app from before /_rulz/quit: 404
    try:
        assert tray.stop_server() is True
        assert tray.proc.returncode != 0 and not _alive(child)  # taskkill /T /F: the server and its child
        tray.logf.close()
        assert "did not take the quit request" in (tmp_path / "app.log").read_text(encoding="utf-8")
    finally:
        if tray.proc.poll() is None:
            tray.proc.kill()


# ------------------------------------------------------------------ Quit from another program: the named event


def _script_wait(tray, script):
    """A fake wait(handle, timeout_ms): returns the items of `script` in turn (an exception is raised), then sets
    `ended` and times out. Each call first lets the Quit threads started so far finish (as a real Set comes later)."""
    seen = []

    def wait(handle, timeout_ms):
        _join_quit_threads()
        seen.append(handle)
        if script:
            r = script.pop(0)
            if isinstance(r, BaseException):
                raise r
            return r
        tray.ended.set()
        return False

    return wait, seen


def _record_quits(tray, monkeypatch):
    quits = []
    monkeypatch.setattr(tray, "quit", lambda ask=True: quits.append(ask))
    return quits


def _join_quit_threads():
    for t in threading.enumerate():
        if t.name == "rulz-tray-quit" and t is not threading.current_thread():
            t.join(5)


def test_quit_event_starts_an_asking_quit_and_keeps_watching(tmp_path, monkeypatch):
    tray, _ = _tray(tmp_path, _FakeProc(), monkeypatch)
    tray.quit_event = 101
    quits = _record_quits(tray, monkeypatch)
    wait, seen = _script_wait(tray, [False, True, False, True])
    tray.watch_quit_event(wait)
    _join_quit_threads()
    # always the asking Quit (the tray decides about a running job); a timeout does nothing; the watcher keeps going
    # after a Quit (one that failed or was answered No leaves the tray running: a second Set must retry)
    assert quits == [True, True] and seen == [101] * 5
    assert (tmp_path / "app.log").read_text(encoding="utf-8").count("quit requested by another program") == 2


def test_overlapping_quit_requests_are_dropped_not_queued(tmp_path, monkeypatch):
    tray, _ = _tray(tmp_path, _FakeProc(), monkeypatch)
    box_open, answer = threading.Event(), threading.Event()
    runs = []

    def slow_quit(ask=True):  # the question box is open until `answer`
        runs.append(ask)
        box_open.set()
        answer.wait(5)

    monkeypatch.setattr(tray, "quit", slow_quit)
    assert tray.start_quit("quit requested by another program") is True
    assert box_open.wait(5)
    assert tray.start_quit("quit requested by another program") is False  # the event again: dropped
    tray.on_quit()  # the menu's Quit: dropped too
    answer.set()  # the user answers No
    _join_quit_threads()
    assert runs == [True]  # nothing ran after the No
    log = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert log.count("a quit is under way already, this request is dropped") == 2
    assert tray.start_quit("Quit on the icon") is True  # over: a later request runs
    _join_quit_threads()
    assert runs == [True, True]


def test_quit_guard_is_released_after_a_no_a_failed_stop_or_an_error(tmp_path, monkeypatch):
    proc = _FakeProc(ends_on_kill=False)
    tray, boxes = _tray(tmp_path, proc, monkeypatch)
    tray.icon = type("I", (), {"stop": lambda self: None})()
    monkeypatch.setattr(tray, "restart_monitor", lambda: None)
    monkeypatch.setattr(rulz_tray, "check_busy", lambda port: {"state": "busy", "what": "A run"})
    answers = [0]  # first No, then Yes
    monkeypatch.setattr(rulz_tray, "message_box",
                        lambda text, title, flags: boxes.append(text) or (answers.pop(0) if flags & rulz_tray.MB_YESNO
                                                                           and answers else rulz_tray.IDYES))
    runs = _fake_run(monkeypatch, proc, returncode=5)  # taskkill fails, the server survives: the icon stays
    assert tray.start_quit("event")
    _join_quit_threads()
    assert runs == [] and not tray.quit_guard.locked()  # No: nothing stopped, guard free
    assert tray.start_quit("event")
    _join_quit_threads()
    assert len(runs) == 1 and not tray.quitting.is_set() and not tray.quit_guard.locked()  # failed stop: free
    assert tray.start_quit("event")  # the launcher sets the event again: retried
    _join_quit_threads()
    assert len(runs) == 2
    monkeypatch.setattr(tray, "quit", lambda ask=True: 1 / 0)
    assert tray.start_quit("event")
    _join_quit_threads()
    assert not tray.quit_guard.locked() and "ZeroDivisionError" in (tmp_path / "app.log").read_text(encoding="utf-8")


def test_quit_event_watcher_ends_and_stops_on_a_failed_wait(tmp_path, monkeypatch):
    tray, _ = _tray(tmp_path, _FakeProc(), monkeypatch)
    quits = _record_quits(tray, monkeypatch)
    calls = []
    tray.watch_quit_event(lambda h, t: calls.append(1))  # no event (creation failed): no watching
    assert calls == []
    tray.quit_event = 202
    wait, seen = _script_wait(tray, [OSError("WAIT_FAILED")])  # the wait fails: stop, never spin
    tray.watch_quit_event(wait)
    assert seen == [202] and quits == []
    assert "waiting for the quit event failed" in (tmp_path / "app.log").read_text(encoding="utf-8")
    tray.ended.set()  # the tray has ended: nothing more is waited for or acted on
    wait, seen = _script_wait(tray, [True])
    tray.watch_quit_event(wait)
    assert seen == [] and quits == []


class _Icon:
    def __init__(self):
        self.visible = False
        self.stops = 0

    def stop(self):
        self.stops += 1


def test_the_quit_event_is_watched_only_once_the_icon_is_up(tmp_path, monkeypatch):
    tray, _ = _tray(tmp_path, _FakeProc(), monkeypatch)
    tray.quit_event = 5
    watching = threading.Event()
    monkeypatch.setattr(tray, "watch_quit_event", watching.set)
    icon = tray.icon = _Icon()
    tray.on_icon_ready(icon)  # pystray's setup callback
    assert icon.visible is True and watching.wait(2) and icon.stops == 0


def test_an_icon_stopped_before_it_runs_stops_once_it_is_up(tmp_path, monkeypatch):
    tray, _ = _tray(tmp_path, _FakeProc(), monkeypatch)
    tray.quit_event = 5
    watching = threading.Event()
    monkeypatch.setattr(tray, "watch_quit_event", watching.set)
    icon = tray.icon = _Icon()
    tray.stop_icon()  # e.g. the server ended at once: pystray ignores stop() before its loop runs
    tray.on_icon_ready(icon)
    assert icon.stops == 2 and not watching.wait(0.3)  # stopped again once up; no watching


def test_main_creates_the_quit_event_only_in_the_tray_that_runs(tmp_path, monkeypatch):
    srv = _serve(200, b"{}")
    port = srv.server_address[1]
    srv.shutdown()
    srv.server_close()  # a free port
    argv, opened, boxes, ran = _main_env(monkeypatch, tmp_path, port)
    created, kept = [], []
    monkeypatch.setattr(rulz_tray, "create_quit_event", lambda name: created.append(name) or 7)
    monkeypatch.setattr(rulz_tray.Tray, "run", lambda self: kept.append(self.quit_event) or 0)
    assert rulz_tray.main(argv) == 0
    assert created == [rulz_tray.quit_event_name("App", port)] and kept == [7]
    created.clear()
    monkeypatch.setattr(rulz_tray, "take_mutex", lambda name: (object(), True))  # another tray holds the mutex
    assert rulz_tray.main(argv) == 0
    assert created == [] and opened == [rulz_tray.local_url(port)]


def test_create_quit_event_never_raises_off_windows(monkeypatch):
    monkeypatch.setattr(rulz_tray.ctypes, "WinDLL", lambda *a, **k: (_ for _ in ()).throw(OSError("no kernel32")),
                        raising=False)
    assert rulz_tray.create_quit_event("a") is None


def _kernel32_events():
    import ctypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenEventW.restype = ctypes.c_void_p
    k.OpenEventW.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_wchar_p]
    k.SetEvent.argtypes = [ctypes.c_void_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    return k


@pytest.mark.skipif(sys.platform != "win32", reason="named events are Windows")
def test_real_quit_event_is_auto_reset_and_seen_by_the_wait():
    import os

    name = rulz_tray.quit_event_name(f"Test tray {os.getpid()}", 1)
    handle = rulz_tray.create_quit_event(name)
    k = _kernel32_events()
    opened = None
    try:
        assert handle
        assert not k.OpenEventW(0x2, False, f"Local\\RulZTrayQuit-Test_tray_{os.getpid()}-1")  # one event only
        assert rulz_tray.wait_for_quit_event(handle, 0) is False  # created not signalled
        opened = k.OpenEventW(0x2, False, name)  # as the launcher does: open by name (EVENT_MODIFY_STATE), set
        assert opened
        for _ in range(2):
            assert k.SetEvent(opened)
            assert rulz_tray.wait_for_quit_event(handle, 1000) is True
            assert rulz_tray.wait_for_quit_event(handle, 0) is False  # auto-reset: taken by the one wait
    finally:
        for h in (opened, handle):
            if h:
                k.CloseHandle(h)


@pytest.mark.skipif(sys.platform != "win32", reason="named events are Windows")
def test_a_set_before_the_icon_is_up_is_handled_once_it_is(tmp_path, monkeypatch):
    import os

    tray, _ = _tray(tmp_path, _FakeProc(), monkeypatch)
    name = rulz_tray.quit_event_name(f"Early tray {os.getpid()}", 2)
    tray.quit_event = rulz_tray.create_quit_event(name)
    k = _kernel32_events()
    opened = k.OpenEventW(0x2, False, name)
    started = threading.Event()
    monkeypatch.setattr(tray, "start_quit", lambda source: started.set() or True)
    try:
        assert opened and k.SetEvent(opened)  # the launcher sets it while the tray is still starting
        assert not started.wait(0.7)  # nothing acts on it yet
        icon = tray.icon = _Icon()
        tray.on_icon_ready(icon)
        assert started.wait(3)  # the Set was kept, and handled now
    finally:
        tray.ended.set()
        for t in threading.enumerate():  # the watcher looks at `ended` between waits of 500 ms
            if t.name == "rulz-tray-events":
                t.join(3)
        for h in (opened, tray.quit_event):
            if h:
                k.CloseHandle(h)


class _DeafIcon:
    """An icon whose loop ends only at the `needed`-th stop message (Windows drops one sent while its menu is open)."""

    def __init__(self, tray, needed):
        self.tray, self.needed, self.messages, self.visible = tray, needed, 0, True

    def _stop(self):
        self.messages += 1
        if self.messages == self.needed:
            self.tray.ended.set()

    def stop(self):
        self._stop()


def test_a_lost_stop_message_is_sent_again(tmp_path, monkeypatch):
    tray, _ = _tray(tmp_path, _FakeProc(), monkeypatch)
    icon = tray.icon = _DeafIcon(tray, needed=3)
    left = []
    t = threading.Thread(target=tray.make_icon_stop, args=(0.01, 10.0, left.append), daemon=True)
    t.start()
    t.join(0.1)
    assert t.is_alive() and icon.messages == 0  # nothing before a stop is wanted
    tray.stop_icon()
    t.join(5)
    assert not t.is_alive() and icon.messages == 3 and left == []


def test_an_icon_that_never_closes_ends_the_tray(tmp_path, monkeypatch):
    tray, _ = _tray(tmp_path, _FakeProc(), monkeypatch)
    icon = tray.icon = _DeafIcon(tray, needed=-1)
    left = []
    tray.stop_icon()
    tray.make_icon_stop(0.01, 0.1, left.append)
    assert left == [0] and icon.visible is False and icon.messages > 1
