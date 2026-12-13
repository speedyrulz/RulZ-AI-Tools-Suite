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
    monkeypatch.setattr(rulz_tray, "take_mutex", lambda name: (object(), False))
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
    assert rulz_tray.main(argv) == 0
    assert ran == [1] and opened == [] and boxes == []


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
    monkeypatch.setattr(rulz_tray, "fetch_status", lambda port: {"busy": True, "what": "A run", "urls": []})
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
