"""rcl.py: the command-line client. No real launcher is reached and none is started: the pipe, the process start,
the clock and the sleeps are stubs (the round trip over a real pipe is in test_ipc.py)."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from rulz_comfy_launcher import pipename, rcl

APP_DIR = Path(__file__).resolve().parent.parent


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, 0.01)


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(rcl, "_clock", c)
    monkeypatch.setattr(rcl, "_sleep", c.sleep)
    return c


@pytest.fixture
def popen(monkeypatch):
    calls = []

    def fake(command, **kwargs):
        calls.append((command, kwargs))
    monkeypatch.setattr(rcl, "_popen", fake)
    return calls


class Script:
    """Stands in for rcl.exchange: answers from a list, and records the requests."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests: list[tuple] = []

    def __call__(self, path, request, connect_timeout=rcl.CONNECT_TIMEOUT, reply_timeout=rcl.REPLY_TIMEOUT,
                 wait_for_pipe=False):
        self.requests.append((path, request, connect_timeout, wait_for_pipe))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def ok(**extra):
    return {"ok": True, "code": 0, "message": extra.pop("message", "Done."), **extra}


# ---------------------------------------------------------------- arguments
@pytest.mark.parametrize("argv", [[], ["--start", "A", "--stop", "B"], ["--stop-all", "--status"],
                                  ["--status", "--wait", "5"], ["--start", "A", "--wait", "-1"],
                                  ["--start", "A", "--wait", "x"], ["--start"], ["--bogus"]])
def test_wrong_arguments_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as caught:
        rcl.main(argv)
    assert caught.value.code == rcl.EXIT_USAGE


def test_help_lists_the_exit_codes(capsys):
    with pytest.raises(SystemExit) as caught:
        rcl.main(["--help"])
    assert caught.value.code == 0
    text = capsys.readouterr().out
    for line in ("--start NAME", "--stop NAME", "--stop-all", "--status", "--wait SECONDS", "--config PATH",
                 "exit codes:", "  4  the start was refused", "  6  --wait", "  7  --wait"):
        assert line in text


def test_the_pipe_follows_the_config_file(monkeypatch, tmp_path):
    script = Script(ok(configurations=[]), ok(configurations=[]))
    monkeypatch.setattr(rcl, "exchange", script)
    rcl.main(["--status"])
    rcl.main(["--config", str(tmp_path / "other.json"), "--status"])
    default = pipename.pipe_path(pipename.server_name(pipename.config_path_from_arg(None)))
    other = pipename.pipe_path(pipename.server_name((tmp_path / "other.json").resolve()))
    assert [r[0] for r in script.requests] == [default, other]
    assert default != other


# ---------------------------------------------------------------- replies and exit codes
def test_status_prints_json(monkeypatch, capsys):
    configs = [{"name": "Caf\u00e9", "id": "a1", "state": "running"}]
    monkeypatch.setattr(rcl, "exchange", Script(ok(configurations=configs, message="")))
    assert rcl.main(["--status"]) == 0
    assert json.loads(capsys.readouterr().out) == configs


def test_start_prints_the_message(monkeypatch, capsys):
    script = Script(ok(message="Starting 'A'.", state="starting", id="a1"))
    monkeypatch.setattr(rcl, "exchange", script)
    assert rcl.main(["--start", "A"]) == 0
    assert capsys.readouterr().out.strip() == "Starting 'A'."
    assert script.requests[0][1] == {"cmd": "start", "name": "A"}


@pytest.mark.parametrize("code", [2, 3, 5])
def test_error_codes_are_the_exit_code(monkeypatch, capsys, code):
    monkeypatch.setattr(rcl, "exchange", Script({"ok": False, "code": code, "message": "No."}))
    assert rcl.main(["--stop", "A"]) == code
    assert capsys.readouterr().err.strip() == "No."


def test_a_refusal_prints_its_reasons(monkeypatch, capsys):
    monkeypatch.setattr(rcl, "exchange", Script({"ok": False, "code": 4, "message": "'A' was not started.",
                                                 "reasons": ["A: port 8188 is in use.", "RAM is low."]}))
    assert rcl.main(["--start", "A"]) == rcl.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "'A' was not started." in err and "  - A: port 8188 is in use." in err and "  - RAM is low." in err


def test_an_unexpected_code_becomes_5(monkeypatch):
    monkeypatch.setattr(rcl, "exchange", Script({"ok": False, "code": 99, "message": "?"}))
    assert rcl.main(["--stop-all"]) == rcl.EXIT_UNAVAILABLE


def test_stop_and_stop_all_start_no_launcher(monkeypatch, popen, capsys):
    monkeypatch.setattr(rcl, "exchange", Script(rcl.NoLauncher("no"), rcl.NoLauncher("no")))
    assert rcl.main(["--stop", "A"]) == 0
    assert rcl.main(["--stop-all"]) == 0
    assert popen == []
    assert "not running" in capsys.readouterr().out


def test_start_starts_the_launcher_when_none_runs(monkeypatch, popen, tmp_path):
    script = Script(rcl.NoLauncher("no"), ok(state="starting", id="a1"))
    monkeypatch.setattr(rcl, "exchange", script)
    config = tmp_path / "c.json"
    assert rcl.main(["--config", str(config), "--start", "A"]) == 0
    (command, kwargs), = popen
    assert command[-3:] == ["--minimized", "--config", str(config.resolve())]
    assert "--autostart" not in command
    assert script.requests[0][3] is False                # no waiting for a launcher that is not there
    assert script.requests[1][2:] == (rcl.SPAWN_TIMEOUT, True)   # up to 20 s for the new launcher


def test_status_starts_the_launcher_too(monkeypatch, popen):
    monkeypatch.setattr(rcl, "exchange", Script(rcl.NoLauncher("no"), ok(configurations=[])))
    assert rcl.main(["--status"]) == 0
    assert len(popen) == 1


def test_a_launcher_that_never_comes_up_is_5(monkeypatch, popen, capsys):
    monkeypatch.setattr(rcl, "exchange", Script(rcl.NoLauncher("no"), rcl.NoLauncher("The launcher is not running.")))
    assert rcl.main(["--start", "A"]) == rcl.EXIT_UNAVAILABLE
    assert "could not be reached" in capsys.readouterr().err


# ---------------------------------------------------------------- starting the launcher
def test_spawn_flags(popen, monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    rcl.spawn_launcher(None)
    (command, kwargs), = popen
    assert kwargs["creationflags"] == (rcl.DETACHED_PROCESS | rcl.CREATE_NEW_PROCESS_GROUP
                                       | rcl.CREATE_BREAKAWAY_FROM_JOB)
    assert kwargs["stdin"] is subprocess.DEVNULL and kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.DEVNULL and kwargs["close_fds"] is True
    assert kwargs["cwd"] == str(APP_DIR)
    assert command[1] == str(APP_DIR / "main.pyw") and command[2:] == ["--minimized"]
    assert Path(command[0]).name.lower() in ("pythonw.exe", Path(sys.executable).name.lower())
    assert (rcl.DETACHED_PROCESS, rcl.CREATE_NEW_PROCESS_GROUP, rcl.CREATE_BREAKAWAY_FROM_JOB) == \
        (0x8, 0x200, 0x01000000)


def test_spawn_retries_without_breakaway(monkeypatch):
    calls = []

    def fake(command, **kwargs):
        calls.append(kwargs["creationflags"])
        if kwargs["creationflags"] & rcl.CREATE_BREAKAWAY_FROM_JOB:
            raise PermissionError(5, "Access is denied")
    monkeypatch.setattr(rcl, "_popen", fake)
    rcl.spawn_launcher(None)
    assert calls == [0x8 | 0x200 | 0x01000000, 0x8 | 0x200]


def test_spawn_failure_is_5(monkeypatch):
    def fake(command, **kwargs):
        raise OSError("nope")
    monkeypatch.setattr(rcl, "_popen", fake)
    with pytest.raises(rcl.RclError) as caught:
        rcl.spawn_launcher(None)
    assert caught.value.code == rcl.EXIT_UNAVAILABLE


def test_frozen_uses_the_launcher_exe_next_to_rcl(monkeypatch, tmp_path):
    (tmp_path / "RulZ ComfyUI Launcher.exe").write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "rcl.exe"))
    command, folder = rcl.launcher_command(Path(r"C:\some where\c.json"))
    assert command == [str(tmp_path / "RulZ ComfyUI Launcher.exe"), "--minimized", "--config", r"C:\some where\c.json"]
    assert folder == str(tmp_path)
    (tmp_path / "RulZ ComfyUI Launcher.exe").unlink()
    with pytest.raises(rcl.RclError):
        rcl.launcher_command(None)


# ---------------------------------------------------------------- the pipe
class FakeHandle:
    def __init__(self, reply: bytes = b"", fail_write=False, block: threading.Event | None = None):
        self.reply = reply
        self.written = b""
        self.closed = False
        self.fail_write = fail_write
        self.block = block

    def write(self, data):
        if self.fail_write:
            raise BrokenPipeError(32, "The pipe is being closed")
        self.written += bytes(data)
        return len(data)

    def read(self, n):
        if self.block is not None:
            self.block.wait(5)
            return b""
        chunk, self.reply = self.reply[:n], self.reply[n:]
        return chunk

    def close(self):
        self.closed = True


def opener(*results):
    calls = []
    results = list(results)

    def fake(path, mode, buffering=-1):
        calls.append((path, mode, buffering))
        result = results.pop(0) if len(results) > 1 else results[0]
        if isinstance(result, BaseException):
            raise result
        return result
    fake.calls = calls
    return fake


def test_exchange_writes_one_rcl_line_and_reads_the_reply(monkeypatch, clock):
    handle = FakeHandle(b'{"ok": true, "code": 0, "message": "hi"}\n')
    fake = opener(handle)
    monkeypatch.setattr(rcl, "_open", fake)
    answer = rcl.exchange(r"\\.\pipe\x", {"cmd": "status"})
    assert answer == {"ok": True, "code": 0, "message": "hi"}
    assert handle.written == b'RCL1 {"cmd": "status"}\n' and handle.closed
    assert fake.calls == [(r"\\.\pipe\x", "r+b", 0)]


def test_a_busy_pipe_is_tried_again(monkeypatch, clock):
    busy = OSError(22, "All pipe instances are busy")
    busy.winerror = rcl.ERROR_PIPE_BUSY
    handle = FakeHandle(b'{"code": 0}\n')
    fake = opener(busy, busy, handle)
    monkeypatch.setattr(rcl, "_open", fake)
    assert rcl.exchange("p", {"cmd": "status"})["code"] == 0
    assert len(fake.calls) == 3


def test_no_pipe_is_no_launcher_at_once(monkeypatch, clock):
    fake = opener(FileNotFoundError(2, "missing"))
    monkeypatch.setattr(rcl, "_open", fake)
    with pytest.raises(rcl.NoLauncher):
        rcl.exchange("p", {"cmd": "status"})
    assert len(fake.calls) == 1 and clock.now == 0.0


def test_after_a_start_no_pipe_until_the_deadline_is_no_launcher(monkeypatch, clock):
    fake = opener(FileNotFoundError(2, "missing"))
    monkeypatch.setattr(rcl, "_open", fake)
    with pytest.raises(rcl.NoLauncher):
        rcl.exchange("p", {"cmd": "status"}, connect_timeout=1.0, wait_for_pipe=True)
    assert len(fake.calls) > 3 and clock.now >= 1.0


def test_a_pipe_that_appears_after_a_start_is_found(monkeypatch, clock):
    handle = FakeHandle(b'{"code": 0}\n')
    fake = opener(*([FileNotFoundError(2, "missing")] * 30 + [handle]))
    monkeypatch.setattr(rcl, "_open", fake)
    assert rcl.exchange("p", {"cmd": "status"}, connect_timeout=rcl.SPAWN_TIMEOUT, wait_for_pipe=True)["code"] == 0


def test_another_users_pipe_is_refused(monkeypatch, clock):
    monkeypatch.setattr(rcl, "_open", opener(PermissionError(13, "denied")))
    with pytest.raises(rcl.RclError) as caught:
        rcl.exchange("p", {"cmd": "status"})
    assert caught.value.code == 5 and "another Windows user" in caught.value.message


@pytest.mark.parametrize("handle", [FakeHandle(b""), FakeHandle(fail_write=True)])
def test_no_answer_means_an_old_launcher(monkeypatch, clock, handle):
    monkeypatch.setattr(rcl, "_open", opener(handle))
    with pytest.raises(rcl.RclError) as caught:
        rcl.exchange("p", {"cmd": "status"})
    assert caught.value.code == rcl.EXIT_UNAVAILABLE and "1.5.0 or older" in caught.value.message


@pytest.mark.parametrize("reply", [b"not json\n", b"[1, 2]\n", b'{"code": "0"}\n', b"\xff\xfe\n"])
def test_an_unreadable_answer_is_5(monkeypatch, clock, reply):
    monkeypatch.setattr(rcl, "_open", opener(FakeHandle(reply)))
    with pytest.raises(rcl.RclError) as caught:
        rcl.exchange("p", {"cmd": "status"})
    assert caught.value.code == rcl.EXIT_UNAVAILABLE


def test_a_launcher_that_never_answers_times_out(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(rcl, "_open", opener(FakeHandle(block=release)))
    try:
        with pytest.raises(rcl.RclError) as caught:
            rcl.exchange("p", {"cmd": "status"}, reply_timeout=0.2)
        assert "did not answer" in caught.value.message
    finally:
        release.set()


# ---------------------------------------------------------------- --wait
def status_of(state):
    return ok(configurations=[{"name": "A", "id": "a1", "state": state}], message="")


def test_wait_until_running(monkeypatch, clock, capsys):
    script = Script(ok(state="starting", id="a1"), status_of("starting"), status_of("starting"), status_of("running"))
    monkeypatch.setattr(rcl, "exchange", script)
    assert rcl.main(["--start", "A", "--wait", "60"]) == 0
    assert [r[1]["cmd"] for r in script.requests] == ["start", "status", "status", "status"]


@pytest.mark.parametrize("state", ["failed", "stopped"])
def test_wait_ends_with_6_when_it_fails_or_stops(monkeypatch, clock, state):
    monkeypatch.setattr(rcl, "exchange", Script(ok(state="starting", id="a1"), status_of("starting"), status_of(state)))
    assert rcl.main(["--start", "A", "--wait", "60"]) == rcl.EXIT_WAIT_FAILED


def test_wait_ends_with_6_when_the_configuration_is_gone(monkeypatch, clock):
    monkeypatch.setattr(rcl, "exchange", Script(ok(state="starting", id="a1"), ok(configurations=[])))
    assert rcl.main(["--start", "A", "--wait", "60"]) == rcl.EXIT_WAIT_FAILED


def test_wait_ends_with_7_when_the_time_is_up(monkeypatch, clock):
    answers = [ok(state="starting", id="a1")] + [status_of("starting")] * 50
    monkeypatch.setattr(rcl, "exchange", Script(*answers))
    assert rcl.main(["--start", "A", "--wait", "5"]) == rcl.EXIT_WAIT_TIMEOUT
    assert 5.0 <= clock.now < 7.0


def test_wait_after_already_running(monkeypatch, clock):
    monkeypatch.setattr(rcl, "exchange", Script(ok(state="already running", id="a1"), status_of("running")))
    assert rcl.main(["--start", "A", "--wait", "10"]) == 0


def test_wait_is_skipped_when_the_start_was_refused(monkeypatch, clock):
    script = Script({"ok": False, "code": 4, "message": "No.", "reasons": ["x"]})
    monkeypatch.setattr(rcl, "exchange", script)
    assert rcl.main(["--start", "A", "--wait", "10"]) == rcl.EXIT_REFUSED
    assert len(script.requests) == 1


def test_wait_when_the_launcher_goes_away_is_5(monkeypatch, clock):
    monkeypatch.setattr(rcl, "exchange", Script(ok(state="starting", id="a1"), rcl.RclError("gone")))
    assert rcl.main(["--start", "A", "--wait", "10"]) == rcl.EXIT_UNAVAILABLE


# ---------------------------------------------------------------- no Qt, and the entry script
def test_rcl_does_not_import_qt():
    code = ("import sys; import rulz_comfy_launcher.rcl; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('PySide6', 'shiboken6')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    done = subprocess.run([sys.executable, "-c", code], cwd=APP_DIR, capture_output=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_entry_script_runs_help():
    done = subprocess.run([sys.executable, str(APP_DIR / "rcl_main.py"), "--help"], cwd=APP_DIR,
                          capture_output=True, timeout=60)
    assert done.returncode == 0 and b"exit codes:" in done.stdout
