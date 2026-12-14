"""C4: fixes for the review findings of the remote-control release (1.6.0). One section per finding; the
numbers are the ones in the review brief. No test starts WSL, uses a GPU or looks at a real ComfyUI port."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QMessageBox

import ui_support
from rulz_comfy_launcher import control, httpcontrol, ipc, pipename, privatefile, rcl
from rulz_comfy_launcher.gpus import GpuInfo
from rulz_comfy_launcher.instance import InstanceManager, State
from rulz_comfy_launcher.model import GPU_AUTO, GPU_CPU, GPU_LEAST, Profile
from rulz_comfy_launcher.ui import main_window
from test_control import FakeTray, LOW, activate, log_text, make, no_dialogs, qapp, two_cards  # noqa: F401
from test_httpcontrol import connect, collect, parse, service  # noqa: F401
from test_ipc import Client, cleanup, pump, server  # noqa: F401

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")


# ======================================================================== 1. the token file is private
@windows_only
def test_restrict_leaves_one_entry_for_the_current_user(tmp_path):
    path = tmp_path / "x.control-token"
    path.write_text("secret", encoding="ascii")
    assert privatefile.is_user_only(path) is False          # inherited: SYSTEM, Administrators, ...
    privatefile.restrict_to_user(path)
    assert privatefile.is_user_only(path) is True
    # A second opinion from Windows itself: one entry, no group that other users belong to.
    out = subprocess.run(["icacls", str(path)], capture_output=True, text=True).stdout
    entries = [line for line in out.splitlines() if ":(" in line]
    assert len(entries) == 1 and "(I)" not in entries[0]
    for other in ("Everyone", "BUILTIN\\Users", "Authenticated Users", "BUILTIN\\Administrators", "SYSTEM"):
        assert other not in out
    assert path.read_text(encoding="ascii") == "secret"     # the owner still reads it


@windows_only
def test_new_and_existing_token_files_are_made_private(tmp_path):
    path = tmp_path / "config.control-token"
    token = httpcontrol.new_token(path)
    assert privatefile.is_user_only(path) and httpcontrol.read_token(path) == token
    assert not (tmp_path / "config.control-token.tmp").exists()
    # A token file made by an older launcher (inherited access) is restricted when the service starts.
    path.unlink()
    path.write_text(token + "\n", encoding="ascii")
    assert not privatefile.is_user_only(path)
    assert httpcontrol.ensure_token(path) == token
    assert privatefile.is_user_only(path)


def test_a_left_over_tmp_file_is_replaced_not_written_into(tmp_path):
    path = tmp_path / "config.control-token"
    (tmp_path / "config.control-token.tmp").write_text("someone else's", encoding="ascii")
    token = httpcontrol.new_token(path)
    assert httpcontrol.read_token(path) == token


def test_a_token_file_that_cannot_be_made_private_keeps_the_service_off(make, tmp_path, monkeypatch):
    port_holder = []

    def refuse(path, *data):
        port_holder.append(path)
        raise privatefile.PrivateFileError("access denied")

    monkeypatch.setattr(httpcontrol, "restrict_to_user", refuse)      # a token file already there
    monkeypatch.setattr(httpcontrol, "write_private_file", refuse)    # a new one (round 2: one handle)
    window = make([Profile(name="A", port=8188)])
    tray = FakeTray()
    window._tray = tray
    window.store.settings.control_http_enabled = True
    window.store.settings.control_http_port = 0
    window._apply_control_http()
    assert port_holder and not window.control_http.is_listening()
    text = window.control_http.state_text()
    assert text.startswith("Off: the token file could not be made readable only by you") and "denied" in text
    assert window.control_http.error
    assert any("could not be made readable only by you" in m[1] for m in tray.messages)
    # Preferences shows the reason as a notice.
    dialog = main_window.PreferencesDialog(window.store.settings, window, control_service=window.control_http,
                                           token_file=window._control_token_path())
    assert "readable only by you" in dialog.control_state.text()
    assert dialog.control_state.objectName() == "notice"


@windows_only
def test_a_new_token_that_fails_the_check_leaves_the_old_file_untouched(tmp_path, monkeypatch):
    """Round 2, B: the check runs on the temporary file before it replaces the old token file."""
    path = tmp_path / "config.control-token"
    old = httpcontrol.new_token(path)
    monkeypatch.setattr(privatefile, "_handle_user_only", lambda handle: False)
    with pytest.raises(privatefile.PrivateFileError):
        httpcontrol.new_token(path)
    assert httpcontrol.read_token(path) == old
    assert not (tmp_path / "config.control-token.tmp").exists()
    assert privatefile.is_user_only(path)


@windows_only
def test_a_first_token_that_fails_the_check_is_never_written(tmp_path, monkeypatch):
    path = tmp_path / "config.control-token"
    monkeypatch.setattr(privatefile, "_handle_user_only", lambda handle: False)
    with pytest.raises(privatefile.PrivateFileError):
        httpcontrol.new_token(path)
    assert list(tmp_path.iterdir()) == []


@windows_only
def test_the_temporary_token_file_cannot_be_opened_or_swapped_while_it_is_written(tmp_path, monkeypatch):
    """Round 2, A: one handle from creation to the rename; nobody else can open, replace or delete it."""
    path = tmp_path / "config.control-token"
    tmp = tmp_path / "config.control-token.tmp"
    planted = tmp_path / "planted"
    planted.write_text("x" * 43 + "\n", encoding="ascii")
    attempts = []
    real_check = privatefile._handle_user_only

    def check_and_attack(handle):
        assert tmp.exists()       # the temporary file is there, its handle open
        for attack in (lambda: open(tmp, "rb").close(), lambda: os.replace(planted, tmp), lambda: tmp.unlink()):
            try:
                attack()
                attempts.append("succeeded")
            except OSError:
                attempts.append("refused")
        return real_check(handle)

    monkeypatch.setattr(privatefile, "_handle_user_only", check_and_attack)
    token = httpcontrol.new_token(path)
    assert attempts == ["refused", "refused", "refused"]
    assert httpcontrol.read_token(path) == token and token != "x" * 43
    assert privatefile.is_user_only(path) and planted.exists() and not tmp.exists()


def test_a_token_that_cannot_be_saved_on_ok_keeps_the_service_off(make, monkeypatch):
    """Round 2, C: the token shown when the box was ticked is the one used, or none: never another."""
    window = make([Profile(name="A", port=8188)])
    tray = FakeTray()
    window._tray = tray

    def fail(path, token):
        raise OSError("disk full")
    monkeypatch.setattr(httpcontrol, "save_token", fail)
    made = []
    monkeypatch.setattr(httpcontrol, "new_token", lambda path: made.append(path) or "y" * 43)

    def accept(dialog):
        dialog.control_enabled.setChecked(True)
        dialog.control_port.setValue(0)
        assert dialog.pending_token
        return main_window.QDialog.DialogCode.Accepted
    monkeypatch.setattr(main_window.PreferencesDialog, "exec", accept)
    window._open_preferences()
    assert not window.control_http.is_listening() and made == []
    assert not window._control_token_path().exists()
    assert window.control_http.state_text() == "Off: its token could not be saved (disk full)"
    assert "could not be saved (disk full)" in window.statusBar().currentMessage()
    assert any("disk full" in m[1] for m in tray.messages)
    # Reopened, Preferences shows the box off and why.
    dialog = main_window.PreferencesDialog(window.store.settings, window, control_service=window.control_http,
                                           token_file=window._control_token_path())
    assert not dialog.control_enabled.isChecked() and "could not be saved" in dialog.control_state.text()
    # Not later either: the setting is off, so the next start or OK makes no token nobody was shown.
    assert window.store.settings.control_http_enabled is False
    window._apply_control_http()
    assert made == [] and not window.control_http.is_listening()


# ======================================================================== 2. crash restart = unattended path
def test_the_crash_restart_check_probes_the_port_like_a_command_start(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    make.reads["open"] = {8188}           # another program opened it; the watcher has not seen it yet
    reason = window._unattended_refusal(profile)
    assert reason and "port 8188 is already in use" in reason
    assert make.reads["probes"] == [8188]


def test_the_crash_restart_check_takes_a_fresh_gpu_reading_in_the_tray(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_LEAST)
    window = make([profile], gpus=two_cards())
    window._in_tray = True
    make.reads["gpus"] = two_cards()
    assert window._unattended_refusal(profile) is None
    assert make.reads["gpu_count"] == 1


# ======================================================================== 3. queued unattended starts
def _real_queue(window):
    """Give back the manager's own start_many (the fixture records it); its start stays a recorder."""
    window.manager.start_many = types.MethodType(InstanceManager.start_many, window.manager)


def test_a_queued_unattended_start_is_checked_again_right_before_it_starts(make, no_dialogs):
    a = Profile(name="A", port=8188, gpu_mode=GPU_CPU, checked=True)
    b = Profile(name="B", port=8189, gpu_mode=GPU_CPU, checked=True)
    window = make([a, b], settings={"autostart_checked": True, "stagger_seconds": 30})
    _real_queue(window)
    tray = FakeTray()
    window._tray = tray
    window._on_autostart_wsl(True)
    assert [p.id for p in make.rec["single"]] == [a.id]     # the first at once, without a second check
    assert make.reads["ram_count"] == 1                     # the batch read RAM once
    assert window.manager.state(b.id) == State.QUEUED
    assert tray.messages == []                              # B may still be refused: the message waits
    make.reads["ram"] = LOW                                 # RAM ran low during the pause
    window.manager._queue_timer.stop()
    window.manager._start_next()
    assert [p.id for p in make.rec["single"]] == [a.id]     # B did not start
    assert window.manager.state(b.id) == State.STOPPED
    assert "[launcher] Not started: WSL has only 3.1 of 64.0 GB" in log_text(window, b)
    assert "Started at sign-in." not in log_text(window, b)
    assert [m[1] for m in tray.messages] == ["Not started at sign-in: B. The log of each one says why."]


def test_a_queued_unattended_start_that_passes_starts(make, no_dialogs):
    a = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    b = Profile(name="B", port=8189, gpu_mode=GPU_CPU)
    window = make([a, b], settings={"stagger_seconds": 30})
    _real_queue(window)
    result = window.start_unattended([a, b], control.SOURCE_AUTOSTART)
    assert result.started == [a.id, b.id]
    window.manager._queue_timer.stop()
    window.manager._start_next()
    assert [p.id for p in make.rec["single"]] == [a.id, b.id]


def test_the_manager_logs_and_signals_a_refused_queued_start(qapp):
    manager = InstanceManager()
    started, refused, lines = [], [], []
    manager.start = lambda profile, *a, **k: started.append(profile.id) or True
    manager.set_unattended_check(lambda profile: "low RAM" if profile.name == "B" else None)
    manager.queued_start_refused.connect(lambda pid, reason: refused.append((pid, reason)))
    manager.output.connect(lambda pid, text: lines.append((pid, text)))
    a, b, c = (Profile(name=n, port=p) for n, p in (("A", 1), ("B", 2), ("C", 3)))
    manager.start_many([(a, None), (b, None), (c, None)], 30, unattended=True)
    assert started == [a.id]
    manager._queue_timer.stop()
    manager._start_next()
    manager._queue_timer.stop()
    manager._start_next()
    assert started == [a.id, c.id] and refused == [(b.id, "low RAM")]
    assert any(pid == b.id and "Not started: low RAM" in text for pid, text in lines)
    assert b.id not in manager._auto_times      # not a crash restart: no try is counted


def test_a_stopped_queued_start_is_not_counted_as_refused(make, no_dialogs):
    a = Profile(name="A", port=8188, gpu_mode=GPU_CPU, checked=True)
    b = Profile(name="B", port=8189, gpu_mode=GPU_CPU, checked=True)
    window = make([a, b], settings={"autostart_checked": True, "stagger_seconds": 30})
    _real_queue(window)
    tray = FakeTray()
    window._tray = tray
    window._on_autostart_wsl(True)
    window.manager.stop(b.id)
    assert window._autostart_waiting == set() and tray.messages == []


# ======================================================================== 4. remote start during a question
def test_a_remote_start_is_refused_while_start_anyway_is_open(make, monkeypatch):
    first = Profile(name="First", port=8188, gpu_mode=GPU_AUTO)
    second = Profile(name="Second", port=8189, gpu_mode=GPU_AUTO)
    other = Profile(name="Other", port=8190, gpu_mode=GPU_CPU)
    window = make([first, second, other])
    activate(window, first)                     # so Second gets "both use every GPU": a question
    answers = []

    def confirm(*args, **kwargs):
        answers.append(control.handle(window, {"cmd": "start", "name": "Other"}, control.SOURCE_RCL))
        answers.append(control.handle(window, {"cmd": "status"}, control.SOURCE_RCL))
        return False
    monkeypatch.setattr(window, "_confirm", confirm)
    window._start_profiles([second])
    start, status = answers
    assert start["code"] == control.NOT_AVAILABLE
    assert start["message"] == "The launcher is waiting for an answer in its window."
    assert status["code"] == control.OK
    assert make.rec["single"] == [] and window._start_questions == 0
    # Once the question is closed, commands start again.
    assert control.handle(window, {"cmd": "start", "name": "Other"}, control.SOURCE_RCL)["code"] == control.OK


def test_a_new_error_after_yes_shows_cannot_start(make, monkeypatch):
    first = Profile(name="First", port=8188, gpu_mode=GPU_AUTO)
    second = Profile(name="Second", port=8189, gpu_mode=GPU_AUTO)
    clash = Profile(name="Clash", port=8189, gpu_mode=GPU_CPU)
    window = make([first, second, clash])
    activate(window, first)
    boxes = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text, *a, **k: boxes.append((title, text)))

    def confirm(*args, **kwargs):
        activate(window, clash)                 # a crash restart or a queued start took the port meanwhile
        return True
    monkeypatch.setattr(window, "_confirm", confirm)
    window._start_profiles([second])
    assert make.rec["single"] == [] and make.rec["many"] == []
    assert len(boxes) == 1 and boxes[0][0] == "Cannot start" and "8189" in boxes[0][1]


def test_a_new_warning_after_yes_is_asked_again(make, monkeypatch):
    first = Profile(name="First", port=8188, gpu_mode=GPU_AUTO)
    second = Profile(name="Second", port=8189, gpu_mode=GPU_AUTO)
    third = Profile(name="Third", port=8190, gpu_mode=GPU_AUTO)
    window = make([first, second, third])
    activate(window, first)
    asked = []

    def confirm(title, text, ok_text, *a, **k):
        asked.append(text)
        if len(asked) == 1:
            activate(window, third)             # one more server on every GPU: a new warning
        return True
    monkeypatch.setattr(window, "_confirm", confirm)
    window._start_profiles([second])
    assert len(asked) == 2 and "'Third'" in asked[1]
    assert [p.id for p in make.rec["single"]] == [second.id]


def test_the_ram_warning_is_not_asked_again_for_new_numbers(make, monkeypatch):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    make.reads["ram"] = LOW
    asked = []

    def confirm(title, text, ok_text, *a, **k):
        asked.append(text)
        make.reads["ram"] = type(LOW)(LOW.total_kb, LOW.available_kb - 1024)   # other numbers next time
        return True
    monkeypatch.setattr(window, "_confirm", confirm)
    window._start_profiles([profile])
    assert len(asked) == 1 and [p.id for p in make.rec["single"]] == [profile.id]


def test_restart_rechecks_after_yes(make, monkeypatch):
    first = Profile(name="First", port=8188, gpu_mode=GPU_AUTO)
    second = Profile(name="Second", port=8189, gpu_mode=GPU_AUTO)
    clash = Profile(name="Clash", port=8189, gpu_mode=GPU_CPU)
    window = make([first, second, clash])
    activate(window, first)
    activate(window, second)
    window._select_profile(second)
    boxes, restarts = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text, *a, **k: boxes.append(title))
    monkeypatch.setattr(window.manager, "restart", lambda *a, **k: restarts.append(a))

    def confirm(*args, **kwargs):
        assert window._start_questions == 1
        window.manager._queue.append((clash.snapshot(), window.catalog_for(clash), 10))
        return True
    monkeypatch.setattr(window, "_confirm", confirm)
    window._restart_current()
    assert restarts == [] and boxes == ["Cannot restart"]


# ======================================================================== 5. readings with a hard deadline
def test_the_deadline_reader_gives_up_and_does_not_pile_up_threads():
    reader = main_window.DeadlineReader()
    release = threading.Event()
    calls = []

    def stuck():
        calls.append(1)
        release.wait(5)
        return "late"

    began = time.monotonic()
    assert reader.read("k", stuck, 0.2) == (False, None)
    assert reader.read("k", stuck, 0.2) == (False, None)    # still stuck: not started again, no wait
    assert time.monotonic() - began < 1.0 and calls == [1]
    release.set()
    reader._stuck["k"].join(5)
    assert reader.read("k", lambda: 7, 1.0) == (True, 7)    # the old one ended: a new reading runs
    assert reader.read("x", lambda: 1 / 0, 1.0) == (True, None)


def test_a_hung_ram_reading_does_not_hold_the_window(make, no_dialogs, monkeypatch):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    release = threading.Event()
    monkeypatch.setattr(main_window.wslmem, "read_once", lambda *a, **k: release.wait(5) and None)
    monkeypatch.setattr(main_window, "RAM_READ_DEADLINE", 1.0)
    try:
        began = time.monotonic()
        result = window.start_unattended([profile], control.SOURCE_RCL)
        assert time.monotonic() - began < 3.0
        assert result.started == [profile.id]           # an unavailable reading is treated as before
        began = time.monotonic()
        window._unattended_refusal(profile)             # the stuck one is not waited for again
        assert time.monotonic() - began < 0.5
    finally:
        release.set()


def test_the_ram_budget_bounds_a_batch(make, no_dialogs, monkeypatch):
    profiles = [Profile(name=f"P{i}", port=8188 + i, gpu_mode=GPU_CPU, distro=f"D{i}") for i in range(5)]
    window = make(profiles)
    release = threading.Event()
    monkeypatch.setattr(main_window.wslmem, "read_once", lambda *a, **k: release.wait(5) and None)
    monkeypatch.setattr(main_window, "RAM_READ_DEADLINE", 0.2)
    monkeypatch.setattr(main_window, "RAM_BUDGET_SECONDS", 0.5)
    try:
        began = time.monotonic()
        window.start_unattended(profiles, control.SOURCE_AUTOSTART)
        assert time.monotonic() - began < 1.5               # not 5 x 0.2 s plus slack each
    finally:
        release.set()


def test_a_hung_gpu_reading_falls_back_to_the_monitor_and_says_so(make, no_dialogs, monkeypatch):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_LEAST)
    window = make([profile], gpus=two_cards())
    window._in_tray = True
    release = threading.Event()
    monkeypatch.setattr(main_window, "read_gpus_once", lambda timeout_seconds=5.0: release.wait(5) and None)
    monkeypatch.setattr(main_window, "GPU_READ_DEADLINE", 0.2)
    try:
        result = window.start_unattended([profile], control.SOURCE_RCL)
        assert result.started == [profile.id]
        assert make.rec["single"][0].gpus[0].uuid == "GPU-aaaa"     # the monitor's last readings
        assert "The GPU reading did not answer" in log_text(window, profile)
    finally:
        release.set()


def test_no_gpu_reading_without_a_least_used_profile(make, no_dialogs):
    """C4 item 17: nvidia-smi only when a profile in the batch needs the readings."""
    profile = Profile(name="A", port=8188, gpu_mode=GPU_AUTO)
    window = make([profile], gpus=[])
    window._in_tray = True
    window.start_unattended([profile], control.SOURCE_RCL)
    window._unattended_refusal(profile)
    assert make.reads["gpu_count"] == 0


# ======================================================================== 6. bounded reads
def test_http_never_buffers_more_than_the_allowance(service, monkeypatch):
    sizes = []
    real = httpcontrol._HttpConnection._examine

    def spy(self):
        sizes.append(len(self.buffer))
        return real(self)
    monkeypatch.setattr(httpcontrol._HttpConnection, "_examine", spy)
    sock = connect(service.port)
    try:
        payload = b"GET /status HTTP/1.1\r\nX-Junk: " + b"a" * (2 * 1024 * 1024)
        sender = threading.Thread(target=lambda: _send_quietly(sock, payload), daemon=True)
        sender.start()
        data, closed = collect(sock, 8.0)
    finally:
        sock.close()
    assert sizes and max(sizes) <= httpcontrol.MAX_HEAD + 1
    # The connection is ended. A client that keeps sending may see a reset instead of the 431 (the socket
    # is closed with its junk unread); a normal oversized head gets the 431 (test_httpcontrol).
    assert closed
    assert data == b"" or parse(data)[0] == 431


def _send_quietly(sock, payload, seconds=3.0):
    """Push the payload through the (non-blocking, shared) socket until it is sent, refused or time is up."""
    view = memoryview(payload)
    end = time.monotonic() + seconds
    while view and time.monotonic() < end:
        try:
            view = view[sock.send(view[:65536]):]
        except BlockingIOError:
            time.sleep(0.002)
        except OSError:
            return   # the service closed the connection: that is the point


def test_http_head_and_body_in_one_segment_still_work(service):
    body = b'{"name": "video"}'
    payload = (f"POST /start HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {'t' * 43}\r\n"
               f"Content-Length: {len(body)}\r\n\r\n").encode("ascii") + body
    sock = connect(service.port)
    try:
        sock.sendall(payload)
        data, closed = collect(sock)
    finally:
        sock.close()
    assert closed and parse(data)[0] == 200


def test_the_pipe_never_buffers_more_than_one_line(server, monkeypatch):
    sizes = []
    real = ipc._Connection._examine

    def spy(self):
        sizes.append(len(self.buffer))
        return real(self)
    monkeypatch.setattr(ipc._Connection, "_examine", spy)
    client = Client(server.name)
    client.send(pipename.PREFIX + b"x" * (pipename.MAX_LINE * 8))
    assert pump(lambda: client.closed, 3.0)
    assert sizes and max(sizes) <= pipename.MAX_LINE + 1
    assert client.data == b""


# ======================================================================== 7. deeply nested JSON
def test_http_deep_json_is_a_bad_request_with_a_reply(service):
    body = b"[" * 5000
    payload = (f"POST /start HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\nAuthorization: Bearer {'t' * 43}\r\n"
               f"Content-Length: {len(body)}\r\n\r\n").encode("ascii") + body
    sock = connect(service.port)
    try:
        sock.sendall(payload)
        data, _closed = collect(sock)
    finally:
        sock.close()
    status, _h, answer = parse(data)
    assert status == 400 and answer["code"] == control.USAGE


def test_command_for_turns_recursion_into_http_400():
    with pytest.raises(httpcontrol.HttpError) as caught:
        httpcontrol.command_for("POST", "/start", b'{"name": ' + b"[" * 5000 + b"}")
    assert caught.value.status == 400


def test_pipe_deep_json_is_a_usage_reply(server):
    client = Client(server.name)
    client.send(pipename.PREFIX + b"[" * 5000 + b"\n")
    pump(lambda: client.closed, 3.0)
    import json
    answer = json.loads(client.data.split(b"\n")[0])
    assert answer["code"] == control.USAGE


# ======================================================================== 13. every checked distro
def test_sign_in_waits_for_the_distros_of_the_checked_configurations(make, monkeypatch):
    profiles = [Profile(name="A", port=8188, checked=True, distro="Ubuntu-24.04"),
                Profile(name="B", port=8189, checked=True, distro=""),
                Profile(name="C", port=8190, checked=False, distro="Other"),
                Profile(name="D", port=8191, checked=True, distro="Ubuntu-24.04")]
    window = make(profiles, settings={"autostart_checked": True})
    window.autostart_requested = True
    seen = []
    monkeypatch.setattr(main_window._WslWaiter, "start", lambda self: None)   # run by hand below
    monkeypatch.setattr(main_window.startup, "wait_for_wsl", lambda **kw: seen.append(kw["distros"]) or False)
    window.begin_autostart()
    assert window._autostart_waiter.distros == ["Ubuntu-24.04", ""]
    window._autostart_waiter._run()
    assert seen == [["Ubuntu-24.04", ""]]
    window._autostart_waiter = None


def test_sign_in_starts_only_the_configurations_it_waited_for(make, no_dialogs, monkeypatch):
    """Round 2, D: ticks changed while WSL was waited for do not add configurations."""
    a = Profile(name="A", port=8188, gpu_mode=GPU_CPU, checked=True)
    b = Profile(name="B", port=8189, gpu_mode=GPU_CPU, checked=True)
    c = Profile(name="C", port=8190, gpu_mode=GPU_CPU, checked=False, distro="NotWaitedFor")
    window = make([a, b, c], settings={"autostart_checked": True})
    window.autostart_requested = True
    monkeypatch.setattr(main_window._WslWaiter, "start", lambda self: None)
    window.begin_autostart()
    b.checked = False          # unticked meanwhile: not started
    c.checked = True           # ticked meanwhile: its distro was never waited for, not started
    window._on_autostart_wsl(True)
    assert [p.id for p in make.rec["single"]] == [a.id] and make.rec["many"] == []


def test_sign_in_skips_one_that_is_already_running(make, no_dialogs, monkeypatch):
    a = Profile(name="A", port=8188, gpu_mode=GPU_CPU, checked=True)
    b = Profile(name="B", port=8189, gpu_mode=GPU_CPU, checked=True)
    window = make([a, b], settings={"autostart_checked": True})
    window.autostart_requested = True
    monkeypatch.setattr(main_window._WslWaiter, "start", lambda self: None)
    window.begin_autostart()
    activate(window, a)        # started by rcl meanwhile
    window._on_autostart_wsl(True)
    assert [p.id for p in make.rec["single"]] == [b.id]


# ======================================================================== 10. quit-time box
def test_a_remote_start_is_refused_while_the_quit_question_is_open(make, monkeypatch):
    """Round 2, E: "Stop all and exit" / "Keep running in the tray" is open: starts refused, stop and status
    still work."""
    a = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    b = Profile(name="B", port=8189, gpu_mode=GPU_CPU)
    window = make([a, b])
    activate(window, a)
    window.store.settings.close_to_tray = False
    answers = []

    def exec_box(box):
        answers.append(control.handle(window, {"cmd": "start", "name": "B"}, control.SOURCE_RCL))
        answers.append(control.handle(window, {"cmd": "status"}, control.SOURCE_RCL))
        answers.append(control.handle(window, {"cmd": "stop", "name": "A"}, control.SOURCE_RCL))
        return 0          # nothing clicked: like Cancel
    monkeypatch.setattr(QMessageBox, "exec", exec_box)
    window.close()
    start, status, stop = answers
    assert control.NOT_AVAILABLE == 5
    assert start["code"] == control.NOT_AVAILABLE and start["message"] == main_window.WAITING_FOR_ANSWER
    assert status["code"] == control.OK and stop["code"] == control.OK
    assert make.rec["single"] == [] and window._start_questions == 0



def test_the_save_error_box_at_quit_refuses_remote_starts(make, monkeypatch):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    window.store.settings.control_http_enabled = True
    answers = []
    monkeypatch.setattr(window, "_save_now", lambda: False)
    monkeypatch.setattr(main_window.QApplication, "quit", lambda: None)

    def box(*args, **kwargs):
        answers.append(control.handle(window, {"cmd": "start", "name": "A"}, control.SOURCE_RCL))
        answers.append(window.control_http.is_listening())
        window._finish_quit()                   # a timer firing inside the box: no second pass
        return QMessageBox.StandardButton.Discard
    monkeypatch.setattr(QMessageBox, "warning", box)
    window._finish_quit()
    assert answers[0]["code"] == control.NOT_AVAILABLE and answers[1] is False
    assert len(answers) == 2 and make.rec["single"] == []


# ======================================================================== 11. rcl: a busy pipe
def test_rcl_treats_einval_from_open_as_a_busy_pipe(monkeypatch):
    """Python's open() turns ERROR_PIPE_BUSY into errno EINVAL with no winerror."""
    busy = OSError(22, "Invalid argument")
    assert getattr(busy, "winerror", None) is None
    results = [busy, busy, "handle"]
    calls = []

    def fake(path, mode, buffering=-1):
        calls.append(1)
        result = results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result
    monkeypatch.setattr(rcl, "_open", fake)
    monkeypatch.setattr(rcl, "_sleep", lambda s: None)
    assert rcl.open_pipe("p", 3.0) == "handle" and len(calls) == 3


def test_rcl_other_errors_are_not_retried(monkeypatch):
    other = OSError(5, "denied")
    other.winerror = 5
    monkeypatch.setattr(rcl, "_open", lambda *a, **k: (_ for _ in ()).throw(other))
    with pytest.raises(rcl.RclError):
        rcl.open_pipe("p", 3.0)


# ======================================================================== 16. splitter of a tray start
def test_a_save_before_the_window_was_shown_keeps_the_stored_layout(qapp, tmp_path, monkeypatch):
    window = ui_support.make_window(tmp_path, monkeypatch, profiles=[Profile(name="A", port=8188)],
                                    settings={"splitter": [300, 900], "geometry": "AAAA"})
    try:
        assert not window._ever_shown
        window._save_now()
        assert window.store.settings.splitter == [300, 900]
        assert window.store.settings.geometry == "AAAA"
        window.show()
        QCoreApplication.processEvents()
        window._save_now()
        assert all(s > 0 for s in window.store.settings.splitter)
        assert window.store.settings.geometry != "AAAA"
    finally:
        ui_support.close_window(window)


# ======================================================================== 19. the token in Preferences
def test_ticking_then_cancel_leaves_no_token_file(make, tmp_path):
    window = make([Profile(name="A", port=8188)])
    dialog = main_window.PreferencesDialog(window.store.settings, window, control_service=window.control_http,
                                           token_file=window._control_token_path())
    dialog.control_enabled.setChecked(True)
    assert dialog.token_field.text() and dialog.copy_token.isEnabled()
    dialog.reject()
    assert not window._control_token_path().exists()


def test_copy_gives_the_token_the_running_service_uses(make, tmp_path, monkeypatch):
    from PySide6.QtGui import QGuiApplication
    window = make([Profile(name="A", port=8188)])
    path = window._control_token_path()
    used = httpcontrol.new_token(path)
    window.control_http.set_token(used)
    assert window.control_http.start(0)
    httpcontrol.save_token(path, "z" * 43)      # the file changed behind the running service's back
    dialog = main_window.PreferencesDialog(window.store.settings, window, control_service=window.control_http,
                                           token_file=path)
    dialog.copy_token.click()
    assert QGuiApplication.clipboard().text() == used
    assert "running service" in dialog.new_token_button.toolTip()
