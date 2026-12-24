"""The drive and folder check in the window: every way of starting, with a fake reading. No WSL, no sockets."""
from __future__ import annotations

import base64
import threading
import time

import pytest
from PySide6.QtWidgets import QMessageBox

from rulz_comfy_launcher import control
from rulz_comfy_launcher.instance import State
from rulz_comfy_launcher.model import OptionState, Settings
from rulz_comfy_launcher.startcheck import request_for
from rulz_comfy_launcher.ui.stop_dialogs import LATER
from rulz_comfy_launcher.ui import drive_check, main_window

from test_render_guard import IDLE, cpu, qapp, rig  # noqa: F401 - fixtures

REAL_SPAWN = drive_check.spawn      # taken at import, before the shared fake replaces it
GB = 1024 ** 3


def record(number, exists=1, is_dir=1, parent=1, drive="-", mounted="-", free=900 * GB, path="/x"):
    encoded = base64.b64encode(path.encode()).decode()
    return f"RCLSC1 {number} {exists} {is_dir} {parent} {drive} {mounted} {free} {1000 * GB} 7 {encoded} END\n"


class Drives:
    """The reading. ``state``: profile name -> "unmounted", "low" or "silent" (no answer)."""

    def __init__(self, names: dict):
        self.names = names              # profile id -> name
        self.state: dict[str, str] = {}
        self.calls: list[tuple] = []    # (distro, [names])
        self.gate: threading.Event | None = None

    def __call__(self, requests, timeout_seconds):
        self.calls.append((requests[0].distro, [self.names[r.key] for r in requests]))
        assert 0 < timeout_seconds <= drive_check.UNATTENDED_LIMIT
        if self.gate is not None:
            self.gate.wait(10)
        out, number = "", 0
        for request in requests:
            state = self.state.get(self.names[request.key], "")
            for target in request.targets:
                if state == "silent":
                    pass
                elif target.kind == "output" and state == "unmounted":
                    out += record(number, 0, 0, 0, "f", 0, path="/mnt/f/out")
                elif target.kind == "output" and state == "low":
                    out += record(number, free=GB, path="/home/out")
                else:
                    out += record(number, path=f"/ok/{number}")
                number += 1
        return out


@pytest.fixture
def check(rig, monkeypatch):   # noqa: F811
    """build(profiles) -> (rig, drives, shown): the warning boxes and "Start anyway?" questions."""
    def build(profiles, answers=(), **kwargs):
        r = rig(profiles, **kwargs)
        drives = Drives({p.id: p.name for p in profiles})
        monkeypatch.setattr(drive_check, "read_drives", drives)
        shown: list[tuple] = []
        answers = list(answers)

        def warning(parent, title, text, *a, **k):
            shown.append((title, text))

        def confirm(title, text, ok_text):
            shown.append((title, text))
            assert answers, f"a question nobody expected: {title} {text}"
            answer = answers.pop(0)
            return answer() if callable(answer) else answer

        monkeypatch.setattr(QMessageBox, "warning", warning)
        monkeypatch.setattr(r.w, "_confirm", confirm)
        return r, drives, shown
    return build


def log_text(r, profile) -> str:
    log = r.w._logs.get(profile.id)
    if log is None:
        return ""
    log._flush()
    return log.toPlainText()


def pump(qapp, until, seconds=5.0):   # noqa: F811
    end = time.time() + seconds
    while time.time() < end and not until():
        qapp.processEvents()
        time.sleep(0.01)
    assert until()


def states(r, *profiles):
    return [r.manager.state(p.id) for p in profiles]


# -- what is looked at ----------------------------------------------------------------
def test_the_folders_comfyui_will_use(catalog):
    profile = cpu("A", 8188, comfy_dir="~/ComfyUI")
    targets = {t.kind: t for t in request_for(profile, catalog).targets}
    assert [targets[k].path for k in ("comfy", "output", "input", "temp", "user", "models", "custom_nodes")] == [
        ".", "output", "input", "temp", "user", "models", "custom_nodes"]
    assert targets["input"].is_created and targets["temp"].is_created and not targets["models"].is_written
    profile.options = {"--temp-directory": OptionState(True, "/mnt/f/t"),
                       "--input-directory": OptionState(True, "~/in")}
    profile.extra_args = "--base-directory /data --output-directory=/mnt/g/out"
    targets = {t.kind: t for t in request_for(profile, catalog).targets}
    assert targets["base"].path == "/data" and targets["temp"].path == "/mnt/f/t/temp"
    assert targets["input"].path == "~/in" and not targets["input"].is_created   # in the home folder
    joined = cpu("B", 8189, comfy_dir="~/ComfyUI", extra_args="--input-directory=~/in")   # a folder called "~"
    assert {t.kind: t for t in request_for(joined, catalog).targets}["input"].path == "./~/in"
    assert targets["output"].path == "/mnt/g/out" and targets["custom_nodes"].path == "/data/custom_nodes"
    assert targets["user"].is_created
    profile.extra_args += " --user-directory /home/u/mine"      # ComfyUI does not start when it is missing
    targets = {t.kind: t for t in request_for(profile, catalog).targets}
    assert targets["user"].path == "/home/u/mine" and not targets["user"].is_created


def test_the_folders_of_a_windows_configuration(catalog):
    profile = cpu("W", 8188, comfy_dir="C:\\ComfyUI", backend="windows")
    profile.extra_args = "--output-directory F:\\out"
    request = request_for(profile, catalog)
    paths = {t.kind: t.path for t in request.targets}
    assert request.windows and paths["output"] == "F:\\out" and paths["temp"] == "temp"


def test_the_launch_script_is_not_changed_by_the_check(catalog):
    from rulz_comfy_launcher.command import launch_signature
    from rulz_comfy_launcher.model import Profile
    profile = Profile(name="A", port=8188, comfy_dir="~/ComfyUI", pre_commands="sudo mount /mnt/f")
    profile.options = {"--output-directory": OptionState(True, "/mnt/f/out")}
    request_for(profile, catalog)
    # The value of 2.4.0, before this check: a kept-running server is recognised by it.
    assert launch_signature(profile, catalog) == "e7dbf5034df7327f30f72e30edb64ba19d00dbcc"


def test_one_that_ends_while_the_question_is_open_is_checked_too(check):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r, drives, shown = check([a, b])
    inst = r.start(a)
    drives.state.update(A="unmounted", B="low")

    def ends_and_yes():
        inst.end(0)
        return True

    r.w._confirm = lambda title, text, ok: (shown.append((title, text)), ends_and_yes())[1]
    r.w._start_profiles([a, b])
    assert [title for title, _text in shown] == ["Start anyway?", "Cannot start"] and "Drive F:" in shown[1][1]
    assert states(r, a, b) == [State.STOPPED, State.STOPPED]


def test_the_preference_is_saved_and_clamped():
    assert Settings().low_space_gb == 20
    assert Settings.from_dict({"low_space_gb": 0}).low_space_gb == 0
    assert Settings.from_dict({"low_space_gb": -5}).low_space_gb == 0
    assert Settings.from_dict({"low_space_gb": 10 ** 9}).low_space_gb == 10000
    assert Settings.from_dict({"low_space_gb": "7"}).low_space_gb == 20
    assert Settings.from_dict(Settings(low_space_gb=55).to_dict()).low_space_gb == 55


def test_preferences_change_the_limit(check, monkeypatch):
    r, _drives, _shown = check([cpu("A", 8188)])
    dialog = main_window.PreferencesDialog(r.w.store.settings, r.w)
    assert dialog.low_space.value() == 20 and dialog.low_space.suffix() == " GB"
    dialog.low_space.setValue(0)
    assert dialog.low_space.text() == "Off"


# -- starts by hand -------------------------------------------------------------------
@pytest.mark.parametrize("how", ["button", "sidebar", "checked"])
def test_an_unmounted_drive_refuses_a_start_by_hand(check, how):
    a = cpu("A", 8188, checked=True)
    r, drives, shown = check([a])
    drives.state["A"] = "unmounted"
    {"button": r.w._start_current, "sidebar": lambda: r.w._on_row_action(a.id),
     "checked": r.w._start_checked}[how]()
    assert states(r, a) == [State.STOPPED]
    [(title, text)] = shown
    assert title == "Cannot start" and "A: Drive F: is not mounted in WSL" in text


@pytest.mark.parametrize("answer", [False, True])
def test_a_warning_is_asked_about(check, answer):
    a = cpu("A", 8188)
    r, drives, shown = check([a], [answer])
    drives.state["A"] = "low"
    r.w._start_current()
    assert [s[0] for s in shown] == ["Start anyway?"] and "A: Only 1.0 GB" in shown[0][1]
    assert states(r, a) == [State.STARTING if answer else State.STOPPED]
    assert len(drives.calls) == 1 and "Warning:" not in log_text(r, a)   # asked, so not logged again


def test_no_answer_starts(check):
    a = cpu("A", 8188)
    r, drives, shown = check([a])
    drives.state["A"] = "silent"
    r.w._start_current()
    assert states(r, a) == [State.STARTING] and shown == []


def test_one_box_and_one_reading_per_distro_for_a_batch(check):
    a, b, c = cpu("A", 8188, checked=True), cpu("B", 8189, checked=True, distro="Two"), cpu(
        "C", 8190, checked=True)
    r, drives, shown = check([a, b, c], [True])
    drives.state.update(A="low", B="low")
    r.w._start_checked()
    assert sorted(drives.calls) == [("", ["A", "C"]), ("Two", ["B"])]
    assert len(shown) == 1 and "A: Only" in shown[0][1] and "B: Only" in shown[0][1]
    assert r.manager.state(a.id) == State.STARTING and r.manager.state(b.id) == State.QUEUED


def test_the_state_is_checked_again_after_the_box_without_a_second_reading(check):
    a, b = cpu("A", 8188, checked=True), cpu("B", 8189, checked=True)
    r, drives, shown = check([a, b])
    drives.state.update(A="low", B="low")

    def start_b_meanwhile():
        assert r.manager.start(b, r.w.catalog_for(b))
        return True

    r.w._confirm = lambda title, text, ok: (shown.append((title, text)), start_b_meanwhile())[1]
    r.w._start_checked()
    assert states(r, a, b) == [State.STARTING, State.STARTING] and len(shown) == 1 and len(drives.calls) == 1


def test_off_means_no_free_space_warning(check):
    a = cpu("A", 8188)
    r, drives, shown = check([a], settings={"low_space_gb": 0})
    drives.state["A"] = "low"
    r.w._start_current()
    assert states(r, a) == [State.STARTING] and shown == []


# -- Restart --------------------------------------------------------------------------
def test_restart_click_is_refused_and_the_server_keeps_running(check):
    a = cpu("A", 8188)
    r, drives, shown = check([a])
    inst = r.start(a)
    drives.state["A"] = "unmounted"
    r.w._restart_current()
    assert shown[0][0] == "Cannot restart" and "Drive F:" in shown[0][1]
    assert inst.stops == 0 and r.looks == []


@pytest.mark.parametrize("answer", [False, True])
def test_restart_click_asks_once_and_reads_once(check, answer):
    a = cpu("A", 8188)
    r, drives, shown = check([a], [answer])
    inst = r.start(a)
    drives.state["A"] = "low"
    r.w._restart_current()
    if answer:
        r.looks[0].answer(IDLE)
    assert [s[0] for s in shown] == ["Restart anyway?"] and len(drives.calls) == 1
    assert inst.stops == int(answer)


def arm_restart(r, profile):
    inst = r.start(profile)
    r.read(profile, True)
    r.boxes.answers = [LATER]
    r.w._restart_current()
    return inst


@pytest.mark.parametrize("state", ["unmounted", "low", "silent", ""])
def test_a_deferred_restart_that_fires(check, state):
    a = cpu("A", 8188)
    r, drives, shown = check([a])
    inst = arm_restart(r, a)
    drives.state["A"] = state          # what changed while it rendered
    drives.calls.clear()
    r.finish_queue(a)
    r.looks[-1].answer(IDLE)
    assert shown == [] and len(drives.calls) == 1
    if state == "unmounted":
        assert inst.stops == 0 and r.manager.state(a.id) == State.RUNNING
        assert "was not restarted: Drive F: is not mounted" in log_text(r, a)
        return
    assert inst.stops == 1
    inst.end(0)
    r.manager._run_restart(a.id)
    assert r.manager.state(a.id) == State.STARTING
    assert ("Warning: Only 1.0 GB" in log_text(r, a)) == (state == "low")


@pytest.mark.parametrize("what", ["cancel", "stop", "end", "exit", "sign-out", "job"])
def test_a_deferred_restart_ignores_a_late_answer(check, qapp, monkeypatch, what):   # noqa: F811
    a = cpu("A", 8188)
    r, drives, _shown = check([a])
    inst = arm_restart(r, a)
    monkeypatch.setattr(drive_check, "spawn", REAL_SPAWN)
    drives.gate = threading.Event()
    r.finish_queue(a)
    assert r.looks == []               # the drives are read first, without blocking
    if what == "cancel":
        r.guard.cancel_by_user(a.id)
    elif what == "stop":
        r.manager.stop(a.id)
    elif what == "end":
        inst.end(0)
    elif what == "exit":
        r.w._begin_quit()
    elif what == "sign-out":
        r.w._on_commit_data()
    else:
        r.read(a, True)
    stops = inst.stops
    drives.gate.set()
    end = time.time() + 0.4
    while time.time() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert r.looks == [] and inst.stops == stops
    if what == "job":                  # it still restarts once that job is done
        r.finish_queue(a)
        pump(qapp, lambda: r.looks)
        r.looks[-1].answer(IDLE)
        assert inst.stops == stops + 1


def test_a_deferred_restart_fires_after_the_background_reading(check, qapp, monkeypatch):   # noqa: F811
    a = cpu("A", 8188)
    r, _drives, _shown = check([a])
    inst = arm_restart(r, a)
    monkeypatch.setattr(drive_check, "spawn", REAL_SPAWN)
    r.finish_queue(a)
    pump(qapp, lambda: r.looks)
    r.looks[-1].answer(IDLE)
    assert inst.stops == 1


# -- nobody watching ------------------------------------------------------------------
@pytest.mark.parametrize("source", [control.SOURCE_RCL, control.SOURCE_HTTP])
def test_commands_answer_with_the_refusal(check, source):
    a = cpu("A", 8188)
    r, drives, shown = check([a])
    drives.state["A"] = "unmounted"
    reply = control.handle(r.w, {"cmd": "start", "name": "A"}, source)
    assert reply["code"] == control.REFUSED and "Drive F: is not mounted" in reply["reasons"][0]
    assert shown == [] and states(r, a) == [State.STOPPED]


def test_a_command_logs_a_warning_and_starts(check):
    a = cpu("A", 8188)
    r, drives, shown = check([a])
    drives.state["A"] = "low"
    assert r.rcl("start", "A")["code"] == control.OK
    assert states(r, a) == [State.STARTING] and shown == []
    assert log_text(r, a).count("[launcher] Warning: Only 1.0 GB") == 1
    assert "A" not in r.w._pending_checks and r.w._pending_checks == {}


def test_sign_in_refuses_one_and_starts_the_rest(check):
    a, b, c = cpu("A", 8188, checked=True), cpu("B", 8189, checked=True, distro="Two"), cpu(
        "C", 8190, checked=True)
    r, drives, shown = check([a, b, c])
    drives.state.update(A="unmounted", B="low")
    r.w._autostart([a, b, c])
    assert sorted(drives.calls) == [("", ["A", "C"]), ("Two", ["B"])] and shown == []
    assert states(r, a, b, c) == [State.STOPPED, State.STARTING, State.QUEUED]
    assert "Not started at sign-in: A: Drive F:" in log_text(r, a)
    assert "Warning: Only" in log_text(r, b)


@pytest.mark.parametrize("state", ["unmounted", "low"])
def test_a_queued_start_is_checked_again(check, state):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r, drives, _shown = check([a, b])
    r.w.start_unattended([a, b], control.SOURCE_AUTOSTART)
    assert r.manager.state(b.id) == State.QUEUED
    drives.state["B"] = state
    r.manager._queue_timer.stop()
    r.manager._start_next()
    if state == "unmounted":
        assert r.manager.state(b.id) == State.STOPPED and "Not started: Drive" not in log_text(r, a)
        assert "Not started: B: Drive F: is not mounted" in log_text(r, b)
    else:
        assert r.manager.state(b.id) == State.STARTING and "Warning: Only" in log_text(r, b)


def crash(r, profile):
    inst = r.start(profile)
    inst.end(1)
    assert r.manager.state(profile.id) == State.QUEUED
    r.manager._queue_timer.stop()
    return inst


@pytest.mark.parametrize("state", ["unmounted", "low", "silent"])
def test_a_crash_restart(check, state):
    a = cpu("A", 8188, restart_on_crash=True)
    r, drives, shown = check([a])
    crash(r, a)
    drives.state["A"] = state
    r.manager._start_next()
    assert shown == []
    if state == "unmounted":
        assert r.manager.state(a.id) == State.FAILED
        assert "Not restarted: A: Drive F: is not mounted" in log_text(r, a)
        assert any(call[0] == "refused" for call in r.w.notifier.calls)
    else:
        assert r.manager.state(a.id) == State.STARTING
        assert ("Warning: Only" in log_text(r, a)) == (state == "low")


@pytest.mark.parametrize("what", ["stop", "stop-all", "exit", "sign-out", "manual"])
def test_a_crash_restart_ignores_a_late_answer(check, qapp, monkeypatch, what):   # noqa: F811
    a = cpu("A", 8188, restart_on_crash=True)
    r, drives, _shown = check([a])
    inst = crash(r, a)
    monkeypatch.setattr(drive_check, "spawn", REAL_SPAWN)
    drives.gate = threading.Event()
    started = time.monotonic()
    r.manager._start_next()
    assert time.monotonic() - started < 1 and r.manager.state(a.id) == State.QUEUED
    starts = []
    monkeypatch.setattr(r.manager, "_start_now", lambda *a, **k: starts.append(a) or True)
    if what == "stop":
        r.w._stop_current()
    elif what == "stop-all":
        r.manager.stop_all()
    elif what == "exit":
        r.w._begin_quit()
    elif what == "sign-out":
        r.w._on_commit_data()
    else:
        r.manager.stop(a.id)
        monkeypatch.undo()
        assert r.manager.start(a, r.w.catalog_for(a))
        monkeypatch.setattr(r.manager, "_start_now", lambda *a, **k: starts.append(a) or True)
    drives.gate.set()
    end = time.time() + 0.4
    while time.time() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert starts == [] and r.manager._preparing is None
    assert inst.state != State.STARTING or what == "manual"


def test_the_queue_goes_on_after_a_stopped_wait(check, qapp, monkeypatch):   # noqa: F811
    a, b = cpu("A", 8188, restart_on_crash=True), cpu("B", 8189, restart_on_crash=True)
    r, drives, _shown = check([a, b])
    first, second = r.start(a), r.start(b)
    first.end(1)
    second.end(1)
    r.manager._queue_timer.stop()
    r.manager.set_stagger_seconds(0)
    monkeypatch.setattr(drive_check, "spawn", REAL_SPAWN)
    drives.gate = threading.Event()
    r.manager._start_next()
    r.manager.stop(a.id)
    drives.gate.set()
    pump(qapp, lambda: r.manager.state(b.id) == State.STARTING)
    assert r.manager.state(a.id) in (State.STOPPED, State.FAILED)


def test_a_reading_that_never_answers_ends_at_the_limit(check, qapp, monkeypatch):   # noqa: F811
    a = cpu("A", 8188, restart_on_crash=True)
    r, drives, _shown = check([a])
    crash(r, a)
    monkeypatch.setattr(drive_check, "spawn", REAL_SPAWN)
    monkeypatch.setattr(drive_check, "UNATTENDED_LIMIT", 0.6)
    drives.gate = threading.Event()
    r.manager._start_next()
    pump(qapp, lambda: r.manager.state(a.id) == State.STARTING, 3)
    drives.gate.set()


def test_a_start_by_hand_waits_no_longer_than_the_limit(check, monkeypatch):
    a, b = cpu("A", 8188, checked=True), cpu("B", 8189, checked=True, distro="Two")
    r, drives, shown = check([a, b])
    monkeypatch.setattr(drive_check, "spawn", REAL_SPAWN)
    monkeypatch.setattr(drive_check, "MANUAL_LIMIT", 0.8)
    drives.gate = threading.Event()
    started = time.monotonic()
    r.w._start_checked()
    assert time.monotonic() - started < 1.5 and shown == []   # one limit for both distros
    assert r.manager.state(a.id) == State.STARTING
    drives.gate.set()
