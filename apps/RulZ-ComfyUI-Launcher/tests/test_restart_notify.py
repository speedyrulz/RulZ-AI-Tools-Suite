"""Settings fields, automatic restart after a crash, and tray notifications.

No wsl.exe is started: Instance.start is replaced by a fake that only sets state.
"""
from __future__ import annotations

import json

import pytest
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from rulz_comfy_launcher import instance as inst_mod
from rulz_comfy_launcher import notify as notify_mod
from rulz_comfy_launcher.command import (EXIT_NO_FOLDER, EXIT_NO_GPU, EXIT_NO_MAIN, EXIT_NO_PYTHON,
                                         EXIT_NO_SMI, EXIT_PORT_BUSY)
from rulz_comfy_launcher.instance import Instance, InstanceManager, State
from rulz_comfy_launcher.model import ConfigStore, Profile, Settings
from rulz_comfy_launcher.notify import Notifier
from rulz_comfy_launcher.options import Catalog


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


# -- model ---------------------------------------------------------------------
NEW_PROFILE_KEYS = ("restart_on_crash", "restart_max_tries", "restart_window_minutes", "log_to_file")
NEW_SETTINGS_KEYS = ("notify_ready", "notify_crash", "notify_stopped", "ram_warn_percent",
                     "ram_notify", "log_file_max_mb", "log_files_keep")


def test_defaults():
    p = Profile()
    assert (p.restart_on_crash, p.restart_max_tries, p.restart_window_minutes, p.log_to_file) == \
        (False, 3, 10, False)
    s = Settings()
    assert (s.notify_ready, s.notify_crash, s.notify_stopped) == (False, True, False)
    assert (s.ram_warn_percent, s.ram_notify, s.log_file_max_mb, s.log_files_keep) == (10, False, 20, 10)


def test_profile_round_trip_clone_snapshot():
    p = Profile(name="A")
    p.restart_on_crash, p.restart_max_tries, p.restart_window_minutes, p.log_to_file = True, 7, 30, True
    again = Profile.from_dict(p.to_dict())
    assert again.to_dict() == p.to_dict()
    assert p.clone("B").restart_max_tries == 7
    assert p.snapshot().restart_on_crash is True


def test_settings_round_trip():
    s = Settings(notify_ready=True, notify_crash=False, notify_stopped=True, ram_warn_percent=25,
                 ram_notify=True, log_file_max_mb=100, log_files_keep=40)
    assert Settings.from_dict(s.to_dict()).to_dict() == s.to_dict()


@pytest.mark.parametrize("raw,expected", [
    (0, 1), (-5, 1), (99, 20), (5, 5), (4.9, 4), ("7", 3), (True, 3), (None, 3),
    (float("nan"), 3), (float("inf"), 3), ([], 3)])
def test_profile_int_clamped_or_defaulted(raw, expected):
    assert Profile.from_dict({"restart_max_tries": raw}).restart_max_tries == expected


def test_profile_window_range_and_wrong_types():
    assert Profile.from_dict({"restart_window_minutes": 0}).restart_window_minutes == 1
    assert Profile.from_dict({"restart_window_minutes": 99999}).restart_window_minutes == 1440
    p = Profile.from_dict({"restart_on_crash": "yes", "log_to_file": 1})
    assert p.restart_on_crash is False and p.log_to_file is False


def test_settings_clamped_or_defaulted():
    s = Settings.from_dict({"ram_warn_percent": 80, "log_file_max_mb": 0, "log_files_keep": "x",
                            "notify_crash": "no", "notify_ready": 1, "ram_notify": None})
    assert (s.ram_warn_percent, s.log_file_max_mb, s.log_files_keep) == (50, 1, 10)
    assert s.notify_crash is True and s.notify_ready is False and s.ram_notify is False
    s = Settings.from_dict({"ram_warn_percent": 0, "log_file_max_mb": 9999, "log_files_keep": 0})
    assert (s.ram_warn_percent, s.log_file_max_mb, s.log_files_keep) == (1, 500, 1)


def test_old_config_loads_with_defaults_and_is_stable(tmp_path):
    new_p = Profile().to_dict()
    for key in NEW_PROFILE_KEYS:
        new_p.pop(key)
    new_s = Settings().to_dict()
    for key in NEW_SETTINGS_KEYS:
        new_s.pop(key)
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"version": 1, "settings": new_s, "profiles": [new_p]}), encoding="utf-8")
    store = ConfigStore(path)
    store.load()
    assert store.load_error == ""
    assert store.settings.notify_crash is True and store.settings.log_files_keep == 10
    assert store.profiles[0].restart_max_tries == 3 and store.profiles[0].restart_on_crash is False
    store.save()
    first = path.read_text(encoding="utf-8")
    again = ConfigStore(path)
    again.load()
    assert again.to_dict() == store.to_dict()
    again.save()
    assert path.read_text(encoding="utf-8") == first
    saved = json.loads(first)
    assert all(k in saved["profiles"][0] for k in NEW_PROFILE_KEYS)
    assert all(k in saved["settings"] for k in NEW_SETTINGS_KEYS)


# -- crash restart -------------------------------------------------------------
class Rig:
    def __init__(self, qapp, monkeypatch):
        self.started: list[tuple[str, str]] = []   # (profile id, profile name it was started with)
        self.clock = 1000.0
        rig = self

        def fake_start(inst, profile, catalog, stop_timeout=10):
            if inst.active:
                return False
            inst.profile = profile.snapshot()
            inst.catalog = catalog
            inst._stop_timeout_ms = stop_timeout * 1000
            inst._stop_requested = False
            inst.exit_code = None
            rig.started.append((profile.id, profile.name))
            inst._set_state(State.STARTING)
            return True

        monkeypatch.setattr(Instance, "start", fake_start)
        monkeypatch.setattr(inst_mod, "_now", lambda: rig.clock)
        self.mgr = InstanceManager()
        self.crashed, self.scheduled, self.refused, self.gave_up, self.logs = [], [], [], [], []
        self.mgr.crashed.connect(lambda i, c: self.crashed.append((i, c)))
        self.mgr.restart_scheduled.connect(lambda i, n, m: self.scheduled.append((i, n, m)))
        self.mgr.restart_refused.connect(lambda i, r: self.refused.append((i, r)))
        self.mgr.restart_gave_up.connect(lambda i, n: self.gave_up.append((i, n)))
        self.mgr.output.connect(lambda i, t: self.logs.append((i, t)))
        self.cat = Catalog()

    def profile(self, name="A", restart=True, tries=3, minutes=10) -> Profile:
        p = Profile(name=name)
        p.restart_on_crash, p.restart_max_tries, p.restart_window_minutes = restart, tries, minutes
        return p

    def run(self, p: Profile) -> None:
        self.mgr.start(p, self.cat)

    def crash(self, p: Profile, code: int = 137, requested: bool = False) -> None:
        inst = self.mgr.instance(p.id)
        inst.exit_code = code
        inst._stop_requested = requested
        inst._set_state(State.FAILED)

    def pump(self) -> None:
        """What the queue timer does when it fires."""
        self.mgr._queue_timer.stop()
        self.mgr._start_next()

    def log_text(self, pid: str) -> str:
        return "".join(t for i, t in self.logs if i == pid)


@pytest.fixture
def rig(qapp, monkeypatch):
    return Rig(qapp, monkeypatch)


def test_crash_then_restart(rig):
    p = rig.profile()
    rig.run(p)
    rig.crash(p, 137)
    assert rig.crashed == [(p.id, 137)]
    assert rig.scheduled == [(p.id, 1, 3)]
    assert rig.mgr.state(p.id) == State.QUEUED
    assert rig.mgr.is_busy(p.id)
    assert "ComfyUI crashed (exit code 137). Restarting in" in rig.log_text(p.id)
    assert "(try 1 of 3)." in rig.log_text(p.id)
    rig.pump()
    assert rig.started == [(p.id, "A")] * 2
    assert rig.mgr.state(p.id) == State.STARTING


def test_three_crashes_in_window_then_gave_up(rig):
    p = rig.profile(tries=3)
    rig.run(p)
    for n in range(3):
        rig.crash(p)
        assert rig.scheduled[-1] == (p.id, n + 1, 3)
        rig.clock += 30
        rig.pump()
    rig.crash(p)
    assert len(rig.scheduled) == 3
    assert rig.gave_up == [(p.id, 3)]
    assert rig.crashed.__len__() == 4
    assert rig.mgr.state(p.id) == State.FAILED
    assert "Gave up after 3 restarts in 10 minutes." in rig.log_text(p.id)
    assert len(rig.started) == 4


def test_old_restarts_leave_the_window(rig):
    p = rig.profile(tries=1, minutes=5)
    rig.run(p)
    rig.crash(p)
    rig.pump()
    rig.clock += 301
    rig.crash(p)
    assert len(rig.scheduled) == 2 and rig.gave_up == []


def test_restart_off_only_reports_the_crash(rig):
    p = rig.profile(restart=False)
    rig.run(p)
    rig.crash(p)
    assert rig.crashed == [(p.id, 137)]
    assert rig.scheduled == [] and rig.mgr.state(p.id) == State.FAILED


@pytest.mark.parametrize("code", [EXIT_NO_FOLDER, EXIT_NO_MAIN, EXIT_PORT_BUSY, EXIT_NO_SMI,
                                  EXIT_NO_GPU, EXIT_NO_PYTHON, -1])
def test_start_check_codes_never_restart(rig, code):
    p = rig.profile()
    rig.run(p)
    rig.crash(p, code)
    assert rig.crashed == [] and rig.scheduled == [] and rig.gave_up == []
    assert rig.mgr.state(p.id) == State.FAILED


def test_codes_just_outside_the_start_check_range_do_restart(rig):
    for code in (90, 97, 1):
        p = rig.profile(name=f"P{code}")
        rig.run(p)
        rig.crash(p, code)
        assert (p.id, code) in rig.crashed


def test_requested_stop_never_restarts(rig):
    p = rig.profile()
    rig.run(p)
    rig.crash(p, 137, requested=True)
    assert rig.crashed == [] and rig.scheduled == []


def test_clean_exit_never_restarts(rig):
    p = rig.profile()
    rig.run(p)
    inst = rig.mgr.instance(p.id)
    inst.exit_code = 0
    inst._set_state(State.STOPPED)
    assert rig.crashed == [] and rig.scheduled == []


def test_stop_during_the_wait_cancels(rig):
    p = rig.profile()
    rig.run(p)
    rig.crash(p)
    assert rig.mgr.state(p.id) == State.QUEUED
    rig.mgr.stop(p.id)
    assert rig.mgr.state(p.id) == State.FAILED
    rig.pump()
    assert len(rig.started) == 1


@pytest.mark.parametrize("how", ["force_stop", "stop_all", "force_stop_all"])
def test_other_stops_cancel_too(rig, how):
    p = rig.profile()
    rig.run(p)
    rig.crash(p)
    getattr(rig.mgr, how)(*([p.id] if how == "force_stop" else []))
    assert rig.mgr.state(p.id) == State.FAILED
    rig.pump()
    assert len(rig.started) == 1


def test_three_crashes_at_once_restart_one_at_a_time(rig):
    rig.mgr.set_stagger_seconds(5)
    ps = [rig.profile(name=n) for n in "ABC"]
    for p in ps:
        rig.run(p)
    for p in ps:
        rig.crash(p)
    assert len(rig.started) == 3                       # nothing restarted yet
    assert all(rig.mgr.state(p.id) == State.QUEUED for p in ps)
    assert rig.mgr._queue_timer.isActive()
    rig.mgr._queue_timer.stop()
    rig.mgr._start_next()
    assert len(rig.started) == 4 and rig.started[-1][0] == ps[0].id
    assert rig.mgr._queue_timer.isActive()             # the next one waits for the stagger
    assert rig.mgr._queue_timer.interval() == 5000
    assert [rig.mgr.state(p.id) for p in ps[1:]] == [State.QUEUED, State.QUEUED]
    rig.pump()
    rig.pump()
    assert [s[0] for s in rig.started[3:]] == [p.id for p in ps]


def test_unattended_check_refusal_blocks_and_keeps_the_try(rig):
    p = rig.profile()
    seen = []
    rig.mgr.set_unattended_check(lambda prof: (seen.append(prof.name), "not enough free memory")[1])
    rig.run(p)
    rig.crash(p)
    rig.pump()
    assert seen == ["A"]
    assert rig.refused == [(p.id, "not enough free memory")]
    assert len(rig.started) == 1 and rig.mgr.state(p.id) == State.FAILED
    assert "Not restarted: not enough free memory" in rig.log_text(p.id)
    # the refusal did not use up a try: three more restarts are still allowed
    rig.mgr.set_unattended_check(None)
    rig.run(p)
    rig.crash(p)
    assert rig.scheduled[-1] == (p.id, 1, 3)


def test_unattended_check_allows_with_none_and_errors_refuse(rig):
    p = rig.profile()
    rig.mgr.set_unattended_check(lambda prof: None)
    rig.run(p)
    rig.crash(p)
    rig.pump()
    assert len(rig.started) == 2
    q = rig.profile(name="Q")

    def boom(prof):
        raise RuntimeError("x")
    rig.mgr.set_unattended_check(boom)
    rig.run(q)
    rig.crash(q)
    rig.pump()
    assert len(rig.refused) == 1 and rig.mgr.state(q.id) == State.FAILED


def test_restart_uses_the_started_with_snapshot(rig):
    p = rig.profile(name="Before")
    rig.run(p)
    p.name = "After"
    p.port = 9999
    p.restart_on_crash = False                         # later edits must not matter
    rig.crash(p)
    rig.pump()
    assert rig.started[-1] == (p.id, "Before")
    assert rig.mgr.instance(p.id).profile.port == 8188


def test_manual_start_resets_the_count(rig):
    p = rig.profile(tries=1)
    rig.run(p)
    rig.crash(p)
    rig.pump()
    rig.crash(p)
    assert rig.gave_up == [(p.id, 1)]
    rig.run(p)                                         # the user starts it again
    rig.crash(p)
    assert len(rig.scheduled) == 2 and len(rig.gave_up) == 1


def test_manual_start_drops_a_pending_automatic_restart(rig):
    p = rig.profile()
    rig.run(p)
    rig.crash(p)
    rig.run(p)
    assert rig.mgr.state(p.id) == State.STARTING
    rig.pump()
    assert len(rig.started) == 2


def test_manual_restart_is_not_a_crash(rig):
    p = rig.profile()
    rig.run(p)
    rig.mgr.restart(p, rig.cat)                        # instance is active: stop, then start again
    inst = rig.mgr.instance(p.id)
    inst.exit_code = 137
    inst._set_state(State.FAILED)                      # the old process ends while the restart waits
    assert rig.crashed == [] and rig.scheduled == []


# -- notifier ------------------------------------------------------------------
class FakeTray:
    def __init__(self):
        self.messages = []

    def showMessage(self, title, text, icon, msecs):
        self.messages.append((title, text, icon, msecs))


@pytest.fixture
def clock(monkeypatch):
    box = {"t": 100.0}
    monkeypatch.setattr(notify_mod, "_clock", lambda: box["t"])
    return box


def make_notifier(qapp, **flags):
    tray = FakeTray()
    settings = Settings(**flags)
    return Notifier(tray, lambda: settings), tray, settings


def test_notifier_without_a_tray_does_nothing(qapp):
    n = Notifier(None, lambda: Settings(notify_ready=True))
    n.ready("A", "http://x")
    n.crashed("A", 1)


def test_notifier_defaults_only_crash_messages(qapp, clock):
    n, tray, _ = make_notifier(qapp)
    n.ready("A", "http://127.0.0.1:8188")
    n.stopped("A")
    n.ram_low(1.0, 16.0)
    assert tray.messages == []
    n.crashed("A", 137)
    n.restarting("A", 1, 3)
    n.gave_up("A", 3)
    n.refused("A", "low memory")
    assert len(tray.messages) == 4


def test_notifier_each_setting_gates_its_messages(qapp, clock):
    n, tray, s = make_notifier(qapp, notify_ready=True, notify_crash=False, notify_stopped=True)
    n.ready("A", "http://127.0.0.1:8188")
    n.stopped("A")
    n.crashed("A", 1)
    n.restarting("A", 1, 3)
    n.gave_up("A", 3)
    n.refused("A", "r")
    n.ram_low(1.0, 16.0)
    assert [m[1] for m in tray.messages] == ["A is ready at http://127.0.0.1:8188.", "A has stopped."]
    s.ram_notify = True
    n.ram_low(1.0, 16.0)
    assert len(tray.messages) == 3 and "1.0 GB of 16.0 GB" in tray.messages[-1][1]


def test_notifier_not_responding_and_idle_follow_their_settings(qapp, clock):
    n, tray, s = make_notifier(qapp, notify_crash=False, notify_stopped=False)
    n.not_responding("A")
    n.idle_stopping("A")
    assert tray.messages == []
    s.notify_crash = True
    s.notify_stopped = True
    n.not_responding("A")
    n.idle_stopping("A")
    warn, info = QSystemTrayIcon.MessageIcon.Warning, QSystemTrayIcon.MessageIcon.Information
    assert [(m[1], m[2]) for m in tray.messages] == [
        ("A is not answering. It may be loading a model, or stuck.", warn),
        ("A is idle and stops in 1 minute unless a job starts.", info)]


def test_notifier_icons(qapp, clock):
    n, tray, _ = make_notifier(qapp, notify_ready=True, notify_stopped=True, ram_notify=True)
    warn, info = QSystemTrayIcon.MessageIcon.Warning, QSystemTrayIcon.MessageIcon.Information
    n.ready("A", "u")
    n.stopped("A")
    n.restarting("A", 1, 3)
    n.crashed("A", 1)
    n.gave_up("A", 3)
    n.refused("A", "r")
    n.ram_low(1.0, 8.0)
    assert [m[2] for m in tray.messages] == [info, info, info, warn, warn, warn, warn]


def test_notifier_same_message_not_repeated_within_60_seconds(qapp, clock):
    n, tray, _ = make_notifier(qapp)
    n.crashed("A", 137)
    clock["t"] += 59
    n.crashed("A", 137)
    assert len(tray.messages) == 1
    n.crashed("A", 139)                                # different text is shown
    n.crashed("B", 137)
    assert len(tray.messages) == 3
    clock["t"] += 2                                    # 61 s after the first one
    n.crashed("A", 137)
    assert len(tray.messages) == 4
