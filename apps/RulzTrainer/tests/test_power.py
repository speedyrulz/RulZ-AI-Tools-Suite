"""After-queue actions: the commands per platform, the dry run (nothing is ever run here), the blockers, settings."""
import json

from rulztrainer import power as P


def test_actions_and_labels():
    assert P.ACTIONS == ("nothing", "sleep", "hibernate", "shutdown", "command")
    assert set(P.LABELS) == set(P.ACTIONS)


def test_command_for_windows():
    assert P.command_for("shutdown", "win32") == ["shutdown", "/s", "/t", "0"]
    assert P.command_for("hibernate", "win32") == ["shutdown", "/h"]
    sleep = P.command_for("sleep", "win32")
    assert sleep[0] == "powershell" and "Add-Type -AssemblyName System.Windows.Forms" in sleep[-1]
    assert "SetSuspendState('Suspend', $false, $false)" in sleep[-1]


def test_command_for_linux():
    assert P.command_for("sleep", "linux") == ["systemctl", "suspend"]
    assert P.command_for("hibernate", "linux") == ["systemctl", "hibernate"]
    assert P.command_for("shutdown", "linux") == ["systemctl", "poweroff"]


def test_command_for_nothing_command_and_unknown():
    for plat in ("win32", "linux"):
        for a in ("nothing", "command", "bogus"):
            assert P.command_for(a, plat) is None


def test_dry_run_runs_nothing(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not run")

    monkeypatch.setattr(P.subprocess, "Popen", boom)
    ok, what = P.run("shutdown", dry_run=True, platform="linux")
    assert ok and what == "dry run: systemctl poweroff"
    ok, what = P.run("command", "echo hi", dry_run=True)
    assert ok and what == "dry run: echo hi"
    assert P.run("command", "  ", dry_run=True)[0] is False
    assert P.run("nothing", dry_run=True)[0] is False


def test_dry_run_default_comes_from_the_environment(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not run")

    monkeypatch.setattr(P.subprocess, "Popen", boom)
    monkeypatch.setenv("RULZ_POWER_DRY_RUN", "1")
    assert P.run("hibernate", platform="win32") == (True, "dry run: shutdown /h")


def test_real_run_goes_through_popen(monkeypatch):
    calls = []
    monkeypatch.setattr(P.subprocess, "Popen", lambda *a, **k: calls.append((a, k)))
    monkeypatch.delenv("RULZ_POWER_DRY_RUN", raising=False)
    assert P.run("sleep", dry_run=False, platform="linux")[0]
    assert calls[0][0][0] == ["systemctl", "suspend"]
    assert P.run("command", "my script.bat", dry_run=False)[0]
    assert calls[1][0][0] == "my script.bat" and calls[1][1]["shell"] is True


def test_run_failing_to_start_does_not_raise(monkeypatch):
    def fail(*a, **k):
        raise FileNotFoundError("nope")

    monkeypatch.setattr(P.subprocess, "Popen", fail)
    ok, what = P.run("shutdown", dry_run=False, platform="linux")
    assert not ok and "did not start" in what
    assert not P.run("command", "x", dry_run=False)[0]


def test_blockers():
    assert P.blockers() == []
    assert P.blockers(run_active=True) == ["a run is still running"]
    assert P.blockers(waiting=1) == ["1 run is waiting in the queue"]
    assert P.blockers(auto_tests=1) == ["1 automatic LoRA test is waiting to start"]
    assert P.blockers(auto_tests=2) == ["2 automatic LoRA tests are waiting to start"]
    assert P.blockers(waiting=3) == ["3 runs are waiting in the queue"]
    got = P.blockers(lora_test=True, fleet_runs=2, fleet_waiting=1, sends=1, downloads=1, remote_render=True)
    assert len(got) == 6 and "a LoRA test is running" in got and "rendering on this PC is running" in got
    assert "2 vast.ai runs are active" in got


def test_settings_round_trip_keeps_other_keys(tmp_path):
    f = tmp_path / ".rulz_settings.json"
    f.write_text(json.dumps({"notify": {"channels": []}, "comfy_loras": "D:\\l"}), encoding="utf-8")
    assert P.load(f) == {"action": "nothing", "command": ""}
    P.save(f, {"action": "sleep", "command": "x"})
    assert P.load(f) == {"action": "sleep", "command": "x"}
    data = json.loads(f.read_text(encoding="utf-8"))
    assert data["notify"] == {"channels": []} and data["comfy_loras"] == "D:\\l"
    P.save(f, {"action": "bogus"})
    assert P.load(f)["action"] == "nothing"
    assert P.load(tmp_path / "missing.json") == {"action": "nothing", "command": ""}


# ---- the one-shot countdown

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(action="shutdown", command=""):
    clock, saved = Clock(), []
    aq = P.AfterQueue(now=clock, save=lambda a, c: saved.append((a, c)))
    aq.configure(action, command)
    return aq, clock, saved


def test_nothing_set_starts_no_countdown():
    aq, _, _ = make("nothing")
    assert aq.on_queue_empty() is None and not aq.counting() and aq.seconds_left() is None


def test_countdown_runs_down_and_fires_once_then_resets():
    aq, clock, saved = make("shutdown")
    assert aq.on_queue_empty() == "The PC will shut down in 60 s"
    assert aq.on_queue_empty() is None  # already counting
    assert aq.seconds_left() == 60 and not aq.due()
    clock.t += 59.5
    assert aq.seconds_left() == 1 and not aq.due()
    clock.t += 1
    assert aq.due()
    status, what = aq.finish([], dry_run=True, platform="linux")
    assert (status, what) == ("done", "dry run: systemctl poweroff")
    assert aq.action == "nothing" and not aq.counting() and saved == [("nothing", "")]
    assert "doing it" in aq.take_notice() and aq.take_notice() == ""


def test_blocked_countdown_does_nothing_and_says_why(monkeypatch):
    monkeypatch.setattr(P.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    aq, clock, saved = make("sleep")
    aq.on_queue_empty()
    clock.t += 61
    status, text = aq.finish(["a run is still running"], dry_run=False)
    assert status == "blocked" and "a run is still running" in text
    assert aq.action == "nothing" and saved == [("nothing", "")]
    assert "still running" in aq.take_notice()


def test_cancel_resets_and_a_second_cancel_does_nothing():
    aq, _, saved = make("hibernate")
    assert aq.cancel() is False  # nothing counting yet
    aq.on_queue_empty()
    assert aq.cancel("Cancelled") is True
    assert aq.action == "nothing" and not aq.counting() and saved == [("nothing", "")]
    assert aq.take_notice() == "Cancelled"


def test_user_command_through_the_countdown_in_dry_run():
    aq, clock, _ = make("command", "echo done")
    assert aq.on_queue_empty() == "The PC will run your command in 60 s"
    clock.t += 60
    assert aq.finish([], dry_run=True) == ("done", "dry run: echo done")


def test_choosing_nothing_ends_a_countdown():
    aq, _, _ = make("sleep")
    aq.on_queue_empty()
    aq.configure("nothing")
    assert not aq.counting()
