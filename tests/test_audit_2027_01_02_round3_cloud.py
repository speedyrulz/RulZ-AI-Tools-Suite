"""The second review of 2027-01-02, rented machines: AutoStop over a restart of the WebUI, switching the watchdog off on
a full disk, a final Google Drive upload with a damaged google_drive.json, and what the pages say."""
import errno
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
import rulz_agent as agent  # noqa: E402
import rulz_drive as rd  # noqa: E402
import rulz_market as mk  # noqa: E402
import webui  # noqa: E402
from rulztrainer import machine  # noqa: E402

from test_drive_fleet import at_once, connected, google, to, world  # noqa: E402,F401  (fixtures)
from test_vast_watchdog import VastKey, agent_json, arm_with, install  # noqa: E402,F401

BOOT = 500_000.0


# ---------------------------------------------------------------- AutoStop: a stop that failed

@pytest.fixture
def rental(tmp_path, monkeypatch):
    """An instance whose start time (.boot) can change, and whose stop answers with .answer."""
    r = SimpleNamespace(boot=BOOT, answer=(False, "timed out"), calls=[], path=tmp_path / "_autostop.json")
    monkeypatch.setattr(machine, "booted", lambda: r.boot, raising=False)

    def webui_start():
        return machine.AutoStop(r.path, grace=10, stop=lambda: (r.calls.append(1), r.answer)[1])

    def failed():
        a = webui_start()
        a.arm(running=True)
        a.tick(False, 0, now=0)
        assert a.tick(False, 0, now=11)[0] is False
        return a
    r.webui_start, r.failed = webui_start, failed
    r.saved = lambda: json.loads(r.path.read_text(encoding="utf-8"))
    return r


@pytest.mark.parametrize("held", [{"waiting": 1}, {"waiting": 0, "testing": True}])
@pytest.mark.parametrize("boot", [BOOT, None])
def test_what_calls_a_retry_off_writes_the_switch_back_on(rental, held, boot):
    rental.boot = boot
    a = rental.failed()
    a.tick(False, now=20, **held)
    assert a.armed and rental.saved()["armed"] is True
    a.tick(True, 0, now=30)
    rental.boot = BOOT + 1000  # the instance itself restarted during the run: it is still on
    assert rental.webui_start().armed


def test_a_switch_that_could_not_be_written_back_is_written_at_a_later_look(rental, monkeypatch):
    a = rental.failed()
    with monkeypatch.context() as m:
        m.setattr(machine.os, "replace", lambda *a: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
        a.tick(True, 0, now=20)
    assert rental.saved()["armed"] is False
    a.tick(True, 0, now=30)
    assert rental.saved()["armed"] is True


def test_a_restarted_webui_goes_on_with_a_stop_that_failed(rental):
    rental.failed()
    rental.boot = BOOT + 1.0  # (the same start, read a little differently)
    a = rental.webui_start()
    assert a.armed and a.tick(False, 0, now=100) is None and len(rental.calls) == 1  # the grace time first
    assert rental.saved()["armed"] is False  # the first stop may still work: nothing for the next start
    assert a.tick(False, 0, now=111)[0] is False
    a = rental.webui_start()  # and once more
    rental.answer = (True, "sent")
    a.tick(False, 0, now=200)
    assert a.tick(False, 0, now=211) == (True, "sent") and len(rental.calls) == 3
    assert not a.armed and not rental.webui_start().armed


def test_a_restarted_webui_that_then_sees_a_run_has_the_switch_on_in_the_file(rental):
    rental.failed()
    a = rental.webui_start()
    a.tick(True, 0, now=100)
    rental.boot = BOOT + 1000
    assert rental.webui_start().armed


def test_a_webui_that_ends_while_the_stop_is_sent_goes_on_with_it(rental):
    a = rental.webui_start()
    a.stop = lambda: (_ for _ in ()).throw(KeyboardInterrupt)
    a.arm(running=True)
    a.tick(False, 0, now=0)
    with pytest.raises(KeyboardInterrupt):
        a.tick(False, 0, now=11)
    assert rental.webui_start().armed
    rental.boot = BOOT + 1000
    assert not rental.webui_start().armed


def test_an_instance_that_was_started_again_is_not_stopped(rental):
    rental.failed()
    rental.webui_start()  # (a restart in between changes nothing)
    rental.boot = BOOT + 1000
    a = rental.webui_start()
    assert not a.armed
    for now in (0, 100, 1000):
        assert a.tick(False, 0, now=now) is None
    assert len(rental.calls) == 1


@pytest.mark.parametrize("before, after", [(None, None), (None, BOOT), (BOOT, None)])
def test_without_a_start_time_a_restarted_webui_leaves_it_off(rental, before, after):
    rental.boot = before
    rental.failed()
    rental.boot = after
    assert not rental.webui_start().armed


@pytest.mark.parametrize("extra", [{}, {"retry_boot": None}, {"retry_boot": "soon"}, {"retry_boot": True}])
def test_a_file_without_a_usable_start_time_is_read_as_before(rental, extra):
    for armed in (False, True):
        rental.path.write_text(json.dumps({"armed": armed, "seen_running": False, "idle_since": None, "last": "x",
                                           **extra}), encoding="utf-8")
        a = rental.webui_start()
        assert a.armed is armed and a.state["seen_running"] is False


def test_switched_off_after_a_failed_stop_stays_off(rental):
    rental.failed().disarm()
    assert not rental.webui_start().armed
    rental.failed()
    rental.webui_start().disarm()
    assert not rental.webui_start().armed


def test_the_start_time_is_the_agents(monkeypatch):
    assert machine.booted() == agent.booted()
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert machine.booted() is None


# ---------------------------------------------------------------- the watchdog, switched off on a full disk

def full_disk(monkeypatch):
    def write(path, data):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(agent, "write_json", write)


def test_a_full_disk_does_not_keep_the_watchdog_from_being_ended(install, monkeypatch):  # noqa: F811
    arm_with(monkeypatch, VastKey(), [])
    agent_json("watchdog", "arm")
    path = install / "output" / "_watchdog" / "state.json"
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "pid": proc.pid, "created": None}),
                        encoding="utf-8")
        full_disk(monkeypatch)
        with pytest.raises(OSError, match="No space left"):  # the PC is told that it was not written
            agent_json("watchdog", "disarm")
        proc.wait(10)
    finally:
        proc.kill()
    assert agent.watchdog_block()["armed"] is False


@pytest.mark.parametrize("state", [None, "{", "[]"])
def test_a_full_disk_does_not_keep_supervisors_watchdog_from_being_ended(install, monkeypatch, state):  # noqa: F811
    calls = []
    monkeypatch.setattr(agent, "supervisorctl", lambda: ["supervisorctl"])
    monkeypatch.setattr(agent, "ctl_run", lambda ctl, *words: calls.append(words) or True)
    agent.WATCH_CONF.write_text("x", encoding="utf-8")
    if state is not None:
        (install / "output" / "_watchdog").mkdir()
        (install / "output" / "_watchdog" / "state.json").write_text(state, encoding="utf-8")
    full_disk(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        agent.watchdog_disarm()
    assert calls == [("stop", "rulz-watch"), ("reread",), ("update",)] and not agent.WATCH_CONF.exists()


def test_a_watchdog_that_cannot_be_armed_leaves_the_boot_timer_on_guard(tmp_path, monkeypatch, capsys):
    """Switched off on a full disk, then armed again before there is room: the watchdog is gone by then."""
    boot = tmp_path / "boot"
    boot.mkdir()
    (boot / "off").touch()
    monkeypatch.setattr(agent, "BOOT_DIR", boot)

    def full(minutes):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(agent, "watchdog_arm", full)
    with pytest.raises(OSError):
        agent.cmd_watchdog(SimpleNamespace(action="arm", idle_minutes=30))
    assert not (boot / "off").exists()


# ---------------------------------------------------------------- a damaged google_drive.json

def test_a_final_upload_waits_while_google_drive_json_is_damaged(world):  # noqa: F811
    to(world, loras="drive")
    world.fleet.set_download({"loras": "end", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a" * 50)
    path = world.fleet.drive.path
    path.write_text("{damaged", encoding="utf-8")
    world.finish(30)
    rec = world.rec(key)
    assert rec["drive_final"] and rec.get("drive_fails", 0) == 0 and rec["drive_wait"]["kind"] == "signed_out"
    assert rec["drive_error"] == rd.DAMAGED and not world.said("drive_failed")
    assert path.read_text(encoding="utf-8") == "{damaged"
    path.unlink()
    connected(world.google, rd.CONFIG)
    world.look(1900)
    rec = world.rec(key)
    assert rec["drive_done"] and "drive_error" not in rec
    assert world.there() == {"1/job1/a.safetensors": [b"a" * 50]}


# ---------------------------------------------------------------- what the pages say

def test_the_classic_banner_holds_for_a_run_that_ended_too():
    for st in ({"done": True, "stage": "finished"}, {"stage": "training"}, {"error": "x"}):
        side = webui.run_notices({**st, "side_job_error": "The final samples: out of memory"})["side"]
        assert side == ("The final samples: out of memory. The run itself was not stopped by this. "
                        "Details are in train.log.")


def test_prices_are_per_h_everywhere():
    for path in (Path(mk.__file__), REPO / "scripts" / "demo_vast.py", REPO / "docs" / "vast-send-contract.md"):
        assert "/hr" not in path.read_text(encoding="utf-8"), path.name
