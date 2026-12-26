"""A machine whose hour limit was reached and that is started again (docs/vast-send-contract.md section 15): it runs for 30
minutes, to save files, and takes no new work. The real program on a fake machine, and the real Market and manager over
a fake vast.ai. Nothing here rents or opens a connection."""
import json
import os
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_agent  # noqa: E402
import rulz_boot as boot  # noqa: E402
import rulz_fleet  # noqa: E402
import rulz_send as rs  # noqa: E402
import test_vast_cap as tc  # noqa: E402
import test_vast_ending as te  # noqa: E402
import test_vast_flow as tf  # noqa: E402
from test_vast_boot_timer import HOUR, LOOK  # noqa: E402

KEY, Killed, CAP = tf.KEY, te.Killed, tc.CAP
asked, held, settled = te.asked, te.held, te.settled
box, nothing_real, real = tc.box, tf.nothing_real, tf.real  # (fixtures)
WINDOW, MINUTE = 60 * boot.CAP_WINDOW, 60


def limit_reached(box):
    """The machine reached its limit in its first start, and rests."""
    box.arm()
    box.run(60 * box.cap - LOOK)
    tc.ends(box)
    assert box.state["phase"] == "stopping"
    box.vast.asked.clear()


def window(box, limit=WINDOW + 2 * LOOK):
    """Runs on to the next stop; the seconds since now."""
    start = box.t
    while not box.vast.stops and box.t - start < WINDOW - 5 * MINUTE:  # (fewer looks: the tests are to be fast)
        box.clock.t += MINUTE
        box.timer.tick()
    while not box.vast.stops:
        assert box.t - start <= limit, "the machine did not stop itself"
        box.clock.t += LOOK
        box.timer.tick()
    return box.vast.stops[0] - start


# ---------------------------------------------------------------- the program on the machine


def test_every_new_start_gives_half_an_hour_and_says_so(box):
    limit_reached(box)
    for n in range(4):
        box.restart(off_for=HOUR, new_host=n % 2 == 1)
        said = box.contact()
        assert boot.cap_reached(said) and boot.cap_window(said)
        assert boot.cap_ends_at(said, box.t) == box.t + WINDOW
        assert boot.cap_check(said, CAP)[0] == "bad"  # (never good enough for a workflow's first contact)
        assert WINDOW <= window(box) <= WINDOW + LOOK
        assert box.state["phase"] == "stopping" and not boot.cap_window(boot.timer_state(dict(box.state, alive=True)))
        box.vast.asked.clear()


def test_the_start_in_which_the_limit_is_reached_gets_none(box):
    box.arm()
    box.vast.put = 401
    tc.ends(box)
    for _ in range(3):  # the program dies and starts again while the stop is refused
        count = len(box.vast.stops)
        box.clock.t += LOOK
        box.start_program()
        assert len(box.vast.stops) == count + 1 and not boot.cap_window(boot.timer_state(dict(box.state, alive=True)))


def test_a_machine_that_was_stopped_with_two_minutes_left_gets_it_too(box):
    box.arm()
    box.run(CAP * 60 - 100)
    assert box.vast.stops == []
    box.restart(off_for=HOUR)  # (the new start counts for two minutes)
    assert boot.cap_window(box.contact()) and window(box) <= WINDOW + LOOK


@pytest.mark.parametrize("what", ["off", "standby", "run", "contact", "forward", "back", "program", "all"])
def test_nothing_but_a_new_start_makes_it_longer(box, what):
    limit_reached(box)
    box.restart(off_for=HOUR)
    began = box.monotonic()
    if what in ("off", "all"):
        box.touch("off")
    if what in ("standby", "all"):
        box.arm()
    if what in ("run", "all"):
        box.start_run()
    while not box.vast.stops:
        assert box.monotonic() - began <= WINDOW + 2 * LOOK, "the machine did not stop itself"
        box.clock.t += LOOK
        if what in ("contact", "all"):
            box.contact()
        if what in ("forward", "back"):
            box.set_clock(3 * HOUR if what == "forward" else -3 * HOUR)
        if what in ("program", "all"):
            box.start_program()
        else:
            box.timer.tick()
    assert WINDOW <= box.monotonic() - began


def test_a_refused_stop_at_its_end_is_asked_again(box):
    limit_reached(box)
    box.restart(off_for=HOUR)
    box.vast.put = 401
    window(box)
    box.run(300, every=LOOK)
    assert len(box.vast.stops) == 6 and box.state["last"] == "Stop failed: 401"


class Files:
    """The program's writes, counted; the `at`-th one ends the program before it is done, or half done."""

    def __init__(self, at, half=False, full=False):
        self.at, self.half, self.full, self.count = at, half, full, 0

    def step(self):
        self.count += 1
        if self.count == self.at:
            raise Killed

    def patch(self, module):
        files = self

        class Out:
            def __init__(self, path, mode):
                self.file = open(path, mode)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.file.close()

            def write(self, text):
                if files.half and files.count + 1 == files.at:
                    self.file.write(text[:len(text) // 3])
                files.step()
                self.file.write(text)

            def __getattr__(self, name):
                return getattr(self.file, name)

        def opened(path, mode="r", **kw):
            if mode == "r":
                return open(path, mode, **kw)
            if files.full and mode == "w":
                raise OSError(28, "No space left on device")
            files.step()  # (before a "w" empties the file)
            return Out(path, mode)

        def replace(a, b):
            files.step()
            os.replace(a, b)
        shim = types.SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if not k.startswith("__")})
        shim.replace = replace
        module.open, module.os = opened, shim


@pytest.mark.parametrize("full", [False, True], ids=["", "full disk"])
@pytest.mark.parametrize("half", [False, True], ids=["before", "half done"])
def test_a_kill_at_every_write_neither_renews_nor_loses_it(tmp_path, half, full):
    at, done = 0, False
    while not done:
        at += 1
        box = tc.CapBox(tmp_path / str(at), cap=2)
        limit_reached(box)
        box.clock.t += HOUR
        files = Files(at, half, full)
        box.patch = files.patch
        began, killed = box.t, False
        try:
            box.start_container()
            while box.t < began + 10 * MINUTE and files.count < at:
                box.clock.t += LOOK
                box.timer.tick()
        except Killed:
            killed = True
        box.patch = lambda module: None
        if killed:
            box.clock.t += LOOK  # the loop starts it again
            box.start_program()
        assert boot.cap_window(boot.timer_state(dict(box.state, alive=True))), at
        window(box)
        ran = box.t - began
        assert WINDOW - tc.LOST <= ran <= WINDOW + 2 * LOOK, (at, ran)
        assert killed
        done = at >= 24  # (three looks and more)


@pytest.mark.parametrize("both", [False, True])
def test_a_count_that_cannot_be_read_in_the_middle_of_it(box, both):
    limit_reached(box)
    box.restart(off_for=HOUR)
    began = box.t
    box.run(20 * MINUTE)
    (box.folder / "ran").write_text("{")
    if both:
        (box.folder / "state.json").write_text("")
    box.clock.t += 5 * MINUTE  # (the program was down)
    box.start_program()
    window(box)
    if both:  # nobody knows how much was left: half an hour from here, and nothing more
        assert box.t - began <= 25 * MINUTE + WINDOW + LOOK
    else:
        assert box.t - began <= WINDOW + LOOK


def test_a_machine_that_cannot_tell_its_starts_apart_gets_none(box):
    limit_reached(box)
    box.clock.t += HOUR
    (box.proc / "1" / "stat").unlink()
    box.start_program()
    assert len(box.vast.stops) == 1


def test_a_start_that_cannot_be_told_for_a_moment_gives_no_new_time_and_takes_none(box):
    """The host's boot id is not there for one read: that says nothing about a new start, nor does the next one."""
    limit_reached(box)
    box.restart(off_for=HOUR)
    began, boot_id = box.t, box.proc / "sys" / "kernel" / "random" / "boot_id"
    text = boot_id.read_text()
    for there in (False, True):
        box.run(5 * MINUTE)
        boot_id.write_text(text) if there else boot_id.unlink()
        box.start_program()
        assert box.vast.stops == [] and boot.cap_ends_at(dict(box.state), box.t) <= began + WINDOW
    window(box)
    assert WINDOW - 2 * tc.LOST - LOOK <= box.t - began <= WINDOW + LOOK
    box.vast.asked.clear()
    box.restart(off_for=HOUR)  # (a start that can be told again)
    assert WINDOW <= window(box) <= WINDOW + LOOK


def test_the_state_goes_through_any_shells_echo(box):
    """dash's echo writes a backslash-n out as a line break: the PC would read half an answer, and no limit in it."""
    text = (box.folder / "state.json").read_text()
    assert json.loads(text)["key"] and "\\" not in text
    assert boot.cap_check(boot.parse_answer(f"RULZ_BOOT 1 1 {text}\n"), CAP) == ("ok", "")


def test_the_program_and_this_pc_agree_on_its_length_and_old_answers_read_as_before():
    assert f"self.ran + {WINDOW}\n" in boot.cap_program()
    old = boot.timer_state({"alive": True, "phase": "waiting", "cap": 150, "ran": 60})
    assert old["end"] is None and boot.cap_ends_at(old, 0) == 150 * 60 - 60 and not boot.cap_reached(old)
    assert not boot.cap_reached(None) and not boot.cap_window(boot.timer_state({"alive": True}))


# ---------------------------------------------------------------- what the machine refuses


def test_the_machine_itself_refuses_a_run_a_test_and_a_resumed_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(rulz_agent, "BOOT_DIR", tmp_path)
    state = tmp_path / "state.json"
    calls = [lambda: rulz_agent.cmd_start(types.SimpleNamespace()),
             lambda: rulz_agent.cmd_test_start(types.SimpleNamespace()),
             lambda: rulz_agent.cmd_queue(types.SimpleNamespace(action="resume", id=None))]
    monkeypatch.setattr(rulz_agent, "SENT_CONFIG", "e30=")  # {}
    monkeypatch.setattr(rulz_agent, "queue", lambda: types.SimpleNamespace(set_paused=lambda x: None))
    monkeypatch.setattr(rulz_agent, "queue_view", lambda: {})
    state.write_text(json.dumps({"cap": 150, "ran": 9000, "end": 10800}))
    for call in calls:
        with pytest.raises(rulz_agent.Refused, match="used up its hour limit"):
            call()
    assert rulz_agent.cmd_queue(types.SimpleNamespace(action="pause", id=None)) == 0
    for text in (json.dumps({"cap": 150, "ran": 8999}), json.dumps({"minutes": 60}), "[]", ""):
        state.write_text(text)
        rulz_agent.refuse_past_limit()
    state.unlink()
    rulz_agent.refuse_past_limit()


# ---------------------------------------------------------------- this PC


def machine(real):
    return real.machines["555"]


def used_up(real, looks=True):
    """The held machine reached its limit and stopped itself. looks=False: this PC was off meanwhile."""
    sid = held(real)

    def rest():
        real.vast.instances[555].update(actual_status="exited", intended_status="stopped")
        machine(real).down = True
    machine(real).box.vast.on_put = rest
    if looks:
        real.pass_time(8 * HOUR)
        real.until(lambda: machine(real).down, limit=200)
        real.ticks(3)
    else:
        real.pass_time(9 * HOUR)
    assert machine(real).down
    machine(real).box.vast.asked.clear()
    return sid


def press_start(real):
    """The Start button."""
    assert real.market.start(555)["started"]
    machine(real).down = False
    machine(real).box.start_container()
    real.mgr.clear_stop(555)


def starts(real):
    return len([c for c in real.vast.of("PUT", "instances/555") if "running" in str(c)])


@pytest.mark.parametrize("looks", [True, False], ids=["", "this PC was off"])
def test_the_app_shows_the_right_time_and_keeps_its_hands_off(real, looks):
    used_up(real, looks)
    real.ticks(2)
    for n in range(2):
        press_start(real)
        began = real.clock.t
        real.ticks(3)
        rental = real.mgr.rental(KEY)
        assert abs(rental["timerEndsAt"] / 1000 - began - WINDOW) <= 60 and rental["state"] == "running"
        assert not rental["held"] and flow_of(real)["spent"]
        real.until(lambda: machine(real).down, limit=80)
        assert WINDOW - MINUTE <= real.clock.t - began <= WINDOW + 2 * MINUTE
        real.ticks(2)
        assert real.mgr.rental(KEY)["state"] == "stopped" and starts(real) == n + 1 and asked(real) == (0, 0)


def flow_of(real):
    return real.mgr._flow_send(KEY)["flow"]


def test_a_machine_started_on_vast_ais_own_site_is_not_shown_as_held(real):
    """Nothing told this app of that start, so the workflow still has it, but nothing can be done there any more."""
    used_up(real)
    real.vast.instances[555].update(actual_status="running", intended_status="running")
    machine(real).down = False
    machine(real).box.start_container()
    real.ticks(3)
    rental = real.mgr.rental(KEY)
    assert real.mgr._held(555) and rental["state"] == "running" and not rental["held"] and asked(real) == (0, 0)


def test_the_start_dialog_can_ask_whether_its_hours_are_used_up(real):
    used_up(real)
    assert real.mgr.past_limit(555) and not real.mgr.past_limit(556)  # (at rest: the dialog is shown before the start)
    press_start(real)
    real.ticks(3)
    assert real.mgr.past_limit(555)


def test_the_start_dialog_says_nothing_of_it_while_hours_are_left(real):
    held(real)
    assert not real.mgr.past_limit(555)
    real.vast.instances[555].update(actual_status="exited", intended_status="stopped")
    real.pass_time(5 * MINUTE)
    real.ticks(3)
    assert flow_of(real)["left"] and not real.mgr.past_limit(555)


def test_nothing_starts_it_but_the_user(real):
    """This app saw that the limit is used up, so it refuses a send there too. When it could not know, it only warns:
    test_a_limit_that_was_reached_while_the_app_was_closed_is_only_warned_of (test_vast_ending_doubts.py)."""
    used_up(real)
    before = starts(real)
    with real.fleet.edit() as st:  # (a run that waits for any machine)
        st["queue"]["waiting"].append({"id": "q1", "job": "waits", "config": {}, "instance": None})
    for then in ("delete", "stop"):
        real.end(then)
    real.restart()
    real.ticks(20)
    with pytest.raises(rs.SendError, match="no time is left"):
        hand(real, start=True)
    real.ticks(5)
    assert starts(real) == before and machine(real).down
    assert real.fleet.read()["queue"]["waiting"]


def hand(real, **kw):
    real.vast.instances[555]["image_uuid"] = "example/rulztrainer:latest"
    return real.mgr.create("mine", dict(real.config(), job_name="mine"), real.root, instance=555, **kw)


def test_no_new_work_goes_to_it_while_it_runs(real):
    used_up(real)
    press_start(real)
    real.ticks(2)
    with pytest.raises(rs.SendError, match="no time is left"):
        hand(real)
    with pytest.raises(rs.SendError, match="used up its hour limit"):
        real.mgr.add_test(KEY, "a-test")
    row = next(r for r in real.mgr.instances() if r["id"] == 555)
    assert not row["selectable"] and "hour limit" in row["reason"]
    snap = real.mgr._look(555, fresh=True)
    inst = dict(real.fleet.read()["instances"]["555"], settled=0)
    inst.pop("reserved", None)
    assert rulz_fleet.past_limit(snap) and not real.fleet.idle(inst, snap)
    free = dict(snap, boot_timer=dict(snap["boot_timer"], ran=0))
    assert real.fleet.idle(inst, free)  # (nothing else is in the way)
    looks = real.fleet.snapshots
    real.fleet.snapshots = lambda: {**looks(), "555": snap}
    with pytest.raises(rulz_fleet.Refused, match="used up its hour limit"):
        real.fleet.enqueue(entries=[{"id": "q2", "job": "waits", "config": {}, "instance": 555}])
    assert real.fleet.read()["queue"]["waiting"] == [] and starts(real) == 1


def test_a_send_that_was_on_it_ends_and_does_not_stop_it(real):
    """A send made by hand whose machine reached the limit, and that the user starts again for the files."""
    used_up(real)
    real.end("stop")
    with real.mgr._edit() as data:
        old = data["sends"][0]
        data["sends"].append({**{k: v for k, v in json.loads(json.dumps(old)).items() if k != "flow"}, "id": "other",
                              "job": "mine", "after": "stop", "state": "interrupted", "step": "run", "started": True,
                              "queued": real.clock.t, "created": real.clock.t})
    press_start(real)
    real.ticks(3)
    send = real.mgr.get("other")
    assert send["state"] == "failed" and "hour limit" in send["error"] and "to save its files" in send["error"]
    with pytest.raises(rs.SendError, match="used up its hour limit"):
        real.mgr.retry("other")
    real.ticks(10)
    assert not machine(real).down and asked(real) == (0, 0)


def test_a_workflows_send_that_failed_by_the_limit_leaves_it_to_the_user(real):
    """The machine was started on vast.ai's own site before this app saw that the limit was reached."""
    sid = real.go("hold")
    real.until(lambda: real.step(sid) == "run")
    machine(real).box.vast.on_put = lambda: setattr(machine(real), "down", True)
    real.pass_time(9 * HOUR)
    assert machine(real).down
    machine(real).running, machine(real).down = None, False
    machine(real).box.start_container()
    end = settled(real)
    assert real.view(sid)["state"] == "failed" and "hour limit" in real.view(sid)["error"]
    assert end["state"] == "done" and "stops itself" in end["text"] and asked(real) == (0, 0)
    real.until(lambda: machine(real).down, limit=80)


@pytest.mark.parametrize("then", ["delete", "stop", "delete-anyway"])
def test_every_ending_works_in_it(real, then):
    used_up(real)
    machine(real).out["t1/late.bin"] = b"x" * 9  # (what the fake download writes)
    end = real.end("delete")
    assert end["state"] == "failed" and "stopped" in end["text"] and starts(real) == 0
    press_start(real)
    real.ticks(1)
    end = real.end(then, confirm=555)
    assert end["state"] == "done", end
    assert asked(real) == ((0, 1) if then == "stop" else (1, 0))
    if then == "delete":
        run = real.mgr._run_of(real.mgr._raw(real.mgr.sends()[0]["id"]))
        assert (real.fleet.pull_folder(run) / "late.bin").read_bytes() == b"x" * 9
        assert end["rental"]["state"] == "deleted"
