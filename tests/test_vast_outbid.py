"""rulz_send.py: a machine that lost its bid is listed as exited but is still meant to run: it starts again by itself once
it has a GPU, and then it bills. Before 0.33.13 it counted as stopped, so its stop was dropped. Everything is a fake:
nothing here rents, starts or stops a machine."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vast"))
import rulz_market  # noqa: E402
from rulz_send import SendError  # noqa: E402

from test_vast_send import events, finish_run_and_reach_after, world  # noqa: E402,F401

OUTBID = {"status": "exited", "actual_status": "exited", "intended_status": "running", "billing": False}
UNKNOWN = {"status": "stopped", "actual_status": "", "intended_status": "stopped", "billing": False}
STOPPED = {"status": "exited", "actual_status": "exited", "intended_status": "stopped", "billing": False}
BACK = {"status": "running", "actual_status": "running", "billing": True}


def set_row(world, state):  # noqa: F811
    world.market.rows[1].update(state)
    world.machines["1"].down = not state["billing"]


def pending_stop(world):  # noqa: F811
    with world.mgr._edit() as data:
        data["pending_stops"].append({"instance": 1, "send": "x", "since": world.clock.t, "next": 0, "alerted": False,
                                      "created": world.clock.t, "asked": world.clock.t})


def ticks(world, n, seconds=60):  # noqa: F811
    for _ in range(n):
        world.tick(seconds)


@pytest.mark.parametrize("state,rests", [(OUTBID, False), (UNKNOWN, None), (STOPPED, True), (BACK, False)])
def test_at_rest(state, rests):
    assert rulz_market.at_rest({"intended_status": "running", **state}) is rests


@pytest.mark.parametrize("state", [OUTBID, UNKNOWN], ids=["outbid", "unknown"])
def test_a_pending_stop_waits_for_the_machine_and_stops_it_when_it_is_back(world, state):  # noqa: F811
    set_row(world, state)
    pending_stop(world)
    ticks(world, 5, 70)
    assert world.mgr._read()["pending_stops"] and not world.market.of("stop")
    set_row(world, BACK)
    ticks(world, 3, 70)
    assert world.market.of("stop") == [("stop", 1)] and not world.mgr._read()["pending_stops"]


def test_a_pending_stop_of_an_outbid_machine_is_made_after_30_minutes_and_does_not_say_that_it_bills(world):  # noqa: F811
    set_row(world, OUTBID)
    pending_stop(world)
    ticks(world, 40)
    assert world.market.of("stop") == [("stop", 1)] and world.market.rows[1]["intended_status"] == "stopped"
    (alert,) = events(world, "send_alert")
    assert "still bills" not in alert["error"] and "may start again" in alert["error"]


def test_a_pending_stop_of_a_stopped_machine_is_over(world):  # noqa: F811
    set_row(world, STOPPED)
    pending_stop(world)
    ticks(world, 2, 70)
    assert not world.mgr._read()["pending_stops"] and not world.market.of("stop")


@pytest.mark.parametrize("state", [OUTBID, UNKNOWN], ids=["outbid", "unknown"])
def test_a_stop_of_an_outbid_machine_is_sent(world, state):  # noqa: F811
    set_row(world, state)
    assert world.mgr._request_stop(1, ["x"], after_run=False) == "requested"
    assert world.market.of("stop") == [("stop", 1)]


def test_a_stop_of_a_stopped_machine_is_not_sent(world):  # noqa: F811
    set_row(world, STOPPED)
    assert world.mgr._request_stop(1, ["x"], after_run=False) == "already" and not world.market.of("stop")


@pytest.mark.parametrize("state,asked", [(OUTBID, 3), (UNKNOWN, 3)], ids=["outbid", "unknown"])
def test_a_followed_stop_goes_on_until_the_machine_is_really_stopped(world, state, asked):  # noqa: F811
    world.market.stop_works = False
    world.mgr._request_stop(1, [], after_run=False)
    set_row(world, state)
    ticks(world, 25)
    assert world.mgr._read_stops() and len(world.market.of("stop")) == asked
    (alert,) = events(world, "send_alert")
    assert "running" not in alert["error"] and "may bill again" in alert["error"]
    set_row(world, STOPPED)
    ticks(world, 3)
    assert not world.mgr._read_stops()


def test_a_finished_send_stops_a_machine_that_was_outbid_before_the_countdown_ended(world):  # noqa: F811
    send = world.create(after="stop")
    finish_run_and_reach_after(world, send["id"])
    set_row(world, OUTBID)
    world.tick()
    assert world.view(send["id"])["state"] != "done"
    ticks(world, 40)
    assert world.market.of("stop") == [("stop", 1)] and world.market.rows[1]["intended_status"] == "stopped"
    assert world.view(send["id"])["state"] == "done"
    (alert,) = events(world, "send_alert")
    assert "is running" not in alert["error"]


def test_a_finished_send_goes_on_when_its_outbid_machine_is_back(world):  # noqa: F811
    send = world.create(after="stop")
    finish_run_and_reach_after(world, send["id"])
    set_row(world, OUTBID)
    ticks(world, 5)
    set_row(world, BACK)
    done = world.run_to_end(send["id"])
    assert done["state"] == "done" and world.market.of("stop") == [("stop", 1)] and not events(world, "send_alert")


def test_a_send_that_leaves_its_machine_running_ends_when_it_is_outbid(world):  # noqa: F811
    send = world.create(after="leave")
    world.until(lambda: world.view(send["id"])["run"])
    world.finish_runs()
    world.tick()
    set_row(world, OUTBID)
    done = world.run_to_end(send["id"])
    assert done["state"] == "done" and "start again" in done["result"] and not world.market.of("stop")


def test_a_send_is_not_called_interrupted_while_vast_does_not_say(world):  # noqa: F811
    send = world.create(after="stop")
    world.until(lambda: world.view(send["id"])["step"] == "files")
    set_row(world, UNKNOWN)
    world.tick()
    assert world.view(send["id"])["state"] != "interrupted"


def test_retry_on_an_outbid_machine_does_not_call_it_stopped(world):  # noqa: F811
    send = world.create(after="leave")
    world.until(lambda: world.view(send["id"])["step"] == "files")
    world.mgr._fail(send["id"], "broken", stop=False)
    set_row(world, OUTBID)
    with pytest.raises(SendError, match="start again by itself"):
        world.mgr.retry(send["id"])
