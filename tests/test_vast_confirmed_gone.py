"""rulz_send.py: a machine that vast.ai's list leaves out counts as gone only when its own page (and the whole list, read
again: Market.stop_state) says so too. Before 5.38.2 two lists without it were enough, and a pending stop was dropped for
a machine that still ran and billed. Everything is a fake: nothing here rents, starts or stops a machine."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "vast"))
import rulz_market as mk  # noqa: E402
import rulz_send as send_module  # noqa: E402

from test_vast_market import inst_row, world as real_market  # noqa: E402,F401  (real_market is a fixture)
import test_vast_flow as tf  # noqa: E402
import test_vast_send as ts  # noqa: E402
from test_vast_send import World, events, finish_run_and_reach_after, to_files_step, world  # noqa: E402,F401

STOPPED = {"status": "exited", "actual_status": "exited", "intended_status": "stopped", "billing": False}


def pending_stop(world):  # noqa: F811
    with world.mgr._edit() as data:
        data["pending_stops"].append({"instance": 1, "send": "x", "since": world.clock.t, "next": 0, "alerted": False,
                                      "created": world.clock.t, "asked": world.clock.t})


def a_stop_that_does_not_work(world):  # noqa: F811
    """vast.ai took the stop, the machine runs on."""
    world.market.stop_works = False
    send = world.create(after="stop")
    to_files_step(world, send)
    world.mgr.cancel(send["id"], instance_action="stop")
    assert len(world.market.of("stop")) == 1 and world.mgr._read_stops()


# ---------------------------------------------------------------- the list leaves out a machine that runs


PAGES = {"shows it": {"instances": inst_row(1)}, "no answer": None, "a refusal": {"success": False}, "a list": [],
         "no instances key": {"msg": "busy"}, "another machine": {"instances": inst_row(2)},
         "a row without an id": {"instances": {"actual_status": "running"}}}


def odd_answers(api, page):
    """vast.ai's list says `{"instances": []}` without total_instances, which reads as an empty account."""
    asked = []

    def call(method, path, *a, **k):
        asked.append(path)
        assert method == "GET"
        if path.startswith("/api/v1/instances/"):
            return mk.Reply(200, {"instances": []}, True)
        if page is None:
            raise mk.MarketError("vast.ai did not answer.", "network", False)
        return mk.Reply(200, page, True)
    api.call = call
    return asked


@pytest.mark.parametrize("page", PAGES.values(), ids=PAGES)
def test_empty_lists_and_an_odd_page_are_no_proof(tmp_path, real_market, page):  # noqa: F811
    asked = odd_answers(real_market.api, page)
    w = World(tmp_path / "w")
    w.mgr.market = real_market
    for _ in range(5):
        w.clock.t += send_module.LIST_EVERY + 1
        assert w.mgr._confirmed_gone(1) is False
    assert "/api/v0/instances/1/" in asked


@pytest.mark.parametrize("page", [{"instances": None}, {"instances": []}])
def test_a_page_that_says_there_is_no_such_machine_is_the_proof(tmp_path, real_market, page):  # noqa: F811
    odd_answers(real_market.api, page)
    w = World(tmp_path / "w")
    w.mgr.market = real_market
    for _ in range(3):
        w.clock.t += send_module.LIST_EVERY + 1
        gone = w.mgr._confirmed_gone(1)
    assert gone is True


def test_a_pending_stop_is_kept_and_made_for_a_machine_the_list_leaves_out(world):  # noqa: F811
    world.market.unlisted.add(1)
    world.machines["1"].down = True
    pending_stop(world)
    for _ in range(5):
        world.tick(70)
    assert world.mgr._read()["pending_stops"]
    world.machines["1"].down = False  # a look works: nothing runs there
    for _ in range(3):
        world.tick(70)
    assert world.market.of("stop") == [("stop", 1)] and world.market.rows[1]["billing"] is False


def test_a_stop_is_followed_sent_again_and_alerted_for_a_machine_the_list_leaves_out(world):  # noqa: F811
    a_stop_that_does_not_work(world)
    world.market.unlisted.add(1)
    for _ in range(25):
        world.tick(60)
    assert world.mgr._read_stops()
    assert len(world.market.of("stop")) == 3  # at once, after 10 minutes, after 20: as for a machine on the list
    assert len(events(world, "send_alert")) == 1


def test_a_finished_send_still_stops_a_machine_the_list_leaves_out(world):  # noqa: F811
    send = world.create(after="stop")
    finish_run_and_reach_after(world, send["id"])
    world.market.unlisted.add(1)
    done = world.run_to_end(send["id"])
    assert done["state"] == "done" and world.market.of("stop") == [("stop", 1)]
    assert "gone" not in done["result"]


def test_a_send_goes_on_when_the_list_leaves_its_machine_out(world):  # noqa: F811
    send = world.create(after="stop")
    world.until(lambda: world.view(send["id"])["step"] == "files")
    world.market.unlisted.add(1)
    done = world.run_to_end(send["id"])
    assert done["state"] == "done" and world.market.of("stop") == [("stop", 1)]


# ---------------------------------------------------------------- no proof either way, and no false alert


def test_a_page_that_cannot_be_read_is_not_gone_and_the_stop_is_asked_again(world):  # noqa: F811
    a_stop_that_does_not_work(world)
    world.market.unlisted.add(1)
    world.market.pages_fail = True
    for _ in range(8):
        world.tick(60)
    assert world.mgr._read_stops() and not events(world, "send_alert")
    for _ in range(12):
        world.tick(60)
    alerts = events(world, "send_alert")
    assert len(alerts) == 1 and "could not be confirmed" in alerts[0]["error"] and len(world.market.of("stop")) == 2
    world.market.pages_fail = False
    world.market.rows.pop(1)
    for _ in range(3):
        world.tick(60)
    assert not world.mgr._read_stops()


def test_a_pending_stop_does_not_claim_that_an_unlisted_machine_bills(world):  # noqa: F811
    world.market.rows.pop(1)  # destroyed by hand
    world.market.pages_fail = True
    world.machines["1"].down = True
    pending_stop(world)
    with world.mgr._edit() as data:
        data["pending_stops"][0]["since"] -= 1700
    for _ in range(3):
        world.tick(70)
    text = events(world, "send_alert")[0]["error"]
    assert "it still bills" not in text and "could not be confirmed" in text


def test_a_finished_send_does_not_claim_that_an_unlisted_machine_runs(world):  # noqa: F811
    send = world.create(after="stop")
    finish_run_and_reach_after(world, send["id"])
    world.market.unlisted.add(1)
    world.market.pages_fail = True
    world.machines["1"].down = True
    for _ in range(40):
        world.tick(60)
    texts = [e["error"] for e in events(world, "send_alert")]
    assert texts and not any("is running but" in t for t in texts) and world.market.of("stop")


def test_a_queued_send_does_not_wait_without_end_on_a_machine_the_list_leaves_out(world):  # noqa: F811
    """The Fleet gives no run to a machine it marked gone, and the send keeps the machine's watchdog quiet."""
    world.fleet.queue_edit("pause")
    send = world.create(after="stop")
    to_files_step(world, send)
    world.until(lambda: world.view(send["id"])["step"] == "queue")
    world.market.unlisted.add(1)
    world.fleet.discover()  # (the Fleet's list has no machine either)
    assert world.fleet.read()["instances"]["1"]["gone"]
    for _ in range(45):
        world.tick(60)
    assert world.view(send["id"])["state"] == "failed" and world.market.of("stop") == [("stop", 1)]


def test_a_send_before_its_run_ends_when_the_page_shows_the_unlisted_machine_stopped(world):  # noqa: F811
    send = world.create(after="stop")
    world.until(lambda: world.view(send["id"])["step"] == "files")
    world.market.unlisted.add(1)
    world.market.rows[1].update(STOPPED)
    world.mgr.executor = lambda *a: None  # (its worker is busy)
    for _ in range(3):
        world.tick(30)
    view = world.view(send["id"])
    assert view["state"] == "failed" and "stopped" in view["error"] and not world.market.of("stop")


def test_a_stop_ends_when_the_page_shows_the_unlisted_machine_stopped(world):  # noqa: F811
    a_stop_that_does_not_work(world)
    world.market.unlisted.add(1)
    world.market.rows[1].update(STOPPED)
    for _ in range(25):
        world.tick(60)
    assert not world.mgr._read_stops() and len(world.market.of("stop")) == 1 and not events(world, "send_alert")


def test_a_pending_stop_ends_without_an_alert_when_the_page_shows_the_unlisted_machine_stopped(world):  # noqa: F811
    world.market.unlisted.add(1)
    world.market.rows[1].update(STOPPED)
    world.machines["1"].down = True
    pending_stop(world)
    for _ in range(40):
        world.tick(60)
    assert not world.mgr._read()["pending_stops"] and not events(world, "send_alert") and not world.market.of("stop")


def test_a_finished_send_ends_without_an_alert_when_the_page_shows_the_unlisted_machine_stopped(world):  # noqa: F811
    send = world.create(after="stop")
    finish_run_and_reach_after(world, send["id"])
    world.market.unlisted.add(1)
    world.market.rows[1].update(STOPPED)
    world.machines["1"].down = True
    for _ in range(40):
        world.tick(60)
    done = world.view(send["id"])
    assert done["state"] == "done" and "already stopped" in done["steps"][-1]["text"], json.dumps(done, default=str)
    assert not events(world, "send_alert") and not world.market.of("stop")


# ---------------------------------------------------------------- a machine that is really gone


def test_a_destroyed_machine_is_gone_after_two_lists_and_its_page(world):  # noqa: F811
    world.market.rows.pop(1)
    world.clock.t += send_module.LIST_EVERY + 1
    assert world.mgr._confirmed_gone(1) is False  # one list is not enough
    assert not world.market.of("stop_state")
    world.clock.t += send_module.LIST_EVERY + 1
    assert world.mgr._confirmed_gone(1) is True and world.mgr._confirmed_gone(1) is True
    assert len(world.market.of("stop_state")) == 1


def test_the_page_is_asked_once_per_list_interval(world):  # noqa: F811
    world.market.unlisted.add(1)
    for _ in range(40):
        world.clock.t += 5
        assert not world.mgr._confirmed_gone(1)
    assert 5 <= len(world.market.of("stop_state")) <= 10  # 200 s


def test_a_machine_back_on_the_list_starts_the_wait_anew(world):  # noqa: F811
    world.market.unlisted.add(1)
    for _ in range(2):
        world.clock.t += send_module.LIST_EVERY + 1
        world.mgr._confirmed_gone(1)
    world.market.unlisted.clear()
    world.clock.t += send_module.LIST_EVERY + 1
    assert not world.mgr._confirmed_gone(1)
    world.market.rows.pop(1)
    world.clock.t += send_module.LIST_EVERY + 1
    assert not world.mgr._confirmed_gone(1)
    world.clock.t += send_module.LIST_EVERY + 1
    assert world.mgr._confirmed_gone(1)


# ---------------------------------------------------------------- a workflow's machine


@pytest.fixture
def flow(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "FakeRemote", tf.FlowRemote)
    w = tf.FlowWorld(tmp_path)
    w.sid = w.held()
    return w


@pytest.mark.parametrize("pages_fail", [False, True])
@pytest.mark.parametrize("then", ["stop", "delete", "delete-anyway"])
def test_a_workflows_ending_stops_a_machine_the_list_leaves_out(flow, then, pages_fail):
    flow.market.unlisted.add(500)
    flow.market.pages_fail = pages_fail
    for _ in range(4):
        flow.tick()
    assert flow.mgr.rental(tf.KEY)["state"] != "deleted"
    flow.mgr.end_rental(tf.KEY, then, 500 if then == "delete-anyway" else None)
    for _ in range(40):
        flow.tick()
    assert flow.market.of("stop") and flow.market.rows[500]["billing"] is False
    flow.market.pages_fail = False
    for _ in range(10):
        flow.tick()
    end = flow.mgr.ending(tf.KEY)
    assert end["state"] != "going" and "no longer on your" not in end["text"] and not flow.market.of("destroy")
    assert end["error"] == (None if then == "stop" else "not-deleted")


def test_a_workflows_ending_leaves_an_unlisted_machine_alone_that_another_run_uses(flow):
    flow.mgr._mut(flow.sid, lambda x: x["flow"].update(released=True))
    flow.market.unlisted.add(500)
    flow.mgr.fleet.runs = lambda **kw: [{"key": "k", "job": "other", "state": "running", "instance": 500}]
    flow.mgr.end_rental(tf.KEY, "stop", None)
    for _ in range(40):
        flow.tick()
    assert not flow.market.of("stop") and "in use by a run" in flow.mgr.ending(tf.KEY)["text"]


def test_an_ending_nobody_asked_for_waits_for_work_on_an_unlisted_machine(flow, monkeypatch):
    real, busy = flow.mgr._after_facts, [True]
    monkeypatch.setattr(flow.mgr, "_after_facts", lambda *a, **k: dict(real(*a, **k), no_job=not busy[0]))
    flow.market.unlisted.add(500)
    flow.mgr._mut(flow.sid, lambda x: x["flow"].update(end=flow.mgr._new_end("stop", "failed")))
    for _ in range(40):
        flow.tick()
    assert not flow.market.of("stop")
    busy[0] = False
    for _ in range(10):
        flow.tick()
    assert flow.market.of("stop")


def test_a_workflows_machine_that_is_gone_ends_as_before(flow):
    flow.market.rows.pop(500)
    flow.gone()
    flow.mgr.end_rental(tf.KEY, "stop", None)
    flow.tick()
    assert "no longer on your vast.ai account" in flow.mgr.ending(tf.KEY)["text"]
