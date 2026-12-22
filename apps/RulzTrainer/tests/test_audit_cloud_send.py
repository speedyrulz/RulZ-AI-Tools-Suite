"""Send to vast.ai (scripts/vast/rulz_send.py): bugs found by the audit of 2026-12-22. The fakes are those of
test_vast_send.py: nothing here rents, stops or reaches anything real."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_files  # noqa: E402
import test_vast_send as ts  # noqa: E402
from test_vast_send import Machine, World, offer  # noqa: E402


def refused_at_dispatch(w):
    """A send whose run passed the check and was then refused by the instance as the Fleet queue sent it."""
    w.fleet.queue_edit("pause")
    send = w.create(after="stop")
    w.until(lambda: w.mgr._raw(send["id"])["queued"])
    w.machines["1"].refuse = "boom"
    w.fleet.queue_edit("resume")
    w.until(lambda: w.view(send["id"])["state"] == "failed")
    assert "refused the run" in w.view(send["id"])["error"]
    w.machines["1"].refuse = ""
    return send


def test_retry_of_a_run_the_instance_refused_is_not_failed_by_the_old_refusal(tmp_path):
    w = World(tmp_path)
    send = refused_at_dispatch(w)
    w.fleet.queue_edit("pause")  # the run waits for its turn: the old refusal is still among the queue's last lines
    w.mgr.retry(send["id"])
    for _ in range(3):
        w.tick()
    view = w.view(send["id"])
    assert view["state"] == "waiting" and view["error"] is None
    w.fleet.queue_edit("resume")
    assert w.run_to_end(send["id"])["state"] == "done"


def test_a_second_refusal_after_a_retry_still_fails_the_send(tmp_path):
    w = World(tmp_path)
    send = refused_at_dispatch(w)
    w.machines["1"].refuse = "again"
    w.mgr.retry(send["id"])
    w.until(lambda: w.view(send["id"])["state"] == "failed", limit=10)
    assert "again" in w.view(send["id"])["error"]


def out_of_reach_failure(tmp_path):
    """A rental whose upload failed for good while it was out of reach: its stop waits for a look (pending_stops)."""
    w, send = ts.rented_with_upload(tmp_path)
    w.until(lambda: w.view(send["id"])["state"] == "failed")
    assert w.mgr._read()["pending_stops"] and not w.market.of("stop")
    w.files.on_upload = None
    return w, send


def test_a_retried_send_is_not_stopped_by_the_stop_its_failure_left_waiting(tmp_path):
    w, send = out_of_reach_failure(tmp_path)
    w.mgr.retry(send["id"])
    w.machines["500"].down = False
    done = w.run_to_end(send["id"])
    assert done["state"] == "done", done["error"]
    assert w.view(send["id"])["result"].count("stopped after the run") == 1


def test_a_new_send_on_the_instance_is_not_stopped_by_an_earlier_sends_waiting_stop(tmp_path):
    w, send = out_of_reach_failure(tmp_path)
    second = w.create(job="t2", instance=500, after="stop")
    w.machines["500"].down = False
    done = w.run_to_end(second["id"])
    assert done["state"] == "done", done["error"]


def test_a_retry_drops_the_stop_request_that_did_not_get_through(tmp_path):
    """The failure's stop request failed, so the app asks again every 2 minutes: not under a send that was retried."""
    w = World(tmp_path, ids=())
    m = w.machines["500"] = Machine(500)
    m.refuse = "boom"
    w.market.stop_errors = [ts.MarketError("Could not reach vast.ai.", "network")] * 2
    send = w.create(instance=None, rent={"offer": offer()}, after="stop")
    w.market.rows[500].update(status="running", actual_status="running")
    assert w.run_to_end(send["id"])["state"] == "failed"
    assert [x["failed"] for x in w.mgr._read()["stops"]] == [True]
    w.market.stop_errors = []
    m.refuse = ""
    w.fleet.queue_edit("pause")
    w.mgr.retry(send["id"])
    stops = len(w.market.of("stop"))
    for _ in range(3):
        w.mgr._follow_stops()
        w.clock.t += 130
    assert len(w.market.of("stop")) == stops
    w.fleet.queue_edit("resume")
    assert w.run_to_end(send["id"])["state"] == "done"
