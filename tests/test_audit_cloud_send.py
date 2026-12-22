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
