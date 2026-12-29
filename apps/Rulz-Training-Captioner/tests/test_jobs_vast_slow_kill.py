"""`caption` on a rented machine whose download is far too slow: the command is ended by force, or stopped, at every point while it
replaces the machine, and then resumed (docs/workflow-steps.md in the suite repository, "On a rented machine"). The machines
are pretend ones."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).with_name("caption_vast")))
import caption_kit as ck  # noqa: E402
import test_jobs as tj  # noqa: E402

pytestmark = tj.win_only
SLOW = 1e6  # bytes per second
make, states, made, get, all_there = ck.with_rates, ck.states, ck.made, ck.get, ck.all_there


# (where, how often it was there before, before or after it). The first machine is slow, the second is not.
KILLS = {
    "deciding": ("slow-list", 1, "before"),
    "decided": ("slow-list", 1, "after"),
    "ending": ("write ending", 1, "after"),
    "work-ended": ("halt", 1, "after"),
    "proven": ("write proven", 1, "after"),
    "delete-sent": ("delete", 1, "after"),
    "deleted": ("note deleted", 1, "after"),
    "job-closed": ("ended", 1, "after"),
    "looks-again": ("offers", 3, "after"),
    "asked-again": ("ask", 2, "after"),
    "second-sent": ("rent", 2, "after"),
    "second-rented": ("note starting", 2, "after"),
    "second-works": ("setup", 2, "after"),
}
STOPS = {name: KILLS[name] for name in ("decided", "work-ended", "delete-sent", "job-closed", "looks-again", "second-sent", "second-works")}


def s_then_stop(tmp):
    r = make(tmp, SLOW, then="stop")
    r.go()
    return r


def s_kill(at, **approval):
    def scenario(tmp):
        r = make(tmp, SLOW, **approval)
        r.go(("kill", *at))
        r.go()
        return r
    return scenario


def s_stop(at, **approval):
    def scenario(tmp):
        r = make(tmp, SLOW, **approval)
        r.go(("stop", *at))
        r.first = {"running": len(r.w.running()), "states": states(r), "machines": len(r.w.machines), "error": r.error()}
        (r.out / "STOP").unlink()
        r.go()
        return r
    return scenario


SCENARIOS = {
    "then-stop": s_then_stop, "then-stop-killed": s_kill(KILLS["decided"], then="stop"), "then-stop-stopped": s_stop(KILLS["decided"], then="stop"),
    "kill-second-noted": s_kill(("note asked", 2, "after")),
    **{f"kill-{k}": s_kill(at) for k, at in KILLS.items()}, **{f"stop-{k}": s_stop(at) for k, at in STOPS.items()},
}


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    return ck.side_by_side(SCENARIOS, tmp_path_factory, workers=12)


@pytest.mark.parametrize("name", list(KILLS))
def test_killed_while_it_is_replaced(ran, name):
    r = get(ran, f"kill-{name}")
    assert r.codes == [9, 0], r.why()
    all_there(r)
    assert r.w.rents == 2 and [m.price for m in made(r)] == [0.5, 0.51] and not r.w.machines, r.why()
    assert [s for s in states(r) if s != "none"] == ["deleted", "deleted"]


@pytest.mark.parametrize("name", list(STOPS))
def test_stopped_while_it_is_replaced(ran, name):
    r = get(ran, f"stop-{name}")
    assert r.codes == [3, 0] and r.first["running"] == 0 and r.first["machines"] == 0, r.why()
    assert set(r.first["states"]) == {"deleted"}
    all_there(r)
    assert [m.price for m in made(r)][:2] == [0.5, 0.51]


def test_one_that_made_nothing_is_deleted_though_a_stop_was_approved(ran):
    r = get(ran, "then-stop")
    assert r.codes == [0] and states(r) == ["deleted", "stopped"] and len(r.w.machines) == 1, r.why()
    r = get(ran, "then-stop-killed")
    assert r.codes == [9, 0] and states(r) == ["deleted", "stopped"], r.why()
    r = get(ran, "then-stop-stopped")
    assert r.codes == [3, 0] and r.first["states"] == ["deleted"], r.why()


def test_a_second_rent_that_may_have_been_sent_is_never_sent_again(ran):
    r = get(ran, "kill-second-noted")
    assert r.codes == [9, 2] and r.error() == "rental-unclear" and r.w.rents == 1 and not r.w.machines, r.why()
